"""Residual RL on top of the kinematic MPC (or, opt-in, the slip-aware MPC: docs/slip_rl_plan.md).

The learned policy adds a steering residual to the MPC command at every control instant (20 Hz):

    delta = clip(delta_MPC + r_max * pi(obs), +-s_max)        (then the shared 3.2 rad/s rate limit)

Everything else is the pilot's closed loop (``pilot.closedloop.LapSim``): same reference line, speed plan,
longitudinal controller, MPC, servo, steering limits and per-step validity checks. The policy only sees
generic, track-independent signals (tracking errors, vehicle state, the MPC's own command and a curvature /
lateral-acceleration preview); it never sees the arc length s or the true friction.

Training distribution (domain randomisation): friction mu/mu0 ~ U(mu_range), speed level a_lat drawn from a
0.5 m/s^2 grid over a_lat_range, start anywhere on the lap with a small pose offset and steady-state
steering, episodes of ``episode_steps`` control steps (truncated, so values bootstrap).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .closedloop import LapSim, Scenario, Track
from .sim import NOMINAL_PARAMS, make_env

# Keep the training and evaluation API available to existing callers.
from .inference import (AY_SCALE, HIST_DIM, HIST_DIMS, INN_SCALE, OBS_DIM, OBS_DIM_DUAL, PREVIEW_T,
                        WALL_CAP, WALL_OBS_SCALE, WALL_PREVIEW_T, ObsExtras, ResidualPolicy, _LapResidual,
                        _LOCK, _MODELS, _READ, build_obs, load_model, model_in, obs_dim, residual_obs,
                        residual_opts, speed_scale, wall_gaps)


class ResidualRacingEnv(gym.Env):
    """Gymnasium env: one step = one MPC control interval (Ts = 50 ms, 5 physics steps)."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: dict, seed: int | None = None):
        super().__init__()
        rc = cfg["residual"]
        self.cfg, self.rc = cfg, rc
        self.r_max = rc["r_max"]
        self.ra_max = float(rc.get("accel_r_max", 0.0))  # > 0: dual channel (steering + acceleration residual)
        self.wall_obs = bool(rc.get("obs_wall_clearance", False))  # side-wall gaps in the observation
        self.K = rc.get("base_K", 0.0)
        self.opts = residual_opts(rc)
        self.speed_kind = self.opts["kind"] == "speed"
        if self.speed_kind and cfg["longitudinal"].get("mode") != "slip":
            raise ValueError("residual.kind: speed needs longitudinal.mode: slip (it scales SlipMPC's speed reference)")
        if self.speed_kind and self.ra_max > 0:
            raise ValueError("residual.kind: speed has a single action; set accel_r_max: 0")
        if self.opts["obs_history"] and self.opts["obs_history_features"] == "f2" and \
                cfg["longitudinal"].get("mode") != "slip":
            raise ValueError("obs_history_features: f2 needs longitudinal.mode: slip (SlipMPC's model innovation)")
        self.extras = ObsExtras(self.opts)
        # training tracks (residual.tracks, default: the config's track). One Track + simulator env per track,
        # built once; with several tracks each episode draws one uniformly (episodes have a fixed length, so this
        # gives about equal samples per track). A single track draws nothing extra from the rng.
        self.track_names = list(rc.get("tracks") or [cfg["track"]])
        self._tracks = {}
        for name in self.track_names:
            tc = {**cfg, "track": name}
            self._tracks[name] = (tc, Track(tc), make_env(name, 1.0, cfg["steer_mode"], cfg["dt"], max_steps=10**9))
        self.track_name = self.track_names[0]
        self.track_cfg, self.track, self._env = self._tracks[self.track_name]
        # kind "speed" uses the dual-channel layout (planned-acceleration preview) with the scale in the
        # previous-residual slot; its previous-acceleration slot is always 0
        self.obs_dim = obs_dim(1.0 if self.speed_kind else self.ra_max, self.wall_obs) + self.extras.dim
        self.observation_space = spaces.Box(-5.0, 5.0, (self.obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2 if self.ra_max > 0 else 1,), np.float32)
        lo, hi = rc["a_lat_range"]
        self.a_lat_levels = np.arange(lo, hi + 1e-9, 0.5)
        self.sim = None
        self._rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        rng, rc, opt = self._rng, self.rc, options or {}
        if "track" in opt:
            self.track_name = opt["track"]
        elif len(self.track_names) > 1:
            self.track_name = self.track_names[int(rng.integers(len(self.track_names)))]
        self.track_cfg, self.track, self._env = self._tracks[self.track_name]
        scn = Scenario(
            a_lat=float(opt.get("a_lat", rng.choice(self.a_lat_levels))),
            mu_scale=float(opt.get("mu_scale", rng.uniform(*rc["mu_range"]))),
            start_s=float(opt.get("start_s", rng.uniform(0.0, self.track.ref.length))),
        )
        ey0 = rng.uniform(-1, 1) * rc["init_ey_m"]
        epsi0 = rng.uniform(-1, 1) * rc["init_epsi_rad"]
        self.sim = LapSim(self.track, scn, self.K, self.track_cfg, log=False, env=self._env, ey0=ey0, epsi0=epsi0,
                          steady_init=True)
        self.prev_res = self.prev_ares = 0.0
        self.prev_s = 1.0
        self.extras.reset()
        self.n = 0
        self.sim.plan()
        return self._obs(0.0, 0.0), {"a_lat": scn.a_lat, "mu_scale": scn.mu_scale, "track": self.track_name}

    def _obs(self, res, ares):
        return build_obs(self.sim, self.r_max, self.ra_max, self.wall_obs, self.opts, self.extras, res, ares,
                         self.prev_s)

    def step(self, action):
        sim, rc = self.sim, self.rc
        if self.speed_kind:  # arm P': the action scales the speed reference of the NEXT solve (50 ms later)
            sc = speed_scale(action[0], self.opts["speed_range"])
            sim.smpc.set_speed_scale(sc)
            res = ares = 0.0
        else:
            res = float(np.clip(action[0], -1.0, 1.0)) * self.r_max
            ares = float(np.clip(action[1], -1.0, 1.0)) * self.ra_max if self.ra_max > 0 else 0.0
        p0 = sim.progress
        sim.apply(res, ares)
        sim.advance_interval()
        self.n += 1
        w = rc["reward"]
        dprog = sim.progress - p0
        ratio = dprog / max(sim.vp * sim.Ts, 1e-3)  # progress relative to the speed plan this step
        rew = (w["progress"] * ratio
               - w["e_y"] * sim.e_y**2
               - w["res"] * res**2
               - w["dres"] * (res - self.prev_res) ** 2
               - w["off_track"] * (sim.off_in_interval > 0))
        if self.ra_max > 0:  # dual channel: gentle acceleration-residual regularisation (size and chatter)
            rew -= w.get("ares", 0.0) * ares**2 + w.get("dares", 0.0) * (ares - self.prev_ares) ** 2
        if w.get("slow", 0.0) > 0:  # opt-in: hinge on running slower than slow_ratio x plan (the lap-time rule is 1.05)
            rew -= w["slow"] * max(w["slow_ratio"] - ratio, 0.0)
        if w.get("beta", 0.0) > 0:  # high sideslip, before it becomes a spin
            rew -= w["beta"] * max(abs(sim.st[6]) - w["beta_soft_rad"], 0.0) ** 2
        if self.speed_kind:  # opt-in chatter penalty on the speed scale
            rew -= w.get("dspeed", 0.0) * (sc - self.prev_s) ** 2
            self.prev_s = sc
        self.prev_res, self.prev_ares = res, ares
        terminated = truncated = False
        info = {}
        if sim.outcome in ("wall_collision", "spin"):
            rew -= w["crash"]
            terminated = True
        elif abs(sim.e_y) > self.cfg["qualifying"]["max_abs_ey_m"]:
            rew -= w["crash"]
            terminated = True
            sim.outcome = "lateral_error"
        elif sim.done or self.n >= rc["episode_steps"]:
            truncated = True
        if terminated or truncated:
            info["outcome"] = sim.outcome or "running"
            info["track"] = self.track_name
            obs = np.zeros(self.obs_dim, np.float32) if sim.outcome == "wall_collision" else self._obs(res, ares)
            return obs, float(rew), terminated, truncated, info
        sim.plan()
        return self._obs(res, ares), float(rew), False, False, info
