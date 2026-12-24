"""Diagnostics of the Phase II benchmark: policy inputs outside the training range, and what the car does in each sector.

Neither feeds back into a controller or a score (docs/phase2_benchmark.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from .closedloop import ROOT
from .residual_env import PREVIEW_T, WALL_PREVIEW_T

_t = lambda name, ts: [f"{name}@{t:g}s" for t in ts]  # noqa: E731
# order of ``residual_env.residual_obs`` + ``ObsExtras`` for the frozen policies (arm R)
INPUTS = ["e_y", "e_psi", "v", "v_error", "yaw_rate", "beta", "yaw_rate_error", "delta", "delta_mpc", "prev_steer_residual", *_t("curvature", PREVIEW_T),
          *_t("planned_ay", PREVIEW_T), "prev_accel_residual", *_t("planned_ax", PREVIEW_T), *_t("gap_left", WALL_PREVIEW_T), *_t("gap_right", WALL_PREVIEW_T), "a_mpc"]
MARGIN = 0.01  # an input counts as outside if it leaves the range by more than this share of its width


# ------------------------------------------------------------------------------------------------ policy inputs
def training_inputs(seed: int, chunk: int, steps=8000) -> np.ndarray:
    """Inputs of a frozen policy in its own training environment, with its training noise and both outputs active.

    The training runs did not save their inputs. This replays the same environment with the finished policy, so it covers what the
    policy saw late in training. Earlier, worse policies saw more, so the true range is somewhat wider."""
    import torch
    from stable_baselines3 import PPO

    from .checkpoints import find
    from .residual_env import ResidualRacingEnv

    torch.set_num_threads(1)
    torch.manual_seed(1000 * seed + chunk)
    cfg = yaml.safe_load((ROOT / f"results_st_pacejka/slip_rl/R/s{seed}/train_config.yaml").read_text())
    env, model = ResidualRacingEnv(cfg, seed=90000 + 100 * seed + chunk), PPO.load(find(seed), device="cpu")
    out, (obs, _) = [], env.reset()
    while len(out) < steps:
        out.append(obs)
        obs, _, end, cut, _ = env.step(model.predict(obs, deterministic=False)[0])
        if end or cut:
            obs, _ = env.reset()
    return np.array(out)


def input_ranges(chunks: dict) -> pd.DataFrame:
    """``chunks``: {seed: [arrays]}. One row per policy and input."""
    rows = []
    for seed, arrays in chunks.items():
        x = np.concatenate(arrays)
        if x.shape[1] != len(INPUTS):
            raise ValueError(f"the policy has {x.shape[1]} inputs, expected {len(INPUTS)}")
        q = np.quantile(x, [0.001, 0.999], axis=0)
        rows += [dict(seed=seed, input=n, lo=x[:, i].min(), hi=x[:, i].max(), q001=q[0, i], q999=q[1, i], steps=len(x)) for i, n in enumerate(INPUTS)]
    return pd.DataFrame(rows)


class InputRecorder:
    """Stands in for the policy network of one controller, passes everything through and keeps the inputs."""

    def __init__(self, model, ranges: pd.DataFrame):
        self.model, self.seen = model, []
        w = MARGIN * (ranges.hi - ranges.lo).to_numpy()
        self.lo, self.hi = ranges.lo.to_numpy() - w, ranges.hi.to_numpy() + w

    def predict(self, obs, **kw):
        self.seen.append(np.array(obs))
        return self.model.predict(obs, **kw)

    def take(self) -> dict:
        """Counts per input since the last call: steps below and above the training range, and the extremes."""
        x, self.seen = np.array(self.seen, float), []
        below, above = x < self.lo, x > self.hi
        return dict(steps=len(x), any=int((below | above).any(axis=1).sum()), below=below.sum(axis=0), above=above.sum(axis=0), lo=x.min(axis=0), hi=x.max(axis=0))


# ------------------------------------------------------------------------------------------------ sectors
def _shape(p, v):
    """Speeds in one sector, and how far before its end the car leaves its highest and its lowest speed (within 0.1 m/s)."""
    i, j = int(v.argmax()), int(v.argmin())
    last = lambda ok: float(p[-1] - p[np.flatnonzero(ok)[-1]])  # noqa: E731
    return dict(v_in=float(v[0]), v_max=float(v[i]), v_min=float(v[j]), v_out=float(v[-1]), drop_m=last(v >= v[i] - 0.1), rise_m=last(v <= v[j] + 0.1))


def tire_use(log: pd.DataFrame, cfg: dict, mu_scale: float) -> np.ndarray:
    """Share of the true grip used by the (front, rear) tires at every row of a log. Privileged: it needs the friction."""
    from gymkhana.envs.dynamic_models.utils import accl_constraints

    from .sim import set_plant, vehicle_params
    from .tires import axle_forces

    set_plant(cfg["model"], cfg["tire"])
    veh, use = vehicle_params(mu_scale), []
    for r in log.itertuples():
        a = accl_constraints(r.v, float(np.clip(r.accel_cmd, -veh["a_max"], veh["a_max"])), veh["v_switch"], veh["a_max"], veh["v_min"], veh["v_max"])
        f = axle_forces(np.array([r.x, r.y, r.delta, max(r.v, 0.5), r.yaw, r.yaw_rate, r.slip]), a, veh, veh["tire_model"])
        use.append([np.hypot(f["fx" + k], f["fy" + k]) / (veh["mu"] * f["fz" + k]) for k in "fr"])
    return np.array(use).reshape(-1, 2)


def sector_profile(log: pd.DataFrame, track, gates: pd.DataFrame, start_s: float, lap: int, mu_scale: float) -> list[dict]:
    """One row per sector for one lap of a stint: the car, the plan (``plan_*``), and what limited it.

    drop_m: the car leaves its highest speed this far before the end of the sector (on a straight: where it brakes for the corner).
    rise_m: the same for its lowest speed (in a corner: where it accelerates out of it). Both also for the plan."""
    from .sim import set_plant, vehicle_params

    ref, cfg = track.ref, track.cfg
    L = ref.length
    s_g = np.array([ref.project(g.x, g.y)[0] for g in gates.itertuples()])
    edges = lap * L + np.r_[0.0, np.mod(s_g[1:] - start_s, L), L]
    if log.progress.iloc[-1] < edges[-1]:
        return []
    set_plant(cfg["model"], cfg["tire"])
    veh = vehicle_params(mu_scale)
    sp_ = cfg["speed_plan"]
    v_ref = track.plan(min(8.0, sp_["a_lat_cap"]), None, sp_["friction_ellipse"])
    d_max, a_step = cfg["limits"]["sv_max"] * cfg["mpc"]["Ts"], cfg["longitudinal"]["slip_mpc"]["da_max"]
    d = log[(log.progress > edges[0] - 2.0) & (log.progress < edges[-1] + 2.0)].copy()
    lim = veh["a_max"] * np.minimum(1.0, veh["v_switch"] / np.maximum(d.v, 1e-3))  # what the motor can give
    d["motor"] = (d.accel_cmd >= lim - 0.05) & (d.v > veh["v_switch"])
    d["steer_rate"], d["accel_step"] = d.delta_mpc.diff().abs() >= d_max - 1e-4, d.accel_cmd.diff().abs() >= a_step - 1e-3
    d["use_f"], d["use_r"] = tire_use(d, cfg, mu_scale).T
    d["wall"] = [track.geo.wall_clearance(r.x, r.y, r.yaw) for r in d.itertuples()]
    d["a_real"] = np.gradient(d.v, d.t)
    rows = []
    for g, a, b in zip(gates.itertuples(), edges[:-1], edges[1:]):
        p = np.linspace(a, b, max(int((b - a) / 0.1), 2) + 1)
        s = np.mod(p + start_s, L)
        v, vp = np.interp(p, d.progress, d.v), np.interp(s, np.r_[ref.s, L], np.r_[v_ref, v_ref[0]])
        w = d[(d.progress >= a) & (d.progress < b)]
        apex = int(np.abs(ref.kappa_at(s)).argmax())
        t = lambda z: float(np.sum(np.diff(p) * 2 / (z[1:] + z[:-1])))  # noqa: E731
        rows.append(dict(sector=g.sector, length=b - a, plan_time=t(vp), **_shape(p, v), v_apex=float(v[apex]), **{f"plan_{k}": x for k, x in _shape(p, vp).items()}, plan_v_apex=float(vp[apex]),
                         ey_rms=float(np.sqrt((w.e_y**2).mean())), ey_max=float(w.e_y.abs().max()), wall_min=float(w.wall.min()), tire_f=float(w.use_f.max()), tire_r=float(w.use_r.max()),
                         a_max=float(w.a_real.max()), a_min=float(w.a_real.min()), motor_limited=float(w.motor.mean()), steer_rate_limited=float(w.steer_rate.mean()),
                         accel_step_limited=float(w.accel_step.mean()), slack=float((w.slack_max > 1e-4).mean())))
    return rows
