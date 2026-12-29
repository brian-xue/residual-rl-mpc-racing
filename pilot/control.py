"""Controllers and the small interface between them and the simulation (docs/architecture.md).

A controller is any object with

    reset(ref: ReferenceData, steer, accel)   new lap; steer / accel are the commands in force at the start
    act(obs: Observation) -> Command          called once per control interval (50 ms)

``Observation`` and ``ReferenceData`` are all it gets. Neither holds the friction, the plant or the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

SLIP_MPC, SLIP_RL = "slip-mpc", "slip-rl"
CONTROLLERS = (SLIP_MPC, SLIP_RL)
BACKENDS = {  # who computes a part of a controller, by name. The first one drives if nobody chooses (docs/architecture.md, "Backends")
    "mpc": ("fast", "reference"),  # pilot.fastmpc.FastSlipMPC, and the frozen pilot.mpc.SlipMPC: the same commands to the last bit
    "policy": ("sb3", "numpy"),  # Stable-Baselines3 with its archive, and pilot.policy with an exported file: the same up to rounding
}

OPT_IN = {"mpc": ("shifted", "equality", "equality-shifted",  # experiments of Phase V-B, pilot.optin. Never a default: only for who asks for them by name
                  "structured", "structured-fused")}  # and of Phase V-C, pilot.structured


@dataclass(frozen=True)
class Observation:
    """What a controller may measure at a control instant. The vehicle state is Gym-Khana's ST state."""

    t: float  # time since the start of the lap [s]
    s: float  # position along the reference line [m]
    e_y: float  # lateral error, > 0 left of the line [m]
    e_psi: float  # yaw minus line heading [rad]
    v_plan: float  # planned speed at s [m/s]
    x: float  # centre of gravity [m]
    y: float
    delta: float  # actual steering angle [rad]
    v: float  # speed [m/s]
    yaw: float  # [rad]
    yaw_rate: float  # [rad/s]
    beta: float  # sideslip angle [rad]

    @property
    def state(self) -> np.ndarray:
        return np.array([self.x, self.y, self.delta, self.v, self.yaw, self.yaw_rate, self.beta])


@dataclass(frozen=True)
class ReferenceData:
    """What is known before the lap."""

    line: Any  # pilot.reference.Reference: s, x, y, psi, kappa, length, kappa_at(s)
    v_plan_at: Callable  # planned speed at s [m/s]
    a_plan_at: Callable  # planned acceleration at s [m/s^2]
    wall_clearance: Callable  # cap -> (s, left, right): distance from the line to the wall on each side [m]


@dataclass(frozen=True)
class Command:
    steer: float  # target steering angle [rad]; clipped, rate-limited and delayed by the simulation
    accel: float  # [m/s^2]; clipped by the simulation
    ok: bool = True  # False: the controller's solver failed and this is a fallback
    solve_s: float = 0.0  # solver time [s]
    info: dict = field(default_factory=dict)  # scalar diagnostics, added to the log


class Controller(Protocol):
    """``prepare(ref)`` is not part of it: a controller that has something to compute once per track offers it, and its ``reset`` calls it."""

    name: str

    def reset(self, ref: ReferenceData, steer: float, accel: float) -> None: ...

    def act(self, obs: Observation) -> Command: ...


def backends_of(cfg: dict, **asked) -> dict:
    """{part: name} for every part in ``BACKENDS``: what the caller asks for, else what the config says (``backends: {mpc: reference}``), else the default.
    For the policy the default is None: the file decides, and ``pilot.checkpoints.find`` gives the archive of Stable-Baselines3."""
    from . import fastmpc

    said, default = cfg.get("backends") or {}, {"mpc": fastmpc.FOR_STUDIES or BACKENDS["mpc"][0], "policy": None}
    if other := sorted(set(said) - set(BACKENDS)):
        raise ValueError(f"backends in the config: there is no {', '.join(other)}, only {', '.join(BACKENDS)}")
    out = {part: asked.get(part) or said.get(part) or default[part] for part in BACKENDS}
    for part, name in out.items():
        if name and name not in (known := (*BACKENDS[part], *OPT_IN.get(part, ()))):
            raise ValueError(f"unknown backend for {part}: {name!r}; choose from {', '.join(known)}")
    return out


class SlipMPCController:
    """The MPC with nominal vehicle parameters, set up from a config as in ``LapSim``. ``mpc_backend``: who computes it, see ``BACKENDS``."""

    name = SLIP_MPC

    def __init__(self, cfg: dict, mpc_backend: str | None = None):
        from .fastmpc import FastSlipMPC, SlipMPC
        from .sim import set_plant, vehicle_params

        if cfg["longitudinal"].get("mode") != "slip":
            raise ValueError("SlipMPCController needs longitudinal.mode: slip")
        w = cfg["longitudinal"]["slip_mpc"]
        extra = [k for k in ("oracle_mu_limits", "limit_scale", "speed_scale") if k in w] + ["friction_ellipse"] * bool(w.get("friction_ellipse"))
        if extra:
            raise ValueError(f"slip_mpc options for experiments are not supported here: {extra}")
        self.backends = {"mpc": backends_of(cfg, mpc=mpc_backend)["mpc"]}
        if self.backends["mpc"] in OPT_IN["mpc"]:
            from . import optin

            known = optin.BACKENDS
            if self.backends["mpc"] not in known:
                from . import structured

                known = structured.BACKENDS
            self.mpc_class = known[self.backends["mpc"]]
        else:
            self.mpc_class = {"fast": FastSlipMPC, "reference": SlipMPC}[self.backends["mpc"]]
        set_plant(cfg.get("model", "st"), cfg.get("tire"))
        self.params = vehicle_params(1.0)  # nominal friction, whatever the plant has
        self.mc, self.w, self.s_max = cfg["mpc"], w, cfg["limits"]["s_max"]
        self.du_max = cfg["limits"]["sv_max"] * self.mc["Ts"]
        self.tau = self.mc["delay_comp_s"]
        self.ref = None

    def reset(self, ref, steer=0.0, accel=0.0):
        # a new MPC each lap: the warm start and the previous prediction must not leak into the next lap
        self.mpc = self.mpc_class(self.params, self.mc["Ts"], self.mc["N"], {k: self.mc[k] for k in ("q_y", "q_psi", "r_du", "q_terminal")},
                                  self.w, self.s_max, self.du_max)
        self.ref, self.steer_prev, self.accel_prev = ref, steer, accel

    def act(self, obs):
        r = self.ref
        steer, accel, ok, t, _ = self.mpc.solve(obs.e_y, obs.e_psi, obs.beta, obs.yaw_rate, obs.v, self.steer_prev, self.accel_prev,
                                                obs.s, r.v_plan_at, r.a_plan_at, r.line.kappa_at, tau=self.tau)
        self.steer_prev, self.accel_prev = steer, accel  # the MPC's own command, without any residual
        slack = float(self.mpc.last_slack.max()) if ok else float("nan")
        return Command(steer, accel, ok, t, dict(delta_mpc=steer, a_mpc=accel, delta_res=0.0, a_res=0.0, slack_max=slack))


class _PolicyView:
    """The attributes ``residual_env.build_obs`` reads from a ``LapSim``, and nothing else."""

    a_res = 0.0

    def __init__(self, ref: ReferenceData, s_max: float, ts: float):
        self.ref, self.vplan_at, self.aplan_at, self.s_max, self.Ts = ref.line, ref.v_plan_at, ref.a_plan_at, s_max, ts
        self.track = self  # build_obs calls sim.track.wall_side_clearance
        self.wall_side_clearance = ref.wall_clearance

    def update(self, obs: Observation, cmd: Command):
        self.st = obs.state
        self.s, self.e_y, self.e_psi, self.v, self.vp = obs.s, obs.e_y, obs.e_psi, obs.v, obs.v_plan
        self.d_mpc, self.a_mpc = cmd.steer, cmd.accel
        return self


class SteeringResidualController:
    """A base controller plus the steering output of a trained residual policy.

    The policy has two outputs, steering and acceleration. Only steering is used. The acceleration residual is 0,
    and the policy observes 0 as its previous acceleration residual, as in the experiments behind this setup
    (docs/accel_scale_plan.md, docs/generalization_plan.md)."""

    name = SLIP_RL

    def __init__(self, base, checkpoint, cfg: dict, policy_backend: str | None = None):
        from .checkpoints import load_compatible

        rc = cfg["residual"]
        if rc.get("apply_accel", False):
            raise ValueError("residual.apply_accel: true is not supported: this controller applies the steering residual only")
        if rc.get("kind", "output") != "output" or rc.get("obs_history", 0) or rc.get("base_K", 0.0):
            raise ValueError("this controller supports the arm R observation and action layout only")
        self.base, self.checkpoint = base, str(checkpoint)
        self.s_max, self.ts = cfg["limits"]["s_max"], cfg["mpc"]["Ts"]
        self.policy, who = load_compatible(checkpoint, rc, backends_of(cfg, policy=policy_backend)["policy"])
        self.backends = {**getattr(base, "backends", {}), "policy": who}

    def prepare(self, ref):
        """What can be computed as soon as the track is known: the distances to the walls, if the policy observes them. About 0.1 s for a new track, which
        then keeps them. ``reset`` calls this, so that no control step has to wait for it; who loads a track ahead of the start can call it then."""
        from .residual_env import WALL_CAP

        if self.policy.wall_obs:
            ref.wall_clearance(WALL_CAP)

    def reset(self, ref, steer=0.0, accel=0.0):
        self.prepare(ref)
        self.base.reset(ref, steer, accel)
        self.policy.reset()
        self.view = _PolicyView(ref, self.s_max, self.ts)

    def act(self, obs):
        cmd = self.base.act(obs)
        d_res, _ = self.policy(self.view.update(obs, cmd))
        self.policy.prev_a = 0.0
        return Command(cmd.steer + d_res, cmd.accel, cmd.ok, cmd.solve_s, {**cmd.info, "delta_res": d_res, "a_res": 0.0})


def make_controller(name: str, cfg: dict, checkpoint=None, mpc_backend: str | None = None, policy_backend: str | None = None):
    """``checkpoint`` is required for ``slip-rl``; there is no fallback to another controller.
    ``mpc_backend``: "fast" or "reference"; None: what the config says in ``backends``, else "fast".
    ``policy_backend``: "sb3" or "numpy"; None: what the config says, else whichever ``checkpoint`` is for. A file for the other one is an error."""
    if name == SLIP_MPC:
        if checkpoint is not None or policy_backend is not None:
            raise ValueError(f"{SLIP_MPC} takes no checkpoint and no policy backend")
        return SlipMPCController(cfg, mpc_backend)
    if name == SLIP_RL:
        if checkpoint is None:
            raise ValueError(f"{SLIP_RL} needs a policy checkpoint (see pilot.checkpoints)")
        return SteeringResidualController(SlipMPCController(cfg, mpc_backend), checkpoint, cfg, policy_backend)
    raise ValueError(f"unknown controller {name!r}; choose from {', '.join(CONTROLLERS)}")
