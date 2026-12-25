"""One run, driven one control interval at a time. ``pilot.closedloop.LapSim`` does the driving; this class keeps what it does.

    run = Session(Setup(track="Monza", direction="forward", line="L0", plan="v8.4_a4_b4", mu_scale=0.8, controller="slip-mpc"))
    frame = run.step()         # one interval of 50 ms, None when the run is over
    run.advance()              # the rest
    run.save("runs/a_lap")     # a standard telemetry file (docs/telemetry.md)

``Session(setup, controller=make)`` drives with a controller of your own: a keyboard, another planner. ``make(cfg)`` returns an object with the
interface of ``pilot.control.Controller``. It is a function, because a branch needs a controller of its own. For a screen that runs faster than 20 Hz,
``frame["fine"]`` has the car at every physics step of 10 ms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import bench, telemetry
from ..checkpoints import find, identify
from ..closedloop import LapSim, Scenario
from ..runner import STATE, Result, _metrics
from ..sim import agent
from . import probe
from .setup import Setup, controller_of, start_of, track_of

FINE = ("t", "x", "y", "delta", "v", "yaw", "yaw_rate", "slip", "s", "e_y", "tires_in", "steer_rate_cmd", "steer_rate")  # what the simulator does in a physics step
TIRES = ("accel_applied", "a_lat", "alpha_front", "alpha_rear", "tire_use_front", "tire_use_rear", "slide_front", "slide_rear")
TIMES = ("solve_ms", "act_ms")  # the computer's, not the run's: different every time
FIELDS = {  # name: (group, unit, meaning), as in pilot.telemetry.COLUMNS, whose names are used wherever it has one
    **telemetry.COLUMNS,
    "k": ("measured", "", "control interval, from 0"),
    "delta_policy": ("controller", "rad", "steering residual the policy asked for; differs from delta_res only in a branch"),
    "delta_req": ("controller", "rad", "steering command before the angle limit: MPC + residual, and what a branch puts in"),
    "a_lat": ("truth", "m/s^2", "lateral acceleration of the centre of gravity, from the tire forces"),
    "alpha_front": ("truth", "rad", "slip angle of the front tires"),
    "alpha_rear": ("truth", "rad", "slip angle of the rear tires"),
    "slide_front": ("truth", "", "front slip angle / slip angle of the largest side force; above 1 the tires slide"),
    "slide_rear": ("truth", "", "rear slip angle / slip angle of the largest side force; above 1 the tires slide"),
    "steer_rate_cmd": ("actuator", "rad/s", "steering rate the servo asks for in this physics step"),
    "steer_rate": ("actuator", "rad/s", "steering rate that acts on the wheels in this physics step, two steps later"),
    "solver_status": ("controller", "", "what OSQP says about its solution"),
    "solver_iterations": ("controller", "", "iterations of OSQP"),
    "solver_primal": ("controller", "", "how far the solution is from meeting its constraints"),
    "solver_dual": ("controller", "", "how far the solution is from being optimal"),
    "slack_step": ("controller", "", "step of the prediction, 1 to 20, with the largest violation of the slip limits; 0 if there is none"),
}


class _Sim(LapSim):
    """LapSim that also writes down every physics step. It only reads: the lap is the same to the last bit."""

    fine: list | None = None

    def _here(self) -> list[float]:
        return [self.t, *agent(self.env).state[:7], self.s, self.e_y, int(self.tires_in.sum())]

    def _physics(self):
        car = agent(self.env)
        row = [*self._here(), 0.0, car.steer_buffer[-1] if len(car.steer_buffer) == car.steer_buffer_size else 0.0]
        ended = super()._physics()
        row[-2] = self.servo.pending[-1]
        self.fine.append([float(x) for x in row])
        return ended


class Session:
    """``frames``: one dict per control interval (``FIELDS``, and the keys below). ``memory``: what was remembered at every control instant
    (``probe.MEMORY``), one more than there are frames, because it includes now.

    A frame describes the control instant at which the interval starts and what the controller decided there. Also in it:

        fine     {name: array} of FINE and TIRES at every physics step of the interval, its start and its end included
        plan     the MPC's prediction for the next second (``probe.prediction``), or None
        flags    limits that were reached or broken in the interval (``probe.FLAGS``)
        policy   what the policy was shown; policy_outside: the names of the inputs outside their training range
        ended    how the run ended in this interval, or ''
    """

    def __init__(self, setup: Setup, changes=(), controller=None):
        from .branch import Driver

        self.setup, self.changes, self.track, self._make = setup, tuple(changes), track_of(setup), controller
        self.cfg, self.start_s = self.track.cfg, start_of(setup, self.track)
        inner = controller(self.cfg) if controller else controller_of(setup, self.cfg)
        self.controller = Driver(inner, self.changes, self.cfg) if self.changes else inner
        self.a_lat = setup.a_lat if setup.a_lat is not None else bench.requested(self.track)
        self.sim = _Sim(self.track, Scenario(self.a_lat, setup.mu_scale, self.start_s), 0.0, self.cfg, ey0=setup.ey0, epsi0=setup.epsi0, dv0=setup.dv0, trim_init=True, controller=self.controller,
                        goal_m=setup.goal_m)  # as in pilot.runner.run
        self.steps_max = float("inf") if setup.duration is None else round(setup.duration / self.sim.Ts)
        self.car = dict(agent(self.sim.env).params)
        self.limits = probe.limits_of(self.cfg, self.car)
        self.frames: list[dict] = []
        self.memory = [probe.snapshot(self.sim, self.controller)]
        self.end = self._end()
        self._open = True
        self._close_if_done()

    def again(self, *changes) -> Session:
        """The same run from its start, not driven yet, with further ``changes``."""
        return Session(self.setup, (*self.changes, *changes), self._make)

    # ---------------------------------------------------------------- driving
    @property
    def done(self) -> bool:
        return self.sim.done or self.sim.n_ctrl >= self.steps_max

    @property
    def outcome(self) -> str:
        """completed, wall_collision, spin, timeout; running: not ended (yet), or stopped by ``duration``"""
        return self.sim.outcome or "running"

    @property
    def t(self) -> float:
        return self.sim.t

    def seed_at(self, k: int) -> int | None:
        """Whose policy makes the residual in control interval ``k``: that of the setup, or of a change."""
        return next((c.seed for c in reversed(self.changes) if c.seed is not None and c.on(k)), self.setup.seed)

    def step(self) -> dict | None:
        """The controller decides once, then the car drives for one control interval. None if the run is over."""
        if self.done:
            return None
        if not self._open:
            raise RuntimeError("this session has been closed")
        sim, before = self.sim, self.memory[-1]
        k = sim.n_ctrl
        sim.plan()
        plan, seen, info = probe.prediction(sim, self.controller, before), probe.policy_seen(self.controller), probe.solver_info(self.controller)
        sim.apply()
        sim.fine = []
        sim.advance_interval()
        self.frames.append(self._frame(k, plan, seen, info))
        self.memory.append(probe.snapshot(sim, self.controller))
        self.end = self._end()
        self._close_if_done()
        return self.frames[-1]

    def advance(self, steps: int | None = None) -> list[dict]:
        """``steps`` intervals, or all that are left. Returns the new frames."""
        out = []
        while (steps is None or len(out) < steps) and (f := self.step()) is not None:
            out.append(f)
        return out

    def close(self):
        """Gives the simulator back for other runs. The session can still be read, but not driven on."""
        if self._open:
            self.sim.close()
            self._open = False

    def _close_if_done(self):
        if self.done:
            self.close()

    # ---------------------------------------------------------------- what is kept
    def _frame(self, k, plan, seen, info) -> dict:
        sim, fine = self.sim, self.sim.fine
        row = {n: x.item() if hasattr(x, "item") else x for n, x in sim.rows[-1].items() if n != "delta_ff"}
        row["tires_in"], row["progress"] = row.pop("n_tires_in"), row["progress"] - sim.progress0
        fine.append([*(float(x) for x in sim._here()), *fine[-1][-2:]])  # the end of the interval, under the last commands
        grip = [probe.tires(f[1:8], row["accel_cmd"], self.car) for f in fine]
        fine = {**dict(zip(FINE, np.array(fine).T)), **{n: np.array([g[n] for g in grip]) for n in TIRES}}
        slack = plan["slack"] if plan else np.zeros(1)
        f = dict(k=k, **{"a_mpc": np.nan, "delta_res": 0.0, "a_res": 0.0, "slack_max": 0.0, **row}, delta_req=float(sim.d_mpc), **{n: grip[0][n] for n in (*TIRES, "fy_front", "fy_rear")},
                 x_ref=float(self.track.ref.pose_at(row["s"])[0]), y_ref=float(self.track.ref.pose_at(row["s"])[1]), **info,
                 slack_step=int(slack.argmax()) + 1 if slack.max() > probe.SLACK else 0, fine=fine, plan=plan, policy=seen[0], policy_outside=seen[1], ended=sim.outcome or "")
        f.setdefault("delta_policy", f["delta_res"])
        f["flags"] = probe.flags_of(f, fine, self.limits, self.memory[-1])
        return f

    def _end(self) -> dict:
        sim = self.sim
        return dict(t=sim.t, s=float(sim.s), progress=float(sim.progress - sim.progress0), e_y=float(sim.e_y), outcome=sim.outcome, **dict(zip(STATE, map(float, agent(sim.env).state[:7]))))

    def result(self) -> Result:
        """The run so far as ``pilot.runner.run`` would return it: for pilot.telemetry, pilot.bench, pilot.replay."""
        if not self.frames:
            raise ValueError("nothing has been driven yet")
        s, log = self.setup, pd.DataFrame(self.sim.rows)
        if s.goal_m is not None:
            log["progress"] -= self.sim.progress0
        return Result(self.controller.name, dict(track=self.cfg["track"], a_lat=self.a_lat, mu_scale=s.mu_scale, start_s=self.start_s, ey0=s.ey0, epsi0=s.epsi0, dv0=s.dv0),
                      _metrics(self.sim.summary(), log, self.sim, self.cfg), log, dict(self.end), self.cfg)

    def telemetry(self) -> telemetry.Telemetry:
        """In the format of docs/telemetry.md. What a branch changed is in the metadata under ``session``."""
        own, seed = self._make is not None, self.setup.seed
        tel = telemetry.from_result(self.result(), self.track, None if own or seed is None else identify(find(seed)))
        tel.meta["session"] = dict(setup={k: v for k, v in self.setup.as_dict().items() if k != "config"}, own_controller=own, changes=[c.as_dict() for c in self.changes if c.what()])
        return tel

    def save(self, path):
        return telemetry.save(self.telemetry(), path)
