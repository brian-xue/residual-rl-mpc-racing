"""Steering planned anew every 50 ms while the car skids. Phase II, step 2C-1 (docs/phase2_step2c1.md, configs/phase2_step2c1.yaml).

An experiment. No recommended controller uses it, and nothing changes unless somebody wraps a controller in it:

    ctl = Replanner(make_controller("slip-mpc", cfg), friction=0.65, settings=spec()["planner"])

``inner`` drives as always, with everything it remembers. When the car turns much faster than the line asks for, the steering is taken over: in every
control interval many steering sequences are tried on a model of the car (the tire curve, the steering with its delay and rate limit), and the first
command of the best one is sent. When the car is calm again, ``inner`` steers again. The acceleration always stays that of ``inner``.

Strictly causal. ``Replanner`` is a controller like any other (pilot.control): it gets the measurement of this instant and what is known before the lap,
and it remembers its own commands. It does not know that there is a push, when, how strong or how long, nor the true friction: ``friction`` is what it
is told to believe. The simulator, the push and the logs of other runs cannot be reached from here.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_k, "1")
import functools  # noqa: E402
import time  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from . import bench, disturb  # noqa: E402
from . import recover as rc  # noqa: E402
from .closedloop import ROOT  # noqa: E402
from .control import Command  # noqa: E402
from .runner import run  # noqa: E402

CONFIG = ROOT / "configs/phase2_step2c1.yaml"
WHEELBASE = rc.P["lf"] + rc.P["lr"]
STEPS = 5  # physics steps per control interval


@functools.cache
def spec() -> dict:
    return yaml.safe_load(CONFIG.read_text())


# ------------------------------------------------------------------------------------------------ the plan
@numba.njit(cache=True)
def _cost(x0, pend, i0, steer, accel, still, models, line, body, w):
    """Mean cost of one steering sequence over the ``models`` (one per friction that is thought possible)."""
    c = 0.0
    for p in models:
        c += rc._roll(x0.copy(), pend.copy(), steer, accel, still, p, line, i0, body, w, False, None)
    return c / len(models)


@numba.njit(cache=True)
def _plan(x0, pend, i0, guesses, accel, models, line, body, w, samples, elite, rounds, spread, least, seed):
    """Cross-entropy search over the steering angle per interval, started from the best of ``guesses``. Returns the best sequence and its cost."""
    np.random.seed(seed)
    n, top = guesses.shape[1], models[0][10]
    still = np.zeros((n, 2))  # no push: nobody has told the car about one
    S, C = np.empty((samples, n)), np.empty(samples)
    best, low = guesses[0].copy(), 1e18
    for g in range(len(guesses)):
        c = _cost(x0, pend, i0, guesses[g], accel, still, models, line, body, w)
        if c < low:
            low, best = c, guesses[g].copy()
    mean, sd = best.copy(), np.full(n, spread)
    for _ in range(rounds):
        for m in range(samples):
            for j in range(n):
                S[m, j] = min(max(mean[j] + sd[j] * np.random.randn(), -top), top)
            C[m] = _cost(x0, pend, i0, S[m], accel, still, models, line, body, w)
        order = np.argsort(C)[:elite]
        if C[order[0]] < low:
            low, best = C[order[0]], S[order[0]].copy()
        for j in range(n):
            mean[j] = S[order, j].mean()
            sd[j] = max(S[order, j].std(), least)
    return best, low


def map_of(ref) -> np.ndarray:
    """What is known of the track before the lap, per point of the line: x, y, heading, curvature, room to the left and right, planned speed."""
    line, near = ref.line, ref.wall_clearance()
    n = line.n
    free = [np.where(near[i][:n] >= 1.5 - 1e-9, 10.0, near[i][:n]) for i in (1, 2)]  # no wall within 1.5 m: only the limit of 0.5 m beside the line
    return np.c_[line.x[:n], line.y[:n], line.psi[:n], line.kappa[:n], *free, ref.v_plan_at(line.s[:n])]


# ------------------------------------------------------------------------------------------------ the controller
class Replanner:
    """See the top of this file. ``settings``: the part ``planner`` of the config. ``friction``: the friction ratio that it believes in."""

    name = "replanner"

    def __init__(self, inner, friction: float, settings: dict):
        self.inner, self.friction, self.c = inner, friction, settings
        self.models = tuple(rc.params_of(friction + d) for d in settings["margin"])
        self.weights = np.array(settings["weights"], float)

    def reset(self, ref, steer=0.0, accel=0.0):
        self.inner.reset(ref, steer, accel)
        self.ref, self.map = ref, map_of(ref)
        self.acting, self.plan, self.sent, self.on_the_way = False, None, None, np.zeros(2)
        self.used = []  # (time, steering angle, planning time [s], cost) of every plan

    def _steering_queue(self):
        """The steering speeds that were asked for and have not acted yet (20 ms): from the last command and the angle measured then."""
        if self.sent is not None:
            delta, steer = self.sent
            for _ in range(STEPS):
                sv = rc._servo(steer, delta, self.on_the_way, rc.DT, rc.SV_MAX, False)
                delta = min(max(delta + rc.DT * sv, -rc.S_MAX), rc.S_MAX)

    def _accel_ahead(self, cmd, n: int) -> np.ndarray:
        """The acceleration that ``inner`` plans from now on (its MPC has just been solved), or the present one if it has no plan."""
        g = getattr(self.inner, "base", self.inner).mpc.guess
        return np.full(n, cmd.accel) if g is None else np.r_[cmd.accel, g[np.minimum(np.arange(1, n), len(g) - 1), 6]]

    def _guesses(self, obs, cmd, dr: float, n: int) -> np.ndarray:
        against, fade, j = -np.sign(dr) * rc.S_MAX, np.linspace(1, 0, n), np.arange(n)
        along = WHEELBASE * self.ref.line.kappa_at(obs.s + obs.v * rc.TS * j)
        out = [np.full(n, cmd.steer), along, against * fade, 0.5 * against * fade, against * np.where(j < n / 2, 1.0, -0.3), against * np.where(j < n / 4, 1.0, 0.0)]
        if self.plan is not None:
            out.insert(0, self.plan)
        return np.clip(np.array(out), -rc.S_MAX, rc.S_MAX)

    def own(self, obs, cmd, dr: float) -> float:
        """The steering angle to send while the car skids: the first one of the best plan from here. With ``hold`` above 1, for comparison, a plan is
        driven for that many intervals before the car looks again."""
        t0, c, n = time.perf_counter(), self.c, self.c["intervals"]
        if self.plan is not None:
            self.plan, self.age = np.r_[self.plan[1:], self.plan[-1:]], self.age + 1
            if self.age < c["hold"]:
                return float(self.plan[0])
        i = int(self.ref.line.idx(obs.s % self.ref.line.length))
        self.plan, cost = _plan(obs.state, self.on_the_way, i, self._guesses(obs, cmd, dr, n), self._accel_ahead(cmd, n), self.models, self.map, rc.BODY, self.weights,
                                c["samples"], c["elite"], c["rounds"], c["spread"], c["least"], c["seed"])
        self.age = 0
        self.used.append((obs.t, float(self.plan[0]), time.perf_counter() - t0, float(cost)))
        return float(self.plan[0])

    def act(self, obs):
        cmd, c = self.inner.act(obs), self.c
        self._steering_queue()
        dr = obs.yaw_rate - obs.v * float(self.ref.line.kappa_at(obs.s))
        if not self.acting and abs(dr) > c["trigger"]:
            self.acting = True
        elif self.acting and abs(dr) < c["calm"][0] and abs(obs.beta) < c["calm"][1]:
            self.acting, self.plan = False, None
        steer = cmd.steer
        if self.acting:
            steer = self.own(obs, cmd, dr)
            getattr(self.inner, "base", self.inner).steer_prev = steer  # the MPC is told what was sent, so that it takes over without a jump
        self.sent = (obs.delta, float(np.clip(steer, -rc.S_MAX, rc.S_MAX)))
        return Command(steer, cmd.accel, cmd.ok, cmd.solve_s, cmd.info)


# ------------------------------------------------------------------------------------------------ one push of step 2C-0 with it
def drive(r: rc.Ready, make=None, whole=False) -> rc.Out:
    """``pilot.recover.go`` for a controller: the same start, push, end of the run and measures. ``make(inner)`` returns the controller that drives."""
    c, tk, mu = disturb.spec(), r.tk, r.case["mu_scale"]
    inner = rc.controller(r.case["controller"], tk.cfg)
    base = getattr(inner, "base", inner)
    base.tau = base.mc["delay_comp_s"]
    ctl = make(inner) if make else inner
    push = disturb.Disturbance(r.back - disturb.NEAR, **rc.push_of(r.case["events"][0]))
    span = 0.98 * float(np.sum(tk.ref.ds / bench.speeds(tk)[0])) - c["run_in_s"] if whole else r.window
    out = run(tk, ctl, r.a_lat, mu, r.start, duration=round((r.k0 * rc.TS + span) / rc.TS) * rc.TS, disturb=push, stop=None if whole else disturb._BackToNormal(r.twin.log, push))
    return rc.Out(disturb.measure(out, r.twin.log, push, tk, mu), out, push, getattr(ctl, "used", []), {}, [])


def finishes(r: rc.Ready, make) -> tuple[bool, rc.Out]:
    """Does the car finish the lap safely, or get as far as without the push where that lap fails too? As in ``pilot.recover.finishes``."""
    if r.lap is None:
        rc.finishes(r)
    o = drive(r, make, whole=True)
    return bool(o.row["safe"] or o.row["fail_m"] >= r.lap - 1.0), o
