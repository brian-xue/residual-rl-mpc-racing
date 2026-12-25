"""Can the car be saved after a yaw push? Phase II, step 2C-0 (docs/phase2_step2c0.md, configs/phase2_step2c0.yaml).

Diagnostics only. Nothing here is a controller for racing, and nothing here changes one: a push of step 1.5 is driven again exactly as it was,
and for a short time somebody else gives the commands (``Takeover``), or one physical limit is lifted from the push on (``Relax``).

    r, = prepare(case)                                 # one push: where the run starts, the undisturbed run, the run as it was
    go(r)                                              # the same run again, with its log
    go(r, dict(kind="hold", steer=-0.4, first=1, n=4))   # full right lock for 0.2 s, from 0.05 s after the push began
    go(r, relax="friction")                            # PHYSICALLY RELAXED: dry road from the push on
    search(r, first=1)                                 # PRIVILEGED: the best of many command sequences on the true model of the car

Times count in control intervals of 50 ms from the one in which the push begins (0). The push acts during intervals 0 and 1, so interval 1 is
the first in which a controller can see it.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_k, "1")
import copy  # noqa: E402
import math  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402
from scipy import optimize  # noqa: E402

from . import bench, disturb  # noqa: E402
from .checkpoints import find  # noqa: E402
from .control import Command, make_controller  # noqa: E402
from .runner import run  # noqa: E402
from .sim import NOMINAL_PARAMS, agent, vehicle_params  # noqa: E402
from .tires import axle_forces  # noqa: E402

TS, DT = 0.05, 0.01
P = NOMINAL_PARAMS
S_MAX, SV_MAX = P["s_max"], P["sv_max"]
_C: dict = {}


# ------------------------------------------------------------------------------------------------ who drives
def controller(name: str, cfg: dict, tag=""):
    """One controller per process and use. ``tag`` keeps apart those whose limits are changed."""
    if (name, tag) not in _C:
        n, _, seed = name.partition(":")
        _C[name, tag] = make_controller(n, cfg, find(int(seed)) if seed else None)
    return _C[name, tag]


class Takeover:
    """``inner`` drives, but in the control intervals ``first`` to ``first + n - 1`` after the push begins its commands are replaced.

    It keeps running in the background with everything it remembers. ``law(obs, command, k)`` returns (steer, accel) for interval k; None leaves that
    command to ``inner``. The simulation then applies its limits and delays as always. A command that replaces the controller's is told to the MPC as
    its last one, so that it takes over without a jump. One that is only added to it (``law.adds``) is not, like the residual."""

    name = "takeover"

    def __init__(self, inner, law, k0: int, first: int, n: int):
        self.inner, self.law, self.k0, self.first, self.n = inner, law, k0, first, n

    def reset(self, ref, steer=0.0, accel=0.0):
        self.inner.reset(ref, steer, accel)
        self.ref, self.used = ref, []

    def act(self, obs):
        cmd, k = self.inner.act(obs), round(obs.t / TS) - self.k0
        if not self.first <= k < self.first + self.n:
            return cmd
        steer, accel = self.law(obs, cmd, k)
        if steer is None and accel is None:
            return cmd
        base, new = getattr(self.inner, "base", self.inner), (steer is not None and not getattr(self.law, "adds", False), accel is not None)
        steer, accel = float(np.clip(cmd.steer if steer is None else steer, -S_MAX, S_MAX)), cmd.accel if accel is None else float(accel)
        self.used.append((k, steer, accel))
        if new[0]:
            base.steer_prev = steer
        if new[1]:
            base.accel_prev = accel
        return Command(steer, accel, cmd.ok, cmd.solve_s, cmd.info)


class Hold:
    """The same command all the time; None leaves it to the controller."""

    def __init__(self, steer=None, accel=None):
        self.steer, self.accel = steer, accel

    def __call__(self, obs, cmd, k):
        return self.steer, self.accel


class Pulse:
    """Steering angle ``steer`` for ``against`` intervals, then along the line."""

    def __init__(self, steer: float, against: int, first: int, accel=None):
        self.steer, self.until, self.accel = steer, first + against, accel

    def __call__(self, obs, cmd, k):
        return self.steer if k < self.until else (P["lf"] + P["lr"]) * float(self.kappa_at(obs.s)), self.accel


class Noise:
    """The controller's own steering and a little more or less, at random: what luck alone does."""

    adds = True

    def __init__(self, first: int, add):
        self.first, self.add = first, add

    def __call__(self, obs, cmd, k):
        return cmd.steer + self.add[k - self.first], None


class Sequence:
    def __init__(self, first: int, steer=None, accel=None):
        self.first, self.steer, self.accel = first, steer, accel

    def __call__(self, obs, cmd, k):
        i = k - self.first
        return None if self.steer is None else self.steer[i], None if self.accel is None else self.accel[i]


class Countersteer:
    """A fixed rule that uses measured signals only: steer against the rotation that does not belong to the corner.

        dr  = yaw rate - v kappa,   dr^ = dr + ahead * (its change since the last interval, per second)
        own:   steer = the controller's command - g dr^
        line:  steer = L kappa + beta - ahead dr^ - g dr^      (front wheels in the direction in which the car will move, and a little more)

    It acts from the first interval in which |dr| is above ``on`` until |dr| and |beta| are both small (``off``), and hands back for good.
    ``accel``: an acceleration command that goes with it."""

    def __init__(self, base="own", g=0.06, ahead=0.05, on=1.0, off=(0.5, 0.15), accel=None):
        if base not in ("own", "line"):
            raise ValueError(f"unknown base {base!r}")
        self.base, self.g, self.ahead, self.on, self.off, self.accel, self.state, self.old = base, g, ahead, on, off, accel, "wait", None
        self.adds = base == "own"

    def __call__(self, obs, cmd, k):
        kap = float(self.kappa_at(obs.s))
        dr = obs.yaw_rate - obs.v * kap
        soon, self.old = dr + self.ahead * (dr - (dr if self.old is None else self.old)) / TS, dr
        if self.state == "wait" and abs(dr) > self.on:
            self.state = "act"
        elif self.state == "act" and abs(dr) < self.off[0] and abs(obs.beta) < self.off[1]:
            self.state = "done"
        if self.state != "act":
            return None, None
        steer = cmd.steer if self.base == "own" else (P["lf"] + P["lr"]) * kap + obs.beta - self.ahead * soon
        return steer - self.g * soon, self.accel


def law_of(spec: dict, line):
    k = spec["kind"]
    if k == "hold":
        return Hold(spec.get("steer"), spec.get("accel"))
    if k == "sequence":
        return Sequence(spec["first"], spec.get("steer"), spec.get("accel"))
    if k == "noise":
        return Noise(spec["first"], spec["add"])
    if k in ("pulse", "countersteer"):
        law = Pulse(spec["steer"], spec["against"], spec["first"], spec.get("accel")) if k == "pulse" else Countersteer(**{x: v for x, v in spec.items() if x not in ("kind", "first", "n")})
        law.kappa_at = line.kappa_at
        return law
    raise ValueError(f"unknown kind of intervention {k!r}")


# ------------------------------------------------------------------------------------------------ which limit is lifted
RELAX = ("delay", "rate", "instant", "angle", "friction", "slip limits", "walls")
FAST = 40.0  # [rad/s] "no rate limit": from the middle to full lock in one physics step


class Relax:
    """From the push on, one limit is gone: PHYSICALLY RELAXED or PRIVILEGED, to see what the limit costs. Needs the Python kernel.

    delay: the steering reacts at once instead of after 20 ms, and the MPC knows | rate: 40 instead of 3.2 rad/s, and the MPC knows |
    instant: both | angle: 0.8 instead of 0.42 rad | friction: full grip | slip limits: the MPC's limits for the slip angles follow the true friction"""

    def __init__(self, what: str, push, ctl):
        self.what, self.push, self.mpc = what, push, getattr(ctl, "base", ctl)
        self.car = None

    def undo(self):
        """The simulator is used again for other runs. Everything else is made new for every run."""
        if self.car is not None:
            self.car.steer_buffer_size = 2

    def __call__(self, sim):
        out = self.push(sim)
        if self.push.t is not None and self.car is None:
            car, on, m = agent(sim.env), self.what, self.mpc
            self.car = car
            if on in ("rate", "instant"):
                sim.sv_max = sim.servo.sv_max = FAST
                m.mpc.du_max = FAST * TS
                car.params = {**car.params, "sv_min": -FAST, "sv_max": FAST}
            if on in ("delay", "instant"):
                m.tau, car.steer_buffer_size, top = 0.01, 1, sim.sv_max

                def command(target, delta):  # what is asked for now acts now: the simulator takes the last entry of its queue
                    sv = float(np.clip((target - delta) / DT, -top, top))
                    car.steer_buffer = np.array([sv])
                    return sv

                sim.servo.command = command
            if on == "angle":
                sim.s_max = m.mpc.s_max = 0.8
                car.params = {**car.params, "s_min": -0.8, "s_max": 0.8}
            if on == "friction":
                car.params = {**car.params, "mu": P["mu"]}
            if on == "slip limits":
                m.mpc.set_limit_scale(sim.scn.mu_scale, sim.scn.mu_scale)
        return out


def without_walls(tk):
    """DIAGNOSTIC: the same track, but walls do not end a run. Controllers and policies see the walls as before."""
    if ("open", id(tk)) not in _C:
        t, g = copy.copy(tk), copy.copy(tk.geo)
        g.wall_boxes = shapely.box(np.array([1e6]), np.array([1e6]), np.array([1e6 + 0.1]), np.array([1e6 + 0.1]))
        g.wall_tree = shapely.STRtree(g.wall_boxes)
        tk.wall_side_clearance()  # computed once per track and kept: what the policy sees stays that of the real walls
        t.geo, t._wall_side, t._pilot_core = g, tk._wall_side, None
        _C["open", id(tk)] = t
    return _C["open", id(tk)]


# ------------------------------------------------------------------------------------------------ one push, again and again
@dataclass
class Ready:
    case: dict  # track, plan, controller, mu_scale, corner, place, s, events = [the push]
    tk: object
    a_lat: float
    start: float  # where the run starts [m]
    back: float  # and how far that is before the place [m]
    k0: int  # control interval in which the push begins
    window: float  # seconds watched after the push
    twin: object  # the undisturbed run
    row: dict  # the row of pilot.disturb for this push
    first: object = field(default=None)  # the run as it was
    zero: object = field(default=None)  # state and commands when the push begins, for ``push_to``
    lap: object = field(default=None)  # how far the undisturbed car gets in the rest of the lap [m], inf if it finishes: for ``finishes``


def start_of(case: dict, tk, ctl) -> float:
    """Where the run starts [m], so that a control instant falls on the place: the same steps as in ``pilot.disturb.simulate``, to the last bit.

    The saved files hold 8 or 9 digits, which is not enough to drive the same run."""
    c, s, a_lat, L = disturb.spec(), case["s"], bench.requested(tk), tk.ref.length
    back, v, seen = disturb._start(tk, s, c["run_in_s"]), bench.speeds(tk)[0], []
    gain = float(v[int(tk.ref.idx(s % L))] / v[int(tk.ref.idx((s - back) % L))])
    for _ in range(6):
        r = run(tk, ctl, a_lat, case["mu_scale"], (s - back) % L, duration=c["run_in_s"] + 1.0, stop=lambda sim: sim.progress - sim.progress0 >= back)
        p = np.r_[r.log.progress, r.end["progress"]]
        miss = float(back - p[int(np.abs(p - back).argmin())])
        if seen and abs(back - seen[-1][1]) > 1e-6:
            gain = float(np.clip((seen[-1][2] - miss) / (seen[-1][1] - back), 0.2, 5.0))
        seen.append((abs(miss), back, miss))
        if abs(miss) <= disturb.NEAR / 2:
            break
        back -= miss / gain
    return min(seen)[1]


def prepare(case: dict, saved: list[dict] | None = None, again=True) -> list[Ready]:
    """One place, plan, controller and friction level, ``case`` as for ``pilot.disturb.simulate``: one ``Ready`` per push in ``case["events"]``.

    ``saved``: the rows that ``pilot.disturb`` wrote for these pushes; without them they are driven with that code first. Every push is then driven
    here and has to end in the same way as in its row, with the same numbers to 6 digits (``again=False``: not driven, only the undisturbed run is)."""
    rows = saved or disturb.simulate(case)
    tk, c = bench.planned_track(case["track"], case["plan"]), disturb.spec()
    ctl = controller(case["controller"], tk.cfg)
    back = start_of(case, tk, ctl)
    start = (case["s"] - back) % tk.ref.length
    twin = run(tk, ctl, bench.requested(tk), case["mu_scale"], start, duration=c["run_in_s"] + c["window_s"] + 1.0)
    at, out = np.flatnonzero(twin.log.progress.to_numpy() >= back - disturb.NEAR), []
    for e, row in zip(case["events"], rows):
        if any(row[k] != e[k] for k in e):
            raise ValueError("the saved rows are not those of these pushes")
        r = Ready({**case, "events": [e]}, tk, bench.requested(tk), start, back, int(at[0]) if len(at) else 0, c["window_s"], twin, row)
        out.append(r)
        if row["failure"] == disturb.BEFORE or row["twin_failure"] or not again:
            continue
        r.first = go(r)
        for k in ("failure", "max_ey", "beta_max", "fail_t", "v0"):
            x, y = row.get(k), r.first.row.get(k) if k != "v0" else float(np.interp(back, twin.log.progress, twin.log.v))
            same = x == y if isinstance(x, str) else abs(x - y) <= 1e-6 * max(abs(y), 1e-2) if x == x and x is not None and y is not None else y is None or y != y
            if not same:
                raise RuntimeError(f"not the same when driven again: {k} {x} and {y}: {disturb.ids_of(case)} {e}")
    return out


@dataclass
class Out:
    row: dict  # pilot.disturb.measure
    run: object  # pilot.runner.Result
    push: object  # pilot.disturb.Disturbance
    used: list  # (interval, steer, accel) commanded by the intervention
    snaps: dict  # {interval: what ``search`` starts from}
    dense: list  # (time after the push, state, steering command) at every physics step


class _Watch:
    """Reads the simulation at every control instant, after ``disturb``. Changes nothing. ``dense``: also at every physics step (Python kernel)."""

    def __init__(self, disturb_, k0, keep=(), dense=False):
        self.disturb, self.k0, self.keep, self.dense, self.snaps, self.rows = disturb_, k0, keep, dense, {}, []

    def __call__(self, sim):
        k = round(sim.t / TS) - self.k0
        if k in self.keep:
            self.snaps[k] = dict(x=np.array(sim.st[:7], float), pending=[float(v) for v in sim.servo.pending], i=int(sim.i_g), s=float(sim.s), ey=float(sim.e_y))
        if self.dense and not self.rows:
            step = sim._physics

            def physics():
                end = step()
                self.rows.append((sim.t - self.k0 * TS, *map(float, agent(sim.env).state[:7]), float(sim.delta_cmd), float(sim.a_mpc)))
                return end

            self.rows.append((sim.t - self.k0 * TS, *map(float, sim.st[:7]), float(sim.delta_cmd), np.nan))
            sim._physics = physics
        return self.disturb(sim)


def push_of(e: dict) -> dict:
    """Force [N], moment [N m] and duration of an event: a push of step 1.5, or dict(force, moment, intervals) for the recovery map."""
    if "kind" in e:
        return dict(force=e["value"] * e["side"] if e["kind"] == "side" else 0.0, moment=e["value"] * e["side"] if e["kind"] == "yaw" else 0.0, intervals=disturb.spec()["push"]["intervals"])
    return dict(force=e["force"], moment=e["moment"], intervals=e["intervals"])


def go(r: Ready, law: dict | None = None, relax: str | None = None, whole=False, keep=(), dense=False, window=None) -> Out:
    """Drives the push once more. ``law``: an intervention, see ``law_of``; ``first`` and ``n`` say when. ``relax``: one of ``RELAX``.

    The run ends when the car is back to normal (as in step 1.5) or after the window; with ``whole`` it goes on for a lap."""
    c, e, tk, slow = disturb.spec(), r.case["events"][0], r.tk, bool(keep or dense or (relax and relax != "walls"))
    if relax == "walls":
        tk = without_walls(tk)
    if slow:
        if ("python", id(tk)) not in _C:
            t = copy.copy(tk)
            t.cfg = {**tk.cfg, "kernel": "python"}
            _C["python", id(tk)] = t
        tk = _C["python", id(tk)]
    inner = controller(r.case["controller"], tk.cfg, "relaxed" if relax and relax != "walls" else "")
    base = getattr(inner, "base", inner)
    base.tau = base.mc["delay_comp_s"]  # what "delay" changed in the run before
    ctl = inner if law is None else Takeover(inner, law_of(law, tk.ref), r.k0, law["first"], law["n"])
    push = disturb.Disturbance(r.back - disturb.NEAR, **push_of(e))
    d = push if not relax or relax == "walls" else Relax(relax, push, inner)
    watch = _Watch(d, r.k0, keep, dense) if slow else d
    span = 0.98 * float(np.sum(tk.ref.ds / bench.speeds(tk)[0])) - c["run_in_s"] if whole else window or r.window
    stop = None if whole else disturb._BackToNormal(r.twin.log, push)
    try:
        out = run(tk, ctl, r.a_lat, r.case["mu_scale"], r.start, duration=round((r.k0 * TS + span) / TS) * TS, disturb=watch, stop=stop)
    finally:
        if isinstance(d, Relax):
            d.undo()
    row = disturb.measure(out, r.twin.log, push, tk, r.case["mu_scale"])
    return Out(row, out, push, getattr(ctl, "used", []), getattr(watch, "snaps", {}), getattr(watch, "rows", []))


def finishes(r: Ready, law: dict | None = None, relax: str | None = None) -> bool:
    """Does the car also finish the lap safely? A few undisturbed laps of SlipMPC fail somewhere else; then the car has to get as far as without the push."""
    if r.lap is None:
        e, r.case["events"] = r.case["events"], [dict(force=0.0, moment=0.0, intervals=1)]
        o = go(r, whole=True)
        r.case["events"], r.lap = e, np.inf if o.row["safe"] else o.row["fail_m"]
    o = go(r, law, relax, whole=True)
    return bool(o.row["safe"] or o.row["fail_m"] >= r.lap - 1.0)


# ------------------------------------------------------------------------------------------------ what the car does, in numbers
def _own_model(tk):
    """The MPC's own picture of the car: linear tires, nominal friction."""
    if ("model", tk.cfg["mpc"]["Ts"]) not in _C:
        c = make_controller("slip-mpc", tk.cfg)
        c.reset(None)
        _C["model", tk.cfg["mpc"]["Ts"]] = c
    return _C["model", tk.cfg["mpc"]["Ts"]]


def signals(log: pd.DataFrame, tk, mu: float) -> pd.DataFrame:
    """Per control instant (rows of a log, one after the other): what the tires do and what the front wheels could do.

    dr: yaw rate that does not belong to the line [rad/s] | steer_line: steering angle along the line, without slip | alpha_f, alpha_r: slip angles | use_f, use_r: share of the grip in use | course: direction of travel against the line |
    moment: yaw moment of the tires against dr [N m] | moment_best: the largest one with the front wheels at any angle they can have |
    miss_tires: yaw rate one interval later minus what the MPC's model says for the angle that the wheels really had | miss_all: the same for the command, as the MPC expects it to act"""
    veh, out, own = vehicle_params(mu), [], _own_model(tk)
    lf, lr = P["lf"], P["lr"]
    kap = np.array([float(tk.ref.kappa_at(s)) for s in log.s])
    rows = list(log.itertuples())
    for i, (q, k) in enumerate(zip(rows, kap)):
        x = np.array([q.x, q.y, q.delta, max(q.v, 0.5), q.yaw, q.yaw_rate, q.slip])
        a = float(np.clip(q.accel_cmd, -veh["a_max"], veh["a_max"] * min(1.0, veh["v_switch"] / max(q.v, 1e-3))))
        f = axle_forces(x, a, veh, veh["tire_model"])
        dr, m = q.yaw_rate - q.v * k, []
        for d in np.linspace(-S_MAX, S_MAX, 43):
            x[2] = d
            g = axle_forces(x, a, veh, veh["tire_model"])
            m.append(-np.sign(dr) * (lf * g["fyf"] - lr * g["fyr"]))
        tires = both = np.nan
        if i + 1 < len(rows):
            z, n, was = np.array([q.e_y, q.e_psi, q.slip, q.yaw_rate, q.v]), rows[i + 1], rows[i - 1] if i else q
            tires = n.yaw_rate - own.mpc.predict(z, ((q.delta + n.delta) / 2, a), k, TS)[3]
            both = n.yaw_rate - own.mpc.predict(own.mpc.predict(z, (was.delta_cmd, was.accel_cmd), k, own.tau), (q.delta_cmd, a), k, TS - own.tau)[3]
        out.append(dict(dr=dr, steer_line=(lf + lr) * k, alpha_f=f["af"], alpha_r=f["ar"], use_f=math.hypot(f["fxf"], f["fyf"]) / (veh["mu"] * f["fzf"]), use_r=math.hypot(f["fxr"], f["fyr"]) / (veh["mu"] * f["fzr"]),
                        moment=-np.sign(dr) * (lf * f["fyf"] - lr * f["fyr"]), moment_best=max(m), a_x=f["a"], a_y=(f["fyf"] + f["fyr"]) / P["m"], course=(q.e_psi + q.slip + math.pi) % (2 * math.pi) - math.pi,
                        clearance=tk.geo.wall_clearance(q.x, q.y, q.yaw), miss_tires=tires, miss_all=both))
    return pd.concat([log.reset_index(drop=True), pd.DataFrame(out)], axis=1)


# ------------------------------------------------------------------------------------------------ the car as a fast model, for the search
@numba.njit(cache=True)
def _side_force(alpha, stiff, peak, c):
    return 0.0 if peak <= 1e-9 else peak * math.sin(c * math.atan(stiff / (c * peak) * alpha))


@numba.njit(cache=True)
def _rate(x, sv, a, p, out):
    """Derivative of the state with the plant of pilot.tires (Pacejka, both splits proportional to the load, derate "peak"). Above 0.5 m/s."""
    mu, mu0, csf, csr, lf, lr, h, m, inertia, c, s_max, sv_max, v_switch, a_max = p
    V, delta, psi, r, beta, L, g = x[3], x[2], x[4], x[5], x[6], lf + lr, 9.81
    if (delta <= -s_max and sv <= 0) or (delta >= s_max and sv >= 0):
        sv = 0.0
    sv = min(max(sv, -sv_max), sv_max)
    up = a_max * v_switch / V if V > v_switch else a_max
    a_cmd = min(max(a, -a_max), up)
    fzf, fzr = max(m * (g * lr - a_cmd * h) / L, 0.0), max(m * (g * lf + a_cmd * h) / L, 0.0)
    a_real = a_cmd
    for turn in range(2):
        lam = fzf / (fzf + fzr)
        fxf = min(max(lam * m * a_cmd, -mu * fzf), mu * fzf)
        fxr = min(max((1.0 - lam) * m * a_cmd, -mu * fzr), mu * fzr)
        new = (fxf + fxr) / m
        if new == a_real:
            break
        a_real = new
        if turn == 0:
            fzf, fzr = max(m * (g * lr - a_real * h) / L, 0.0), max(m * (g * lf + a_real * h) / L, 0.0)
    xif = math.sqrt(max(1.0 - (fxf / (mu * fzf)) ** 2, 0.0))
    xir = math.sqrt(max(1.0 - (fxr / (mu * fzr)) ** 2, 0.0))
    fyf = _side_force(delta - beta - lf * r / V, mu0 * csf * fzf, xif * mu * fzf, c)
    fyr = _side_force(-beta + lr * r / V, mu0 * csr * fzr, xir * mu * fzr, c)
    out[0], out[1], out[2], out[3], out[4] = V * math.cos(psi + beta), V * math.sin(psi + beta), sv, a_real, r
    out[5], out[6] = (lf * fyf - lr * fyr) / inertia, (fyf + fyr) / (m * V) - r


@numba.njit(cache=True)
def _step(x, sv, a, p, dt, k):
    """One RK4 step in place. ``k``: work space (5, 7)."""
    _rate(x, sv, a, p, k[0])
    for i in range(7):
        k[4, i] = x[i] + dt * (k[0, i] / 2)
    _rate(k[4], sv, a, p, k[1])
    for i in range(7):
        k[4, i] = x[i] + dt * (k[1, i] / 2)
    _rate(k[4], sv, a, p, k[2])
    for i in range(7):
        k[4, i] = x[i] + dt * k[2, i]
    _rate(k[4], sv, a, p, k[3])
    for i in range(7):
        x[i] = x[i] + dt * (1 / 6) * (k[0, i] + 2 * k[1, i] + 2 * k[2, i] + k[3, i])


@numba.njit(cache=True)
def _servo(target, delta, pend, dt, sv_max, instant):
    """pilot.sim.SteeringServo and the simulator's queue of two steps: returns the steering speed that acts now."""
    if instant:
        return min(max((target - delta) / dt, -sv_max), sv_max)
    sv = min(max((target - (delta + dt * (pend[0] + pend[1]))) / dt, -sv_max), sv_max)
    now = pend[0]
    pend[0], pend[1] = pend[1], sv
    return now


@numba.njit(cache=True)
def _roll(x, pend, steer, accel, push, p, line, i, body, w, instant, trace):
    """Cost of one command sequence. ``push``: (sideways, turning) acceleration in every interval. ``line``: x, y, heading, curvature, room to the
    left and right of every point, plan speed. ``w``: weights. Runs into a wall, off the track by more than 0.5 m or a spin cost ``w[6]`` and more, the sooner the more."""
    n, k, cost, nl, half = len(steer), np.empty((5, 7)), 0.0, len(line), 0.0
    for j in range(n):
        for q in range(5):
            _step(x, _servo(steer[j], x[2], pend, 0.01, p[11], instant), accel[j], p, 0.01, k)
            x[6] += push[j, 0] * 0.01 / max(x[3], 0.5)
            x[5] += push[j, 1] * 0.01
            best, i0 = 1e18, i
            for z in range(i0 - 3, i0 + 9):
                d = (line[z % nl, 0] - x[0]) ** 2 + (line[z % nl, 1] - x[1]) ** 2
                if d < best:
                    best, i = d, z % nl
            psi = line[i, 2]
            ey = -math.sin(psi) * (x[0] - line[i, 0]) + math.cos(psi) * (x[1] - line[i, 1])
            rel = (x[4] - psi + math.pi) % (2 * math.pi) - math.pi
            half = abs(math.sin(rel)) * body[0] / 2 + abs(math.cos(rel)) * body[1] / 2
            over = max(ey + half - line[i, 4], -ey + half - line[i, 5], abs(ey) - 0.48, (abs(x[6]) - 0.95) * 0.5)
            if trace is not None:
                trace[j * 5 + q, :7] = x
                trace[j * 5 + q, 7] = ey
            if over > 0 or x[3] < 1.0:
                return cost + w[6] * (1 + n * 5 - (j * 5 + q))
            cost += 0.2 * w[5] * max(over + 0.05, 0.0)
        course, dr = rel + x[6], x[5] - x[3] * line[i, 3]
        scale = w[7] if j == n - 1 else 1.0
        cost += scale * (w[0] * ey**2 + w[1] * course**2 + w[2] * dr**2 + w[3] * x[6] ** 2) + w[4] * (x[3] - line[i, 6]) ** 2
    return cost


@numba.njit(cache=True)
def _cem(x0, pend0, i0, start_s, start_a, sig_s, sig_a, push, p, line, body, w, instant, lo_a, hi_a, samples, elite, rounds, seed):
    """Cross-entropy search over steering angle and acceleration per interval. ``sig_a`` = 0 keeps the acceleration as given."""
    np.random.seed(seed)
    n = len(start_s)
    ms, ma, ss, sa = start_s.copy(), start_a.copy(), np.full(n, sig_s), np.full(n, sig_a)
    S, A, C = np.empty((samples, n)), np.empty((samples, n)), np.empty(samples)
    bs, ba, bc = ms.copy(), ma.copy(), 1e18
    for _ in range(rounds):
        for m in range(samples):
            for j in range(n):
                S[m, j] = min(max(ms[j] + ss[j] * np.random.randn(), -p[10]), p[10]) if m else min(max(bs[j], -p[10]), p[10])
                A[m, j] = ma[j] if sig_a == 0 else (min(max(ma[j] + sa[j] * np.random.randn(), lo_a), hi_a) if m else ba[j])
            C[m] = _roll(x0.copy(), pend0.copy(), S[m], A[m], push, p, line, i0, body, w, instant, None)
        order = np.argsort(C)[:elite]
        if C[order[0]] < bc:
            bc, bs, ba = C[order[0]], S[order[0]].copy(), A[order[0]].copy()
        for j in range(n):
            ms[j], ma[j] = S[order, j].mean(), A[order, j].mean()
            ss[j] = max(S[order, j].std(), 0.01)
            if sig_a > 0:
                sa[j] = max(A[order, j].std(), 0.1)
    return bs, ba, bc


@numba.njit(cache=True)
def _interval(x, pend, steer, accel, push, p):
    """The state after one control interval with a push; changes x and pend."""
    k = np.empty((5, 7))
    for _ in range(5):
        _step(x, _servo(steer, x[2], pend, 0.01, p[11], False), accel, p, 0.01, k)
        x[6] += push[0] * 0.01 / max(x[3], 0.5)
        x[5] += push[1] * 0.01
    return x


def params_of(mu: float, instant=False) -> tuple:
    v = vehicle_params(mu)
    return (v["mu"], P["mu"], P["C_Sf"], P["C_Sr"], P["lf"], P["lr"], P["h"], P["m"], P["I"], float(v["tire_shape_C"]), S_MAX, FAST if instant else SV_MAX, P["v_switch"], P["a_max"])


def line_of(tk) -> np.ndarray:
    if ("line", id(tk)) not in _C:
        ref, near = tk.ref, tk.wall_side_clearance()
        n, far = ref.n, 10.0  # [m] no wall. The limit of 0.5 m beside the line is always there
        free = [np.where(near[i][:n] >= 1.5 - 1e-9, far, near[i][:n]) for i in (1, 2)]
        _C["line", id(tk)] = np.c_[ref.x[:n], ref.y[:n], ref.psi[:n], ref.kappa[:n], *free, bench.speeds(tk)[0][:n]]
    return _C["line", id(tk)]


WEIGHTS = np.array([40.0, 20.0, 0.3, 10.0, 0.05, 20.0, 1e4, 20.0])  # e_y, course, yaw rate, sideslip, speed, closeness to a limit, failure, last interval
BODY = np.array([P["length"], P["width"]])


def saved(row: dict) -> bool:
    """Safe by the rules of step 1.5 and back to normal in the time watched: within 5 cm and 0.2 m/s of the undisturbed run for a second. Not just later."""
    return bool(row["safe"] and row.get("recovered"))


def search(r: Ready, first=1, lengths=(10, 16, 6), channels="both", budget=None, instant=False, whole=True, assume=None, seed=0) -> dict:
    """PRIVILEGED: the best command sequence from interval ``first`` on, found on the true model of the car, with its friction and the push.
    ``assume``: a friction ratio to believe in instead, without knowing of the push: what a car can know. Then give it one length only, because trying in the simulator is a privilege too.

    For each of ``lengths`` (intervals) several searches with different starting points; the best sequence is then driven in the simulator, and the
    controller takes over again. Returned is the first that saves the car and also finishes the lap, or else the first that saves it (``whole=False``: the lap is not driven).
    ``channels``: "steer" keeps the acceleration that the controller had asked for in the original run, "both" does not."""
    b = dict(samples=300, elite=30, rounds=12, starts=4) | (budget or {})
    out, relax = dict(saved=False, whole_lap=False, first_try=False, tried=0, rollouts=0, n=0, cost=np.nan, steer=None, accel=None), "instant" if instant else None
    base = go(r, keep=(first,)) if first not in (r.first.snaps or {}) else r.first
    if first not in base.snaps:
        return out | dict(why="over before the intervention")
    z, e, log = base.snaps[first], r.case["events"][0], base.run.log
    u, both = push_of(e), channels == "both"
    moment = np.array([u["force"] / P["m"], u["moment"] / P["I"]])
    sign, p = -np.sign(moment[1]) if moment[1] else -np.sign(moment[0]), params_of(r.case["mu_scale"] if assume is None else assume, instant)
    for t, n in enumerate(lengths):
        n += max(1 - first, 0)  # before the push: as long after it
        push = np.array([moment if 0 <= first + j < u["intervals"] and assume is None else 0 * moment for j in range(n)])
        at, fade = np.clip(np.arange(n) + r.k0 + first, 0, len(log) - 1), np.linspace(1, 0, n)
        own_s, own_a = log.delta_cmd.to_numpy()[at], log.accel_cmd.to_numpy()[at]
        guesses = [own_s, sign * S_MAX * fade, sign * 0.5 * S_MAX * fade, np.zeros(n), sign * S_MAX * np.where(np.arange(n) < n / 2, 1.0, -0.3)]
        found = [_cem(z["x"], np.array(z["pending"]), z["i"], np.asarray(guesses[q % len(guesses)], float), own_a if not both or q % 2 == 0 else np.zeros(n), 0.15, 2.0 if both else 0.0, push, p, line_of(r.tk),
                      BODY, WEIGHTS, instant, -P["a_max"], P["a_max"], b["samples"], b["elite"], b["rounds"], seed + q) for q in range(b["starts"])]
        s, a, c = min(found, key=lambda f: f[2])
        s, a = np.round(s, 4), np.round(a, 3)  # so that a saved sequence is the one that was driven
        law = dict(kind="sequence", first=first, n=n, steer=s, accel=a)
        o = go(r, law, relax=relax)
        good = saved(o.row)
        lap = good and whole and finishes(r, law, relax)
        out |= dict(tried=t + 1, rollouts=out["rollouts"] + b["samples"] * b["rounds"] * b["starts"], first_try=good if t == 0 else out["first_try"])
        if t == 0 or (good and (lap or not out["saved"])):
            out |= dict(saved=good, whole_lap=lap, n=n, cost=float(c), steer=s, accel=a, row=o.row)
        if good and (lap or not whole):
            break
    return out


def push_to(r: Ready, beta: float, dr: float) -> dict:
    """The force and the moment that, during the one interval after the car has reached the place, give it this sideslip and yaw rate deviation.

    No controller can react during that interval, so that all of them then stand before the same state. A state with a history, not one that is set."""
    if r.zero is None:
        e, r.case["events"] = r.case["events"], [dict(force=0.0, moment=0.0, intervals=1)]
        o = go(r, keep=(0,), window=0.1)
        r.case["events"], q = e, o.run.log.iloc[r.k0]
        r.zero = (o.snaps[0], float(q.delta_cmd), float(q.accel_cmd))
    z, steer, accel = r.zero
    p, unit = params_of(r.case["mu_scale"]), np.array([z["x"][3], 1.0]) / TS

    def miss(u):
        x = _interval(z["x"].copy(), np.array(z["pending"]), steer, accel, u * unit, p)
        s = z["s"] + TS * z["x"][3]
        return np.array([x[6] - beta, (x[5] - x[3] * float(r.tk.ref.kappa_at(s)) - dr) / 5])

    best = optimize.root(miss, np.array([beta, dr]), tol=1e-8)
    if np.abs(best.fun).max() > 0.01:
        raise RuntimeError(f"no push gives sideslip {beta} and yaw rate deviation {dr}")
    u = best.x * unit
    return dict(force=float(u[0] * P["m"]), moment=float(u[1] * P["I"]), intervals=1)
