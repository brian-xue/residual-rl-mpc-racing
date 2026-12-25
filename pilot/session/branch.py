"""Another decision from a chosen moment, and proof that nothing else is different.

A branch is driven again from the start of the run. OSQP cannot be put back into an earlier state exactly, so nothing is restored: the same setup is
driven the same way up to the chosen control interval, and everything before it is compared with the first run, to the last bit: the car, the
actuators' queues, the memory of MPC, solver and policy, every command, every physics step. ``Change(at)`` without any change has to give the whole
run again.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from ..checkpoints import find
from ..control import Command, SlipMPCController, SteeringResidualController
from . import probe
from .core import TIMES, Session
from .push import LARGEST
from .setup import listen, seeds


@dataclass(frozen=True)
class Change:
    """What is decided differently from control interval ``at`` on, for ``steps`` intervals (None: to the end). None leaves a thing as it was."""

    at: int
    steps: int | None = None
    residual: float | None = None  # factor on the learned steering residual: 0 switches it off
    seed: int | None = None  # the policy of this seed makes the residual, also where there was none
    steer: float | None = None  # [rad] instead of the steering command
    steer_add: float | None = None  # [rad] on top of it
    accel: float | None = None  # [m/s^2] instead of the acceleration command
    accel_add: float | None = None  # [m/s^2] on top of it
    speed: float | None = None  # factor on the planned speed that the MPC follows
    force: float | None = None  # [N] side force from outside, > 0 to the left; no controller is told (pilot.session.push)
    moment: float | None = None  # [N m] yaw moment from outside, > 0 counter-clockwise
    push: float | None = None  # factor on the pushes of the setup: 0 takes them away

    def __post_init__(self):
        for f, least in (("at", 0), ("steps", 1)):
            v = getattr(self, f)
            if (v is None and f == "at") or (v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < least)):
                raise ValueError(f"{f} must be a whole number from {least}, got {v!r}")
        for f, (lo, hi) in RANGES.items():
            v = getattr(self, f)
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                    raise ValueError(f"{f} must be between {lo:g} and {hi:g}, got {v!r}")
                object.__setattr__(self, f, float(v))
        if self.seed is not None and self.seed not in seeds():
            raise ValueError(f"no policy with seed {self.seed!r}; there are {', '.join(map(str, seeds()))}")

    @classmethod
    def of(cls, d: dict) -> Change:
        if bad := set(d) - {f.name for f in dataclasses.fields(cls)}:
            raise ValueError(f"unknown change: {', '.join(sorted(bad))}")
        return cls(**d)

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)

    def what(self) -> dict:
        return {k: v for k, v in self.as_dict().items() if k not in ("at", "steps") and v is not None}

    def decides(self) -> dict:
        """The part that is about the controller; the rest pushes the car from outside."""
        return {k: v for k, v in self.what().items() if k not in ("force", "moment", "push")}

    def on(self, k: int) -> bool:
        return self.at <= k and (self.steps is None or k < self.at + self.steps)

    def label(self, ts=0.05) -> str:
        w, out = self.what(), []
        if "residual" in w:
            out.append("residual off" if w["residual"] == 0 else f"residual x {w['residual']:g}")
        if "seed" in w:
            out.append(f"residual of seed {w['seed']}")
        for k, words, unit in (("steer", "steering set to", "rad"), ("steer_add", "steering", "rad"), ("accel", "acceleration set to", "m/s²"), ("accel_add", "acceleration", "m/s²")):
            if k in w:
                out.append(f"{words} {w[k]:+g} {unit}")
        if "speed" in w:
            out.append(f"planned speed x {w['speed']:g}")
        for k, words, unit in (("force", "side force", "N"), ("moment", "yaw moment", "N m")):
            if k in w:
                out.append(f"{words} {w[k]:+g} {unit}")
        if "push" in w:
            out.append("without the push" if w["push"] == 0 else f"push x {w['push']:g}")
        return f"{', '.join(out) or 'no change'} from {self.at * ts:.2f} s" + ("" if self.steps is None else f" for {self.steps * ts:.2f} s")


RANGES = {"residual": (-2.0, 2.0), "steer": (-0.4189, 0.4189), "steer_add": (-0.4189, 0.4189), "accel": (-9.51, 9.51), "accel_add": (-9.51, 9.51), "speed": (0.1, 1.5),
          **{k: (-v, v) for k, v in LARGEST.items()}, "push": (-2.0, 2.0)}


class _Off:
    def reset(self, *_):
        pass


class Driver:
    """A controller with other decisions in some intervals. Up to the first of them it calls the controller and does nothing else.

    Who is told what follows ``pilot.recover.Takeover``. A command put in place of the MPC's is told to the MPC as its last one, so that it goes on
    from there. What is only added is not, like the residual. The policy is shown the residual that was really applied: 0 while it is off."""

    def __init__(self, inner, changes, cfg: dict):
        self.inner, self.changes, self.now = inner, tuple(changes), inner
        base = probe.base_of(inner)
        if not isinstance(base, SlipMPCController) and any(set(c.decides()) - {"steer_add", "accel_add"} for c in changes):
            raise ValueError("these changes need the SlipMPC controller; for another one only steer_add, accel_add and pushes are possible")
        self.others = {s: listen(SteeringResidualController(base, find(s), cfg), s) for s in sorted({c.seed for c in changes if c.seed is not None})}
        self.name = f"{inner.name}, changed" if any(c.decides() for c in changes) else inner.name
        self.s_max = cfg["limits"]["s_max"]
        if hasattr(inner, "memory"):
            self.memory = inner.memory

    base = property(lambda self: probe.base_of(self.now))
    policy = property(lambda self: getattr(self.now, "policy", None))

    def reset(self, ref, steer=0.0, accel=0.0):
        self.inner.reset(ref, steer, accel)
        self.k, self.now, self.touched, self.applied = 0, self.inner, False, 0.0
        base = probe.base_of(self.inner)
        for c in self.others.values():
            c.base = _Off()  # they share the MPC, which has just been reset
            c.reset(ref, steer, accel)
            c.base = base

    def act(self, obs):
        k, self.k, on = self.k, self.k + 1, {}
        for c in self.changes:  # where two say something about the same thing, the later one counts
            if c.on(k):
                on.update(c.decides())
        if not on and not self.touched:
            cmd = self.inner.act(obs)
            self.applied = cmd.info.get("delta_res", 0.0)
            return cmd
        self.touched, self.now = True, self.others[on["seed"]] if "seed" in on else self.inner
        base, policy = self.base, self.policy
        if policy is not None:
            policy.prev = self.applied
        if isinstance(base, SlipMPCController):
            base.mpc.set_speed_scale(on.get("speed", 1.0))
        cmd = self.now.act(obs)
        steer, accel, asked = cmd.steer, cmd.accel, cmd.info.get("delta_res", 0.0)
        res = asked
        if "residual" in on:
            res = asked * on["residual"]
            steer = cmd.info["delta_mpc"] + res
        if "steer" in on:
            steer, res = float(np.clip(on["steer"], -self.s_max, self.s_max)), 0.0
            base.steer_prev = steer
        if "accel" in on:
            accel = on["accel"]
            base.accel_prev = float(np.clip(accel, -base.mpc.a_max, base.mpc._a_upper(obs.v)))  # what the car can give: from there the MPC has a way on
        steer, accel = steer + on.get("steer_add", 0.0), accel + on.get("accel_add", 0.0)
        self.applied = res
        if policy is not None:
            policy.prev = res
        return Command(steer, accel, cmd.ok, cmd.solve_s, {**cmd.info, "delta_res": res, "delta_policy": asked})


# ------------------------------------------------------------------------------------------------ the same, to the last bit?
def _numbers(run: Session, k: int):
    """(group, names, numbers) of control interval ``k``: what was decided and what the car did, without computing times."""
    f = run.frames[k]
    plain = {n: f[n] for n in sorted(f) if isinstance(f[n], (int, float)) and n not in TIMES}
    yield "command and log", tuple(plain), list(plain.values())
    for n, x in f["fine"].items():
        yield "physics steps", (n,), x
    for n, x in (f["plan"] or {}).items():
        yield "MPC prediction", (n,), x
    yield "policy inputs", None, f["policy"]


def _differs(group, names, a, b):
    """The first number that is not the same bit for bit, or None. NaN equals NaN."""
    a, b = (np.asarray(x, float).ravel() for x in (a, b))
    if a.shape == b.shape:
        if a.tobytes() == b.tobytes():
            return None
        i = int(np.flatnonzero(a.view(np.int64) != b.view(np.int64))[0])
        x, y = float(a[i]), float(b[i])
    else:
        i, x, y = 0, float(len(a)), float(len(b))
    name = "how many" if a.shape != b.shape else names[i] if names and len(names) == len(a) else f"{names[0]} [{i}]" if names else f"[{i}]"
    return dict(group=group, name=name, a=x, b=y)


def compare(a: Session, b: Session, upto: int | None = None) -> dict:
    """Are two runs the same to the last bit? Before control interval ``upto``, or as a whole, their ends included.

    ``first``: where the first difference is. ``steps``: control intervals that are the same. ``numbers``: how many were compared, per group."""
    n = min(len(a.frames), len(b.frames)) if upto is None else upto
    if n > min(len(a.frames), len(b.frames)):
        raise ValueError(f"cannot compare {n} intervals of runs with {len(a.frames)} and {len(b.frames)}")
    count: dict[str, int] = {}

    def check(k, group, names, x, y):
        count[group] = count.get(group, 0) + np.size(x)
        d = _differs(group, names, x, y)
        return d and dict(step=k, t=t(k), **d)

    def t(k):
        return float(a.memory[k]["lap"][0])

    def first():
        for k in range(n + 1):  # the memory at instant k, then what happened from there; at the last one only the memory
            for g in dict.fromkeys((*a.memory[k], *b.memory[k])):  # also what only one of them has
                if d := check(k, f"memory: {g}", probe.MEMORY[g][2] if g in probe.MEMORY else None, a.memory[k].get(g, ()), b.memory[k].get(g, ())):
                    return d
            if k < n:
                for (g, names, x), (g2, names2, y) in zip(_numbers(a, k), _numbers(b, k)):
                    if (g, names) != (g2, names2):
                        return dict(step=k, t=t(k), group=g, name="not the same quantities", a=math.nan, b=math.nan)
                    if d := check(k, g, names, x, y):
                        return d
        if upto is None:
            if len(a.frames) != len(b.frames):
                return dict(step=n, t=t(n), group="end", name="how many intervals", a=float(len(a.frames)), b=float(len(b.frames)))
            if a.outcome != b.outcome:
                return dict(step=n, t=t(n), group="end", name=f"{a.outcome} / {b.outcome}", a=math.nan, b=math.nan)
        return None

    d = first()
    return dict(identical=d is None, whole=upto is None, steps=n if d is None else d["step"], physics_steps=sum(len(f["fine"]["t"]) - 1 for f in a.frames[:n if d is None else d["step"]]), numbers=count, first=d)


def branch(run: Session, change: Change) -> tuple[Session, dict]:
    """Drives ``run`` again up to ``change.at``, compares, and stops there: step on to see what the change does. What ``run`` itself had changed stays.

    Returns (the branch, the comparison). If they are not identical, the branch is not a branch of this run: do not use it."""
    if change.at > len(run.frames):
        raise ValueError(f"the run has {len(run.frames)} control intervals, cannot branch at {change.at}")
    new = run.again(change)
    new.advance(change.at)
    if len(new.frames) < change.at:
        return new, compare(run, new)
    return new, compare(run, new, change.at)
