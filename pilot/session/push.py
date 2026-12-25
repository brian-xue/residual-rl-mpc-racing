"""Forces and moments from outside: what pushes the car while it drives.

The pushes are those of Phase II, step 1.5 (docs/phase2_step15.md): a constant side force at the centre of gravity, a yaw moment around it, or both, for some
control intervals of 50 ms. ``pilot.disturb.Disturbance`` does the work, and the plant takes them as it takes the side forces of the tires. No controller is told.

    Setup(..., pushes=(Push(force=35.0, at=40),))          # 35 N to the left from 2.00 s on, for 0.1 s
    Setup(..., pushes=(Push(moment=-2.7, at_m=16.75),))    # 2.7 N m clockwise, at the first control instant at or after 16.75 m
    branch(run, Change(at=79, steps=2, force=-55.0))       # the same run, and a push at 3.95 s
    branch(run, Change(at=0, push=0.5))                    # the pushes of the setup, half as strong. 0: without them

Pushes that act at the same time add up.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from ..disturb import Disturbance

LARGEST = {"force": 200.0, "moment": 10.0}  # [N], [N m]. The strong pushes of Phase II have 55 N and 2.7 N m; the car weighs 37 N
FOREVER = 10**9  # control intervals


@dataclass(frozen=True)
class Push:
    """It begins at control interval ``at``, or at the first control instant at or after ``at_m`` metres from the start of the run, as in Phase II."""

    force: float = 0.0  # [N], > 0 to the left
    moment: float = 0.0  # [N m], > 0 counter-clockwise
    steps: int = 2  # control intervals of 50 ms
    at: int | None = None
    at_m: float | None = None

    def __post_init__(self):
        for f, top in LARGEST.items():
            v = getattr(self, f)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not -top <= v <= top:
                raise ValueError(f"{f} of a push must be between {-top:g} and {top:g}, got {v!r}")
            object.__setattr__(self, f, float(v))
        if not (self.force or self.moment):
            raise ValueError("a push needs a force or a moment")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError(f"steps of a push must be a whole number from 1, got {self.steps!r}")
        if (self.at is None) == (self.at_m is None):
            raise ValueError("a push needs either at, a control interval, or at_m, a distance from the start")
        if self.at is not None and (isinstance(self.at, bool) or not isinstance(self.at, int) or self.at < 0):
            raise ValueError(f"at of a push must be a whole number from 0, got {self.at!r}")
        if self.at_m is not None:
            if isinstance(self.at_m, bool) or not isinstance(self.at_m, (int, float)) or not 0 <= self.at_m < math.inf:
                raise ValueError(f"at_m of a push must be a distance from the start, got {self.at_m!r}")
            object.__setattr__(self, "at_m", float(self.at_m))

    @classmethod
    def of(cls, d: dict) -> Push:
        if not isinstance(d, dict):
            raise ValueError(f"a push is a set of names and numbers, got {d!r}")
        if bad := set(d) - {f.name for f in dataclasses.fields(cls)}:
            raise ValueError(f"unknown in a push: {', '.join(sorted(bad))}")
        return cls(**d)

    def disturbance(self) -> Disturbance:
        return Disturbance(-math.inf if self.at_m is None else self.at_m, self.force, self.moment, self.steps)

    def label(self, ts=0.05) -> str:
        what = [f"{abs(self.force):g} N to the {'left' if self.force > 0 else 'right'}"] * bool(self.force) + [f"{abs(self.moment):g} N m {'counter-clockwise' if self.moment > 0 else 'clockwise'}"] * bool(self.moment)
        return f"{' and '.join(what)} for {self.steps * ts:.2f} s, from {f'{self.at * ts:.2f} s' if self.at_m is None else f'{self.at_m:.2f} m'} on"


class Pushes:
    """Everything that pushes the car in one run: what ``pilot.runner.run`` calls ``disturb``. Ask it once at every control instant, before the controller acts.

    ``force`` [N] and ``moment`` [N m] are what acts in the coming interval. A change's own force and moment come on top of the pushes of the setup;
    where two changes give the same one, the later one counts, as everywhere (``pilot.session.branch``)."""

    def __init__(self, pushes, changes):
        self.changes = tuple(changes)
        self.own = [(p, p.disturbance()) for p in pushes]
        self.added = [(c, Disturbance(-math.inf, c.force or 0.0, c.moment or 0.0, FOREVER if c.steps is None else c.steps)) for c in self.changes if c.force is not None or c.moment is not None]
        self.force = self.moment = 0.0

    def __bool__(self) -> bool:
        return bool(self.own or self.added)

    def __call__(self, sim, k: int):
        """(force / mass, moment / inertia) for ``LapSim.advance_interval``, or None. ``k``: the control interval that begins."""
        if sim.command is not None and "delta_res" not in sim.command.info:  # pilot.disturb writes down the last residual; a controller of your own may have none
            sim.command = dataclasses.replace(sim.command, info={**sim.command.info, "delta_res": 0.0})
        share = next((c.push for c in reversed(self.changes) if c.push is not None and c.on(k)), 1.0)
        now = [(share, d, x) for p, d in self.own if (p.at is None or p.at <= k) and (x := d(sim)) is not None]
        parts = {"force": [(f * d.force, f * x[0]) for f, d, x in now], "moment": [(f * d.moment, f * x[1]) for f, d, x in now]}
        last = {}
        for c, d in self.added:
            if c.on(k):
                x = d(sim)
                last.update({n: (getattr(c, n), x[i]) for i, n in enumerate(parts) if getattr(c, n) is not None})
        for n, y in last.items():
            parts[n].append(y)
        self.force, self.moment = (sum(y[0] for y in v) for v in parts.values())
        a, b = (sum(y[1] for y in v) for v in parts.values())
        return (a, b) if a or b else None

    def memory(self) -> np.ndarray:
        """For each push of the setup: when it began [s], NaN before that, and how many intervals it still acts."""
        return np.array([x for _, d in self.own for x in (math.nan if d.t is None else d.t, getattr(d, "left", d.intervals))], float)
