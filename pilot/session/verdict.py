"""What may be said about a run: completed, safe, qualifying. Three different things, by the rules that Phases I and II used.

    completed    the car drove the whole distance: one lap, or ``goal_m``
    safe         no rule was broken: the run did not end in a wall, a spin or out of time, at least one tire was always on the track, the solver never
                 failed, and the car stayed within 0.5 m of the line. ``pilot.bench.failure`` decides, with the limit in the run's config
    qualifying   a safe lap that took at most 5% longer than the requested plan. ``pilot.closedloop.qualifies`` decides

A run that finishes can be unsafe, and a safe lap can be too slow to qualify: the plans of Phase II are more careful than the requested one, so most safe
laps do not qualify (docs/reproducing.md). ``safe`` is also said of runs that are no lap, such as three seconds from a disturbed start. The other two are not.

Why a run is not safe and since when are two questions. ``failure`` is the one reason that the benchmarks give: what ended the run or, if it did not end badly,
the first broken rule in the order of their list. ``first_violation`` is the earliest moment at which any of the rules was broken. The car can be too far from
the line for a while before it hits the wall that ends the run.
"""

from __future__ import annotations

import numpy as np

from .. import bench
from ..closedloop import qualifies

LEVELS = ("completed", "safe", "qualifying")
WHY = {"spin": "spun", "wall_collision": "hit a wall", "timeout": "ran out of time", "off_track": "left the track", "solver": "solver failed", "tracking": "too far from the line"}
FLAG = {"off_track": "off_track", "solver": "solver_failed", "tracking": "off_line"}  # rules that can be broken without ending the run, and ``probe.FLAGS`` for it


def failure(summary: dict, limit: float) -> str:
    """Which rule for a safe run is broken, in the words and the order of ``pilot.bench.failure``; '' if none is. ``limit``: largest distance from the line [m]."""
    m = {**summary, "outcome": summary["outcome"] or "running"}
    return bench.failure({**m, "max_ey": 0.0}) or ("tracking" if m["max_ey"] > limit else "")  # pilot.bench has the 0.5 m of the config written out


def first_violation(frame: dict, limit: float) -> dict | None:
    """The first rule for a safe run that is broken in one control interval, by time: ``rule``, ``t`` [s] and the control ``step``. None if none is.

    ``t`` is that of the physics step (10 ms) after which the rule was broken; a failed solve counts from its control instant. Of two at the same moment it is
    the one that ``pilot.bench.failure`` names. ``pilot.session.Session`` asks once for every interval and keeps the first answer."""
    fine, t = frame["fine"], frame["fine"]["t"]
    when = {frame["ended"]: t[-1]} if frame["ended"] in WHY else {}
    for rule, broken in (("off_track", fine["tires_in"] == 0), ("solver", np.array([not frame["solver_ok"]])), ("tracking", np.abs(fine["e_y"]) > limit)):
        if broken.any():
            when[rule] = t[int(broken.argmax())]
    rule = min(when, key=when.get, default=None)
    return rule and dict(rule=rule, t=float(when[rule]), step=frame["k"])


def verdict(run) -> dict:
    """``run``: a ``pilot.session.Session``, finished or not.

    ``completed``, ``safe``, ``qualifying``: True, False, or None if it is not known yet or does not apply; ``why`` has words for each of them.
    ``failure``: why it is not safe, by the benchmarks, or ''. ``first_violation``: ``run.first_violation`` with words for it, or None. ``text``: how the run
    ended and whether it was safe, in one line. ``level``: how to show that line, "good" only for a safe run that is over, "critical" as soon as a rule is
    broken, "note" while nothing can be said yet."""
    m, q, t, over = run.sim.summary(), run.cfg["qualifying"], run.t, run.done
    ended, broken = m["outcome"] is not None, failure(m, q["max_abs_ey_m"])  # ended by itself, not by a time limit
    completed = m["outcome"] == "completed" if ended else None
    lap = run.setup.goal_m is None and (run.setup.duration is None or bool(completed))  # a whole lap, or on the way to one: its time can be judged
    safe = False if broken else True if over else None
    fits = None if not lap else False if broken else qualifies(m, q)[0] if ended else None

    what = {"off_track": "left the track", "solver": f"the solver failed {m['solver_failures']} time{'s' * (m['solver_failures'] != 1)}",
            "tracking": f"{m['max_ey']:.2f} m from the line, {q['max_abs_ey_m']:g} m allowed"}.get(broken) or WHY.get(broken, "")
    end = f"{WHY[m['outcome']]} at {t:.2f} s" if ended and not completed else ""
    stopped = f"stopped after {t:.2f} s, " + ("back to normal" if run.stopped else "as set")
    why = dict(
        completed=f"{'one lap' if run.setup.goal_m is None else f'{run.setup.goal_m:.1f} m'} in {t:.2f} s" if completed else end or (stopped if over else "not over yet"),
        safe=what or ("no rule broken" if over else "no rule broken so far"),
        qualifying="only for whole single laps" if not lap else "not safe" if broken else _speed(m, q) if ended else "not over yet",
    )
    if completed:
        text = f"Completed but unsafe: {what}" if broken else f"Completed and safe, {t:.2f} s"
    elif over:
        text = end[:1].upper() + end[1:] or f"{f'Unsafe: {what}' if broken else 'Safe'}, {stopped}"
    else:
        text = f"Unsafe already: {what}. Driven to {t:.2f} s" if broken else f"Driven to {t:.2f} s, safe so far" if run.frames else "Not started"
    first = run.first_violation and dict(run.first_violation, text=f"{WHY[run.first_violation['rule']]} at {run.first_violation['t']:.2f} s")
    return dict(over=over, completed=completed, safe=safe, qualifying=fits, why=why, failure=broken, first_violation=first, text=text, level="critical" if broken else "good" if over else "note")


def _speed(m: dict, q: dict) -> str:
    x = 100 * (m["lap_time_ratio"] - 1)
    return f"{abs(x):.1f}% {'slower' if x > 0 else 'faster'} than the requested plan, {100 * (q['max_lap_time_ratio'] - 1):.0f}% slower is allowed"
