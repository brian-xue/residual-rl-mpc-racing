"""The failures that Phase II recorded, as setups that drive them again, and how much of them comes out again.

The final evaluation (docs/phase2_step5.md) saved one row per run: how it ended, and about thirty numbers with 9 digits. ``setup_of`` takes the start from
the frozen tables, because the 9 digits of the row are not enough to drive the same run. ``reproduced`` compares a finished run with its row. No trajectory was
saved, so this can show that a run ends as it did, not that it went the same way: ``judge`` keeps the two apart.

A push while driving is a run that starts about two seconds before a place on the track, is pushed there, and ends when the car has failed, when it has been
back to normal for a second, or four seconds later. Its start was searched so that a control instant falls on the place. That search, and the undisturbed
run beside it, are done again here with the same code (``pilot.recover.start_of``, ``pilot.disturb``).

A saved lap (docs/telemetry.md) can be opened too, also that of a branch. It holds every control interval with all digits, so ``same_as_lap`` compares the
trajectory to the last bit. For a run with its branches see ``pilot.session.experiment``.
"""

from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np
import pandas as pd

from .. import bench, disturb, families, final, recover, room, telemetry
from ..closedloop import ROOT
from ..control import CONTROLLERS, SLIP_RL
from .branch import Change
from .core import TIMES, Session, undisturbed
from .push import Push
from .setup import Setup, _final_tables, controller_of, named, track_of
from .verdict import FLAG, WHY, failure

RESULTS = ROOT / "results/phase2/step5"
KINDS = {"laps": "single lap", "p2": "3 s from a disturbed start", "recovery": "lap from a disturbed start", "stints": "six laps in one run", "pushes": "push while driving"}
PUSHES = {"side": ("side force", "N"), "yaw": ("yaw moment", "N m")}
DEMO = {  # what Phase II ended with: the selected configuration fails on two tracks that Phase I had driven the other way round
    "saopaulo": dict(line="L2", kind="laps", plan="v12_a4_b4", controller="slip-rl:0", track="SaoPaulo", direction="reverse", mu_scale=0.6, scenario=0),
    "yasmarina": dict(line="L2", kind="laps", plan="v12_a4_b4", controller="slip-rl:0", track="YasMarina", direction="reverse", mu_scale=0.6, scenario=0),
    "moscow": dict(line="L2", kind="laps", plan="v12_a4_b4", controller="slip-mpc", track="MoscowRaceway", direction="reverse", mu_scale=0.6, scenario=1),  # without a policy file
    "pushed": dict(line="L2", kind="pushes", plan="v12_a4_b4", controller="slip-rl:0", track="SaoPaulo", direction="reverse", mu_scale=0.6, corner="C1", place="approach", push="side", level="moderate", side=1),
}
PLACE = ["line", "plan", "controller", "track", "direction", "mu_scale", "corner", "place"]  # what the pushes at one place have in common


@functools.lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    """Every failed run of the final evaluation. ``case`` is its name here: line, kind and row of the saved table.

    A push has ``corner`` and ``place`` instead of a ``scenario``, and its own size: ``push`` (side, yaw), ``level``, ``value`` [N] or [N m] and ``side``
    (1: to the left, counter-clockwise). Its ``time_s`` counts from the push, and so does ``progress_m``, the distance to the failure."""
    out = []
    for line in final.LINES:
        for kind in KINDS:
            d = pd.read_csv(RESULTS / line / f"{kind}.csv.gz")
            d = d[d.failure.notna()]
            if kind == "pushes":
                d = d.rename(columns={"kind": "push"}).assign(progress_m=d.fail_m)
            out.append(d.assign(case=[f"{line}-{kind}-{i}" for i in d.index], line=line, kind=kind, plan=d.plan.map(lambda p: families.split(p)[1])))
    return pd.concat(out, ignore_index=True).sort_values(["track", "direction", "line", "kind", "plan", "controller", "mu_scale", "scenario", "corner", "place", "push", "level", "side"], ignore_index=True)


def row_of(case: str) -> dict:
    """A case by its name in ``table`` or in ``DEMO``."""
    d = table()
    if case in DEMO:
        d = d[np.logical_and.reduce([d[k] == v for k, v in DEMO[case].items()])]
    else:
        d = d[d.case == case]
    if len(d) != 1:
        raise ValueError(f"no such case: {case!r}")
    return {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in d.iloc[0].to_dict().items()}


def push_text(row: dict) -> str:
    return f"{row['side'] * row['value']:+g} {PUSHES[row['push']][1]}"


def title(row: dict) -> str:
    name, _, seed = row["controller"].partition(":")
    when = f"{'within' if row['failure'] in FLAG else 'at'} {row['time_s']:.2f} s" if row["kind"] != "pushes" else f"{row['fail_t']:.2f} s after a {PUSHES[row['push']][0]} of {push_text(row)}"
    return f"{row['track']}{' reverse' if row['direction'] == 'reverse' else ''}: {WHY[row['failure']]} {when} ({'SlipMPC' if not seed else f'residual, seed {seed}'})"


def _on(row: dict, table_: str) -> pd.DataFrame:
    """The saved places of this track and direction, on the line of this case: as ``pilot.final.register`` hands them to the benchmark."""
    d = _final_tables()[table_]
    d = d[(d.track == row["track"]) & (d.direction == row["direction"])].reset_index(drop=True)
    return d if row["line"] == "L0" else room.on_line(track_of(_plain(row)), d)


def _plain(row: dict) -> Setup:
    name, _, seed = row["controller"].partition(":")
    return Setup(track=row["track"], direction=row["direction"], line=row["line"], plan=row["plan"], mu_scale=float(row["mu_scale"]), controller=name, seed=int(seed) if seed else None)


@functools.lru_cache(maxsize=8)
def _place(*key) -> dict:
    """What ``pilot.disturb.simulate`` finds out at a place before it pushes: where the run has to start, how the undisturbed one goes, and when it ends."""
    row, c, near = dict(zip(PLACE, key)), disturb.spec(), disturb.NEAR
    s = _plain(row)
    tk, p = track_of(s), _on(row, "places")
    at = float(p[(p.corner == row["corner"]) & (p.place == row["place"])].s.iloc[0])
    back = recover.start_of(dict(s=at, mu_scale=s.mu_scale), tk, controller_of(s, tk.cfg))
    start = (at - back) % tk.ref.length
    twin = undisturbed(dataclasses.replace(s, start_s=start), c["run_in_s"] + c["window_s"] + 1.0)
    t0 = float(twin.log.t.iloc[int(np.flatnonzero(twin.log.progress.to_numpy() >= back - near)[0])])
    why = bench.failure({**twin.metrics, "outcome": twin.metrics["outcome"] or "running"})
    fails = disturb._when(why, twin) if why else math.inf
    base = dict(s=at, start_s=start, v0=float(np.interp(back, twin.log.progress, twin.log.v)), twin_failure=why if fails <= t0 + c["window_s"] else "", twin_fail_after=fails - t0 if why else None)
    return dict(base=base, back=back, duration=round((t0 + c["window_s"]) / 0.05) * 0.05, twin=twin.log if not base["twin_failure"] else None)  # no comparison with a run that fails too


def _pushed(row: dict) -> Setup:
    p, e = _place(*(row[k] for k in PLACE)), recover.push_of({"kind": row["push"], "value": float(row["value"]), "side": int(row["side"])})
    push = Push(e["force"], e["moment"], e["intervals"], at_m=p["back"] - disturb.NEAR)
    return dataclasses.replace(_plain(row), start_s=p["base"]["start_s"], duration=p["duration"], pushes=(push,), until_normal=p["twin"] is not None)


def setup_of(row: dict) -> Setup:
    """What ``pilot.bench.simulate`` drove for this row, or ``pilot.disturb.simulate`` for a push."""
    if row["kind"] == "pushes":
        return _pushed(row)
    s, k = _plain(row), int(row["scenario"])
    if row["kind"] in ("laps", "stints"):
        s = dataclasses.replace(s, start=k)
        if row["kind"] == "stints":
            c = bench.spec()["stints"]
            s = dataclasses.replace(s, goal_m=(c["warmup_laps"] + c["timed_laps"]) * track_of(s).ref.length + c["overrun_m"])
        return s
    d = _on(row, "p2_draws")
    d = d[d.draw == k].iloc[0]
    s = dataclasses.replace(s, start_s=float(d.s), **{c: float(d[c]) for c in ("ey0", "epsi0", "dv0")})
    return dataclasses.replace(s, duration=float(bench.spec()["p2"]["duration_s"])) if row["kind"] == "p2" else s


def _pushed_row(row: dict, run: Session) -> dict:
    """What ``pilot.disturb.simulate`` writes about a push."""
    p, d = _place(*(row[k] for k in PLACE)), run.pushes.own[0][1]
    if d.t is None:
        raise ValueError("the car was not pushed")
    old = bench._C.get("scenarios")
    bench._C["scenarios"] = {"gates": _on(row, "gates").assign(track=row["track"])}  # pilot.disturb looks here, whatever the direction: see pilot.final.register
    try:
        m = disturb.measure(run.result(), p["twin"], d, run.track, run.setup.mu_scale)
    finally:
        bench._C["scenarios"] = old
    return {**p["base"], "place_error": d.m - p["back"], **{f"before_{k}": v for k, v in d.before.items()}, **m}


def reproduced(row: dict, run: Session) -> dict:
    """A finished run against its saved row, as in ``judge``: outcome, verdict and every number that the benchmark computes from one run, to all 9 digits that
    were saved. ``endpoint`` is the best that can come out, because the row has no trajectory. Not compared: what needs a second run (recovery of a disturbed
    start against the undisturbed lap) or the gates of whole stints."""
    if not run.done:
        raise ValueError("the run is not over yet")
    if row["kind"] == "pushes":
        now = _pushed_row(row, run)
    else:
        now = bench._row({}, run.result(), run.track, _on(row, "gates"))
        if run.setup.controller == SLIP_RL:
            now["outside_share"] = sum(bool(f["policy_outside"]) for f in run.frames) / len(run.frames)
        if row["kind"] == "stints":
            now.update(lap_time=None, lap_time_exact=None)
    text = lambda x: "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.9g}" if isinstance(x, (float, np.floating)) else str(x)  # noqa: E731
    was, is_ = ({k: d[k] for k in VERDICT if k in now and row.get(k) is not None} for d in (row, now))
    return judge(was, is_, {k: (text(row[k]), text(v)) for k, v in now.items() if k in row and k not in was})


# ------------------------------------------------------------------------------------------------ how much of a saved run came out again
VERDICT = ("outcome", "failure", "safe", "qualifying")
LEVELS = {
    "exact": "exact trajectory",  # every control step of the saved trajectory, the end, the outcome and the verdict are the same to the last bit
    "endpoint": "endpoint only",  # the same outcome and verdict, and no other saved value further away than CLOSE. But the trajectory is another one, or was not saved
    "failed": "not reproduced",  # another outcome or verdict, or a value further away
}
# A thousandth of the size of a number, or of 1 where it is smaller. There has to be such a limit because the policy network computes in single precision, and
# another processor rounds its last digit in another way. A car that is about to spin makes that grow: noise of this size (6e-8) on the network's output moved
# the saved values of 116 failures by up to 2e-4, on the computer that had saved them, and changed no ending (docs/phase3_summary.md).
CLOSE = 1e-3


def judge(was: dict, now: dict, values: dict[str, tuple], way: str | None = None, steps: int = 0) -> dict:
    """How much of a saved run came out again: ``level``, one of ``LEVELS``, and ``text``, which says what was compared and what was found.

    ``was``, ``now``: outcome and verdict, as saved and of this run. ``values``: {name: (saved, now)}, about the end or the run as a whole. ``way``: '' if all
    ``steps`` of the saved trajectory are the same to the last bit, words for where they are not, None if none was saved. Only '' can be ``exact``: two runs
    can go different ways and end alike. ``largest`` and ``worst``: the largest difference among ``values``, and where it is."""
    flips, bad = [k for k in was if was[k] != now[k]], {k: d for k, (a, b) in values.items() if (d := apart(a, b))}
    names, n = sorted(bad, key=bad.get, reverse=True), len(values)
    worst = names[0] if names else ""
    largest = bad.get(worst, 0.0)
    if way == "" and bad:
        way = "after its last control step"  # where it ended is part of it
    level = "failed" if flips or largest > CLOSE else "exact" if way == "" else "endpoint"

    verdict = f"Same outcome and safety verdict ({_ending(was)})" if not flips else "Another outcome or safety verdict (" + ", ".join(f"{k}: {_word(was[k])} → {_word(now[k])}" for k in flips) + ")"
    if not bad:
        rest = f"All {n} other saved values are the same"
    elif largest <= CLOSE:
        rest = f"{n - len(bad)} of {n} other saved values are the same, the rest differ by {largest:.0e} at most ({worst})"
    else:
        far = [f"{k} ({_word(values[k][0])} → {_word(values[k][1])})" for k in names if bad[k] > CLOSE]
        rest = f"{len(far)} of {n} other saved values are further away than {CLOSE:g}: {', '.join(far[:3])}{', …' if len(far) > 3 else ''}"
    path = "No trajectory was saved, so none was compared" if way is None else f"The trajectory is different {way}" if way else f"All {steps} control steps of the trajectory are the same to the last bit"
    return dict(level=level, trajectory="not saved" if way is None else "different" if way else "same", steps=steps, limit=CLOSE, largest=largest, worst=worst, compared=len(was) + n, different=flips + names,
                text=". ".join([LEVELS[level], verdict, rest, path]), rows=[dict(name=k, saved=_word(a), now=_word(b)) for k, (a, b) in ({k: (was[k], now[k]) for k in was} | values).items()])


def _ending(d: dict) -> str:
    """Outcome and safety verdict in words: 'completed, not safe: off_track'. The rows of pushes have no outcome."""
    why, outcome = d.get("failure"), d.get("outcome")
    safe = {True: "safe", False: "not safe", None: "safe so far"}[d["safe"]] + (f": {why}" if why and why != outcome else "")
    return f"{outcome}, {safe}" if outcome else safe


def _word(x) -> str:
    return "none" if x is None or x == "" else ("yes" if x else "no") if isinstance(x, (bool, np.bool_)) else f"{x:.9g}" if isinstance(x, float) else str(x)


def apart(a, b) -> float:
    """How far two values are apart, relative to their size where that is above 1. Infinite for words that differ, and where only one is a number."""
    if a == b:
        return 0.0
    try:
        x, y = float(a), float(b)
    except ValueError:
        return math.inf
    d = abs(x - y) / max(abs(x), abs(y), 1.0)
    return 0.0 if math.isnan(x) and math.isnan(y) else math.inf if math.isnan(d) else d


# ------------------------------------------------------------------------------------------------ saved laps
def open_lap(path) -> tuple[Setup, tuple[Change, ...], telemetry.Telemetry]:
    """A lap saved by pilot.demo, pilot.compare, pilot.bench or this package: the setup and, for a branch, the changes that drive it again, and the file.

    A run that had not ended when it was saved becomes one that stops there."""
    data, meta = telemetry._paths(path)
    if not (data.is_file() and meta.is_file()):
        raise ValueError(f"not a saved lap: {path}. A lap is a table (.csv.gz) with a metadata file (.json) next to it")
    tel = telemetry.load(path)
    m, sc, mine = tel.meta, tel.meta["scenario"], tel.meta.get("session", {})
    name, was = m["controller"].removesuffix(", changed"), mine.get("setup", {})
    if name not in CONTROLLERS or mine.get("own_controller"):
        raise ValueError(f"this lap was driven by a controller that is not one of {', '.join(CONTROLLERS)}: {name}")
    seed = (m.get("checkpoint") or {}).get("phase1_seed")
    if name == SLIP_RL and seed is None:
        raise ValueError("this lap was driven with a policy that is not one of the Phase I seeds")
    if was.get("goal_m") is None and m["end"]["progress"] > track_length(m) + 1.0:
        raise ValueError("this file holds more than one lap; its goal is not in the metadata")
    tel = telemetry.Telemetry(pd.read_csv(data, float_precision="round_trip"), m)  # telemetry.load reads quickly, not to the last bit
    s = Setup(**(named(m["config"]) or dict(config=m["config"])), mu_scale=sc["mu_scale"], controller=name, seed=seed, start_s=sc["start_s"], a_lat=sc["a_lat"], **{k: sc[k] for k in ("ey0", "epsi0", "dv0")},
              duration=None if m["end"]["outcome"] else round(m["end"]["t"], 6), goal_m=was.get("goal_m"), pushes=was.get("pushes", ()))
    return dataclasses.replace(s, a_lat=None) if s.a_lat == bench.requested(track_of(s)) else s, tuple(Change.of(c) for c in mine.get("changes", ())), tel


def track_length(meta: dict) -> float:
    return track_of(Setup(config=meta["config"], controller="slip-mpc", mu_scale=1.0, start_s=0.0)).ref.length


def same_as_lap(tel: telemetry.Telemetry, run: Session) -> dict:
    """The file against the run, as in ``judge``: every column at every control step to the last bit, and the end, the outcome and the verdict. Computing times
    are left out. Where the trajectories differ, the largest difference is the largest on the whole way, not at the end."""
    new, cols, limit = run.telemetry(), [c for c in tel.data if c not in TIMES], tel.meta["config"]["qualifying"]["max_abs_ey_m"]
    n, way = min(len(tel.data), len(new.data)), ""
    a, b = (d.reindex(columns=cols).to_numpy(float)[:n] for d in (tel.data, new.data))
    if len(off := np.argwhere(a.view(np.int64) != b.view(np.int64))):
        far = [apart(a[i, j], b[i, j]) for i, j in off]
        i, j = off[int(np.argmax(far))]
        way = f"from {tel.data.t[off[0][0]]:.2f} s on, by {max(far):.0e} at most ({cols[j]} at {tel.data.t[i]:.2f} s)"
    elif len(tel.data) != len(new.data):
        way = f"in length: {len(tel.data)} → {len(new.data)} control steps"
    was, now = (dict(outcome=m["outcome"] or "running", failure=(why := failure(m, limit)), safe=not why, qualifying=m["qualifying"]) for m in (tel.meta["metrics"], new.meta["metrics"]))
    return judge(was, now, {k: (v, new.meta["end"][k]) for k, v in tel.meta["end"].items() if k != "outcome"}, way, n)
