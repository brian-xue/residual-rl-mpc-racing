"""The failures that Phase II recorded, as setups that drive them again, and whether they come out the same.

The final evaluation (docs/phase2_step5.md) saved one row per run: how it ended, and about thirty numbers with 9 digits. ``setup_of`` takes the start from
the frozen tables, because the 9 digits of the row are not enough to drive the same run. ``reproduced`` compares a finished run with its row.

A saved lap (docs/telemetry.md) can be opened too. It holds every control interval with all digits, so ``same_as_lap`` compares to the last bit.
"""

from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np
import pandas as pd

from .. import bench, families, final, room, telemetry
from ..closedloop import ROOT
from ..control import CONTROLLERS, SLIP_RL
from .core import TIMES, Session
from .setup import Setup, _final_tables, named, track_of

RESULTS = ROOT / "results/phase2/step5"
KINDS = {"laps": "single lap", "p2": "3 s from a disturbed start", "recovery": "lap from a disturbed start", "stints": "six laps in one run"}  # pushes while driving are not here: see docs/console.md
WHY = {"spin": "spun", "wall_collision": "hit a wall", "timeout": "ran out of time", "off_track": "left the track", "solver": "solver failed", "tracking": "too far from the line"}
DEMO = {  # what Phase II ended with: the selected configuration fails on two tracks that Phase I had driven the other way round
    "saopaulo": dict(line="L2", kind="laps", plan="v12_a4_b4", controller="slip-rl:0", track="SaoPaulo", direction="reverse", mu_scale=0.6, scenario=0),
    "yasmarina": dict(line="L2", kind="laps", plan="v12_a4_b4", controller="slip-rl:0", track="YasMarina", direction="reverse", mu_scale=0.6, scenario=0),
    "moscow": dict(line="L2", kind="laps", plan="v12_a4_b4", controller="slip-mpc", track="MoscowRaceway", direction="reverse", mu_scale=0.6, scenario=1),  # without a policy file
}
KEYS = ["line", "kind", "plan", "controller", "track", "direction", "mu_scale", "scenario"]


@functools.lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    """Every failed run of the final evaluation, except pushes. ``case`` is its name here: line, kind and row of the saved table."""
    out = []
    for line in final.LINES:
        for kind in KINDS:
            d = pd.read_csv(RESULTS / line / f"{kind}.csv.gz")
            d = d[d.failure.notna()]
            plan = d.plan.map(lambda p: families.split(p)[1])
            out.append(d.assign(case=[f"{line}-{kind}-{i}" for i in d.index], line=line, plan=plan))
    return pd.concat(out, ignore_index=True).sort_values(["track", "direction", "line", "kind", "plan", "controller", "mu_scale", "scenario"], ignore_index=True)


def row_of(case: str) -> dict:
    """A case by its name in ``table`` or in ``DEMO``."""
    d = table()
    if case in DEMO:
        want = DEMO[case]
        d = d[np.logical_and.reduce([d[k] == want[k] for k in KEYS])]
    else:
        d = d[d.case == case]
    if len(d) != 1:
        raise ValueError(f"no such case: {case!r}")
    return {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in d.iloc[0].to_dict().items()}


def title(row: dict) -> str:
    name, _, seed = row["controller"].partition(":")
    return f"{row['track']}{' reverse' if row['direction'] == 'reverse' else ''}: {WHY[row['failure']]} at {row['time_s']:.2f} s ({'SlipMPC' if not seed else f'residual, seed {seed}'})"


def _on(row: dict, table_: str) -> pd.DataFrame:
    """The saved places of this track and direction, on the line of this case: as ``pilot.final.register`` hands them to the benchmark."""
    d = _final_tables()[table_]
    d = d[(d.track == row["track"]) & (d.direction == row["direction"])].reset_index(drop=True)
    return d if row["line"] == "L0" else room.on_line(track_of(_plain(row)), d)


def _plain(row: dict) -> Setup:
    name, _, seed = row["controller"].partition(":")
    return Setup(track=row["track"], direction=row["direction"], line=row["line"], plan=row["plan"], mu_scale=float(row["mu_scale"]), controller=name, seed=int(seed) if seed else None)


def setup_of(row: dict) -> Setup:
    """What ``pilot.bench.simulate`` drove for this row."""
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


def reproduced(row: dict, run: Session) -> dict:
    """Does a finished run give the saved row again? Every number that the benchmark computes from one run, to all 9 digits that were saved.

    Not compared: what needs a second run (recovery against the undisturbed lap) or the gates of whole stints."""
    if not run.done:
        raise ValueError("the run is not over yet")
    now = bench._row({}, run.result(), run.track, _on(row, "gates"))
    if run.setup.controller == SLIP_RL:
        now["outside_share"] = sum(bool(f["policy_outside"]) for f in run.frames) / len(run.frames)
    if row["kind"] == "stints":
        now.update(lap_time=None, lap_time_exact=None)
    text = lambda x: "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.9g}" if isinstance(x, (float, np.floating)) else str(x)  # noqa: E731
    rows = [dict(name=k, saved=text(row[k]), now=text(v)) for k, v in now.items() if k in row]
    bad = [r["name"] for r in rows if r["saved"] != r["now"]]
    return dict(same=not bad, compared=len(rows), different=bad, rows=rows)


# ------------------------------------------------------------------------------------------------ saved laps
def open_lap(path) -> tuple[Setup, telemetry.Telemetry]:
    """A lap saved by pilot.demo, pilot.compare, pilot.bench or this package, with the setup that drives it again."""
    data, meta = telemetry._paths(path)
    if not (data.is_file() and meta.is_file()):
        raise ValueError(f"not a saved lap: {path}. A lap is a table (.csv.gz) with a metadata file (.json) next to it")
    tel = telemetry.load(path)
    m, sc, name = tel.meta, tel.meta["scenario"], tel.meta["controller"]
    if m.get("session", {}).get("changes"):
        raise ValueError("this lap comes from a branch: open the run it was branched from, and branch again")
    if name not in CONTROLLERS:
        raise ValueError(f"this lap was driven by a controller that is not one of {', '.join(CONTROLLERS)}: {name}")
    seed = (m.get("checkpoint") or {}).get("phase1_seed")
    if name == SLIP_RL and seed is None:
        raise ValueError("this lap was driven with a policy that is not one of the Phase I seeds")
    if m["end"]["progress"] > track_length(m) + 1.0:
        raise ValueError("this file holds more than one lap; its goal is not in the metadata")
    tel = telemetry.Telemetry(pd.read_csv(data, float_precision="round_trip"), m)  # telemetry.load reads quickly, not to the last bit
    s = Setup(**(named(m["config"]) or dict(config=m["config"])), mu_scale=sc["mu_scale"], controller=name, seed=seed, start_s=sc["start_s"], a_lat=sc["a_lat"], **{k: sc[k] for k in ("ey0", "epsi0", "dv0")},
              duration=None if m["end"]["outcome"] else round(m["end"]["t"], 6))
    return dataclasses.replace(s, a_lat=None) if s.a_lat == bench.requested(track_of(s)) else s, tel


def track_length(meta: dict) -> float:
    return track_of(Setup(config=meta["config"], controller="slip-mpc", mu_scale=1.0, start_s=0.0)).ref.length


def same_as_lap(tel: telemetry.Telemetry, run: Session) -> dict:
    """Every column of the file against the run, to the last bit. Computing times are left out."""
    now, old = run.telemetry().data, tel.data
    cols = [c for c in old if c not in TIMES]
    bad = [c for c in cols if c not in now or len(now) != len(old) or now[c].to_numpy(float).tobytes() != old[c].to_numpy(float).tobytes()]
    return dict(same=not bad, compared=len(cols) * len(old), different=bad, rows=[dict(name="control intervals", saved=str(len(old)), now=str(len(now)))])
