"""The final evaluation of Phase II: step 5 (docs/phase2_step5.md, configs/phase2_step5.yaml). Driven once.

    uv run python -m pilot.final freeze                               # code, rules and protocol, before the final tracks are opened (once)
    uv run python -m pilot.final prepare                              # lines, starts, gates and disturbances of the final tracks (once)
    uv run python -m pilot.final check                                # measures the saved lines again
    uv run python -m pilot.final run --out results/phase2/step5       # drives everything (once)
    uv run python -m pilot.final config --track Monza --out runs/monza.yaml      # the selected configuration on one track, for pilot.demo

``prepare`` and ``run`` with ``--rehearse`` do the same on tracks that were used before, in ``runs/``.

This module makes no rule of its own for the car: lines come from ``pilot.line`` and ``pilot.families``, starts, gates and disturbed starts
from ``pilot.bench``, places of pushes from ``pilot.disturb``. It applies them to both directions and hands them to the same frozen code.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import datetime  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from . import bench, disturb, families, fastmpc, line, room, telemetry  # noqa: E402
from .checkpoints import find, manifest, sha256  # noqa: E402
from .closedloop import ROOT, Track  # noqa: E402
from .control import make_controller  # noqa: E402
from .runner import load_config, run  # noqa: E402

CONFIG = ROOT / "configs/phase2_step5.yaml"
DIR = ROOT / "benchmarks/phase2_step5"
PAGE = ROOT / "docs/phase2_step5.md"
REHEARSAL = ROOT / "runs/phase2_step5_rehearsal"  # not in git
LINES = ("L0", "L2")
PARTS = ("bench", "pushes", "cost")
FROZEN = tuple(dict.fromkeys(["pilot/final.py", "results/phase2/step5_analysis.py", *families.CODE, *bench.FROZEN, *disturb.FROZEN, "pilot/geometry.py", "pilot/sim.py", "pilot/kernel.py", "pilot/checkpoints.py", "pilot/telemetry.py", "configs/phase2_step2b1.yaml",
                              "benchmarks/phase2_v2/manifest.json", "benchmarks/phase2_step15/manifest.json", "benchmarks/phase2_step2b1/manifest.json", "configs/phase2_step5.yaml"]))
TIMES = ("step_ms_median", "step_ms_p99", "step_ms_max", "solve_ms_median", "solve_ms_p99")
_C: dict = {}


def spec() -> dict:
    if "spec" not in _C:
        _C["spec"] = yaml.safe_load(CONFIG.read_text())
    return _C["spec"]


# ------------------------------------------------------------------------------------------------ the two freezes
def protocol() -> str:
    """The protocol on the page of this step: everything between the headings "Protocol" and "Results"."""
    text = PAGE.read_text()
    a, b = text.index("\n## Protocol\n"), text.find("\n## Results\n")
    return text[a:b if b > 0 else None].strip()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def freeze():
    f = DIR / "protocol.json"
    if f.exists():
        sys.exit(f"error: {f} exists. The protocol is frozen once")
    DIR.mkdir(parents=True, exist_ok=True)
    m = dict(name="phase2-step5", created=datetime.datetime.now().isoformat(timespec="seconds"), git=telemetry._git(), settings=spec(), protocol_sha256=_digest(protocol()), sha256={f: sha256(ROOT / f) for f in FROZEN},
             checkpoints=[{k: e[k] for k in ("seed", "asset", "sha256")} for e in manifest()["checkpoints"]], versions=telemetry.versions(), final_tracks="not opened yet")
    f.write_text(json.dumps(m, indent=1) + "\n")
    print(f"wrote {f}: {len(FROZEN)} files and the protocol")


def changed() -> list[str]:
    """What differs from the first freeze: code, settings, the protocol on the page. Written into every record."""
    m = json.loads((DIR / "protocol.json").read_text())
    return [f for f in FROZEN if sha256(ROOT / f) != m["sha256"][f]] + ["the protocol"] * (_digest(protocol()) != m["protocol_sha256"])


# ------------------------------------------------------------------------------------------------ tracks
def track_on(folder, name: str, x: str, direction: str, generated: bool) -> Track:
    """A track with the Phase I settings and line ``x``, driven in ``direction``. ``generated``: the map has no racing line, so L0 is a saved line too."""
    cfg = load_config(ROOT / bench.spec()["base"], track=name)
    ref = {**cfg["reference"], "direction": direction}
    if generated:
        ref["source"] = "centerline"
    if x == "L2" or generated:
        ref["line_file"] = str(pathlib.Path(folder) / f"{name}_{x}.csv")
    tk = Track({**cfg, "reference": ref})
    tk.wall_side_clearance()
    return tk


def _plain(x):
    return x.item() if hasattr(x, "item") else str(x)


def _lines_of(job) -> dict:
    """L0, if the map has none, and L2 of one track. Both are made once and serve both directions."""
    folder, name, generated = job
    out = dict(track=name, generated=generated)
    try:
        if generated:
            out["generator"] = line.generate(name, folder / f"{name}_L0.csv")
        old = track_on(folder, name, "L0", "forward", generated)
        xy, m, short = families.move(old)
        np.savetxt(folder / f"{name}_L2.csv", xy, delimiter=",", fmt="%.6f", header=f"x, y [m]: {name}, L0 with 35 cm of room wherever there is a wall, pilot.families.move, configs/phase2_step2b1.yaml")
        new = track_on(folder, name, "L2", "forward", generated)
        out.update(shift_max_m=float(np.abs(m).max()), shift_mean_m=float(np.abs(m).mean()), no_room_at_s=[round(float(old.ref.s[i]), 2) for i in short],
                   geometry=dict(L0=families.geometry(old, old), L2=families.geometry(new, old)))
    except ValueError as e:  # the frozen rule finds no line: reported, never repaired
        out["error"] = str(e)
    return out


def _scenarios_of(job) -> dict:
    """Starts, gates, disturbed starts and places for pushes of one track in one direction, all made on L0 by the frozen rules."""
    folder, group, name, direction, generated = job
    out = dict(group=group, track=name, direction=direction, generated=generated)
    try:
        tk = track_on(folder, name, "L0", direction, generated)
        starts = bench.make_starts(tk)
        gates = bench.make_gates(tk, float(starts.s[0]))
        draws, out["p2_rejected"] = bench.make_draws(tk, name if direction == "forward" else f"{name}-{direction}")
        saved = pd.read_csv(io.StringIO(gates.to_csv(index=False, float_format="%.6f")))  # as in step 1.5, places come from the gates as they are saved
        bench._C[(name, "forward", None)], bench._C["scenarios"] = tk, dict(gates=saved.assign(track=name))  # pilot.disturb looks here; this process does nothing else
        places = disturb.places(name)
        places = places[(places.plan == "") & places.place.isin(spec()["pushes"]["places"])].drop(columns=["plan", "track"])
        out["tables"] = {k: d.assign(group=group, track=name, direction=direction) for k, d in dict(starts=starts, gates=gates, p2_draws=draws, places=places).items()}
    except ValueError as e:
        out["error"] = str(e)
    return out


def prepare(folder: pathlib.Path, groups: dict, workers=8) -> dict:
    """Everything that the runs need to know about the tracks, before a controller drives them."""
    if (folder / "manifest.json").exists():
        sys.exit(f"error: {folder}/manifest.json exists. The scenarios are made once")
    folder.mkdir(parents=True, exist_ok=True)
    names = [(folder, t, g["line"] == "generated") for g in groups.values() for t in g["tracks"]]
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
        lines = list(ex.map(_lines_of, names))
        ok = {x["track"] for x in lines if "error" not in x}
        res = list(ex.map(_scenarios_of, [(folder, k, t, d, g["line"] == "generated") for k, g in groups.items() for t in g["tracks"] if t in ok for d in g["directions"]]))
    good = [r for r in res if "error" not in r]
    for k in ("starts", "gates", "p2_draws", "places"):
        d = pd.concat([r["tables"][k] for r in good], ignore_index=True)
        d = d[["group", "track", "direction", *[c for c in d if c not in ("group", "track", "direction")]]]
        d.to_csv(folder / f"{k}.csv", index=False, **({} if k == "places" else dict(float_format="%.6f")))
    maps = pathlib.Path.home() / ".gymkhana/maps"
    files = sorted(f for f in folder.glob("*.csv"))
    m = dict(name="phase2-step5", created=datetime.datetime.now().isoformat(timespec="seconds"), git=telemetry._git(), groups=groups, cases=[{k: r[k] for k in ("group", "track", "direction", "generated")} for r in good],
             not_possible=[{k: r.get(k) for k in ("track", "direction", "error")} for r in [*lines, *res] if "error" in r], lines=[x for x in lines if "error" not in x], p2_rejected={f"{r['track']} {r['direction']}": r["p2_rejected"] for r in good},
             sha256={f.name: sha256(f) for f in files}, maps={t: {f.name: sha256(f) for f in sorted((maps / t).iterdir()) if f.is_file()} for _, t, _ in names}, versions=telemetry.versions())
    if folder == DIR:
        m.update(protocol=sha256(DIR / "protocol.json"), changed_since_freeze=changed())
    (folder / "manifest.json").write_text(json.dumps(m, indent=1, default=_plain) + "\n")
    return m


def load(folder) -> tuple[dict, dict]:
    """(manifest, tables). Refuses files that are not the saved ones."""
    folder = pathlib.Path(folder)
    m = json.loads((folder / "manifest.json").read_text())
    if bad := [f for f, h in m["sha256"].items() if sha256(folder / f) != h]:
        raise ValueError(f"{folder} does not match its manifest: {', '.join(bad)}")
    read = lambda k: pd.read_csv(folder / f"{k}.csv", float_precision="round_trip" if k == "places" else None)  # noqa: E731
    return m, {k: read(k).fillna({"failed_screen": ""} if k == "p2_draws" else {}) for k in ("starts", "gates", "p2_draws", "places")}


def _check(job) -> dict:
    folder, name, direction, generated = job
    out = dict(track=name, direction=direction)
    for x in LINES:
        tk = track_on(folder, name, x, direction, generated)
        ref, need = tk.ref, families.spec()["line"]["room_m"]
        free = lambda i, d: tk.geo.wall_clearance(ref.x[i] - d * np.sin(ref.psi[i]), ref.y[i] + d * np.cos(ref.psi[i]), ref.psi[i]) > 0.0  # noqa: B023, E731
        pose = [tk.geo.check(ref.x[i], ref.y[i], ref.psi[i], 0.0) for i in range(ref.n)]
        out.update({f"{x}_points": ref.n, f"{x}_off_track": sum(p[0] for p in pose), f"{x}_wall_contacts": sum(p[1] for p in pose), f"{x}_without_room": sum(not (free(i, need) and free(i, -need)) for i in range(ref.n))})
    return out


def check(folder, workers=8) -> bool:
    """Measures the saved lines again, with single poses instead of the arrays that made them. L2 needs its room everywhere, except where the
    rule itself reported that there is none; neither line may touch a wall or leave the track."""
    m, _ = load(folder)
    with ProcessPoolExecutor(workers) as ex:
        d = pd.DataFrame(list(ex.map(_check, [(folder, c["track"], c["direction"], c["generated"]) for c in m["cases"]])))
    print(d.to_string(index=False))
    known = {x["track"]: len(x["no_room_at_s"]) for x in m["lines"]}
    return not d[[c for c in d if c.endswith(("off_track", "wall_contacts"))]].to_numpy().any() and not ((d.L2_without_room > 0) & (d.track.map(known) == 0)).any()


# ------------------------------------------------------------------------------------------------ runs
def _put(name, slot, mine, forward):
    if slot == "forward":
        forward.append(mine)
    else:
        bench._C[("scenarios", name, slot)] = mine


def register(folder, x: str, direction: str | None = None, fast=True, tracks=True):
    """In this process the tracks of ``folder`` have line ``x`` for ``pilot.bench``, each direction under its own name. Starts, gates and draws keep
    their place on the map, friction and offsets, as in ``pilot.families.register``.

    ``direction``: only the tracks driven that way, in the forward place of the benchmark, the only one that ``pilot.disturb`` knows.
    ``fast``: with ``pilot.fastmpc``, which gives the same laps. ``tracks`` = False: only the tables, enough to list the runs."""
    if fast:
        fastmpc.enable()
    m, t = load(folder)
    old, forward = bench.load_scenarios(), []
    for c in m["cases"]:
        if direction and c["direction"] != direction:
            continue
        mine = {k: d[(d.track == c["track"]) & (d.direction == c["direction"])].drop(columns=["group", "direction"]).reset_index(drop=True) for k, d in t.items() if k != "places"}
        slot = "forward" if direction else c["direction"]
        if tracks:
            tk = bench._C[(c["track"], slot, None)] = track_on(folder, c["track"], x, c["direction"], c["generated"])
            mine = mine if x == "L0" else {k: room.on_line(tk, d) for k, d in mine.items()}
        _put(c["track"], slot, mine, forward)
    bench._C["scenarios"] = {**{k: pd.concat([f[k] for f in forward], ignore_index=True) if forward else old[k][:0] for k in ("starts", "gates", "p2_draws")}, "policy_inputs": old["policy_inputs"]}
    if x != "L0":
        bench.add_plans({families.plan_on(x, p): bench.plans()[p] for p in families.spec()["plans"]}, start=dict(beyond_grip="nearest"))


def arms(x: str) -> dict:
    """{plan name on this line: {controller: kinds of run}}"""
    every = [*spec()["judged"], "slip-mpc"]
    return {families.plan_on(x, a["plan"]): {c: a[k] for c in every if (k := c.split(":")[0]) in a} for a in spec()["arms"].values() if a["line"] == x}


def jobs(folder, x: str) -> list[dict]:
    """Every run of the benchmark on one line. Changes the tables of this process: see ``register``."""
    register(folder, x, fast=False, tracks=False)
    out = []
    for plan, who in arms(x).items():
        for c, kinds in who.items():
            for d in ("forward", "reverse"):
                names = [k["track"] for k in load(folder)[0]["cases"] if k["direction"] == d]
                out += bench.make_jobs([k for k in kinds if k in bench.KINDS], [plan], bench.available([c]), names, d, stress=True)
    return out


def push_cases(folder, x: str, direction: str) -> list[dict]:
    """The moderate and strong pushes of step 1.5, at the places made on L0."""
    m, t = load(folder)
    sizes = json.loads((disturb.DIR / "manifest.json").read_text())["sizes"]
    events = [dict(kind=k, level=n, value=v, side=side) for k, lv in sizes.items() for n, v in lv.items() if n in spec()["pushes"]["levels"] for side in (1, -1)]
    out = []
    for c in m["cases"]:
        if c["direction"] != direction:
            continue
        p = t["places"][(t["places"].track == c["track"]) & (t["places"].direction == direction)]
        p = p if x == "L0" else room.on_line(track_on(folder, c["track"], x, direction, c["generated"]), p)
        out += [dict(track=c["track"], corner=r.corner, place=r.place, turn=int(r.turn), s=float(r.s), plan=plan, controller=a, mu_scale=mu, events=events)
                for r in p.itertuples() for plan, who in arms(x).items() for mu in bench.spec()["mu_scale"]["main"] for a, kinds in who.items() if "pushes" in kinds]
    return out


def pushes(folder, x: str, workers=8) -> pd.DataFrame:
    out = []
    for d in ("forward", "reverse"):
        if cs := push_cases(folder, x, d):
            out.append(disturb.drive(cs, workers, setup=functools.partial(register, folder, x, d)).assign(direction=d))
    return pd.concat(out, ignore_index=True)


def _cost(job) -> dict:
    name, direction, plan, controller = job
    kc, tk = ("cost", controller), bench.planned_track(name, plan, direction)
    if kc not in _C:
        n, _, seed = controller.partition(":")
        _C[kc] = make_controller(n, tk.cfg, find(int(seed)) if seed else None)
        run(tk, _C[kc], bench.requested(tk), spec()["cost"]["mu_scale"], 0.0, duration=5.0)  # the first steps of a process load code
    r = run(tk, _C[kc], bench.requested(tk), spec()["cost"]["mu_scale"], float(bench.scenarios_of(name, direction)["starts"].s.iloc[0]))
    return dict(track=name, direction=direction, plan=plan, controller=controller, steps=len(r.log), lap_time=r.metrics["lap_time"], **{k: r.metrics[k] for k in TIMES})


def cost(folder) -> pd.DataFrame:
    """Computing time per control step with the frozen solver code, one lap after the other. Nothing else should run on the computer."""
    out, m = [], load(folder)[0]
    for a in ("reference", "candidate"):
        x, plan = spec()["arms"][a]["line"], families.plan_on(spec()["arms"][a]["line"], spec()["arms"][a]["plan"])
        with ProcessPoolExecutor(1, initializer=functools.partial(register, folder, x, fast=False)) as ex:
            out += list(ex.map(_cost, [(c["track"], c["direction"], plan, k) for c in m["cases"] for k in spec()["cost"]["controllers"]]))
    return pd.DataFrame(out)


def drive(folder, out: pathlib.Path, parts=PARTS, workers=8):
    """Every part, saved as soon as it is done."""
    m = load(folder)[0]
    files = {("bench", x): out / x / "laps.csv.gz" for x in LINES} | {("pushes", x): out / x / "pushes.csv.gz" for x in LINES} | {("cost", ""): out / "cost.csv.gz"}
    todo = {k: f for k, f in files.items() if k[0] in parts}
    if there := [str(f) for f in todo.values() if f.exists()]:
        sys.exit(f"error: already driven: {', '.join(there)}")
    for part, x in todo:
        print(f"== {part} {x}", flush=True)
        git, t0 = telemetry._git(), time.time()
        res = bench.drive(jobs(folder, x), workers, setup=functools.partial(register, folder, x)) if part == "bench" else {"pushes": pushes(folder, x, workers)} if part == "pushes" else {"cost": cost(folder)}
        families.save(res, out / x)
        info = dict(part=part, line=x, git=git, changed_since_freeze=changed() if folder == DIR else None, scenarios=sha256(pathlib.Path(folder) / "manifest.json"), made=m["created"], finished=datetime.datetime.now().isoformat(timespec="seconds"),
                    rows={k: len(d) for k, d in res.items()}, seconds=round(time.time() - t0), workers=1 if part == "cost" else workers, solver="pilot.mpc" if part == "cost" else "pilot.fastmpc")
        f = out / "run.json"
        f.write_text(json.dumps([*(json.loads(f.read_text()) if f.exists() else []), info], indent=1) + "\n")
        print(f"{info['rows']} in {info['seconds']} s", flush=True)


# ------------------------------------------------------------------------------------------------ the selected configuration
def selected(name: str, direction="forward") -> dict:
    """configs/phase1.yaml with the line L2 of one track and the selected top speed. Only for tracks whose line is saved."""
    a = spec()["arms"]["candidate"]
    files = {**{f.stem: f for f in sorted(families.DIR.glob("*.csv"))}, **{f.name[:-7]: f for f in sorted(DIR.glob("*_L2.csv"))}}
    if name not in files:
        raise ValueError(f"no saved line for {name}; there is one for {', '.join(sorted(files))}")
    cfg = load_config(ROOT / bench.spec()["base"], track=name)
    ref = {**cfg["reference"], "direction": direction, "line_file": str(files[name].relative_to(ROOT))}
    if name in spec()["groups"]["new"]["tracks"]:
        ref["source"] = "centerline"
    return {**cfg, "reference": ref, "speed_plan": {**cfg["speed_plan"], **bench.plans()[a["plan"]]}, "start": dict(beyond_grip="nearest")}


def main():
    ap = argparse.ArgumentParser(prog="python -m pilot.final", description="The final evaluation of Phase II, step 5.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze", help="record code, settings and protocol before the final tracks are opened (once)")
    p = sub.add_parser("prepare", help="lines, starts, gates and disturbances of the tracks (once)")
    c = sub.add_parser("check", help="measure the saved lines again")
    r = sub.add_parser("run", help="drive the evaluation (once)")
    r.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    r.add_argument("--out", required=True)
    for q in (p, c, r):
        q.add_argument("--rehearse", action="store_true", help="on tracks that were used before, in runs/")
        q.add_argument("--workers", type=int, default=8)
    g = sub.add_parser("config", help="write the selected configuration for one track")
    g.add_argument("--track", required=True)
    g.add_argument("--reverse", action="store_true")
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "freeze":
        return freeze()
    if a.cmd == "config":
        try:
            cfg = selected(a.track, "reverse" if a.reverse else "forward")
        except ValueError as e:
            sys.exit(f"error: {e}")
        out = pathlib.Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"# Written by pilot.final for {a.track}: configs/phase1.yaml with the selected line and top speed of Phase II (docs/phase2_step5.md)\n" + yaml.safe_dump(cfg, sort_keys=False))
        return print(f"wrote {out}; use it with: uv run python -m pilot.demo --config {out} --track {a.track} --controller slip-rl")
    folder = REHEARSAL if a.rehearse else DIR
    if folder == DIR and (bad := changed()):
        sys.exit("error: changed since the protocol was frozen: " + ", ".join(bad))
    if a.cmd == "prepare":
        m = prepare(folder, spec()["rehearsal" if a.rehearse else "groups"], a.workers)
        for x in m["lines"]:
            print(f"{x['track']}: L2 moved by up to {100 * x['shift_max_m']:.0f} cm, {len(x['no_room_at_s'])} points without the room")
        return print(f"{len(m['cases'])} tracks and directions ready; not possible: {m['not_possible'] or 'none'}")
    if a.cmd == "check":
        sys.exit(not check(folder, a.workers))
    drive(folder, pathlib.Path(a.out), a.parts, a.workers)


if __name__ == "__main__":
    main()
