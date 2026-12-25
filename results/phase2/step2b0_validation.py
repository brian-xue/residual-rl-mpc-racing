"""Step 2B-0 on the six validation tracks: the line test of pilot/room.py with configs/phase2_step2b0_val.yaml (docs/phase2_step2b0_val.md).

    export PYTHONPATH=.
    uv run python results/phase2/step2b0_validation.py lines      # writes benchmarks/phase2_step2b0_val/ (once; refuses to change it)
    uv run python results/phase2/step2b0_validation.py check      # measures the room of the saved lines again
    uv run python results/phase2/step2b0_validation.py run laps p2 stints starts screen pushes pushes_old --out runs/room_val

pilot/room.py is frozen with the development test. This script only points it to other settings and another folder. Worker processes import
their main script again, so the same holds there. ``pushes_old`` are the pushes on the Phase I line, which step 1.5 did not drive on these tracks.
"""

import argparse
import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from pilot import bench, disturb, room, telemetry
from pilot.checkpoints import sha256

room.CONFIG, room.DIR = room.ROOT / "configs/phase2_step2b0_val.yaml", room.ROOT / "benchmarks/phase2_step2b0_val"
room._C.pop("spec", None)


def write_lines():
    m = room.write_lines(room.DIR)
    m["name"] = "phase2-step2b0-val"
    m["sha256"]["results/phase2/step2b0_validation.py"] = sha256(pathlib.Path(__file__))
    (room.DIR / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    return m


def push_cases(line: str) -> list[dict]:
    """The pushes of step 1.5 on the straight and before the corner. The places are the same on the map for both lines."""
    c = room.spec()
    sizes = {k: {n: v for n, v in lv.items() if n in c["pushes"]} for k, lv in disturb.frozen()["sizes"].items()}
    cases = disturb.push_cases(c["tracks"], c["push_plans"][line], sizes, keep=c["push_places"])
    if line == "phase1_line":
        return cases
    at = pd.concat([room.on_line(room.new_track(t), disturb.places(t)) for t in c["tracks"]])
    at = at[at.plan == ""].set_index(["track", "corner", "place"]).s
    return [{**x, "plan": room.on_new_line(x["plan"]), "s": float(at[x["track"], x["corner"], x["place"]])} for x in cases]


def more_starts(workers) -> pd.DataFrame:
    """16 more undisturbed laps per track at 10 m/s on the new lines."""
    c = room.spec()
    jobs = [(room.on_new_line(c["driven"][0]), a, t) for t in c["tracks"] for a in bench.available(bench.spec()["controllers"])]
    with ProcessPoolExecutor(workers, initializer=room.register) as ex:
        return pd.DataFrame([r for rows in ex.map(room._laps_from, jobs) for r in rows])


def laps_and_starts(kinds, workers) -> dict:
    c = room.spec()
    return bench.drive(bench.make_jobs(kinds, [room.on_new_line(p) for p in c["driven"]], bench.available(bench.spec()["controllers"]), c["tracks"]), workers, setup=room.register)


PARTS = {  # beside laps, p2 and stints: (name of the file, function)
    "starts": ("laps_more_starts", more_starts),
    "screen": ("screen", room.screen),
    "pushes": ("pushes", lambda n: disturb.drive(push_cases("new_line"), n, setup=room.register)),
    "pushes_old": ("pushes_old", lambda n: disturb.drive(push_cases("phase1_line"), n)),
}


def run(parts, out: pathlib.Path, workers: int):
    names, changed, m = [PARTS[p][0] if p in PARTS else p for p in parts], room.changed_code(), room.frozen()
    if there := [n for n in names if (out / f"{n}.csv.gz").exists()]:
        sys.exit(f"error: already in {out}: {', '.join(there)}")
    if changed:
        print("warning: changed since the lines were frozen: " + ", ".join(changed))
    git, t0, res = telemetry._git(), time.time(), {}
    if kinds := [p for p in parts if p not in PARTS]:
        res.update(laps_and_starts(kinds, workers))
    res.update({PARTS[p][0]: PARTS[p][1](workers) for p in parts if p in PARTS})
    out.mkdir(parents=True, exist_ok=True)
    bench.save(res, out)
    info = dict(git=git, changed_since_freeze=changed, lines=sha256(room.DIR / "manifest.json"), parts=parts, rows={k: len(d) for k, d in res.items()}, seconds=round(time.time() - t0))
    log = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else []
    (out / "run.json").write_text(json.dumps([*log, info], indent=1) + "\n")
    print(f"{info['rows']} in {info['seconds']} s, saved in {out}; made for {m['name']}")


def main():
    ap = argparse.ArgumentParser(description="The line test on the six validation tracks.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lines")
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("parts", nargs="+", choices=("laps", "p2", "stints", *PARTS))
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "lines":
        print(json.dumps(write_lines()["geometry"], indent=1))
    elif a.cmd == "check":
        sys.exit(not room.check())
    else:
        run(a.parts, pathlib.Path(a.out), a.workers)


if __name__ == "__main__":
    main()
