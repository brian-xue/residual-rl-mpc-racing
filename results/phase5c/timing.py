"""How fast is it? The measurements of docs/phase5c.md. Plan: configs/phase5c.yaml, "timing".

    PYTHONPATH=. uv run python results/phase5c/timing.py notes --out runs/phase5c              # what the solvers do in every step of these runs. Not timed, several processes
    PYTHONPATH=. uv run python results/phase5c/timing.py run --parts laps --out runs/phase5c   # one part: laps stages hard paced cold first_ever. Without --parts: all, about half an hour
    PYTHONPATH=. uv run python results/phase5c/timing.py run --try --out runs/try5c            # a few minutes, to find mistakes. No results

What measures is the program of Phase V-B (results/phase5b/timing.py), unchanged: here it only gets other controllers, the plan of this phase, and marks for the new code. Every measurement
is a fresh process, and only one runs at a time. Leave the computer alone meanwhile.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import collections  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backends as V  # noqa: E402
import labels  # noqa: E402
import points  # noqa: E402

B5 = V.load("phase5b_timing", "results/phase5b/timing.py")
PROGRAMS = ("backends", "points", "driving", "timing")
BEFORE, base = B5.HERE, B5.base
B5.V, B5.T, B5.HERE = V, V.C["timing"], HERE  # its functions make our controllers, follow our plan, and start this file
B5.HOLD = sys.modules["replay"] = SimpleNamespace(same5a=points.same5a, sample=points.replay.sample, Driver=points.Driver)  # what job_hard and the notes import by this name
_marks = B5.marks


def marks():
    """The marks of Phase V-B, with those for ``FusedSlipMPC.solve``. ``StructuredSlipMPC`` needs none of its own: it only replaces what is called inside two stages."""
    m = _marks()
    if "mpc/fused" in m.STAGES:
        return m
    from pilot import structured

    m.STAGES["mpc/fused"] = "delay, linearise, discretise and attempt in one call"
    m.NAMES[:] = [*m.STAGES, *m.DEEP]
    m.ID.clear()
    m.ID.update({n: i for i, n in enumerate(m.NAMES)})
    m.TABLE["stages"][structured.FusedSlipMPC, "solve"] = [
        ("N, lw, w = self.N", "mpc/state"), ("par, g = self._limits[1]", "mpc/warm"), ("speed = np.concatenate(", "mpc/preview"), ("z0, Phi, Gam, wv, vb, rb, a_up = ", "mpc/vectors"), ("t0 = time.perf_counter()", "mpc/fused"),
        ("spent = time.perf_counter() - t0", "mpc/result"), ("dt += spent", "mpc/result")]
    return m


B5.marks = marks


def measured(job) -> dict:
    """The tables of one measuring process. When it has ended, every hard case gets the label of the controller that drove it: Phase V-B's program writes ``numpy`` for all (labels.py)."""
    return {name: labels.corrected(x, labels.who_drove(points.same5a.recorded_rows())) if "case" in x else x for name, x in B5.process(job).items()}


def cmd_run(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.few:
        base.C["quiet"]["wait_max_s"] = 0
    awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    t0, rng, T = time.monotonic(), np.random.default_rng(V.C["seed"] + 1), V.C["timing"]
    say = lambda *x: print(f"[{time.monotonic() - t0:6.0f} s]", *x, flush=True)  # noqa: E731
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    file, info = out / "machine.json", base.machine()
    info["source_sha256"].update({str(p.relative_to(V.ROOT)): sha(p) for p in [V.ROOT / "configs/phase5c.yaml", BEFORE / "timing.py", BEFORE / "start.py", *(HERE / f"{n}.py" for n in PROGRAMS)]})
    file.write_text(json.dumps([*(json.loads(file.read_text()) if file.exists() else []), dict(parts=a.parts, **info)], indent=1) + "\n")
    try:
        for part in [p for p in B5.PARTS if p in a.parts]:
            tables = collections.defaultdict(list)
            if part in ("cold", "first_ever"):
                B5.HERE = BEFORE  # start.py is the one of Phase V-B
                n = 1 if a.few else T["cold"]["processes" if part == "cold" else "first_ever"]
                for i in range(n) if part == "first_ever" else range(-1, n):  # the first round of "cold" only fills the caches
                    say(part, i)
                    for v in rng.permutation(T["cold"]["backends"]):
                        x = B5.cold(str(v), i, part, clean=part == "first_ever")
                        if i >= 0:
                            tables["cold"].append(x)
                B5.HERE = HERE
            else:
                for job in B5.plan(part, a.few):
                    say(part, job["round"], job["backend"], job["residual"])
                    for name, x in measured(job).items():
                        tables[name].append(x)
            for name, x in tables.items():
                d, path = pd.concat(x, ignore_index=True), out / f"{name}.csv{'.gz' * (name in ('steps', 'stages', 'hard_steps'))}"
                if path.exists():
                    old = pd.read_csv(path)
                    d = pd.concat([old[old.part != part], d], ignore_index=True)
                d.to_csv(path, index=False, float_format="%.6g")
    finally:
        awake.terminate()
    say("done")


def cmd_notes(a):
    T = V.C["timing"]
    tasks = [("laps", b, r, t) for b in V.BACKENDS for r in T["laps"]["residual"] for t in base.C["tracks"]] + [("hard", b, rows) for rows in B5.hard_tasks(a.few) for b in V.BACKENDS]
    d = labels.corrected(pd.concat(points.same5a.spread(B5.notes_task, tasks, a.workers, "notes")), labels.who_drove(points.same5a.recorded_rows())).sort_values(["residual", "run", "backend", "step"])
    d.groupby(["backend", "residual", "run"], as_index=False).digest.first().to_csv(pathlib.Path(a.out) / "notes_runs.csv", index=False)
    d.drop(columns="digest").to_csv(pathlib.Path(a.out) / "notes.csv.xz", index=False)
    print(f"notes: {len(d)} steps")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--parts", nargs="+", choices=B5.PARTS, default=list(B5.PARTS))
    p.add_argument("--out", default=str(V.ROOT / "runs/phase5c"))
    p.add_argument("--try", dest="few", action="store_true", help="one short process of each kind, without waiting for a quiet computer")
    p = sub.add_parser("notes")
    p.add_argument("--out", default=str(V.ROOT / "runs/phase5c"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--try", dest="few", action="store_true")
    p = sub.add_parser("job")
    p.add_argument("job")
    a = ap.parse_args()
    dict(run=cmd_run, notes=cmd_notes, job=B5.cmd_job)[a.cmd](a)


if __name__ == "__main__":
    main()
