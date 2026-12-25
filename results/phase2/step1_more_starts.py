"""Undisturbed laps at friction 0.6 from 16 more start positions per development track. A diagnostic: no selection rule uses it.

    PYTHONPATH=. uv run python results/phase2/step1_more_starts.py

Added after the recovery laps, where one undisturbed lap at 10 m/s failed that had not begun at one of the three standard starts. Another
start shifts the 20 Hz control steps along the track, so the car arrives at every corner in a slightly different state.
"""

import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from pilot import bench, score, telemetry
from pilot.checkpoints import find
from pilot.control import make_controller
from pilot.runner import run

STARTS, MU, PLANS = 16, 0.6, ("v8.4_a4_b4", "v10_a4_b4", "v14_a4_b4")
OUT = pathlib.Path(__file__).parent / "step1_dev_starts"


def laps(plan, controller, track) -> list[dict]:
    base, gates = bench.bench_track(track), bench.scenarios_of(track)["gates"]
    name, _, seed = controller.partition(":")
    tk, c, rows = bench.with_plan(base, bench.plans()[plan]), make_controller(name, base.cfg, find(int(seed)) if seed else None), []
    for k in range(STARTS):
        s = (k + 0.5) / STARTS * tk.ref.length
        job = dict(kind="laps", plan=plan, controller=controller, track=track, direction="forward", mu_scale=MU, scenario=k, start_s=s)
        rows.append(bench._row(job, run(tk, c, bench.spec()["a_lat"], MU, s), tk, gates))
    return rows


def summary(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in PLANS:
        for c in d.controller.unique():
            m = score.paired(score.pick(d, PLANS[0], c), score.pick(d, p, c))
            bad = m[~m.safe]
            rows.append(dict(plan=p, controller=c, laps=len(m), unsafe=len(bad), new=int((m.safe_ref & ~m.safe).sum()), newly_safe=int((~m.safe_ref & m.safe).sum()),
                             where=", ".join(f"{t} {s} ({n})" for (t, s), n in bad.groupby(["track", "fail_sector"]).size().items())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if OUT.exists():
        sys.exit(f"error: {OUT} exists; its runs are kept")
    git, changed, t0 = telemetry._git(), bench.changed_code(), time.time()
    jobs = [(p, c, t) for t in bench.spec()["tracks"]["dev"] for p in PLANS for c in bench.available(bench.spec()["controllers"])]
    with ProcessPoolExecutor(8) as ex:
        d = pd.DataFrame([r for f in [ex.submit(laps, *j) for j in jobs] for r in f.result()])
    OUT.mkdir()
    bench.save(dict(laps=d), OUT)
    (OUT / "run.json").write_text(json.dumps(dict(git=git, changed_since_freeze=changed, plans=PLANS, starts="16 per track, evenly spaced, from 1/32 of the lap", mu_scale=MU, script="results/phase2/step1_more_starts.py"), indent=1) + "\n")
    print(f"{len(d)} laps, {time.time() - t0:.0f} s\n{summary(d).to_string(index=False)}")
