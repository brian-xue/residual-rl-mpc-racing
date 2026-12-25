"""Drive the laps of the friction study (docs/phase2_step2a1.md) and keep what a controller can see, plus the friction as the answer.

    PYTHONPATH=. uv run python results/phase2/step2a1_data.py dev      # 1440 laps, about 15 minutes
    PYTHONPATH=. uv run python results/phase2/step2a1_data.py val      # 240 laps, driven once the estimators are fixed

Writes runs/phase2_step2a1/<set>.npz (not in git: about 130 MB, and the same laps come out again). One row per control instant.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from pilot import bench
from pilot.checkpoints import find
from pilot.control import make_controller
from pilot.runner import run

OUT = pathlib.Path(__file__).resolve().parents[2] / "runs/phase2_step2a1"
MAIN = (0.6, 0.65, 0.8, 1.0)  # the friction levels of the benchmark
BETWEEN = (0.55, 0.625, 0.7, 0.75, 0.875, 0.95)  # never used to fit anything
PLANS = ("v8.4_a4_b4", "v10_a4_b4", "v14_a4_b4")
# What a controller has at a control instant: its Observation, the plan and the line, and the commands sent so far. No friction, no tire
# forces, no simulator settings. x and y are left out, so that nothing can recognise the track by its map position.
VISIBLE = ("t", "progress", "v", "yaw_rate", "slip", "delta", "e_y", "e_psi", "v_plan", "a_plan", "kappa", "delta_cmd", "accel_cmd", "delta_mpc")
SETS = {"dev": dict(tracks=bench.spec()["tracks"]["dev"], mus=(*MAIN, *BETWEEN), plans=PLANS, starts=(0, 1, 2)),
        "val": dict(tracks=bench.spec()["tracks"]["val"], mus=(*MAIN, *BETWEEN), plans=PLANS[:1], starts=(0,))}


def laps_of(job):
    track, controller, plan, start, mus = job
    tk = bench.planned_track(track, plan)
    name, _, seed = controller.partition(":")
    ctl = make_controller(name, tk.cfg, find(int(seed)) if seed else None)
    s0 = float(bench.scenarios_of(track)["starts"].s.iloc[start])
    v, a = bench.speeds(tk)
    grid = np.r_[tk.ref.s, tk.ref.length]
    out = []
    for mu in mus:
        r = run(tk, ctl, bench.requested(tk), mu, s0)
        d = r.log.assign(kappa=tk.ref.kappa_at(r.log.s.to_numpy()), a_plan=np.interp(r.log.s, grid, np.r_[a, a[0]]))
        out.append((dict(track=track, controller=controller, plan=plan, start=start, mu=mu, failure=bench.failure(r.metrics), length=tk.ref.length), d[list(VISIBLE)].to_numpy(float)))
    return out


def load(name):
    """(laps, rows, columns): one line per lap with first and last row, and the rows of all laps."""
    z = np.load(OUT / f"{name}.npz", allow_pickle=False)
    laps = pd.DataFrame({k: z[f"lap_{k}"] for k in ("track", "controller", "plan", "start", "mu", "failure", "length", "first", "last")})
    return laps, z["rows"], {c: i for i, c in enumerate(z["columns"])}


def main(which, workers=8):
    c, t0 = SETS[which], time.time()
    jobs = [(t, a, p, k, c["mus"]) for t in c["tracks"] for p in c["plans"] for a in c.get("controllers", bench.spec()["controllers"]) for k in c["starts"]]
    with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
        res = [x for r in ex.map(laps_of, jobs) for x in r]
    laps = pd.DataFrame([m for m, _ in res])
    n = np.array([len(d) for _, d in res])
    laps["last"] = n.cumsum()
    laps["first"] = laps["last"] - n
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{which}.npz", rows=np.concatenate([d for _, d in res]), columns=np.array(VISIBLE), **{f"lap_{k}": laps[k].to_numpy(str if laps[k].dtype == object or str(laps[k].dtype) in ("str", "string") else None) for k in laps})
    print(f"{len(laps)} laps, {n.sum()} rows, {time.time() - t0:.0f} s; unsafe: {(laps.failure != '').sum()}")
    print(laps.assign(unsafe=laps.failure != "").pivot_table(index=["plan", "controller"], columns="mu", values="unsafe", aggfunc="sum").to_string())


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
