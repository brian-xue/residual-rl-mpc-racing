"""How much memory does a friction estimate need? Descriptive part of step 2A-1 (docs/phase2_step2a1.md), added after the criteria were fixed.

    PYTHONPATH=. uv run python results/phase2/step2a1_memory.py

"lap, tires" adds up evidence since the start of the lap, which is only right if the friction is the same everywhere. Here the same estimator
forgets everything older than a given time. Development tracks, Phase I plan, first start, all four controllers.
"""

import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path[:0] = [str(pathlib.Path(__file__).parent)]
from step2a1_data import MAIN, PLANS, load  # noqa: E402
from step2a1_estimators import CASES, GRID, SKIP, TS, evidence, measured, posterior, set_up, unknown_tires  # noqa: E402

SECONDS = (1, 2, 5, 10, 20, 40, np.inf)


def one(job):
    set_up()
    laps, rows, col = load("dev")
    out = []
    for i in job:
        x = laps.iloc[i]
        for case in ("exact", "noise low"):
            noise, _, trust = CASES[case]
            d = measured(rows[x["first"]:x["last"]], col, noise, np.random.default_rng(1000 + i))[SKIP - 1:]
            sums = [np.cumsum(z[1:], axis=0) for z in evidence(d, col, noise, 1.0, trust)]
            for sec in SECONDS:
                n = len(sums[0]) if np.isinf(sec) else min(int(round(sec / TS)), len(sums[0]))
                old = [np.concatenate([np.zeros((n, *z.shape[1:])), z[: len(z) - n]]) for z in sums]
                used = np.clip(posterior(unknown_tires(*(z - o for z, o in zip(sums, old))))[1], 0.6, 1.0)
                out.append(dict(case=case, memory_s=sec, mu=x["mu"], steps=len(used), dangerous=int((used - x["mu"] > 0.05 + 1e-9).sum()), useful=int((used >= 0.75).sum())))
    return out


if __name__ == "__main__":
    laps = load("dev")[0]
    idx = np.flatnonzero(((laps.plan == PLANS[0]) & (laps.start == 0) & laps.mu.isin(MAIN)).to_numpy())
    with ProcessPoolExecutor(2) as ex:
        d = pd.DataFrame([r for x in ex.map(one, np.array_split(idx, 8)) for r in x])
    g = d.groupby(["case", "memory_s", "mu"])[["steps", "dangerous", "useful"]].sum()
    t = pd.DataFrame(dict(steps=g.steps, dangerous=100 * g.dangerous / g.steps, useful=100 * g.useful / g.steps))
    t.to_csv(pathlib.Path(__file__).parent / "step2a1_tables/memory.csv", float_format="%.4g")
    print(t.useful.unstack("mu").round(1).to_string(), "\n\n", t.dangerous.unstack("mu").round(2).to_string(), f"\n{len(idx)} laps, {len(GRID)} friction levels")
