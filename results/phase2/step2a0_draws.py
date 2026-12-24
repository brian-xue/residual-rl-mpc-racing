"""Is a plan stopped by the road or by the starts that were drawn for it? An extra check for step 2A-0 (docs/phase2_step2a0.md).

    PYTHONPATH=. uv run python results/phase2/step2a0_draws.py [-w 8] v14_a4_b4@0.8 v14_a4_b4@1 ...    # drive, then the table
    PYTHONPATH=. uv run python results/phase2/step2a0_draws.py                                          # only the table

In the benchmark every friction level has its own 100 raw disturbed starts, so a few unlucky starts can make one level look worse than
another. Here a cell gets all 400 raw starts of the development tracks at its own friction. Phase I is driven the same way. This decides
nothing: the rules use the benchmark's starts.
"""

import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [str(pathlib.Path(__file__).parent)]
from step2a0_added import load, register  # noqa: E402

from pilot import bench, oracle, telemetry  # noqa: E402

HERE = pathlib.Path(__file__).parent
OUT, REF = HERE / "step2a0_draws", bench.reference_plan()
KEY = ["track", "scenario", "controller"]


def drive(cells, workers):
    """Adds the cells that are not there yet, and Phase I at the same friction."""
    f = OUT / "p2.csv.gz"
    old = pd.read_csv(f, keep_default_na=False, na_values=["", "nan"]).fillna({"failure": ""}) if f.exists() else pd.DataFrame(columns=["plan", "mu_scale"])
    have = set(zip(old.plan, old.mu_scale))
    want = [c for c in dict.fromkeys([*((REF, mu) for _, mu in cells), *cells]) if c not in have]
    jobs = [dict(kind="p2", plan=oracle.tag(p, mu), controller=c, track=t, direction="forward", mu_scale=mu, scenario=k) for t in bench.spec()["tracks"]["dev"] for p, mu in want for c in bench.spec()["controllers"] for k in range(100)]
    if not jobs:
        return
    d = bench.drive(jobs, workers, setup=register)["p2"]
    d = d.assign(plan=d.plan.str.split("@").str[0])
    OUT.mkdir(exist_ok=True)
    pd.concat([old, d] if len(old) else [d], ignore_index=True).to_csv(f, index=False, compression=dict(method="gzip", mtime=0))
    runs = json.loads((OUT / "run.json").read_text()) if (OUT / "run.json").exists() else []
    (OUT / "run.json").write_text(json.dumps([*runs, dict(git=telemetry._git(), cells=want)], indent=1) + "\n")


def table() -> pd.DataFrame:
    d = pd.read_csv(OUT / "p2.csv.gz", low_memory=False).fillna({"failure": ""})
    d = d.assign(safe=d.safe.astype(bool), family=np.where(d.controller == "slip-mpc", "SlipMPC", "residual"))
    draws = bench.load_scenarios()["p2_draws"].set_index(["track", "draw"]).loc[pd.MultiIndex.from_frame(d[["track", "scenario"]])]
    d["own"] = draws.mu_scale.to_numpy() == d.mu_scale  # drawn for this friction
    d["at_wall"] = (draws.failed_screen.fillna("").astype(str) != "").to_numpy()  # failed the fixed-action screen, at its own friction
    a = load()["p2"]  # where a start was drawn for this friction, this is the benchmark run again
    a = a[a.plan.isin(d.plan.unique()) & (a.scenario < 100)].set_index(["plan", "mu_scale", *KEY]).safe.astype(bool)
    b = d[d.own].set_index(["plan", "mu_scale", *KEY]).safe
    same = a.reindex(b.index)
    assert same.notna().all() and (same.astype(bool) == b).all(), "a benchmark run did not repeat"
    rng, rows = np.random.default_rng(0), []
    for (mu, p), q in d.groupby(["mu_scale", "plan"]):
        ref = d[(d.mu_scale == mu) & (d.plan == REF)].set_index(KEY).safe
        for fam, g in q.groupby("family"):
            more = (~g.set_index(KEY).safe).astype(int) - (~ref.loc[pd.MultiIndex.from_frame(g[KEY])]).astype(int).to_numpy()
            by_start = more.groupby(["track", "scenario"]).mean().to_numpy()  # the three seeds share their starts
            boot = by_start[rng.integers(0, len(by_start), (10000, len(by_start)))].mean(axis=1)
            seeds = lambda z: "/".join(str(int((~x.safe).sum())) for _, x in z.groupby("controller"))  # noqa: E731
            rows.append(dict(mu_scale=mu, plan=p, family=fam, starts=len(by_start), failed=seeds(g), failed_screen_starts=int(g.at_wall.sum()) // g.controller.nunique(), failed_there=seeds(g[g.at_wall]), failed_elsewhere=seeds(g[~g.at_wall]),
                             failed_percent=100 * float((~g.safe).mean()), points=100 * by_start.mean(), lo=100 * np.quantile(boot, 0.025), hi=100 * np.quantile(boot, 0.975),
                             own_points=100 * float(more[g.set_index(KEY).own].mean()), other_points=100 * float(more[~g.set_index(KEY).own].mean())))
    return pd.DataFrame(rows).sort_values(["mu_scale", "family", "points"])


if __name__ == "__main__":
    a = sys.argv[1:]
    w = int(a[a.index("-w") + 1]) if "-w" in a else 8
    cells = [(p, float(mu)) for p, _, mu in (c.partition("@") for c in a if "@" in c)]
    if cells:
        drive(cells, w)
    t = table()
    t.to_csv(HERE / "step2a0_tables/all_draws.csv", index=False, float_format="%.4g")
    print(t.round(2).to_string(index=False))
