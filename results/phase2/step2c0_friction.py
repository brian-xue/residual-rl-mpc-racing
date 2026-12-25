"""How exactly must the friction be known? An addition to docs/phase2_step2c0.md, made after its results were known: exploratory, it decides nothing.

    PYTHONPATH=. uv run python results/phase2/step2c0_friction.py            # writes results/phase2/step2c0/friction.csv.gz

The drawn failed pushes that the all-knowing search saves at its first try from interval 2 with steering alone. For each of them the same search
again, but for a friction ratio that is wrong by a little; its plan over 0.5 s is driven once on the true road. As in the part ``search``
("what a car can know"), a real controller would correct itself on the way.
"""

import argparse
import sys
import time

import pandas as pd
import step2c0_run as run

from pilot import recover as rc

WRONG_BY = (-0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05)


def _one(task):
    r, = run.prepared(task)
    z, out = run.C["search"], []
    for d in WRONG_BY:
        m = round(r.case["mu_scale"] + d, 3)
        s = rc.search(r, first=2, channels="steer", whole=False, lengths=z["lengths"][:1], budget={k: z[k] for k in ("samples", "elite", "rounds", "starts")}, assume=m)
        o = rc.go(r, dict(kind="sequence", first=2, n=len(s["steer"]), steer=s["steer"], accel=s["accel"]))
        out.append(dict(case=task["case"], mu_scale=r.case["mu_scale"], wrong_by=d, saved=s["first_try"], failure=o.row["failure"], steer=" ".join(f"{x:g}" for x in s["steer"])))
        if s["first_try"] != rc.saved(o.row):
            raise RuntimeError("the plan does not end the same way twice")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cases", type=int, default=None, help="only the first few, to try it")
    a = ap.parse_args()
    if run.changed_code():
        sys.exit("error: the code or the cases have changed since the cases were drawn")
    q = pd.read_csv(run.OUT / "search.csv.gz")
    q = q[(q["first"] == 2) & (q.channels == "steer") & ~q.instant & q["assume"].isna() & q.first_try].case.tolist()[:a.cases]
    t0, tasks = time.time(), [x for x in run.drawn(("failed",)) if x["case"] in q]
    d = run.flat(run.spread(_one, tasks, run.C["line"], a.workers, "friction"))
    if a.cases is None:
        run.save(d, "friction")
    print((100 * d.groupby(["mu_scale", "wrong_by"]).saved.mean()).unstack().round(0).to_string(), f"{len(tasks)} cases, {time.time() - t0:.0f} s", sep="\n")
