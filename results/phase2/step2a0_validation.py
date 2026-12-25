"""The strategies of step 2A-0 on the six validation tracks (docs/phase2_step2a0.md). A second look, not a final test: step 1 has used them.

    PYTHONPATH=. uv run python results/phase2/step2a0_added.py val <plan@friction[:family] ...>  # drives them into step2a0_val/
    PYTHONPATH=. uv run python results/phase2/step2a0_validation.py

Judges every strategy named in step2a0_tables/best.csv whose cells have been driven, with the rules of step 1: against Phase I with the same
controller, laps no worse at any friction level, flying laps no worse in total, at most 1 point (6 of 600) more failed disturbed starts.
"""

import argparse
import pathlib

import numpy as np
import pandas as pd

from pilot import bench, oracle, score

HERE = pathlib.Path(__file__).parent
MUS, REF = bench.spec()["mu_scale"]["main"], bench.reference_plan()
SIMPLE = (REF, REF, "v10_a4_b4", "v10_a4_b4")  # not a best strategy, for comparison: two plans that differ in top speed only. Step 1 has driven it


def load(folder) -> dict:
    parts = [bench.load(HERE / "step1_val"), *([bench.load(folder)] if pathlib.Path(folder).exists() else [])]
    return {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True) for k in ("laps", "p2", "stints", "sectors", "profile", "inputs") if any(k in p for p in parts)}


def to_judge(best=HERE / "step2a0_tables/best.csv") -> pd.DataFrame:
    """The best strategies, and SIMPLE for both families with its gain on the development tracks."""
    gain = pd.read_csv(pathlib.Path(best).parent / "cells.csv").set_index(["family", "mu_scale", "plan"]).gain
    also = [dict(rules="comparison", set="10 m/s on good roads", family=f, gain=float(np.mean([gain[f, mu, p] for mu, p in zip(MUS, SIMPLE)])), **{f"plan_{mu:g}": p for mu, p in zip(MUS, SIMPLE)}) for f in ("SlipMPC", "residual")]
    return pd.concat([pd.read_csv(best).dropna(subset="plan_0.6"), pd.DataFrame(also)], ignore_index=True)


def judge(runs, plans: dict, family: str) -> pd.DataFrame | None:
    """One row per controller of the family: the strategy ``plans`` ({friction: plan}) over the four friction levels together."""
    cells, cs = [], [c for c in bench.spec()["controllers"] if (c == "slip-mpc") == (family == "SlipMPC")]
    for mu, p in plans.items():
        lv = oracle.at_level(runs, mu)
        if any(set(cs) - set(lv[k][lv[k].plan == p].controller) for k in ("laps", "p2", "stints")):
            return None
        cells.append(pd.DataFrame([dict(mu_scale=mu, family=family, **score.gates(lv, p, c, REF)) for c in cs]))
    d = pd.concat(cells)
    num = lambda c: pd.to_numeric(d[c], errors="coerce").fillna(0)  # noqa: E731
    d = d.assign(ds=num("screened") - num("screened_ref"), dr=num("raw") - num("raw_ref"), dt=num("failed_stints") - num("failed_stints_ref"), gain=pd.to_numeric(d.gain, errors="coerce"))
    per = d.pivot(index="controller", columns="mu_scale", values="gain").add_prefix("gain_")
    g = d.groupby("controller")
    t = g.agg(family=("family", "first"), laps_ok=("laps_ok", "all"), unsafe=("unsafe", "sum"), screened=("screened", "sum"), d_screened=("ds", "sum"), raw=("raw", "sum"), d_raw=("dr", "sum"), d_stints=("dt", "sum"), gain=("gain", lambda x: x.mean() if x.notna().all() else np.nan))
    p2 = runs["p2"]
    n = int(p2[(p2.plan == REF) & (p2.controller == "slip-mpc")].raw.sum())  # disturbed starts per set and controller, all friction levels
    limit = n * oracle.spec()["rules"]["overall_points"] / 100
    t = t.assign(passes=t.laps_ok & (t.d_stints <= 0) & (t.d_screened <= limit), raw_ok=t.d_raw <= limit, draws=n)
    return t.join(per).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "step2a0_val"))
    ap.add_argument("--best", default=str(HERE / "step2a0_tables/best.csv"))
    ap.add_argument("--out", default=str(HERE / "step2a0_tables/validation.csv"))
    a = ap.parse_args()
    runs, out, seen = load(a.runs), [], set()
    for _, x in to_judge(a.best).iterrows():
        plans = {mu: x[f"plan_{mu:g}"] for mu in MUS}
        if (x.family, *plans.values()) in seen:
            continue
        seen.add((x.family, *plans.values()))
        r = judge(runs, plans, x.family)
        name = " / ".join(plans.values())
        if r is None:
            print("not driven:", x.family, name)
            continue
        out.append(r.assign(rules=x.rules, strategy=name, dev_gain=x.gain))
    d = pd.concat(out, ignore_index=True)
    d.to_csv(a.out, index=False, float_format="%.4g")
    print(d.drop(columns=["family", "strategy"]).assign(strategy=d.strategy).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
