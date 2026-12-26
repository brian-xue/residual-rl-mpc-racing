"""Looked at after the results of Phase IV-A were known, so exploratory: no rule uses it (docs/phase4a.md, "Looked at afterwards").

    PYTHONPATH=. uv run python results/phase4a/after.py            # writes results/phase4a/tables/after_*.csv, about 20 s

Two questions that the frozen tables left open: are the differences between harmful and helpful pushes only those between the kinds of push, and why does the
nudge to the left save more cars than the one to the right?
"""

import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
import analysis as an  # noqa: E402

from pilot import counterfactual as cf  # noqa: E402

TURNS = {1: "left", -1: "right"}  # a moment or a side force above zero is to the left (pilot/disturb.py)


def sides(p: pd.DataFrame) -> pd.DataFrame:
    """All saved pushes with their partner, by the direction of the push."""
    d = p[p.kind == "pushes"]
    t = d.groupby(["set", "seed", "push", "side"]).category.value_counts().unstack(fill_value=0)[an.CATS].reset_index()
    return t.assign(side=t.side.map(TURNS), runs=t[an.CATS].sum(axis=1))


def nudges(w: pd.DataFrame) -> pd.DataFrame:
    """Failed pushes that a change 0.1 s after the push saves, by the direction of the push. Counts of driven cases."""
    d = w[(w.instant == "after") & (w.kind == "pushes") & (w.weight > 0) & ~w.original.astype(bool)]
    names = ["off", "half", "nudge_left", "nudge_right"]
    g = d.groupby(["set", "push", "side"])
    t = g[names].agg(lambda x: int(x.eq(True).sum())).join(g.size().rename("failed")).reset_index()
    return t.assign(side=t.side.map(TURNS))


def answers(w: pd.DataFrame, series: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """The steering corrections in the 0.15 s before and after a yaw push (mean, > 0 to the left), in the runs as they were."""
    d = w[(w.instant == "onset") & (w.push == "yaw") & (w.weight > 0)]
    at = runs[runs.instant == "onset"].groupby("id")["at"].first()
    s = series[(series.variant == "original") & series.id.isin(d.id)]
    s = s.assign(j=s.k - s.id.map(at), mpc=s.delta_mpc - s.steer_line)
    x = d.set_index("id").join(s[s.j.between(2, 4)].groupby("id")[["delta_res", "mpc"]].mean()).join(s[s.j.between(-3, -1)].groupby("id").delta_res.mean().rename("before"))
    m = lambda g, c: float(np.average(g[c], weights=g.weight))  # noqa: E731
    return pd.DataFrame([dict(set=a, seed=b, side=TURNS[c], pushes=len(g), residual_before=m(g, "before"), residual=m(g, "delta_res"), mpc=m(g, "mpc")) for (a, b, c), g in x.dropna(subset=["delta_res"]).groupby(["set", "seed", "side"])])


def strata(k: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Harmful against helpful once more: within yaw pushes, within side pushes, and between pushes of the same kind at the same friction only."""
    d, rows = k[k.weight > 0].merge(f, on="id"), []
    d = d[d["class"].isin(["helpful", "harmful"])]
    for name in [c for c in f if c != "id"]:
        row = dict(feature=name)
        for where in ("dev", "val"):
            x = d[d.set == where]
            for push in ("yaw", "side"):
                y = x[x.push == push]
                v = an.auc_interval(y[name].to_numpy(float), y["class"].eq("harmful").to_numpy(), y.weight.to_numpy(), y.cluster.to_numpy())
                row |= {f"{where}_{push}": v[0], f"{where}_{push}_lo": v[1], f"{where}_{push}_hi": v[2]}
            a = b = 0.0
            for _, y in x.groupby(["push", "mu_scale"]):
                h = y["class"].eq("harmful").to_numpy()
                q, n = an.auc(y[name].to_numpy(float), h, y.weight.to_numpy()), y.weight[h].sum() * y.weight[~h].sum() / y.weight.sum()
                if q == q:
                    a, b = a + q * n, b + n
            row[f"{where}_same_kind_and_friction"] = a / b
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parts = ["dev", "val"]
    cases, runs, series = an.load(HERE, parts)
    w = an.wide(cases, runs)
    w["side"] = [cf.row_of(c)["side"] if k == "pushes" else np.nan for c, k in zip(w.case, w.kind)]
    p = pd.concat([cf.pairs(cf.saved(x)) for x in parts], ignore_index=True)
    for n, t in dict(sides=sides(p), nudges=nudges(w), answers=answers(w, series, runs), strata=strata(an.classes(w), an.features(cases, runs, series))).items():
        t.to_csv(HERE / "tables" / f"after_{n}.csv", index=False, float_format="%.6g")
        print(f"\n{n}\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
