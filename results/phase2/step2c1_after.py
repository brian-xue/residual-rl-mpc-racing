"""ADDED AFTER THE RESULTS, exploratory (docs/phase2_step2c1.md). Nothing here changes the verdict, and no setting of the controller is changed.

    PYTHONPATH=. uv run python results/phase2/step2c1_after.py

1. The runs that count as failed because the MPC had no solution at one instant: what did the car do afterwards? (the same runs once more)
2. The lost neighbours against the tiny random steering changes (R0) of step 2C-0, and how much closer to failing the neighbours are than other safe pushes.
3. Every failed push that some steering command has ever saved: the room there is, measured more generously than in the rule.
4. A projection from the drawn cases to every yaw push with the residual at 10 and 12 m/s, and the same projection for the fixed rule, for which every push
   was driven in step 2C-0.
"""

import json

import numpy as np
import pandas as pd
import step2c1_analysis as a
import step2c1_run as run
from scipy.stats import beta
from step2c1_run import C, old, rc, replan

HERE, OUT, MAIN = a.HERE, a.OUT, run.MAIN


def no_solution(d: pd.DataFrame) -> pd.DataFrame:
    tasks, rows = {x["case"]: x for x in old.drawn()}, []
    old._setup(C["line"], None)
    for z in d[(d.arm == MAIN) & (d.failure == "solver")].itertuples():
        r, = old.prepared(tasks[z.case])
        o = replan.drive(r, run.armed(z.believed))
        g = o.run.log
        g = g[g.t >= r.k0 * rc.TS - 1e-9]
        if o.row["failure"] != "solver" or o.row["max_ey"] != z.max_ey and abs(o.row["max_ey"] - z.max_ey) > 1e-5:
            raise ValueError(f"{z.case}, {z.error}: not the saved run")
        tw, bad, used = r.twin.log, g[~g.solver_ok], np.array([u[0] for u in o.used])
        ok = (g.e_y - np.interp(g.progress, tw.progress, tw.e_y)).abs().le(0.05) & (g.v - np.interp(g.progress, tw.progress, tw.v)).abs().le(0.2)
        held = np.convolve(ok.astype(int), np.ones(21, int), "valid") == 21 if len(ok) >= 21 else np.zeros(1, bool)  # one second, as in pilot.disturb.measure
        rows.append(dict(case=z.case, role=z.role, error=z.error, steps_without=len(bad), at=float(bad.t.iloc[0] - r.k0 * rc.TS), it_steers_then=bool(np.isclose(used, bad.t.iloc[0]).any()),
                         ends_early=o.run.metrics["outcome"] is not None, max_ey=float(g.e_y.abs().max()), back_to_normal=bool(held.any())))
    return pd.DataFrame(rows)


def random_changes(d: pd.DataFrame) -> dict:
    p = pd.read_csv(HERE / "step2c0/actions.csv.gz", keep_default_na=False)
    p = p[(p.role == "safe") & (p.family == "R0")].assign(lost=lambda x: x.failure != "")
    per_try, per_case = p.groupby("action").lost.sum(), p.groupby("case").lost.sum()
    m = d[(d.arm == MAIN) & (d.role == "safe") & (d.failure != "")]
    ids = sorted(m.case.unique())
    return dict(tries=len(per_try), mean_lost=float(per_try.mean()), fewest=int(per_try.min()), most=int(per_try.max()), tries_with_at_most_6=int((per_try <= 6).sum()), lost_by_the_controller=len(ids),
                never_lost_by_random_changes=int((per_case[ids] == 0).sum()), lost_with_one_error_only=int((m.groupby("case").size() == 1).sum()))


def lost_among(d: pd.DataFrame) -> dict:
    """The lost neighbours without the runs in which only the MPC had no solution. And the fixed rule, which has driven every push: what it loses of the neighbours and of all safe pushes."""
    m = d[(d.arm == MAIN) & (d.role == "safe") & (d.failure != "")]
    x, e = a.arms(d), pd.read_csv(HERE / "step2c0/rule_all.csv.gz", keep_default_na=False)
    e = e[(e.kind == "yaw") & (e.braking.astype(str) == "False") & (e.before == "")]
    n, k = C["rules"]["safe"], {e: int((m.error == e).sum()) for e in ("-0.05", "+0.05")}
    exact = {e: [float(100 * beta.ppf(0.025, x, n - x + 1)), float(100 * beta.ppf(0.975, x + 1, n - x))] for e, x in k.items()}  # Clopper and Pearson
    return dict(lost_percent_interval=exact, lost_without_no_solution={e: int((m[m.error == e].failure != "solver").sum()) for e in k}, rule_lost_of_neighbours_percent=float(100 * (1 - x[(x.arm == "fixed rule") & (x.role == "safe")].good.mean())),
                rule_lost_of_all_safe_percent=float(100 * (e.failure != "").mean()), all_safe=len(e))


def ever_saved(d: pd.DataFrame) -> dict:
    """Failed pushes that at least one steering command has saved: pulses, tiny random changes and the search of step 2C-0, and this controller with any error."""
    x, p = a.arms(d), pd.read_csv(HERE / "step2c0/actions.csv.gz", keep_default_na=False)
    f = x[x.role == "failed"].pivot(index="case", columns="arm", values="good").astype(bool)
    p = p[(p.role == "failed") & p.family.isin(["R0", "R1"])]
    old_ones = f["search"] | (p.saved.astype(str) == "True").groupby(p.case).any().reindex(f.index)
    mine, q = f[a.MAIN_ARMS], d[(d.arm == MAIN) & (d.role == "failed") & (d.saved == 1)]
    return dict(step2c0=int(old_ones.sum()), step2c0_or_this=int((old_ones | mine.any(axis=1)).sum()), this_with_some_error=int(mine.any(axis=1).sum()), this_with_all_errors=int(mine.all(axis=1).sum()),
                time_lost_median_s=float(q.time_lost.median()), time_lost_p90_s=float(q.time_lost.quantile(0.9)))


def projection(d: pd.DataFrame, draws=4000) -> pd.DataFrame:
    """Failed now = failed before x (1 - saved) + safe before x lost. ``saved``: drawn failed pushes of the residual at this speed, weighted by friction. ``lost``: its drawn
    neighbours at this speed. The neighbours belong to failed pushes, so they are closer to failing than other safe pushes."""
    n = pd.read_csv(a.FROZEN / "strata.csv").set_index(["family", "speed", "mu_scale"])
    x, rng, rows = a.arms(d), np.random.default_rng(2), []
    every = pd.read_csv(HERE / "step2c0/rule_all.csv.gz", keep_default_na=False)
    every = every[(every.kind == "yaw") & (every.braking.astype(str) == "False") & (every.controller != "slip-mpc")]
    for arm in (*a.MAIN_ARMS, "fixed rule"):
        for v in C["every"]["speeds"]:
            g = x[(x.arm == arm) & (x.family == "residual") & (x.stratum_speed == v)]
            h = [(n.failed["residual", v, m], q.good.to_numpy(float)) for m, q in g[g.role == "failed"].groupby("stratum_mu")]
            z = n.loc[("residual", v)]
            w, p, safe = sum(k for k, _ in h), z.failed.sum() / z.pushes.sum(), g[g.role == "safe"].good.to_numpy(float)
            one = lambda s, lost: 100 * (p * (1 - s) + (1 - p) * lost)  # noqa: B023, E731
            boot = one(sum(k * q[rng.integers(0, len(q), (draws, len(q)))].mean(axis=1) for k, q in h) / w, 1 - safe[rng.integers(0, len(safe), (draws, len(safe)))].mean(axis=1))
            e = every[every.speed == v]
            rows.append(dict(arm=arm, speed=v, before=100 * p, saved=100 * sum(k * q.mean() for k, q in h) / w, lost=100 * (1 - safe.mean()), projected=one(sum(k * q.mean() for k, q in h) / w, 1 - safe.mean()),
                             lo=np.quantile(boot, 0.025), hi=np.quantile(boot, 0.975), driven=100 * (e.failure != "").mean() if arm == "fixed rule" else np.nan))
    return pd.DataFrame(rows)


def main():
    d = a.read("cases")
    today = a.today()
    t = dict(after_no_solution=no_solution(d), after_projection=projection(d))
    for k, x in t.items():
        x.to_csv(OUT / f"{k}.csv", index=False, float_format="%.5g")
        print(f"== {k}", x.round(2).to_string(index=False), sep="\n")
    m = random_changes(d) | lost_among(d) | ever_saved(d) | dict(phase1_today_percent=100 * (today[today.kind == "yaw"].failure != "").mean())
    (OUT / "after.json").write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
