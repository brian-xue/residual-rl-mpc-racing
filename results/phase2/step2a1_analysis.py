"""Tables and figures of docs/phase2_step2a1.md from the saved laps and estimates. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step2a1_analysis.py            # needs step2a1_tables/laps_*.csv.gz
    PYTHONPATH=. uv run python results/phase2/step2a1_analysis.py --project  # also what is left of the step 2A-0 gain; needs runs/phase2_step2a1

The projection is arithmetic on recorded laps and measured sector times. No car has driven with an estimated friction.
"""

import argparse
import itertools
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
import step2a0_added  # noqa: E402
from step2a1_data import BETWEEN, MAIN, OUT, PLANS, load  # noqa: E402
from step2a1_estimators import CASES, SKIP, TS  # noqa: E402

from pilot import bench, oracle  # noqa: E402

TAB, FIG = HERE / "step2a1_tables", HERE.parents[1] / "docs/assets/phase2"
NAMES = ["constant", "innovation", "network", "classifier", "window", "lap", "lap, tires"]
ORANGE, BLUE, INK, MUTED, GRID = "#eb6834", "#2a78d6", "#222222", "#6b6b6b", "#e4e4e1"
CRIT = dict(dangerous=1.0, long_s=0.25, long_laps=1.0, useful=50.0, seconds=10.0, reach=90.0)  # docs/phase2_step2a1.md, criteria


def scores(d: pd.DataFrame, by) -> pd.DataFrame:
    """All shares in percent. Denominators: ``steps`` (after the first second) for shares of steps, ``laps`` for shares of laps."""
    g = d.groupby(by, sort=False)
    s = g[["steps", "available", "abs_err", "sq_err", "err", "over", "under", "bad", "raised", "bad_braking", "braking", "high", "useful"]].sum()
    pc = lambda a, b: 100 * s[a] / s[b]  # noqa: E731
    return pd.DataFrame(dict(laps=g.size(), steps=s.steps, estimate_available=pc("available", "steps"), mae=s.abs_err / s.available, rmse=np.sqrt(s.sq_err / s.available), bias=s.err / s.available,
                             over=pc("over", "available"), under=pc("under", "available"), dangerous=pc("bad", "steps"), dangerous_braking=pc("bad_braking", "braking"),
                             laps_with_dangerous=100 * g.bad.apply(lambda x: (x > 0).mean()), laps_with_long=100 * g.longest_bad_s.apply(lambda x: (x > CRIT["long_s"] + 1e-9).mean()), longest_s=g.longest_bad_s.max(),
                             raised=pc("raised", "steps"), useful=pc("useful", "steps"), high=pc("high", "steps"), laps_reaching=100 * g.first_useful_s.apply(lambda x: x.notna().mean()),
                             # a lap that never gets there counts as infinitely late
                             reach_s_median=g.first_useful_s.apply(lambda x: x.fillna(np.inf).median()), reach_s_90=g.first_useful_s.apply(lambda x: x.fillna(np.inf).quantile(0.9, interpolation="higher")),
                             reach_m_median=g.first_useful_m.apply(lambda x: x.fillna(np.inf).median())))


def criteria(t: pd.DataFrame) -> pd.DataFrame:
    """Criteria 1 to 4 for every estimator and case, on the Phase I plan."""
    rows = []
    for (case, name), g in t.reset_index().groupby(["case", "estimator"], sort=False):
        q = g.set_index("mu")
        lo, hi = q.loc[[0.6, 0.65]], q.loc[[0.8, 1.0]]
        ok = [bool((lo.dangerous < CRIT["dangerous"]).all()), bool((lo.laps_with_long <= CRIT["long_laps"]).all()), bool((hi.useful >= CRIT["useful"]).all()), bool((hi.reach_s_median <= CRIT["seconds"]).all() and (hi.laps_reaching >= CRIT["reach"]).all())]
        rows.append(dict(case=case, estimator=name, screening=ok[0], no_long_errors=ok[1], used=ok[2], early=ok[3], all=all(ok), dangerous_06=lo.dangerous[0.6], dangerous_065=lo.dangerous[0.65], long_laps_06=lo.laps_with_long[0.6],
                         long_laps_065=lo.laps_with_long[0.65], useful_08=hi.useful[0.8], useful_10=hi.useful[1.0], reach_s_08=hi.reach_s_median[0.8], reach_s_10=hi.reach_s_median[1.0], reaching_08=hi.laps_reaching[0.8], reaching_10=hi.laps_reaching[1.0]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ what is left of the oracle gain (3.6)
def sector_gains(runs, plans: dict, controllers) -> pd.DataFrame:
    """Measured time saved against Phase I per track and sector, for the plan of each friction level, and the time of Phase I (``ref ...``)."""
    out = {}
    for mu, p in plans.items():
        s = oracle.at_level(runs, mu)["sectors"]
        s = s[s.controller.isin(controllers)].groupby(["plan", "track", "sector"]).sector_time.mean()
        out[mu] = s[bench.reference_plan()] - s[p]
        out[f"ref {mu:g}"] = s[bench.reference_plan()]
    return pd.DataFrame(out)


def lap_values(which="dev"):
    """(lap line, progress, {case|estimator: (steps, 2)}) for every Phase I lap with estimates."""
    laps, rows, col = load(which)
    z = np.load(OUT / f"estimates_{which}.npz")
    series, k = {n: z[n] for n in z.files}, 0
    for i in np.flatnonzero((laps.plan == PLANS[0]).to_numpy()):
        x = laps.iloc[i]
        n = x["last"] - x["first"] - SKIP
        yield x, rows[x["first"] + SKIP:x["last"], col["progress"]], {c: v[k:k + n] for c, v in series.items()}
        k += n


def project(runs, plans: dict, two_plans: dict, controllers, which="dev") -> pd.DataFrame:
    """Lap time saved if every sector were driven on the plan for the friction known by then. Conservative: a sector uses the LOWEST value
    the estimator gave during the sector before it and the sector itself, and a sector that began in the skipped first second uses 0.6.

    ``plans``: {family: {friction: plan}}, never slower on a better road, for a planner that uses the lower bound as a number. A plan made for
    friction u is assumed to save as much on a grippier road as it did at u; between levels the gain is interpolated.
    ``two_plans``: one plan up to 0.65 and one from 0.8, for a planner that only asks whether the bound is at least 0.75 ("two levels").
    ``later``: a second lap, with the last value of the first one."""
    gains = {(fam, two): sector_gains(runs, (two_plans if two else plans)[fam], cs) for fam, cs in controllers.items() for two in (False, True)}
    fam_of, sc, levels = {c: f for f, cs in controllers.items() for c in cs}, bench.load_scenarios(), np.array(MAIN)
    rows = []
    for x, prog, est in lap_values(which):
        mu, fam = float(x["mu"]), fam_of[x["controller"]]
        if mu not in MAIN or x["failure"]:
            continue
        s0 = float(sc["starts"][sc["starts"].track == x["track"]].s.iloc[x["start"]])
        g = sc["gates"][sc["gates"].track == x["track"]]
        at = np.mod(g.s.to_numpy() - s0, x["length"])
        o = np.argsort(at)
        names, at = g.sector.to_numpy()[o], at[o]
        ends, before = np.r_[at[1:], x["length"]], np.r_[0.0, at[:-1]]
        for key, v in est.items():
            case, name = key.split("|")
            u = np.array([v[(prog >= a) & (prog < b), 1].min(initial=1.0) if a > prog[0] else 0.6 for a, b in zip(before, ends)])
            for two in (False, True) if name == "lap, tires" else (False,):
                G = gains[fam, two].loc[x["track"]].reindex(names)
                table, T = G[list(MAIN)].to_numpy(), float(G[f"ref {mu:g}"].sum())
                use = (lambda w: np.where(np.asarray(w) >= 0.75, max(mu, 0.8), min(mu, 0.65))) if two else np.asarray  # noqa: B023
                save = lambda w: 100 * sum(np.interp(a, levels, r) for a, r in zip(w, table)) / T  # noqa: B023, E731
                now, last = use(u), use(np.full(len(names), v[-1, 1]))
                rows.append(dict(case=case, estimator=name + ", two levels" * two, family=fam, controller=x["controller"], track=x["track"], start=x["start"], mu=mu, oracle_percent=save(np.full(len(names), mu)),
                                 first_percent=save(now), later_percent=save(last), too_fast=bool((now > mu + 0.05).any() or last[0] > mu + 0.05)))
    d = pd.DataFrame(rows)
    d.loc[~d.estimator.str.startswith("lap"), "later_percent"] = np.nan  # an estimate from the last second does not carry over
    return d.groupby(["case", "estimator", "family", "mu"], sort=False).agg(laps=("mu", "size"), oracle_percent=("oracle_percent", "mean"), first_percent=("first_percent", "mean"), later_percent=("later_percent", "mean"), laps_too_fast=("too_fast", "sum")).reset_index()


# ------------------------------------------------------------------------------------------------ figures
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_first_metres(path, track="Spielberg", controller="slip-rl:2", start=0, name="lap, tires", reach=200):
    """What the planner would be told, against distance, for the four friction levels of the benchmark."""
    cases = ("exact", "tires 5% softer", "tires 5% stiffer")
    tint = dict(zip(MAIN, ("#0b2f57", "#2a78d6", "#6fa8e6", "#a9cbf0")))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), sharey=True)
    for x, prog, est in lap_values():
        if (x["track"], x["controller"], x["start"]) != (track, controller, start) or x["mu"] not in MAIN:
            continue
        for ax, c in zip(axes, cases):
            k = prog <= reach
            ax.axhline(x["mu"], color=tint[x["mu"]], lw=0.9, ls=":")
            ax.plot(prog[k], est[f"{c}|{name}"][k, 1], color=tint[x["mu"]], lw=2, label=f"{x['mu']:g}")
    for ax, c in zip(axes, cases):
        ax.set_title(dict(zip(cases, ("Tires as assumed", "Tires 5% softer, small noise", "Tires 5% stiffer, small noise")))[c], loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("distance from the start, m", fontsize=9, color=INK)
        ax.set_ylim(0.55, 1.05)
        style(ax)
    axes[0].set_ylabel("friction the planner may assume", color=INK)
    axes[0].legend(title="true friction", frameon=False, fontsize=9, title_fontsize=9, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    d = pd.read_csv(TAB / "laps_dev.csv.gz")
    p1 = d[d.plan == PLANS[0]]
    main_ = p1[p1.mu.isin(MAIN)]
    out = dict(scores=scores(p1, ["case", "estimator", "mu"]))
    out["criteria"] = criteria(out["scores"][out["scores"].index.get_level_values("mu").isin(MAIN)])
    exact = d[(d.case == "exact") & d.mu.isin(MAIN)]
    out["by_plan"] = scores(exact, ["estimator", "plan", "mu"])
    out["by_track"] = scores(exact[exact.plan == PLANS[0]], ["estimator", "track", "mu"])
    out["by_controller"] = scores(exact[exact.plan == PLANS[0]], ["estimator", "controller", "mu"])
    if (TAB / "laps_val.csv.gz").exists():
        v = pd.read_csv(TAB / "laps_val.csv.gz")
        out["scores_val"] = scores(v, ["case", "estimator", "mu"])
        out["criteria_val"] = criteria(out["scores_val"][out["scores_val"].index.get_level_values("mu").isin(MAIN)])
    if a.project:
        from step2a0_analysis import SETS, cells, strategies
        from step2a0_validation import SIMPLE

        runs = step2a0_added.load()
        c, fams = cells(runs), {"SlipMPC": ["slip-mpc"], "residual": [x for x in bench.spec()["controllers"] if x != "slip-mpc"]}
        parts = []
        for raw in (True, False):
            best = lambda name: {f: {mu: strategies(c, f, budget=4, raw=raw, **SETS[name])[f"plan_{mu:g}"] for mu in MAIN} for f in fams}  # noqa: B023, E731
            parts.append(project(runs, best("never lower on a better road"), best("two plans: up to 0.65, from 0.8"), fams).assign(rules="all" if raw else "without P2-raw"))
        # Not a best strategy: 10 m/s if the bound is at least 0.75, else Phase I. The one that also holds on the validation tracks, for both families
        simple = {f: dict(zip(MAIN, SIMPLE)) for f in fams}
        p = project(runs, simple, simple, fams).assign(rules="10 m/s on good roads")
        out["projection"] = pd.concat([*parts, p[p.estimator == "lap, tires, two levels"]])
    for k, t in out.items():
        t.to_csv(TAB / f"{k}.csv", index="mu" in t.index.names, float_format="%.4g")
    if not a.no_figures:
        FIG.mkdir(parents=True, exist_ok=True)
        fig_first_metres(FIG / "step2a1_first_metres.png")
    print("wrote", ", ".join(out), f"({len(main_)} scored laps on the Phase I plan)")


if __name__ == "__main__":
    main()
