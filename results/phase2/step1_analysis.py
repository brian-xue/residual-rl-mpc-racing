"""Tables and figures of docs/phase2_step1.md from the saved step 1 runs. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step1_analysis.py [--dev FOLDER ...] [--val FOLDER ...] [--out FOLDER]

Verdicts come from the frozen pilot.score. Everything else here only describes the runs and was written before they were looked at.
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pilot import bench, score

HERE = pathlib.Path(__file__).parent
REF = bench.reference_plan()
ORANGE, BLUE, INK, MUTED, GRID = "#eb6834", "#2a78d6", "#222222", "#6b6b6b", "#e4e4e1"  # controllers as in pilot.replay
NAMES = {"slip-mpc": "SlipMPC", "slip-rl:0": "residual s0", "slip-rl:1": "residual s1", "slip-rl:2": "residual s2"}
MARK = {"slip-mpc": "o", "slip-rl:0": "^", "slip-rl:1": "s", "slip-rl:2": "D"}
color = lambda c: ORANGE if c == "slip-mpc" else BLUE  # noqa: E731
main = lambda d: d[d.mu_scale.isin(bench.spec()["mu_scale"]["main"])]  # noqa: E731


def gather(folders) -> dict:
    """Tables of several result folders together (laps and P2, stints and recovery were driven in stages)."""
    parts = [bench.load(f) for f in folders]
    out = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True) for k in bench.TABLES if any(k in p for p in parts)}
    for k in ("laps", "p2", "recovery", "stints"):
        if k in out:
            assert not out[k].duplicated(["plan", "controller", *score.KEY]).any(), f"{k} was driven twice"
    return out


# ------------------------------------------------------------------------------------------------ 1. each limit alone
def contributions(runs) -> pd.DataFrame:
    """What top speed, acceleration and braking each add, on single laps, mean over controllers and worst controller, with P2 failures."""
    P, rows = bench.plans(), []
    val = {}
    for p in runs["laps"].plan.unique():
        g = [score.pace(score.pick(runs["laps"], REF, c), score.pick(runs["laps"], p, c)) for c in runs["laps"].controller.unique()]
        plan = main(runs["laps"][runs["laps"].plan == p]).groupby("track").plan_time.first()
        ref = main(runs["laps"][runs["laps"].plan == REF]).groupby("track").plan_time.first()
        d = score.p2_sets(main(runs["p2"][runs["p2"].plan == p]))
        val[p] = dict(planned=float((100 * (1 - plan / ref)).mean()), driven=np.mean([x["percent"] for x in g]), driven_min=min(x["percent"] for x in g),
                      screened=100 * float((~d["screened"].safe).mean()), raw=100 * float((~d["raw"].safe).mean()))
    name = {tuple(x.values()): p for p, x in P.items()}
    lo, hi = bench.spec()["plans"]["a_acc"]
    for v in bench.spec()["plans"]["v_cap"]:
        base = name[(v, lo, lo)]
        for label, key in (("top speed only", (v, lo, lo)), ("+ acceleration", (v, hi, lo)), ("+ braking", (v, lo, hi)), ("+ both", (v, hi, hi))):
            p = name[key]
            if p in val:
                rows.append(dict(v_cap=v, change=label, plan=p, **val[p], **{f"added_{k}": val[p][k] - val[base][k] if base in val else np.nan for k in ("planned", "driven", "screened", "raw")}))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ 2. same plan, both controllers
def matched(runs) -> pd.DataFrame:
    """Every residual seed against SlipMPC on the same plan: runs that only one of them finishes safely."""
    rows = []
    for p in runs["laps"].plan.unique():
        for c in runs["laps"].controller.unique():
            if c == "slip-mpc":
                continue
            r = dict(plan=p, controller=c)
            sets = {"laps": main(runs["laps"]), **{f"P2-{k}": main(d) for k, d in score.p2_sets(runs["p2"]).items()}, "stress": runs["laps"][runs["laps"].mu_scale < 0.6]}
            for k, d in sets.items():
                if len(d):
                    m = score.paired(score.pick(d, p, "slip-mpc"), score.pick(d, p, c))
                    r.update({f"{k} n": len(m), f"{k} SlipMPC": int((~m.safe_ref).sum()), f"{k} residual": int((~m.safe).sum()), f"{k} only residual safe": int((m.safe & ~m.safe_ref).sum()),
                              f"{k} only SlipMPC safe": int((~m.safe & m.safe_ref).sum())})
            both = main(runs["laps"])
            r["pace %"] = score.pace(score.pick(both, p, "slip-mpc"), score.pick(both, p, c))["percent"]
            rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ 3. changes against Phase I
def changes(runs) -> pd.DataFrame:
    """New failures and newly recovered starts against the same controller on the Phase I plan, per P2 set and friction."""
    rows = []
    for k, d in {"laps": runs["laps"], **{f"P2-{k}": x for k, x in score.p2_sets(runs["p2"]).items()}}.items():
        for p in d.plan.unique():
            for c in d.controller.unique():
                m = main(score.paired(score.pick(d, REF, c), score.pick(d, p, c)))
                for mu, g in [("all", m), *m.groupby("mu_scale")]:
                    rows.append({"set": k, "plan": p, "controller": c, "mu_scale": mu, "runs": len(g), "failed_ref": int((~g.safe_ref).sum()), "failed": int((~g.safe).sum()),
                                 "new_failures": int((g.safe_ref & ~g.safe).sum()), "newly_safe": int((~g.safe_ref & g.safe).sum())})
    return pd.DataFrame(rows)


def places(runs, plans) -> pd.DataFrame:
    """Where P2-screened and laps fail on some plans, compared with Phase I."""
    out = []
    for k, d in {"laps": main(runs["laps"]), "P2-screened": main(score.p2_sets(runs["p2"])["screened"])}.items():
        for p in plans:
            f = d[(d.plan == p) & ~d.safe]
            g = f.groupby(["track", "fail_sector", "mu_scale"]).agg(runs=("safe", "size"), starts=("scenario", "nunique"), controllers=("controller", "nunique"), kinds=("failure", lambda x: "/".join(sorted(set(x)))))
            out.append(g.reset_index().assign(set=k, plan=p))
    return pd.concat(out, ignore_index=True).sort_values(["set", "plan", "runs"], ascending=[True, True, False])


def recoveries(runs) -> pd.DataFrame:
    rows = []
    for k, d in score.p2_sets(runs["recovery"]).items():
        for (p, c), g in d.groupby(["plan", "controller"], sort=False):
            rows.append(dict(set=k, plan=p, controller=c, **score.recovery(g)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ 4. policy inputs
def outside(runs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of control steps with an input outside the training range: any input (per run kind), and per group of inputs on laps."""
    d = pd.concat([main(runs[k]).assign(kind=k) for k in ("laps", "p2") if k in runs])
    d = d[d.outside_share.notna()]
    a = d.groupby(["plan", "kind"], sort=False).outside_share.mean().unstack()
    i = runs["inputs"]
    i = main(i[i.kind == "laps"]).assign(group=lambda x: x.input.str.split("@").str[0], out=lambda x: x.below + x.above)
    g = i.groupby(["plan", "input", "group"], sort=False)[["out", "steps"]].sum()
    return a, (g.out / g.steps).groupby(["plan", "group"], sort=False).max().unstack()


# ------------------------------------------------------------------------------------------------ 5. where the time is
def limits_share(plans, tracks) -> pd.DataFrame:
    """What bounds the plan, as a share of planned lap time, and what 10% more of each limit would save. Planner only, nothing is driven."""
    rows = []
    for p in plans:
        for t in tracks:
            tk = bench.with_plan(bench.bench_track(t), bench.plans()[p])
            sp = tk.cfg["speed_plan"]
            v, a = bench.speeds(tk)
            dt = tk.ref.ds / v
            corner = np.abs(v - np.sqrt(sp["a_lat_cap"] / np.maximum(np.abs(tk.ref.kappa), 1e-9))) < 0.02 * v
            top = v >= sp["v_cap"] - 0.02
            kind = np.select([top, corner, a > 0], ["top speed", "corner cap", "acceleration"], "braking")
            r = dict(plan=p, track=t, plan_time=float(dt.sum()), **{k: 100 * float(dt[kind == k].sum() / dt.sum()) for k in ("top speed", "corner cap", "acceleration", "braking")})
            for k, name in (("v_cap", "top speed"), ("a_lat_cap", "corner cap"), ("a_acc", "acceleration"), ("a_dec", "braking")):
                r[f"10% more {name}"] = 100 * (1 - float((tk.ref.ds / bench.speeds(bench.with_plan(tk, {k: 1.1 * sp[k]}))[0]).sum()) / dt.sum())
            rows.append(r)
    return pd.DataFrame(rows)


def sectors(runs, plans, ref=REF) -> pd.DataFrame:
    """Per sector, mean over friction and controllers: driven and planned time, and the gain over ``ref``."""
    key = ["track", "sector"]
    t = main(runs["sectors"]).groupby(["plan", "controller", "track", "mu_scale", "sector"]).sector_time.mean().rename("time").reset_index()
    d = main(runs["profile"]).merge(t, on=["plan", "controller", "track", "mu_scale", "sector"])
    a = d[d.plan == ref][["controller", "track", "mu_scale", "sector", "time", "plan_time"]]
    d = d[d.plan.isin(plans)].merge(a, on=["controller", "track", "mu_scale", "sector"], suffixes=("", "_ref"))
    d = d.assign(gain=d.time_ref - d.time, planned_gain=d.plan_time_ref - d.plan_time, late=d.time - d.plan_time, brake_early=d.drop_m - d.plan_drop_m, exit_short=d.plan_v_out - d.v_out)
    num = [c for c in d.select_dtypes("number").columns if c != "mu_scale"]
    order = {(x.track, x.sector): i for i, x in enumerate(bench.load_scenarios()["gates"].itertuples())}
    out = d.groupby(["plan", *key])[num].mean().reset_index()
    return out.assign(order=[order[k] for k in zip(out.track, out.sector)]).sort_values(["plan", "order"]).drop(columns="order")


# ------------------------------------------------------------------------------------------------ figures
def _style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(length=0, labelsize=8.5, colors=MUTED)


def frontier(runs, path, title):
    """Pace against P2 failures, one point per controller and plan."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    lap = {(p, c): score.pace(score.pick(runs["laps"], REF, c), score.pick(runs["laps"], p, c))["percent"] for p in runs["laps"].plan.unique() for c in runs["laps"].controller.unique()}
    for ax, (k, d) in zip(axes, reversed(score.p2_sets(main(runs["p2"])).items())):
        f = 100 * (~d.safe).groupby([d.plan, d.controller]).mean()
        for c in d.controller.unique():
            pts = sorted((lap[p, c], f[p, c], p) for p in d.plan.unique())
            ax.scatter([x for x, *_ in pts], [y for _, y, _ in pts], s=52, marker=MARK[c], color=color(c), ec="white", lw=1.2, label=NAMES[c], zorder=3)
        for v in bench.spec()["plans"]["v_cap"]:  # name each top speed once, above its points
            q = [(lap[p, c], f[p, c]) for p in d.plan.unique() if bench.plans()[p]["v_cap"] == v for c in d.controller.unique()]
            if q:
                ax.annotate(f"{v:g} m/s", (np.mean([x for x, _ in q]), max(y for _, y in q)), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.set_title(f"P2-{k}", fontsize=11, color=INK, loc="left")
        ax.set_xlabel("lap time saved against Phase I [%]", fontsize=9, color=MUTED)
        _style(ax)
    axes[0].set_ylabel("failed disturbed starts [%]", fontsize=9, color=MUTED)
    axes[0].set_ylim(0, None)
    axes[0].margins(y=0.15)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sector_figure(s, path, title):
    """Time saved per sector on one plan: planned (outline) and driven (bar)."""
    tr = list(s.track.unique())
    fig, axes = plt.subplots(len(tr), 1, figsize=(11, 2.1 * len(tr)), squeeze=False)
    for ax, t in zip(axes[:, 0], tr):
        d = s[s.track == t]
        x = np.arange(len(d))
        ax.bar(x, 1e3 * d.gain, width=0.62, color=[BLUE if n[0] == "S" else "#9ec5f4" for n in d.sector], zorder=3)
        ax.plot(x, 1e3 * d.planned_gain, "_", ms=13, mew=2, color=INK, zorder=4)
        ax.set_xticks(x, d.sector, fontsize=7.5)
        ax.set_title(f"{t}: {d.gain.sum():.2f} s saved of {d.planned_gain.sum():.2f} s planned", fontsize=10, color=INK, loc="left")
        ax.set_ylabel("ms", fontsize=8.5, color=MUTED)
        ax.margins(x=0.01)
        _style(ax)
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color="#9ec5f4"), plt.Line2D([], [], ls="", marker="_", ms=13, mew=2, color=INK)]
    fig.legend(h, ["straight, driven", "corner, driven", "planned"], ncol=3, frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main_(dev, val, out):
    out.mkdir(parents=True, exist_ok=True)
    show = lambda name, d, **k: (d.to_csv(out / f"{name}.csv", index=k.pop("index", False), float_format="%.4g"), print(f"\n== {name}\n{d.round(2).to_string()}"))  # noqa: E731
    for split, folders in (("dev", dev), ("val", val)):
        if not folders:
            continue
        runs = gather(folders)
        print(f"\n######## {split}\n" + score.select_text(runs, REF, split))
        if "stints" in runs:
            j, single = score.judge(runs, REF, bench.spec()["min_gain_percent"] if split == "dev" else bench.spec()["selection"]["min_validation_gain_percent"])
            show(f"{split}_verdicts", j), show(f"{split}_comparisons", single)
        show(f"{split}_contributions", contributions(runs)) if split == "dev" else None
        show(f"{split}_same_plan", matched(runs)), show(f"{split}_changes", changes(runs)[lambda d: d.mu_scale == "all"])
        changes(runs).to_csv(out / f"{split}_changes.csv", index=False)
        show(f"{split}_screened_out", score.screened_out(runs["p2"]))
        a, b = outside(runs)
        show(f"{split}_inputs_outside", (100 * a).join(100 * b), index=True)
        show(f"{split}_failure_places", places(runs, runs["laps"].plan.unique()))
        if "recovery" in runs:
            show(f"{split}_recovery", recoveries(runs))
        if "stints" in runs:
            show(f"{split}_sectors", sectors(runs, runs["stints"].plan.unique()))
            show(f"{split}_plan_limits", limits_share(runs["stints"].plan.unique(), runs["laps"].track.unique()))
        frontier(runs, out / f"{split}_frontier.png", f"Faster plans and disturbed starts, {'development' if split == 'dev' else 'validation'} tracks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev", nargs="*", default=[])
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "step1_tables")
    a = ap.parse_args()
    main_(a.dev, a.val, a.out)
