"""Tables and figures of docs/phase2_step2c1.md. The rule that judges the controller is in step2c1_run.py and was fixed before the frozen cases were driven.

    PYTHONPATH=. uv run python results/phase2/step2c1_analysis.py
"""

import json
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
import step2c1_run as run  # noqa: E402
from step15_analysis import GRID, INK, MUTED, interval  # noqa: E402

C, MAIN, ROOT = run.C, run.MAIN, run.ROOT
DATA, OUT, FIG, FROZEN = HERE / "step2c1", HERE / "step2c1_tables", ROOT / "docs/assets/phase2", ROOT / "benchmarks/phase2_step2c0"
BLUE, ORANGE, SEARCH, GREY, NEW = "#2a78d6", "#eb6834", "#8c1d5b", "#8a8a84", "#0f7f78"
ERRORS = ["-0.05", "-0.02", "0", "+0.02", "+0.05"]
MAIN_ARMS = [f"{MAIN}, {e}" for e in ERRORS]
NUMBERS = ("fail_t", "max_ey", "beta_max", "time_lost", "plans", "first", "last", "believed", "lap_plans", "seconds_more", "fail_m", "fail_m_without")


def read(name: str, folder=None) -> pd.DataFrame:
    d = pd.read_csv((folder or DATA) / f"{name}.csv.gz", keep_default_na=False, dtype={"error": str})
    for k in d.columns:
        if k in NUMBERS:
            d[k] = pd.to_numeric(d[k].replace("", np.nan))
        elif k in ("saved", "whole_lap") and d[k].dtype != bool:
            d[k] = d[k].map({"True": 1.0, "False": 0.0, "": np.nan})
    return d


# ------------------------------------------------------------------------------------------------ the drawn cases
def arms(d: pd.DataFrame) -> pd.DataFrame:
    """The new runs with the fixed rule and the search of step 2C-0 beside them: one row per case and arm, with what the case is."""
    keep = ["case", "role", "arm", "good", "failure", "whole_lap"]
    c = pd.read_csv(FROZEN / "cases.csv", keep_default_na=False)[["case", "family", "stratum_speed", "stratum_mu", "track", "corner", "place", "controller", "level"]]
    r, s = read("rule", HERE / "step2c0"), pd.read_csv(HERE / "step2c0/search.csv.gz", keep_default_na=False)
    r = r[(r.rule == C["compare"]["rule"]) & (r["first"] == C["compare"]["first"])].assign(arm="fixed rule")
    s = s[(s["first"] == 1) & (s.channels == "steer") & ~s.instant.astype(bool) & (s["assume"] == "")].assign(arm="search", role="failed", failure="", whole_lap=np.nan)
    s = s.assign(saved=s.saved.astype(str) == "True")
    x = pd.concat([d.assign(arm=d.arm + ", " + d.error), r, s], ignore_index=True)
    return x.assign(good=run.good)[keep].merge(c, on="case", validate="many_to_one")


def scores(a: pd.DataFrame, by=()) -> pd.DataFrame:
    """Saved and lost per arm, and per group. 95% bootstrap interval over the corners."""
    out = []
    for k, g in a.groupby([*by, "arm"], sort=False):
        f, s = g[g.role == "failed"].assign(n=1), g[g.role == "safe"]
        lo, hi = interval(f.assign(good=f.good.astype(int)), "good", "n") if len(f) else (np.nan, np.nan)
        out.append(dict(zip([*by, "arm"], k)) | dict(failed=len(f), saved=int(f.good.sum()), percent=100 * f.good.mean(), lo=lo, hi=hi, safe=len(s), lost=int((~s.good.astype(bool)).sum()) if len(s) else None))
    return pd.DataFrame(out)


def weighted(a: pd.DataFrame, draws=4000) -> pd.DataFrame:
    """The drawn cases weigh every family, speed and friction level alike. Here each of these weighs as much as it has failed pushes on the line."""
    n, rng, out = pd.read_csv(FROZEN / "strata.csv").set_index(["family", "speed", "mu_scale"]).failed, np.random.default_rng(1), []
    for arm, g in a[a.role == "failed"].groupby("arm", sort=False):
        for name, q in [("all", g), *g.groupby("family")]:
            h = [(n[i], z.good.to_numpy(float)) for i, z in q.groupby(["family", "stratum_speed", "stratum_mu"])]
            w = sum(x for x, _ in h)
            boot = sum(x * z[rng.integers(0, len(z), (draws, len(z)))].mean(axis=1) for x, z in h) / w
            out.append(dict(arm=arm, family=name, failed=w, percent=100 * sum(x * z.mean() for x, z in h) / w, lo=100 * np.quantile(boot, 0.025), hi=100 * np.quantile(boot, 0.975)))
    return pd.DataFrame(out)


def pairs(a: pd.DataFrame) -> pd.DataFrame:
    """The same failed pushes in two arms: how many only one of them saves."""
    f, out = a[a.role == "failed"].pivot(index="case", columns="arm", values="good").astype(bool), []
    for x in MAIN_ARMS:
        for y in ("fixed rule", "search", f"{MAIN}, 0"):
            if x != y:
                out.append(dict(arm=x, other=y, both=int((f[x] & f[y]).sum()), only_arm=int((f[x] & ~f[y]).sum()), only_other=int((~f[x] & f[y]).sum()), neither=int((~f[x] & ~f[y]).sum())))
    return pd.DataFrame(out)


def left_over(d: pd.DataFrame) -> pd.DataFrame:
    """How the runs end that this controller does not save, and the ones it loses."""
    q = d[(d.arm == MAIN)].assign(good=run.good)
    q = q[~q.good.astype(bool)].assign(end=lambda z: z.failure.replace("", "safe, not back to normal"))
    return q.groupby(["role", "error", "end"]).agg(runs=("case", "size"), median_t=("fail_t", "median")).reset_index()


def whole_laps(d: pd.DataFrame) -> pd.DataFrame:
    """Do the cars that are still driving after four seconds also finish the lap?"""
    q = d[(d.arm == MAIN) & d.whole_lap.notna()]
    return q.groupby(["role", "error"]).agg(cars=("case", "size"), finish=("whole_lap", "sum")).reset_index()


# ------------------------------------------------------------------------------------------------ laps, computing time, every push
def lap_table(d: pd.DataFrame) -> pd.DataFrame:
    d = d.assign(family=np.where(d.controller == "slip-mpc", "SlipMPC", "residual"), acts=d.plans > 0, new=(d.failure != "") & (d.failure_without == ""), rescued=(d.failure == "") & (d.failure_without != ""))
    return d.groupby(["family", "error"]).agg(laps=("plans", "size"), acts=("acts", "sum"), failed_without=("failure_without", lambda x: (x != "").sum()), failed=("failure", lambda x: (x != "").sum()), new=("new", "sum"), rescued=("rescued", "sum")).reset_index()


def time_table(d: pd.DataFrame) -> pd.DataFrame:
    p, limit = d[d.plan_ms > 0], 1000 * run.rc.TS
    rows = [("whole control step while it plans", p.step_ms), ("planning alone", p.plan_ms), ("whole control step otherwise", d[d.plan_ms == 0].step_ms)]
    return pd.DataFrame([dict(what=k, steps=len(x), median=x.median(), p95=x.quantile(0.95), p99=x.quantile(0.99), largest=x.max(), late=100 * (x > limit).mean()) for k, x in rows])


def net(d: pd.DataFrame) -> pd.DataFrame:
    """Every push of the line: failed before and now, saved and new. Interval over the corners for the difference in points."""
    rows = []
    for (kind, speed, error), g in d.groupby(["kind", "speed", "error"]):
        g = g.assign(b=g.before != "", f=g.failure != "", n=1)
        g["net"] = g.f.astype(int) - g.b.astype(int)
        lo, hi = interval(g, "net", "n")
        rows.append(dict(kind=kind, speed=speed, error=error, pushes=len(g), acted=100 * (g.plans > 0).mean(), before=int(g.b.sum()), now=int(g.f.sum()), saved=int((g.b & ~g.f).sum()), new=int((~g.b & g.f).sum()),
                         before_percent=100 * g.b.mean(), now_percent=100 * g.f.mean(), points=100 * g.net.mean(), lo=lo, hi=hi, removed=100 * (1 - g.f.sum() / g.b.sum())))
    return pd.DataFrame(rows)


def by_friction(d: pd.DataFrame) -> pd.DataFrame:
    g = d.assign(b=100.0 * (d.before != ""), f=100.0 * (d.failure != "")).groupby(["kind", "speed", "error", "mu_scale"])
    return g.agg(pushes=("b", "size"), before=("b", "mean"), now=("f", "mean")).reset_index()


# ------------------------------------------------------------------------------------------------ figures
def tidy(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def fig_cases(t: pd.DataFrame, path):
    """All arms on the frozen cases: failed pushes saved (left), safe neighbours lost (right), with the two marks."""
    t, r = t.set_index("arm"), C["rules"]
    bars = [("controller as it is", 0, 0, GREY), ("fixed rule of step 2C-0", *t.loc["fixed rule", ["saved", "lost"]], GREY)]
    bars += [(f"new plan every 50 ms, friction {'right' if e == '0' else e.replace('-', '−')}", *t.loc[f"{MAIN}, {e}", ["saved", "lost"]], NEW) for e in ERRORS]
    bars += [(f"every {ms} ms, friction right", *t.loc[f"every {ms} ms, 0", ["saved", "lost"]], "#9cc7c3") for ms in (100, 200)]
    bars += [("search of step 2C-0, knows everything", t.loc["search", "saved"], None, SEARCH)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained", sharey=True, width_ratios=[1.6, 1])
    b.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    for i, (_, s, x, col) in enumerate(bars[::-1]):
        for ax, v, end in ((a, s, r["failed"]), (b, x, 24)):  # a longer bar is cut off at the end of the axis and says so
            cut = v is not None and v > end
            ax.barh(i, min(v or 0, end), color=col, height=0.64)
            ax.annotate("not driven" if v is None else f"{int(v)} →" if cut else f"{int(v)}", (min(v or 0, end), i), (-6 if cut else 5, 0), textcoords="offset points", ha="right" if cut else "left", va="center",
                        fontsize=9, color=MUTED if v is None else INK, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    a.set_yticks(range(len(bars)), [x[0] for x in bars[::-1]], fontsize=9.5, color=INK)
    for ax, v, text in ((a, r["saved_at_least"], f"at least {r['saved_at_least']}"), (b, r["lost_at_most"], f"at most {r['lost_at_most']}")):
        ax.axvline(v, color=INK, lw=1.2, ls="--")
        ax.text(v, 1.01, text, transform=ax.get_xaxis_transform(), fontsize=9, color=INK, ha="center", va="bottom")
        tidy(ax)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(bars) - 0.4)
    a.tick_params(axis="y", labelsize=9.5, labelcolor=INK)
    a.set_xlim(0, r["failed"])
    b.set_xlim(0, 24)
    a.set_xlabel(f"saved, of {r['failed']} failed pushes", fontsize=9.5, color=INK)
    b.set_xlabel(f"lost, of {r['safe']} safe neighbours", fontsize=9.5, color=INK)
    fig.savefig(path, dpi=150)


def fig_every(d: pd.DataFrame, today: pd.DataFrame, path):
    """Every yaw push with the residual: failed before, now, and with today's Phase I, per seed."""
    speeds, seeds = C["every"]["speeds"], sorted(d.controller.unique())
    z = run.against_phase1(d, today)
    fig, axes = plt.subplots(1, len(speeds), figsize=(9.6, 3.9), layout="constrained", sharey=True)
    for ax, v in zip(axes, speeds):
        q = z[(z.speed == v) & (z.kind == "yaw")]
        for i, c in enumerate(seeds):
            g = q[q.controller == c].set_index("error")
            for dx, val, col in ((-0.27, g.before.iloc[0], BLUE), (0.0, g.now["-0.05"], NEW), (0.27, g.now["+0.05"], "#6fb3ad")):
                ax.bar(i + dx, val, 0.25, color=col)
                ax.text(i + dx, val + 1, f"{val:.0f}", ha="center", fontsize=8.5, color=INK, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
            ax.plot([i - 0.43, i + 0.43], [g.phase1.iloc[0]] * 2, color=INK, lw=1.6, ls="--")
        ax.set_xticks(range(len(seeds)), [f"residual s{c[-1]}" for c in seeds])
        ax.set_title(f"{v:g} m/s on L1", loc="left", fontsize=10.5, color=INK)
        tidy(ax)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=9.5, labelcolor=INK)
        ax.set_ylim(0, 70)
    axes[0].set_ylabel("failed yaw pushes [%]", fontsize=9.5, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=x) for x in (BLUE, NEW, "#6fb3ad")] + [plt.Line2D([], [], color=INK, lw=1.6, ls="--")]
    axes[0].legend(handles, ["as it is", "new plan every 50 ms, friction −0.05", "friction +0.05", "today's Phase I (8.4 m/s, L0)"], frameon=False, fontsize=8.5, loc="upper right")
    fig.savefig(path, dpi=150)


def fig_examples(d: pd.DataFrame, path):
    """Three drawn cases as they were and with the new controller: path, yaw rate and front wheels."""
    look = {"as it was": (BLUE, "-"), "-0.05": (NEW, "-"), "+0.05": (NEW, "--"), "undisturbed": (GREY, ":")}
    names, c = list(dict.fromkeys(d.case)), pd.read_csv(FROZEN / "cases.csv", keep_default_na=False).set_index("case")
    how = {"": "safe", "wall_collision": "wall", "off_track": "off the track", "tracking": "far from the line", "solver": "no solution"}
    fig, axes = plt.subplots(3, len(names), figsize=(4.1 * len(names), 7.4), layout="constrained", squeeze=False)
    for j, n in enumerate(names):
        z, q = d[d.case == n], c.loc[n]
        base = z[z.run == "undisturbed"].iloc[0]
        rot = np.array([[math.cos(base.yaw), math.sin(base.yaw)], [-math.sin(base.yaw), math.cos(base.yaw)]])
        for name, g in z.groupby("run", sort=False):
            col, ls = look[name]
            end = how.get(g.failure.iloc[0], g.failure.iloc[0])
            label = {"as it was": f"as it was: {end}", "undisturbed": "no push"}.get(name, f"new, friction {name.replace('-', '−')}: {end}")
            g = g[g.t <= 1.5 + 1e-9]
            xy = rot @ np.vstack([g.x - base.x, g.y - base.y])
            axes[0, j].plot(xy[0], xy[1], color=col, ls=ls, lw=2, label=label)
            axes[1, j].plot(g.t, g.yaw_rate, color=col, ls=ls, lw=1.8)
            axes[2, j].plot(g.t, g.delta, color=col, ls=ls, lw=1.8)
        axes[0, j].set_title(f"{q.track} {q.corner}, {q.place}, residual s{q.controller[-1]}\n{q.speed:g} m/s, friction {q.mu_scale:g}", loc="left", fontsize=10, color=INK)
        axes[0, j].legend(facecolor="white", framealpha=0.85, edgecolor="none", fontsize=8)
        axes[0, j].set_xlabel("along the track [m]", fontsize=8.5, color=INK)
        axes[2, j].set_xlabel("time after the push begins [s]", fontsize=8.5, color=INK)
        for i in range(3):
            tidy(axes[i, j])
            if i:
                axes[i, j].axvspan(0, 0.1, color="#efeeea", lw=0)
    for i, label in enumerate(("sideways [m]", "yaw rate [rad/s]", "front wheels [rad]")):
        axes[i, 0].set_ylabel(label, fontsize=9.5, color=INK)
    fig.savefig(path, dpi=150)


# ------------------------------------------------------------------------------------------------ all of it
def tables() -> dict:
    d, t = read("cases"), {}
    a = arms(d)
    t["scores"], t["weighted"], t["pairs"], t["left_over"], t["whole_laps"] = scores(a), weighted(a), pairs(a), left_over(d), whole_laps(d)
    keep = a[a.arm.isin([*MAIN_ARMS, "fixed rule", "search"])]
    for name, by in dict(speed=["stratum_speed"], friction=["stratum_mu"], controller=["controller"], family=["family"], family_speed=["family", "stratum_speed"], family_friction=["family", "stratum_mu"]).items():
        t[f"by_{name}"] = scores(keep, by)
    if (DATA / "laps.csv.gz").exists():
        t["laps"] = lap_table(read("laps"))
    if (DATA / "seconds.csv.gz").exists():
        t["seconds"] = time_table(read("seconds"))
    if (DATA / "every.csv.gz").exists():
        e = read("every")
        t["every"], t["every_friction"], t["every_phase1"] = net(e), by_friction(e), run.against_phase1(e, today())
    return t


def tuning_table(d: pd.DataFrame) -> pd.DataFrame:
    d = d.assign(good=run.good)
    g = d.groupby(["arm", "error", "role"], sort=False).good.agg(["size", "sum"]).unstack("role")
    out = pd.DataFrame(dict(failed=g["size"].failed, saved=g["sum"].failed, safe=g["size"].safe, lost=g["size"].safe - g["sum"].safe)).astype(int)
    return out.unstack("error").reindex(list(C["tuning"]["designs"]))


def today() -> pd.DataFrame:
    d = run.old.saved_pushes()
    return d[(d.line == "L0") & (d.speed == 8.4) & (d.family == C["every"]["family"])]


def main():
    OUT.mkdir(exist_ok=True)
    print(tuning_table(read("tuning")).to_string())
    if not (DATA / "cases.csv.gz").exists():
        return
    t = tables()
    for k, x in t.items():
        x.to_csv(OUT / f"{k}.csv", index=False, float_format="%.5g")
        print(f"== {k}", x.round(1).to_string(index=False), sep="\n")
    v = run.verdict(read("cases"))
    (OUT / "verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    print(json.dumps(v))
    fig_cases(t["scores"], FIG / "step2c1_cases.png")
    if "every" in t:
        fig_every(read("every"), today(), FIG / "step2c1_every.png")
    if (DATA / "examples.csv.gz").exists():
        fig_examples(pd.read_csv(DATA / "examples.csv.gz", keep_default_na=False), FIG / "step2c1_examples.png")


if __name__ == "__main__":
    main()
