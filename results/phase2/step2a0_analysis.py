"""Tables and figures of docs/phase2_step2a0.md from the saved step 2A-0 (planned and added stages) and step 1 runs. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step2a0_analysis.py

A cell is one plan at one friction level. A strategy is one cell per friction level, i.e. a planner that knows the friction. The rules are
those of docs/phase2_step2a0.md; ``pilot.score`` does the counting.
"""

import argparse
import itertools
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import step2a0_added as added  # next to this file
from pilot import bench, oracle, score
from pilot.runner import load_config
from pilot.sim import NOMINAL_PARAMS as P
from pilot.tires import pacejka

HERE = pathlib.Path(__file__).parent
SHAPE, CAP = load_config()["tire"]["C"], load_config()["speed_plan"]["a_lat_cap"]  # CAP: Phase I, m/s^2
FIG = HERE.parents[1] / "docs/assets/phase2"
REF, MUS = bench.reference_plan(), bench.spec()["mu_scale"]["main"]
ORANGE, BLUE, INK, MUTED, GRID = "#eb6834", "#2a78d6", "#222222", "#6b6b6b", "#e4e4e1"
FAMS = score.FAMILIES
RULES = oracle.spec()["rules"]


def group(plan: str) -> str:
    """The families of docs/phase2_step2a0.md. C is made from A and B cells."""
    if plan == REF:
        return "A"
    if plan in bench.plans():
        return "B"
    m = oracle.NAME.fullmatch(plan)
    return "B'" if m["kind"] == "f" else "F" if m["x"] else "D" if float(m["v"]) == 8.4 else "E"


def cells(runs) -> pd.DataFrame:
    """One row per friction level, plan and controller."""
    keep = lambda p: p in oracle.spec()["top_speed_only"] or oracle.NAME.fullmatch(p)  # noqa: E731
    d = pd.concat([oracle.judge(runs, mu, [p for p in oracle.at_level(runs, mu)["laps"].plan.unique() if keep(p)]) for mu in MUS], ignore_index=True)
    num = lambda c: pd.to_numeric(d[c], errors="coerce")  # noqa: E731
    return d.assign(group=d.plan.map(group), d_screened=d.screened - d.screened_ref, d_raw=d.raw - d.raw_ref, d_stints=num("failed_stints") - num("failed_stints_ref"))


def table(c) -> pd.DataFrame:
    """The same, one row per family: counts per seed, gain of the worst seed. No lap gain for a cell with more unsafe laps than Phase I:
    the laps that are left are not the same ones."""
    seeds = lambda x: "/".join(str(v) for v in x)  # noqa: E731
    g = c.groupby(["mu_scale", "plan", "family"], sort=False)
    t = g.agg(group=("group", "first"), unsafe=("unsafe", seeds), screened=("screened", seeds), raw=("raw", seeds), d_screened=("d_screened", "max"), d_raw=("d_raw", "max"), laps_ok=("laps_ok", "all"),
              screened_ok=("screened_ok", "all"), raw_ok=("raw_ok", "all"), stints_ok=("stints_ok", "all"), lap_gain=("lap_gain", "min"), gain=("gain", lambda x: x.min() if x.notna().all() else np.nan)).reset_index()
    return t.assign(lap_gain=t.lap_gain.where(t.laps_ok), passes=t.laps_ok & t.screened_ok & t.stints_ok, passes_raw_too=t.laps_ok & t.screened_ok & t.stints_ok & t.raw_ok)


def absolute(plan, mu) -> np.ndarray:
    """Cornering cap, top speed, acceleration and braking of a plan at one friction level, m/s^2 and m/s."""
    z = oracle.limits(plan, mu)
    return np.array([z.get("a_lat_cap", CAP), z["v_cap"], z["a_acc"], z["a_dec"]])


def strategies(c, family, groups, budget=4, raw=True, fixed=False, floor=None, kind=None) -> dict | None:
    """The best strategy from the cells of ``groups``: laps no worse at any level, stints no worse in total, at most ``budget`` more failed
    disturbed starts of 400 (each set, each seed), highest mean flying-lap gain of the worst seed. ``fixed``: one plan name at all levels.
    ``floor``: smallest gain of the worst seed at 0.8 and at 1.0. ``kind``: "rising": no limit is lower on a better road; "two": one plan
    for 0.6 and 0.65 and one for 0.8 and 1.0, the same limits in m/s and m/s^2."""
    d = c[(c.family == family) & c.group.isin(groups)]
    opts = []
    for mu in MUS:
        g = [(p, x) for p, x in d[d.mu_scale == mu].groupby("plan", sort=False) if x.laps_ok.all() and x.gain.notna().all()]
        opts.append(g)
    if not all(opts):
        return None
    arr = lambda col: [np.array([x[col].to_numpy(float) for _, x in g]) for g in opts]  # per level: (cells, seeds)  # noqa: E731
    total = lambda col: (a := arr(col))[0][:, None, None, None] + a[1][None, :, None, None] + a[2][None, None, :, None] + a[3][None, None, None, :]  # noqa: E731
    ok = (total("d_screened") <= budget).all(-1) & (total("d_stints") <= 0).all(-1)
    if raw:
        ok &= (total("d_raw") <= budget).all(-1)
    if floor is not None:
        g = arr("gain")
        ok &= (g[2].min(-1) >= floor)[None, None, :, None] & (g[3].min(-1) >= floor)[None, None, None, :]
    if fixed:
        names = [np.array([p for p, _ in g]) for g in opts]
        ok &= (names[0][:, None, None, None] == names[1][None, :, None, None]) & (names[0][:, None, None, None] == names[2][None, None, :, None]) & (names[0][:, None, None, None] == names[3][None, None, None, :])
    if kind:
        lim = [np.array([absolute(p, mu) for p, _ in g]) for mu, g in zip(MUS, opts)]
        no_lower = lambda a, b: (b[None] >= a[:, None] - 0.01).all(-1)  # noqa: E731
        same = lambda a, b: (abs(b[None] - a[:, None]) <= 0.01).all(-1)  # noqa: E731
        low, mid, high = [no_lower(a, b) for a, b in zip(lim, lim[1:])]
        if kind == "two":
            low, high = same(lim[0], lim[1]), same(lim[2], lim[3])
        ok &= low[:, :, None, None] & mid[None, :, :, None] & high[None, None, :, :]
    if not ok.any():
        return None
    gain = np.where(ok, (total("gain") / 4).min(-1), -np.inf)
    i = np.unravel_index(gain.argmax(), gain.shape)
    pick = [opts[k][i[k]] for k in range(4)]
    s = lambda col: "/".join(f"{v:+.0f}" for v in sum(x[col].to_numpy(float) for _, x in pick))  # noqa: E731
    return dict(family=family, gain=float(gain[i]), **{f"plan_{mu:g}": p for mu, (p, _) in zip(MUS, pick)}, **{f"gain_{mu:g}": float(x.gain.min()) for mu, (_, x) in zip(MUS, pick)}, d_screened=s("d_screened"), d_raw=s("d_raw"), d_stints=s("d_stints"))


ALL = ["A", "B", "D", "E", "F"]
SETS = {  # what may be combined; B and B' as fixed plans need no knowledge of the friction. The last two were added after the runs
    "A, B: best fixed plan of step 1": dict(groups=["A", "B"], fixed=True),
    "A, B, B': best fixed plan": dict(groups=["A", "B", "B'"], fixed=True),
    "C: top speed knows the friction": dict(groups=["A", "B"]),
    "D: corners know the friction": dict(groups=["A", "D"]),
    "C, D, E: corners and top speed": dict(groups=["A", "B", "D", "E"]),
    "C to F: all limits": dict(groups=ALL),
    "never lower on a better road": dict(groups=ALL, kind="rising"),
    "two plans: up to 0.65, from 0.8": dict(groups=[*ALL, "B'"], kind="two"),
}


def best(c) -> pd.DataFrame:
    rows = []
    for fam, raw, (name, kw) in itertools.product(FAMS, (True, False), SETS.items()):
        r = strategies(c, fam, budget=RULES["overall_points"] * 4, raw=raw, **kw)
        rows.append(dict(rules="all" if raw else "without P2-raw", set=name, **(r or dict(family=fam))))
    return pd.DataFrame(rows)


def frontier(c) -> pd.DataFrame:
    """Best gain for every number of additional failures that one is willing to accept."""
    rows = []
    for fam, raw, name, n in itertools.product(FAMS, (True, False), ("A, B, B': best fixed plan", "never lower on a better road", "C to F: all limits"), range(0, 21)):
        r = strategies(c, fam, budget=n, raw=raw, **SETS[name])
        rows.append(dict(rules="both sets" if raw else "P2-screened only", set=name, more_failures=n, **(r or dict(family=fam))))
    return pd.DataFrame(rows)


def level_best(t) -> pd.DataFrame:
    """Fastest passing cell per friction level: with fixed-plan cells only (A, B, B') and with all cells."""
    rows = []
    for mu, fam, (rule, col), (name, groups) in itertools.product(MUS, FAMS, (("all", "passes_raw_too"), ("without P2-raw", "passes")), (("fixed plans", ("A", "B", "B'")), ("all plans", ("A", "B", "D", "E", "F", "B'")))):
        g = t[(t.mu_scale == mu) & (t.family == fam) & t[col] & t.group.isin(groups)].sort_values("gain", ascending=False)
        rows.append(dict(mu_scale=mu, family=fam, rules=rule, among=name, **(g.iloc[0][["plan", "gain", "unsafe", "screened", "raw"]].to_dict() if len(g) else {})))
    return pd.DataFrame(rows)


def parts(t) -> pd.DataFrame:
    """The gain of every cell with faster corners and a higher top speed, taken apart: top speed alone, corners alone, both, what only
    appears together, and what braking and accelerating harder adds. Single laps, worst seed."""
    q = t.set_index(["family", "mu_scale", "plan"]).lap_gain
    get = lambda f, mu, p: q.get((f, mu, p), np.nan)  # noqa: E731
    rows = []
    for x in t[t.group == "E"].itertuples():
        m = oracle.NAME.fullmatch(x.plan)
        a, b, ab = get(x.family, x.mu_scale, f"v{m['v']}_a4_b4"), get(x.family, x.mu_scale, f"c{m['share']}_v8.4"), x.lap_gain
        rows.append(dict(family=x.family, mu_scale=x.mu_scale, plan=x.plan, top_speed=a, corners=b, both=ab, together=ab - a - b, corner_share_percent=100 * (ab - a) / ab, harder_braking=get(x.family, x.mu_scale, x.plan + "_x") - ab, passes=x.passes, passes_raw_too=x.passes_raw_too))
    return pd.DataFrame(rows)


def sources(t, b) -> pd.DataFrame:
    """The mean gain of every best strategy taken apart in the same way: single laps, worst seed, mean over the friction levels."""
    q, rows = t.set_index(["family", "mu_scale", "plan"]).lap_gain, []
    for x in b.dropna(subset="gain").to_dict("records"):
        part = dict(top_speed=0.0, corners=0.0, together=0.0, harder_braking=0.0)
        for mu in MUS:
            p, get = x[f"plan_{mu:g}"], lambda name: float(q[x["family"], mu, name])  # noqa: B023
            if p == REF:
                continue
            if (m := oracle.NAME.fullmatch(p)) is None:  # Phase I corners, higher top speed
                part["top_speed"] += get(p) / 4
                continue
            fast, slow = "" if float(m["v"]) == 8.4 else f"v{m['v']}_a4_b4", f"{m['kind']}{m['share']}_v8.4"
            both = get(p[:-2] if m["x"] else p)
            a, c = get(fast) if fast else 0.0, get(slow)
            part["top_speed"] += a / 4
            part["corners"] += c / 4
            part["together"] += (both - a - c) / 4
            part["harder_braking"] += (get(p) - both) / 4
        rows.append(dict(rules=x["rules"], set=x["set"], family=x["family"], **part, total=sum(part.values()), flying_laps=x["gain"]))
    return pd.DataFrame(rows)


def longitudinal(t) -> pd.DataFrame:
    """What braking and accelerating in proportion to the friction adds to a cell: the same plan with and without ``_x``."""
    a, b = t[~t.plan.str.endswith("_x")], t[t.plan.str.endswith("_x")].assign(plan=lambda d: d.plan.str[:-2])
    j = a.merge(b, on=["mu_scale", "plan", "family"], suffixes=("", "_x"))
    return j[["mu_scale", "plan", "family", "lap_gain", "lap_gain_x", "unsafe", "unsafe_x", "screened", "screened_x", "raw", "raw_x", "passes", "passes_x", "passes_raw_too", "passes_raw_too_x"]].assign(more=j.lap_gain_x - j.lap_gain)


def shares_at_84(t) -> pd.DataFrame:
    """Family D: how lap time and failures depend on the share of the grip used in corners, at 8.4 m/s top speed."""
    q = t[t.plan.str.fullmatch(r"c\d\.\d\d_v8\.4") | (t.plan == REF)]
    share = lambda p, mu: CAP / (mu * oracle.GRIP) if p == REF else float(p[1:5])  # Phase I: 0.80, 0.74, 0.60, 0.48 of the grip  # noqa: E731
    q = q.assign(share=[round(share(p, mu), 2) for p, mu in zip(q.plan, q.mu_scale)], cap=[oracle.limits(p, mu).get("a_lat_cap", CAP) for p, mu in zip(q.plan, q.mu_scale)])
    q = q.sort_values(["mu_scale", "share", "family", "plan"], ascending=[True, True, True, False]).drop_duplicates(["mu_scale", "share", "family"])
    return q[["mu_scale", "share", "cap", "plan", "family", "lap_gain", "laps_ok", "unsafe", "screened", "raw", "d_screened", "d_raw", "passes", "passes_raw_too"]]


def corner_speed(runs) -> pd.DataFrame:
    """K4: slowest speed in every corner sector, driven against planned, with the largest error to the line there."""
    d = []
    for mu in MUS:
        lv = oracle.at_level(runs, mu)
        d.append(lv["profile"])
    d = pd.concat(d, ignore_index=True)
    d = d[d.sector.str.startswith("C")].drop_duplicates(["plan", "controller", "track", "mu_scale", "sector"])
    d = d.assign(share=d.v_apex / d.plan_v_apex, family=np.where(d.controller == "slip-mpc", "SlipMPC", "residual"))
    g = d.groupby(["mu_scale", "plan", "family"])
    return g.agg(corners=("share", "size"), driven_over_planned=("share", "mean"), lowest=("share", "min"), ey_max=("ey_max", "median"), wall_min=("wall_min", "median"), tire_r=("tire_r", "median")).reset_index()


def sector_gain(runs, picks) -> pd.DataFrame:
    """Where a cell gains its time against Phase I, seconds per lap in corners and on straights. ``picks``: [(plan, friction)]."""
    rows = []
    for p, mu in picks:
        lv = oracle.at_level(runs, mu)["sectors"]
        s = lv.groupby(["plan", "controller", "track", "sector"]).sector_time.mean()
        a, b = s[REF].rename("ref"), s[p].rename("new")
        j = pd.concat([a, b], axis=1, join="inner").reset_index()
        j = j.assign(kind=np.where(j.sector.str.startswith("C"), "corners", "straights"), gain=j.ref - j.new, family=np.where(j.controller == "slip-mpc", "SlipMPC", "residual"))
        g = j.groupby(["family", "controller", "track", "kind"]).gain.sum().groupby(["family", "kind"]).mean().unstack()
        rows += [dict(mu_scale=mu, plan=p, family=f, corners_s=x.corners, straights_s=x.straights, corner_share_percent=100 * x.corners / (x.corners + x.straights)) for f, x in g.iterrows()]
    return pd.DataFrame(rows)


def where_failed(runs, picks) -> pd.DataFrame:
    out = []
    for p, mu in picks:
        d = oracle.at_level(runs, mu)["p2"]
        k = ["track", "controller", "scenario"]
        a, b = d[d.plan == REF].set_index(k).safe, d[(d.plan == p) & d.raw]
        b = b.assign(ref_safe=[a[tuple(x)] for x in b[k].itertuples(index=False)], family=np.where(b.controller == "slip-mpc", "SlipMPC", "residual"), plan=p, mu_scale=mu)
        out.append(b[~b.safe])
    d = pd.concat(out)
    return d.groupby(["mu_scale", "plan", "family", "track", "fail_sector", "failure"]).agg(runs=("safe", "size"), new=("ref_safe", "sum"), screened=("screened", "sum")).reset_index().sort_values(["mu_scale", "plan", "family", "runs"], ascending=[True, True, True, False])


# ------------------------------------------------------------------------------------------------ figures
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_cells(t, path):
    """Residual: gain against additional failures for every cell whose laps are as safe as in Phase I, one panel per friction level."""
    look = {"A": ("Phase I", INK, "o"), "B": ("top speed only", "#8a8a84", "s"), "D": ("corners only", "#3fc4a6", "^"), "E": ("corners and top speed", BLUE, "D"), "F": ("all limits", "#4a34b0", "v"), "B'": ("fixed, slower corners", "#d9a200", "P")}
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.9), sharey=True)
    for ax, mu in zip(axes, MUS):
        q = t[(t.family == "residual") & (t.mu_scale == mu) & t.laps_ok].assign(worst=lambda d: d[["d_screened", "d_raw"]].max(axis=1), order=lambda d: d.group.map({g: i for i, g in enumerate(look)}))
        q = q.sort_values("order").drop_duplicates(["worst", "lap_gain"])  # at friction 0.6 a corner cap of 0.80 is the Phase I one
        for g, (name, col, mk) in look.items():
            x = q[q.group == g]
            if len(x):
                ax.scatter(x.worst, x.lap_gain, s=62, color=col, marker=mk, ec="white", lw=1.0, label=name, zorder=3)
        ax.axvspan(-100, 1.5, color="#eef4fb", zorder=0)
        ax.set_xlim(min(-2, q.worst.min()) - 1, min(q.worst.max(), 40) + 2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.set_title(f"friction {mu:.2g}" if mu < 1 else "friction 1.0", loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("more failed starts, of 100", fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel("faster than Phase I, %", color=INK)
    h, n = {}, None
    for ax in axes:
        for a, b in zip(*ax.get_legend_handles_labels()):
            h.setdefault(b, a)
    fig.legend(h.values(), h.keys(), loc="lower center", ncol=6, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_corners(s, path):
    """Failed starts against the share of the grip used in corners, at 8.4 m/s. Hollow: more unsafe laps than Phase I."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.7), sharey=True)
    worst = lambda x: max(int(v) for v in str(x).split("/"))  # noqa: E731
    for ax, mu in zip(axes, MUS):
        for fam, col in (("SlipMPC", ORANGE), ("residual", BLUE)):
            q = s[(s.mu_scale == mu) & (s.family == fam)].sort_values("share")
            y = q.screened.map(worst)
            ax.plot(100 * q.share, y, color=col, lw=2, zorder=2, label="SlipMPC" if fam == "SlipMPC" else "residual, worst of three seeds")
            for good, face in ((True, col), (False, "white")):
                ax.scatter(100 * q.share[q.laps_ok == good], y[q.laps_ok == good], s=52, color=face, ec=col, lw=1.8, zorder=3)
        at = 100 * float(9.81 * pacejka(0.12, P["mu"] * P["C_Sr"], mu * P["mu"], SHAPE)) / (mu * oracle.GRIP)
        ax.axvline(at, color=MUTED, lw=1, ls=":", zorder=1)
        ax.set_title(f"friction {mu:.2g}" if mu < 1 else "friction 1.0", loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("share of the grip used in corners, %", fontsize=9, color=INK)
        ax.set_xlim(45, 93)
        style(ax)
    axes[0].text(0.02, 0.97, "dotted: rear slip\n0.12 rad, SlipMPC's limit", fontsize=8.5, color=MUTED, transform=axes[0].transAxes, va="top", bbox=dict(fc="white", ec="none", pad=1.5))
    axes[0].set_ylabel("failed starts, of 100 (P2-screened)", fontsize=9, color=INK)
    h, n = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.8, ms=7))
    fig.legend(h, [*n, "hollow: more unsafe laps than Phase I"], loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_frontier(f, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    look = {"C to F: all limits": ("friction known, any plans", "-", "o"), "never lower on a better road": ("never slower on a better road", "-", "^"), "A, B, B': best fixed plan": ("best fixed plan", "-", "s")}
    for ax, fam, tint in zip(axes, FAMS, (("#8f3412", ORANGE, "#f6b79c"), ("#12406f", BLUE, "#9cc3ee"))):
        for (s, (name, ls, mk)), col in zip(look.items(), tint):
            q = f[(f.family == fam) & (f["set"] == s) & (f.rules == "both sets")]
            ax.plot(q.more_failures, q.gain, ls=ls, color=col, lw=1.6, marker=mk, ms=8, mec="white", mew=1.0, label=name, markevery=2, drawstyle="steps-post")
        ax.axvline(4, color=MUTED, lw=0.9, ls=":")
        ax.text(3.8, 0.97, "step 1 limit", fontsize=8.5, color=MUTED, ha="right", va="top", transform=ax.get_xaxis_transform())
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title("SlipMPC" if fam == "SlipMPC" else "Residual, worst of three seeds", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("additional failed starts accepted, of 400 in each P2 set", color=INK, fontsize=9)
        style(ax)
    axes[0].set_ylabel("faster than Phase I, % (flying laps)", color=INK)
    fig.legend([plt.Line2D([], [], color=c, lw=1.6, marker=mk, ms=8, mec="white", mew=1.0) for (_, _, mk), c in zip(look.values(), ("#333333", "#7a7a7a", "#b9b9b9"))], [n for n, _, _ in look.values()], loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def same_as_phase1(folder) -> str:
    """c0.80_v8.4 at friction 0.6 is the Phase I plan: every number of its runs has to be the one of step 1."""
    a, b, n = {k: pd.concat([bench.load(f)[k] for f in oracle.STEP1 if k in bench.load(f)]) for k in ("laps", "p2")}, bench.load(folder / "cap"), 0
    for k in ("laps", "p2"):
        x = a[k][(a[k].plan == REF) & (a[k].mu_scale == 0.6)].drop(columns="plan").sort_values(["track", "controller", "scenario"]).reset_index(drop=True)
        y = b[k][(b[k].plan == "c0.80_v8.4") & (b[k].mu_scale == 0.6)].drop(columns="plan").sort_values(["track", "controller", "scenario"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(x, y[list(x)], check_exact=True)
        n += len(x)
    return f"c0.80_v8.4 at 0.6 repeats Phase I exactly: {n} runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "step2a0_tables"))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    folder, out, runs = HERE / "step2a0", pathlib.Path(a.out), added.load()
    c = cells(runs)
    t = table(c)
    r = dict(cells=t, best=best(c), frontier=frontier(c), level_best=level_best(t), parts=parts(t), longitudinal=longitudinal(t), shares=shares_at_84(t), corner_speed=corner_speed(runs))
    r["sources"] = sources(t, r["best"])
    timed = {(x.plan, x.mu_scale) for x in t.itertuples() if np.isfinite(x.gain) and x.plan != REF}
    r["sectors"] = sector_gain(runs, sorted(timed, key=lambda z: (z[1], z[0])))
    used = {(p, mu) for mu in MUS for p in r["best"][f"plan_{mu:g}"].dropna().unique() if p != REF}
    if used:
        r["failures"] = where_failed(runs, sorted(used, key=lambda z: (z[1], z[0])))
    out.mkdir(exist_ok=True)
    for k, d in r.items():
        d.to_csv(out / f"{k}.csv", index=False, float_format="%.4g")
    print(same_as_phase1(folder))
    if not a.no_figures:
        FIG.mkdir(parents=True, exist_ok=True)
        fig_cells(t, FIG / "step2a0_cells.png")
        fig_corners(r["shares"], FIG / "step2a0_corners.png")
        fig_frontier(r["frontier"], FIG / "step2a0_frontier.png")
    print("wrote", ", ".join(r))


if __name__ == "__main__":
    main()
