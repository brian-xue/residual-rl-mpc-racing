"""Do the reports of steps 1.5, 2A-0 and 2A-1 say what the generated tables say? Rebuilds the rows of their result tables and looks each one up.

    uv run python results/phase2/check_step2_reports.py            # check
    uv run python results/phase2/check_step2_reports.py --print    # show the rows, ready to paste
    uv run python results/phase2/check_step2_reports.py step2a1    # only one report
"""

import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
DOCS = HERE.parents[1] / "docs"
MPC, RL = "slip-mpc", ["slip-rl:0", "slip-rl:1", "slip-rl:2"]
P1, TEN, FOURTEEN = "v8.4_a4_b4", "v10_a4_b4", "v14_a4_b4"
row = lambda *cells: "|" + "".join(f" {c} |" if c != "" else " |" for c in cells)  # noqa: E731
out = {}


def add(report, table, *rows):
    out.setdefault(report, {}).setdefault(table, []).extend(rows)


def share(x):
    """Percent, without pretending that a few steps are none."""
    return "0" if x == 0 else "< 0.01%" if x < 0.01 else f"{x:.2g}%" if x < 1 else f"{x + 1e-9:.1f}%" if x < 10 else f"{x + 1e-9:.0f}%"


def secs(x):
    return "never" if not np.isfinite(x) else f"{x + 1e-9:.0f} s" if x >= 10 else f"{x + 1e-9:.1f} s"


# ------------------------------------------------------------------------------------------------ step 2A-1
def step2a1():
    rd = lambda n: pd.read_csv(HERE / f"step2a1_tables/{n}.csv")  # noqa: E731
    c, s = rd("criteria"), rd("scores")
    q = c[c.case == "exact"].set_index("estimator")
    real = ["noise low", "tires 5% softer", "tires 5% stiffer"]
    for e in ("constant", "innovation", "window", "classifier", "network", "lap", "lap, tires"):
        x, r = q.loc[e], c[(c.estimator == e) & c.case.isin(real)]
        fails = [n for n, k in enumerate(("screening", "no_long_errors", "used", "early"), 1) if not x[k]]
        later = [n for n, k in enumerate(("screening", "no_long_errors", "used", "early"), 1) if not r[k].all()]
        add("step2a1", "estimators, exact signals", row(e, f"{share(x.useful_08)} / {share(x.useful_10)}", f"{secs(x.reach_s_08)} / {secs(x.reach_s_10)}", "all met" if not fails else "fails " + ", ".join(map(str, fails)), "all met" if not later else "fails " + ", ".join(map(str, later))))
    names = {"exact": "Exact", "noise low": "Small noise", "tires 5% softer": "Small noise, tires 5% softer", "tires 5% stiffer": "Small noise, tires 5% stiffer", "noise medium": "Medium noise (not required)"}
    for case, label in names.items():
        z = s[(s.case == case) & (s.estimator == "lap, tires")].set_index("mu")
        add("step2a1", "lap, tires", row(label, f"{share(z.dangerous[0.6])} / {share(z.dangerous[0.65])}", f"{max(z.longest_s[0.6], z.longest_s[0.65]):.3g} s", f"{share(z.useful[0.8])} / {share(z.useful[1.0])}", f"{secs(z.reach_s_median[0.8])} / {secs(z.reach_s_median[1.0])}", f"{secs(z.reach_s_90[0.8])} / {secs(z.reach_s_90[1.0])}"))
    levels = [0.55, 0.6, 0.625, 0.65, 0.7, 0.75, 0.8, 0.875, 0.95, 1.0]
    for e in ("constant", "innovation", "network", "window", "lap", "lap, tires"):
        z = s[(s.case == "noise low") & (s.estimator == e)].set_index("mu")
        add("step2a1", "mean error", row(e, *[f"{z.mae[m]:.3f}" for m in levels]))
    m = rd("memory")
    for case in ("exact", "noise low"):
        z = m[(m.case == case)].pivot(index="memory_s", columns="mu", values="useful")
        add("step2a1", "memory", row({"exact": "Exact", "noise low": "Small noise"}[case], *[f"{z.loc[k, 0.8]:.0f} / {z.loc[k, 1.0]:.0f}%" for k in (1, 5, 10, 20, 40, np.inf)]))
    k = rd("tire_curve").set_index("share_of_peak")
    for u in (0.3, 0.5, 0.8):
        x = k.loc[u]
        add("step2a1", "tire curve", row(f"{100 * u:.0f}%", f"{x.below_linear_percent:.0f}%", f"{x.force_change_percent_for_10_percent_friction:.1f}%", f"{x.stiffness_error_percent_that_looks_the_same:.{0 if x.stiffness_error_percent_that_looks_the_same >= 10 else 1}f}%"))
    i = rd("information")
    i = i[i.plan == P1].groupby("where")[["time_share", "information_share"]].mean() * 100
    i.loc["straights"] = i.loc["straight"] + i.loc["braking, straight"]
    for w, label, n in (("braking in a corner", "Braking in a corner", 0), ("accelerating in a corner", "Accelerating in a corner", 0), ("steady corner", "Steady cornering", 0), ("straights", "Straights, braking on straights", 1)):
        add("step2a1", "where", row(label, f"{i.time_share[w]:.0f}%", f"{i.information_share[w]:.{n}f}%"))
    b = rd("time_to_estimate")
    b = b[(b.noise == "low") & (b.tires == "stiffness within 5%")].fillna(dict(seconds=np.inf, metres=np.inf)).groupby(["mu", "plan"])[["seconds", "metres"]].median()
    for mu in (0.6, 0.65, 0.8, 1.0):
        cell = lambda p: "not within a lap" if not np.isfinite(b.seconds[mu, p]) else f"{b.seconds[mu, p] + 1e-9:.0f} s, {b.metres[mu, p]:.0f} m"  # noqa: B023, E731
        add("step2a1", "best possible", row(f"{mu:.2f}", *[cell(p) for p in (P1, TEN, FOURTEEN)]))
    if (HERE / "step2a1_tables/criteria_val.csv").exists():
        v = rd("criteria_val")
        for case, label in names.items():
            a, b = (t[(t.case == case) & (t.estimator == "lap, tires")].iloc[0] for t in (c, v))
            add("step2a1", "validation", row(label, *[f"{share(z.dangerous_06)} / {share(z.dangerous_065)}" for z in (a, b)], *[f"{share(z.useful_08)} / {share(z.useful_10)}" for z in (a, b)], *[f"{secs(z.reach_s_08)} / {secs(z.reach_s_10)}" for z in (a, b)]))


# ------------------------------------------------------------------------------------------------ step 1.5
def step15():
    rd = lambda n: pd.read_csv(HERE / f"step15_tables/{n}.csv")  # noqa: E731
    name = {MPC: "SlipMPC", RL[0]: "s0", RL[1]: "s1", RL[2]: "s2"}
    e = rd("speed_effect").set_index(["group", "controller", "plan"])
    o = rd("overview").set_index(["plan", "controller"])
    cell = lambda x: f"{x.points:+.1f} [{x.lo:+.1f}, {x.hi:+.1f}] | {x.new} / {x.saved}"  # noqa: E731
    for c in (MPC, *RL):
        x = o.loc[(P1, c)]
        add("step15", "same push, faster plan", row(name[c], f"{100 * x.failed / (x.runs - x.no_reference):.1f}%", cell(e.loc[("all", c, TEN)]), cell(e.loc[("all", c, FOURTEEN)])))
    g, h = rd("gap").set_index(["seed", "plan"]), rd("gap_change").set_index(["seed", "plan"])
    for s in (*RL, "all seeds"):
        ch = lambda p: f"{h.points[s, p]:+.1f} [{h.lo[s, p]:+.1f}, {h.hi[s, p]:+.1f}]"  # noqa: B023, E731
        add("step15", "residual against SlipMPC", row(name.get(s, s), *[f"{g.gap[s, p]:.1f}" for p in (P1, TEN, FOURTEEN)], ch(TEN), ch(FOURTEEN)))

    z = rd("gap_by_kind").set_index(["kind", "level", "seed"])
    for k in ("side", "yaw"):
        for lv in ("mild", "moderate", "strong"):
            x = z.loc[(k, lv, "all seeds")]
            add("step15", "by kind and size", row(f"{k.capitalize()}, {lv}", *[" / ".join(f"{x[f'{c}_{v}']:.0f}" for v in ("8.4", "10", "14")) for c in ("slipmpc", "residual")], f"{x['gap_8.4']:.0f} → {x.gap_14:.0f}", f"{x.change:+.1f} [{x.lo:+.1f}, {x.hi:+.1f}]"))

    def by(t, key, order, label):
        t = t.assign(family=np.where(t.controller == MPC, "m", "r")).groupby([key, "family", "plan"])[["runs", "failed"]].sum()
        x = 100 * t.failed / t.runs
        for k in order:
            add("step15", f"by {key}", row(label(k), *[" / ".join(f"{x[k, f, p]:.0f}" for p in (P1, TEN, FOURTEEN)) for f in "mr"]))

    by(rd("by_friction"), "mu_scale", (0.6, 0.65, 0.8, 1.0), lambda k: f"Friction {k}")
    for pl, label in ((P1, "8.4 m/s"), (TEN, "10 m/s"), (FOURTEEN, "14 m/s")):
        for fam, cs in (("SlipMPC", [MPC]), ("residual", RL)):
            x = o.loc[[(pl, c) for c in cs]]
            j = lambda col, f: " / ".join(f.format(v) for v in x[col])  # noqa: B023, E731
            add("step15", "what became of the runs", row(f"{label}, {fam}", x.runs.sum(), x.no_reference.sum(), x.failed.sum(), x.not_recovered.sum(), x.recovered.sum(), j("recovery_s_median", "{:.2f}") + " s", j("recovery_s_95", "{:.1f}") + " s", j("time_lost_ms_mean", "{:.0f}") + " ms"))
    w = rd("by_speed")
    for name in w.faster.unique():
        z = w[w.faster == name].set_index("family")
        x = lambda f: f"{z.failed_ref[f]:.0f}% → {z.failed[f]:.0f}% | {z.points[f]:+.1f} [{z.lo[f]:+.1f}, {z.hi[f]:+.1f}]"  # noqa: B023, E731
        add("step15", "by speed difference", row(name[0].upper() + name[1:] + ("" if "same" in name else " m/s"), z.places.max(), x("SlipMPC"), x("residual")))
    t = rd("by_corner")
    t = t.assign(family=np.where(t.controller == MPC, "m", "r")).groupby(["track", "corner", "family", "plan"])[["runs", "failed"]].sum()
    x = (100 * t.failed / t.runs).unstack(["family", "plan"])
    for (tr, co), z in x.loc[(x["r", TEN] - x["r", P1]).sort_values(ascending=False).index[:5]].iterrows():
        add("step15", "corners with the largest rise", row(f"{tr} {co}", *[" / ".join(f"{z[f, p]:.0f}" for p in (P1, TEN, FOURTEEN)) for f in "mr"]))
    v = rd("severity").set_index(["plan", "family"])
    for pl, label in ((P1, "8.4 m/s"), (TEN, "10 m/s"), (FOURTEEN, "14 m/s")):
        for fam in ("SlipMPC", "residual"):
            x = v.loc[(pl, fam)]
            add("step15", "how hard it hits", row(f"{label}, {fam}", f"{100 * x.peak_dey:.0f} cm", f"{x.peak_dbeta:.2f} rad", f"{x.peak_dr:.1f} rad/s", f"{x.wall_min:.2f} m", f"{100 * x.use_front:.0f} / {100 * x.use_rear:.0f}%", f"{x.steer_limited:.1f}%", f"{x.accel_limited:.2f}%"))
    if (HERE / "step15_tables/p2_state_audit.csv").exists():
        u = rd("p2_state_audit").set_index(["controller", "quantile"])
        for col, label, unit in (("beside_the_line_cm", "Beside the line", "{:.1f} cm"), ("speed_off_plan", "Speed off the plan", "{:.2f} m/s"), ("course_mrad", "Course off the line", "{:.0f} mrad"), ("sideslip_mrad", "Sideslip differs by", "{:.0f} mrad"),
                                 ("yaw_rate", "Yaw rate differs by", "{:.2f} rad/s"), ("steering_mrad", "Steering angle differs by", "{:.0f} mrad"), ("steering_still_to_come_mrad", "Steering commanded but not yet done", "{:.0f} mrad"), ("last_residual_mrad", "Last steering correction", "{:.0f} mrad")):
            add("step15", "state audit", row(label, *[" / ".join(unit.format(u[col][f, q]).split(" ")[0] for q in (0.5, 0.95)) + " " + unit.split(" ")[1] for f in ("SlipMPC", "residual")]))
    if (HERE / "step15_tables/p2_in_motion.csv").exists():
        m = rd("p2_in_motion").set_index(["set", "plan", "controller"])
        for st, label in (("screened", "P2-screened"), ("raw", "P2-raw")):
            for pl, v in ((P1, "8.4"), (TEN, "10"), (FOURTEEN, "14")):
                x = m.loc[[(st, pl, c) for c in (MPC, *RL)]]
                j = lambda col: f"{x[col].iloc[0]} · " + "/".join(str(k) for k in x[col].iloc[1:])  # noqa: B023, E731
                add("step15", "P2 in motion", row(f"{label}, {v} m/s", j("failed_reset"), j("failed_motion"), j("only_reset"), j("only_motion"), f"{x.same.min():.1f}%"))


# ------------------------------------------------------------------------------------------------ step 2A-0
def plan_name(p):
    """c0.70_v10_x -> 70%, 10 m/s, harder braking: share of the grip in corners and top speed. Step 1 plans, with the Phase I corners: their speed."""
    if p == P1:
        return "Phase I"
    if p.startswith("v"):
        return f"{p.split('_')[0][1:]} m/s"
    s, v, *x = p.split("_")
    return f"{'fixed ' if s[0] == 'f' else ''}{100 * float(s[1:]):.0f}%, {v[1:]} m/s{', harder braking' if x else ''}"


def step2a0():
    rd = lambda n: pd.read_csv(HERE / f"step2a0_tables/{n}.csv")  # noqa: E731
    b, mus = rd("best"), ("0.6", "0.65", "0.8", "1")
    label = {"A, B, B': best fixed plan": "Nothing: best fixed plan", "D: corners know the friction": "Corner speed", "C: top speed knows the friction": "Top speed",
             "C, D, E: corners and top speed": "Corner speed and top speed", "C to F: all limits": "All limits"}
    of = lambda x, m: plan_name(x[f"plan_{m}"]) + (f" ({x[f'gain_{m}']:.1f}%)" if x[f"plan_{m}"] != P1 else "")  # noqa: E731
    for rules, fam in ((r, f) for r in ("all", "without P2-raw") for f in ("SlipMPC", "residual")):
        for name, text in label.items():
            x = b[(b.rules == rules) & (b.family == fam) & (b["set"] == name)].iloc[0]
            add("step2a0", f"best strategies, {fam}, rules: {rules}", row(text, *[of(x, m) for m in mus], f"{x.gain:.1f}%", x.d_screened, x.d_raw))
    s, gain = rd("shares"), lambda v: "–" if not np.isfinite(v) else f"{v:+.1f}%"
    for (mu, cap), q in s.groupby(["mu_scale", "cap"], sort=False):
        m, r = (q[q.family == f].iloc[0] for f in ("SlipMPC", "residual"))
        add("step2a0", "corner speed alone", row(mu, f"{100 * m.share:.0f}%" + (" (Phase I)" if m["plan"] == P1 else ""), f"{cap:.2f}", f"{gain(m.lap_gain)} / {gain(r.lap_gain)}", f"{m.unsafe} · {r.unsafe}", f"{m.screened} · {r.screened}", f"{m.raw} · {r.raw}"))
    c = rd("cells").set_index(["mu_scale", "plan", "family"])
    for mu in (0.6, 0.65, 0.8, 1.0):
        for p in (P1, TEN, "v12_a4_b4", FOURTEEN):
            m, r = c.loc[(mu, p, "SlipMPC")], c.loc[(mu, p, "residual")]
            add("step2a0", "top speed alone", row(mu, plan_name(p), f"{gain(m.lap_gain)} / {gain(r.lap_gain)}" if p != P1 else "", f"{m.screened} · {r.screened}", f"{m.raw} · {r.raw}"))
    for x in (z := rd("slip_limit").set_index(["mu_scale", "family"])).index.get_level_values(0).unique():
        m, r = z.loc[(x, "SlipMPC")], z.loc[(x, "residual")]
        add("step2a0", "slip limit", row(x, f"{m.cap:.1f}", f"{m.at_limit:.1f}", f"{m.plans_at_limit_percent:.0f}%", f"{100 * m.speed_share:.0f}%", f"{m.outside_95_cm:.0f} cm", f"{m.unsafe:.0f} of {m.laps:.0f}", f"{r.outside_95_cm:.0f} cm", f"{r.unsafe:.0f} of {r.laps:.0f}"))
    for x in rd("in_motion").itertuples():
        p, mu = x.cell.split("@")
        add("step2a0", "in motion", row(float(mu), plan_name(p), {"slip-mpc": "SlipMPC"}.get(x.controller, "s" + x.controller[-1]), f"{100 * x.failed_ref / x.pairs:.0f}%", f"{100 * x.failed / x.pairs:.0f}%", f"{x.points:+.1f} [{x.lo:.1f}, {x.hi:.1f}]"))
    v = rd("validation")
    for (rules, strategy, fam), q in v.groupby(["rules", "strategy", "family"], sort=False):
        add("step2a0", "validation", row(fam, {"all": "all"}.get(rules, rules), " / ".join(plan_name(p) for p in strategy.split(" / ")), f"{q.dev_gain.iloc[0]:.1f}%", f"{q.gain.min():.1f}%", "/".join(f"{k:+.0f}" for k in q.d_screened), "/".join(f"{k:+.0f}" for k in q.d_raw), "yes" if q.laps_ok.all() and (q.d_stints <= 0).all() else "no"))


REPORTS = {"step15": ("phase2_step15.md", step15), "step2a0": ("phase2_step2a0.md", step2a0), "step2a1": ("phase2_step2a1.md", step2a1)}

if __name__ == "__main__":
    bad = 0
    for name, (doc, build) in REPORTS.items():
        if (asked := [a for a in sys.argv[1:] if a in REPORTS]) and name not in asked:
            continue
        build()
        text = (DOCS / doc).read_text().replace("**", "")
        for table, rows in out[name].items():
            missing = [r for r in rows if r not in text]
            bad += len(missing)
            print(f"{name}, {table}: {len(rows) - len(missing)} of {len(rows)} rows found")
            for r in rows if "--print" in sys.argv else missing:
                print("   ", r)
    sys.exit(bool(bad))
