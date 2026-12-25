"""Do the reports of steps 1.5, 2A-0, 2A-1, 2B-0, 2B-1, 2C-0, 2C-1 and 5 say what the generated tables say? Rebuilds the rows of their result tables and looks each one up.

    uv run python results/phase2/check_step2_reports.py            # check
    uv run python results/phase2/check_step2_reports.py --print    # show the rows, ready to paste
    uv run python results/phase2/check_step2_reports.py step2a1    # only one report

Also checks the summary of Phase II, its section in docs/results.md, and the numbers of the final test in the README.
"""

import json
import pathlib
import re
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


def span(x):
    """From the smallest to the largest, or one number if they look the same."""
    lo, hi = f"{x.min():.1f}", f"{x.max():.1f}"
    return f"{lo}%" if lo == hi else f"{lo} to {hi}%"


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


    z = pd.read_csv(HERE / "step2a1_tables/projection.csv")
    z = z[z.rules != "without P2-raw"].groupby(["family", "rules", "estimator", "case"])[["oracle_percent", "first_percent", "later_percent"]].mean()
    for fam in ("SlipMPC", "residual"):
        for rules, est, text in (("all", "lap, tires", "the lower bound as a number"), ("all", "lap, tires, two levels", "only whether it is at least 0.75"), ("10 m/s on good roads", "lap, tires, two levels", "the same, and then only the top speed: 10 m/s")):
            for case, signals in (("exact", "exact"), ("noise low", "small noise")):
                x = z.loc[(fam, rules, est, case)]
                part = lambda v: f"{v:.1f}% ({100 * v / x.oracle_percent:.0f}%)"  # noqa: B023, E731
                add("step2a1", "projection", row({"residual": "Residual"}.get(fam, fam), text, signals, f"{x.oracle_percent:.1f}%", part(x.first_percent), part(x.later_percent)))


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
    z = rd("room")
    z = z[z["where"] == "straights and approaches"].set_index(["wall", "family", "plan"])
    for wall, text in (("towards the near wall", "Towards a wall closer than 35 cm"), ("away from it", "Away from that wall"), ("no near wall", "No wall that close on either side")):
        three = lambda fam, k: " / ".join(f"{z.loc[(wall, fam, p), k]:.0f}" for p in (P1, TEN, FOURTEEN))  # noqa: B023, E731
        add("step15", "near a wall", row(text, f"{z.loc[(wall, 'residual', P1), 'places']:.0f}", three("SlipMPC", "failed_percent"), three("residual", "failed_percent"), three("residual", "side_percent"), three("residual", "yaw_percent")))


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
    b, mus = rd("best").dropna(subset="plan_0.6"), ("0.6", "0.65", "0.8", "1")
    v = rd("validation")
    pick = lambda rules, fam, name: b[(b.rules == rules) & (b.family == fam) & (b["set"] == name)].iloc[0]  # noqa: E731
    FIXED, ANY, RISING, TWO, OFF = "A, B, B': best fixed plan", "C to F: all limits", "never lower on a better road", "two plans: up to 0.65, from 0.8", "without P2-raw"
    for rules, name, text in (("all", FIXED, "All rules, best fixed plan"), ("all", ANY, "All rules, friction known"), ("all", RISING, "All rules, friction known, never slower on a better road"), (OFF, FIXED, "Without P2-raw, best fixed plan"), (OFF, ANY, "Without P2-raw, friction known")):
        cells = []
        for fam in ("SlipMPC", "residual"):
            x = pick(rules, fam, name)
            q = v[(v.family == fam) & (v.strategy == " / ".join(x[f"plan_{m}"] for m in mus))]
            holds = q.passes.all() and (q.raw_ok.all() or rules == OFF)
            cells += [f"{x.gain + 1e-9:.1f}%", "not driven" if q.empty else f"{q.gain.min() + 1e-9:.1f}%" if holds else "fails"]
        add("step2a0", "result", row(text, *cells))
    of = lambda x, m: plan_name(x[f"plan_{m}"]) + (f" ({x[f'gain_{m}']:.1f}%)" if x[f"plan_{m}"] != P1 else "")  # noqa: E731
    four = lambda strategy: " / ".join(plan_name(p) for p in p4) if len(set(p4 := strategy.split(" / "))) > 1 else plan_name(p4[0]) + " on every road"  # noqa: E731
    label = {FIXED: "Nothing, best fixed plan", "C: top speed knows the friction": "Top speed", "D: corners know the friction": "Corner speed", ANY: "All limits", RISING: "All limits, never slower on a better road", TWO: "All limits, two plans only"}
    for rules, names in (("all", list(label)[1:]), (OFF, [FIXED, *list(label)[1:]])):
        for fam in ("SlipMPC", "residual"):
            for name in names:
                x = pick(rules, fam, name)
                add("step2a0", f"best strategies, rules: {rules}", row({"residual": "Residual"}.get(fam, fam), label[name], *[of(x, m) for m in mus], f"{x.gain + 1e-9:.1f}%", x.d_screened, x.d_raw))
    z = rd("level_best")
    for mu in (0.6, 0.65, 0.8, 1.0):
        y = z[(z.mu_scale == mu) & (z.among == "all plans")].set_index(["rules", "family"])
        cell = lambda k: plan_name(y.loc[k, "plan"]) + ("" if y.loc[k, "plan"] == P1 else f" ({y.loc[k, 'gain']:.1f}%)")  # noqa: B023, E731
        add("step2a0", "fastest plan per friction level", row(mu, *[cell((r, f)) for r in ("all", OFF) for f in ("SlipMPC", "residual")]))
    z = rd("sources").set_index(["rules", "family", "set"])
    for rules, name, text in (("all", RISING, "All rules, never slower on a better road"), ("all", ANY, "All rules, any plans"), (OFF, ANY, "Without P2-raw, any plans")):
        for fam in ("SlipMPC", "residual"):
            x = z.loc[(rules, fam, name)]
            add("step2a0", "sources", row({"residual": "Residual"}.get(fam, fam), text, *[f"{x[k] + 0.0:+.1f}" if abs(x[k]) >= 0.05 else "0" for k in ("top_speed", "corners", "together", "harder_braking")], f"{x.flying_laps + 1e-9:.1f}%"))
    s, gain = rd("shares"), lambda v: "–" if not np.isfinite(v) else f"{v:+.1f}%"
    for (mu, cap), q in s.groupby(["mu_scale", "cap"], sort=False):
        m, r = (q[q.family == f].iloc[0] for f in ("SlipMPC", "residual"))
        add("step2a0", "corner speed alone", row(mu, f"{100 * m.share:.0f}%" + (" (Phase I)" if m["plan"] == P1 else ""), f"{cap:.2f}", f"{gain(m.lap_gain)} / {gain(r.lap_gain)}", f"{m.unsafe} · {r.unsafe}", f"{m.screened} · {r.screened}", f"{m.raw} · {r.raw}"))
    for x in (z := rd("slip_limit").set_index(["mu_scale", "family"])).index.get_level_values(0).unique():
        m, r = z.loc[(x, "SlipMPC")], z.loc[(x, "residual")]
        add("step2a0", "slip limit", row(x, f"{m.cap:.1f}", f"{m.at_limit:.1f}", f"{m.plans_at_limit_percent:.0f}%", f"{100 * m.speed_share:.0f}%", f"{m.outside_95_cm:.0f} cm", f"{m.unsafe:.0f} of {m.laps:.0f}", f"{r.outside_95_cm:.0f} cm", f"{r.unsafe:.0f} of {r.laps:.0f}"))
    d = rd("all_draws").set_index(["mu_scale", "plan", "family"])
    more = lambda x, p: "" if p == P1 else f"{x.points:+.1f} [{x.lo:.1f}, {x.hi:.1f}]"  # noqa: E731
    for mu in (0.6, 0.65, 0.8, 1.0):
        for p in (P1, TEN, FOURTEEN):
            m, r = d.loc[(mu, p, "SlipMPC")], d.loc[(mu, p, "residual")]
            add("step2a0", "all starts", row(mu, plan_name(p), f"{m.failed_there} · {r.failed_there}", f"{m.failed_elsewhere} · {r.failed_elsewhere}", more(m, p), more(r, p)))
    who = lambda c: {"slip-mpc": "SlipMPC"}.get(c, "s" + c[-1])  # noqa: E731
    for (strategy, fam), q in rd("in_motion_strategies").groupby(["strategy", "family"], sort=False):
        if set(strategy.split(" / ")) != {P1}:
            g = v[(v.family == fam) & (v.strategy == strategy)].dev_gain.iloc[0]
            add("step2a0", "in motion", row({"residual": "Residual"}.get(fam, fam), four(strategy), f"{g + 1e-9:.1f}%", " / ".join(f"{100 * x.failed_ref / x.pairs:.0f}" for x in q.itertuples()) + "%", " / ".join(f"{x.points:+.1f} [{x.lo:.1f}, {x.hi:.1f}]" for x in q.itertuples())))
    for (strategy, fam), q in v.groupby(["strategy", "family"], sort=False):
        if set(strategy.split(" / ")) != {P1}:
            assert (q.controller.map(who) == (["SlipMPC"] if fam == "SlipMPC" else ["s0", "s1", "s2"])).all()
            bad = "" if fam == "SlipMPC" else " (" + ", ".join(who(c) for c in q.controller[~q.passes.astype(bool)]) + ")"
            ok = "yes" if q.passes.all() and q.raw_ok.all() else "all but P2-raw" if q.passes.all() else "**no**" + bad
            add("step2a0", "validation", row({"residual": "Residual"}.get(fam, fam), four(strategy), f"{q.dev_gain.iloc[0] + 1e-9:.1f}%", f"{q.gain.min() + 1e-9:.1f}%", "/".join(f"{k:+.0f}" for k in q.d_screened), "/".join(f"{k:+.0f}" for k in q.d_raw), ok))


# ------------------------------------------------------------------------------------------------ step 2B-0
def step2b0(folder=HERE / "step2b0_tables"):
    """today: the Phase I plan on the Phase I line; the plans ending in _r35 are on the new line."""
    rd = lambda n: pd.read_csv(folder / f"{n}.csv")  # noqa: E731
    fams = {"SlipMPC": [MPC], "Residual": RL}
    pace = lambda x: f"{abs(x):.1f}% {'faster' if x > 0 else 'slower'}"  # noqa: E731
    e, v = rd("controllers").set_index(["plan", "controller"]), rd("verdict").set_index(["plan", "family"])
    for fam, cs in fams.items():
        j = lambda p, k: "/".join(f"{x:.0f}" for x in e.loc[[(p, c) for c in cs], k])  # noqa: B023, E731
        keys = ("unsafe", "screened", "raw", "failed_stints")
        add("step2b0", "the rule", row(f"{fam}, today's Phase I", *[j(TEN, f"{k}_ref") for k in keys], "–", "–"))
        for p, text in ((TEN, "10 m/s, Phase I line"), (f"{P1}_r35", "8.4 m/s, new line"), (f"{TEN}_r35", "10 m/s, new line")):
            x = v.loc[(p, fam if fam == "SlipMPC" else "residual")]
            add("step2b0", "the rule", row(f"{fam}, {text}", *[j(p, k) for k in keys], pace(x.worst_gain), "yes" if x.passes else f"no: {x.fails}"))
    d = rd("by_place").set_index(["family", "where"])
    for w, text in (("fast, wall near", "Fast, wall within 35 cm in the next 10 m"), ("fast, no wall near", "Fast, no wall that near"), ("not faster", "Not faster than 8.4 m/s")):
        add("step2b0", "by place", row(text, f"{d.starts['SlipMPC', w]:.0f}", *[" / ".join(f"{d.loc[(f, w), p]:.0f}" for p in (P1, TEN, f"{TEN}_r35")) for f in ("SlipMPC", "residual")]))
    p = rd("pushes").set_index(["where", "comparison", "controller"])
    cell = lambda x: f"{x.points:+.1f} [{x.lo:+.1f}, {x.hi:+.1f}]"  # noqa: E731
    who = {MPC: "SlipMPC", RL[0]: "s0", RL[1]: "s1", RL[2]: "s2", "residual": "residual, all seeds"}
    for w, cs in (("straight and approach", (MPC, *RL)), ("corner", (MPC, "residual")), ("all five places", (MPC, "residual"))):
        for c in cs:
            x = {n: p.loc[(w, n, c)] for n in ("10 m/s on the Phase I line, against Phase I", "10 m/s on the new line, against Phase I", "new line instead of the Phase I line, at 10 m/s")}
            a, b, n = x.values()
            add("step2b0", "pushes", row(f"{w[0].upper() + w[1:]}, {who[c]}", f"{a.failed_ref:.1f}%", cell(a), cell(b), cell(n)))
    z = rd("push_endings").set_index(["kind", "family", "plan"])
    for k in ("side", "yaw"):
        for fam in ("SlipMPC", "residual"):
            add("step2b0", "how pushes end", row(f"{k.capitalize()}, {fam}", *[" / ".join(f"{x:.0f}" for x in z.loc[(k, fam, q), ["wall", "spin", "off the line or track"]]) + "%" for q in (P1, TEN, f"{TEN}_r35")]))
    x = rd("expectations").set_index("expectation")
    q = rd("pushes").query("where == 'straight and approach' and comparison == 'new line instead of the Phase I line, at 10 m/s' and controller != 'residual'").points
    for k, text, value in (("R1", "At 8.4 m/s, at most 0.5% slower", f"{x.value['R1']:.2f}% slower, slowest controller"), ("R2", "The residual meets the rule at 10 m/s", "all three seeds"), ("R3", "At least 80% of the avoided failures where the Phase I line is fast and near a wall", f"{x.value['R3']:.0f}%"),
                           ("R4", "Pushes on the straight and before the corner fail less often, by at least 1 point", f"{-q.max():.0f} to {-q.min():.0f} points, every interval below zero")):
        add("step2b0", "expectations", row(k, text, value, "yes" if x.shown[k] else "no"))


def step2b0_val(folder=HERE / "step2b0_val_tables"):
    """As step2b0, on the validation tracks."""
    rd = lambda n: pd.read_csv(folder / f"{n}.csv")  # noqa: E731
    new, fams = f"{TEN}_r35", {"SlipMPC": [MPC], "Residual": RL}
    e, v = rd("controllers").set_index(["plan", "controller"]), rd("verdict").set_index(["plan", "family"])
    keys = ("unsafe", "screened", "raw", "failed_stints")
    for fam, cs in fams.items():
        j = lambda p, k: "/".join(f"{x:.0f}" for x in e.loc[[(p, c) for c in cs], k])  # noqa: B023, E731
        add("step2b0_val", "the rule", row(f"{fam}, today's Phase I", *[j(TEN, f"{k}_ref") for k in keys], "–", "–"))
        for p, text in ((TEN, "10 m/s, Phase I line"), (new, "10 m/s, new line"), (f"{FOURTEEN}_r35", "14 m/s, new line")):
            x = v.loc[(p, fam if fam == "SlipMPC" else "residual")]
            add("step2b0_val", "the rule", row(f"{fam}, {text}", *[j(p, k) for k in keys], f"{abs(x.worst_gain):.1f}% {'faster' if x.worst_gain > 0 else 'slower'}", "yes" if x.passes else f"no: {x.fails}"))
    d = rd("by_place").set_index(["family", "where"])
    three = lambda x: " / ".join(f"{x[p]:.0f}" for p in (P1, TEN, new))  # noqa: E731
    for w, text in (("fast, wall near", "Fast, wall within 35 cm in the next 10 m"), ("fast, no wall near", "Fast, no wall that near"), ("not faster", "Not faster than 8.4 m/s")):
        add("step2b0_val", "by place", row(text, f"{d.starts['SlipMPC', w]:.0f}", *[three(d.loc[(f, w)]) for f in ("SlipMPC", "residual")]))
    d = rd("by_room").query("family == 'residual'").groupby(["near", "tracks"])[["starts", TEN, new]].sum()
    for w, text in (("wall near, new line has 35 cm", "Phase I line within 35 cm of a wall, new line not"), ("wall near on both lines", "Both lines within 35 cm of a wall"), ("no wall near", "No wall that near on the Phase I line")):
        add("step2b0_val", "by room", row(text, *[c for k in ("development", "validation") for c in (f"{d.starts[w, k]:.0f}", f"{d[TEN][w, k]:.0f} → {d[new][w, k]:.0f}")]))
    d = rd("by_track").query("set == 'raw'").set_index(["family", "track"])
    for n in d.loc["residual"].index:
        add("step2b0_val", "by track", row(n.replace("BrandsHatch", "Brands Hatch"), *[three(d.loc[(f, n)]) for f in ("SlipMPC", "residual")]))
    cell, who = lambda x: f"{x.points:+.1f} [{x.lo:+.1f}, {x.hi:+.1f}]", {MPC: "SlipMPC", RL[0]: "s0", RL[1]: "s1", RL[2]: "s2", "residual": "residual, all seeds"}  # noqa: E731
    against = ("10 m/s on the Phase I line, against Phase I", "10 m/s on the new line, against Phase I", "new line instead of the Phase I line, at 10 m/s")
    for kind, p in (("All", rd("pushes")), *((k.capitalize(), rd("push_by_kind").query("kind == @k")) for k in ("side", "yaw"))):
        p = p.set_index(["comparison", "controller"])
        for c in (MPC, *RL, "residual") if kind == "All" else (MPC, "residual"):
            x = [p.loc[(n, c)] for n in against]
            add("step2b0_val", "pushes", row(f"{kind}, {who[c]}", f"{x[0].failed_ref:.1f}%", *map(cell, x)))
    z = rd("push_endings").set_index(["kind", "family", "plan"])
    for k in ("side", "yaw"):
        for fam in ("SlipMPC", "residual"):
            add("step2b0_val", "how pushes end", row(f"{k.capitalize()}, {fam}", *[" / ".join(f"{x:.0f}" for x in z.loc[(k, fam, q), ["wall", "spin", "off the line or track"]]) + "%" for q in (P1, TEN, new)]))
    c = rd("counts").query("set == 'raw'").set_index(["tracks", "controller"])
    for a in (MPC, *RL):
        x, y = c.loc[("development", a)], c.loc[("validation", a)]
        add("step2b0_val", "all ten tracks", row({MPC: "SlipMPC"}.get(a, f"Residual {who[a]}"), three(x), three(y), three(x + y)))
    x = rd("expectations").set_index("expectation")
    q = rd("pushes").query("comparison == @against[2] and controller != 'residual'").points
    drop, u = e.raw[TEN] - e.raw[new], rd("unsafe").query("runs == 'laps' and plan == @new and controller == @MPC")
    at = " and ".join(sorted({f"{t} {s}" for t, s in zip(u.track, u.fail_sector)}))
    for k, text, value in (("V1", "The residual meets the rule at 10 m/s", "/".join(f"{e.raw[new, c]:.0f}" for c in RL) + " failed raw starts, at most " + "/".join(f"{e.raw_ref[new, c] + 6:.0f}" for c in RL)),
                           ("V2", "The line is the reason: every seed fails less often than on the Phase I line, at least 80% of it at fast places near a wall", "/".join(f"{drop[c]:.0f}" for c in RL) + f" fewer, {x.value['V2']:.0f}% of it at fast places near a wall"),
                           ("V3", "Pushes on the straight and before the corner fail less often, by at least 1 point", f"{-q.max():.0f} to {-q.min():.0f} points, every interval below zero"), ("V4", "SlipMPC does not meet the rule, because of unsafe laps", f"{x.value['V4']:.0f} more unsafe laps, all at {at}")):
        add("step2b0_val", "expectations", row(k, text, value, "yes" if x.shown[k] else "no"))


def step2b1():
    d = pd.read_csv(HERE / "step2b1_tables/geometry.csv")
    base = d[d.line == "L0"].set_index("track")
    sign = lambda x, n: "0" if round(x, n) == 0 else f"{x:+.{n}f}".replace("-", "−")  # noqa: E731

    def cells(value, n=0, unit="", rel=False, first=True):
        """One cell per line: lowest to highest of the ten tracks."""
        z = []
        for x in ("L0", "L1", "L2"):
            v = value(d[d.line == x].set_index("track"))
            f = (lambda q: sign(q, n)) if rel else (lambda q: "0" if q == 0 else f"{q:.{n}f}")  # noqa: E731
            z.append("" if x == "L0" and not first else f(v.min()) + unit if f(v.min()) == f(v.max()) else f"{f(v.min())} to {f(v.max())}{unit}")
        return z

    against = lambda k: lambda x: 100 * (x[k] / base.loc[x.index, k] - 1)  # noqa: E731
    add("step2b1", "geometry",
        row("Least room", *cells(lambda x: 100 * x.room_min, unit=" cm")), row("Room, 5th percentile of the lap", *cells(lambda x: 100 * x.room_p5, unit=" cm")),
        row("Share of the lap with less than 35 cm", *cells(lambda x: 100 * x.short_share, 1, "%")),
        row("Shift from L0, mean", *cells(lambda x: 100 * x.shift_mean, unit=" cm", first=False)), row("Shift from L0, largest", *cells(lambda x: 100 * x.shift_max, unit=" cm", first=False)),
        row("Length", *cells(against("length_m"), 2, "%", True, False)), row("Curvature, median (1/m)", *cells(lambda x: x.kappa_p50, 3)), row("Curvature, 99th percentile", *cells(against("kappa_p99"), 1, "%", True, False)),
        row("Curvature, highest", *cells(against("kappa_max"), 1, "%", True, False)), row("Turning, whole lap", *cells(against("turning_rad"), 1, "%", True, False)),
        row("Change of curvature along the line, rms", *cells(against("dkappa_rms"), 1, "%", True, False)), row("Change of curvature, largest", *cells(against("dkappa_max"), 1, "%", True, False)),
        row("Curvature peaks, more or fewer", *cells(lambda x: x.bends - base.loc[x.index, "bends"], 0, "", True, False)))
    for w, label in (("dev", "Development"), ("val", "Validation")):
        for x in ("L0", "L1", "L2"):
            z = d[(d.line == x) & (d.set == w)].set_index("track")
            add("step2b1", "planned gain", row(f"{label}, {x}", *["–" if (x, p) == ("L0", "v8.4") else sign((100 * (1 - z[f"time_{p}"] / base.loc[z.index, "time_v8.4"])).mean(), 1) + "%" for p in ("v8.4", "v10", "v12", "v14")]))


    if (HERE / "step2b1_tables/verdict.csv").exists():
        step2b1_results()


def pm(x, n=1):
    """With a sign, a real minus and no "-0.0"."""
    return f"{0:.{n}f}" if round(x, n) == 0 else f"{x:+.{n}f}".replace("-", "−")


def step2b1_results():
    rd = lambda n: pd.read_csv(HERE / f"step2b1_tables/{n}.csv")  # noqa: E731
    e, v, sets = rd("controllers"), rd("verdict"), {"dev": "development", "val": "validation"}
    fams, keys, names = {"SlipMPC": [MPC], "residual": RL}, ("unsafe", "screened", "raw", "failed_stints"), {"SlipMPC": "SlipMPC", "residual": "Residual"}
    line_of = lambda p: "L1" if p.endswith("_r35") else "L2" if p.endswith("_g35") else "L0"  # noqa: E731
    for w in [w for w in sets if w in set(e.set)]:
        z, r = e[e.set == w].set_index(["family", "line", "speed", "controller"]), v[v.set == w].set_index(["family", "line", "speed"])
        for fam, cs in fams.items():
            j = lambda x, y, k: "/".join(f"{z.loc[(fam, x, y, c), k]:.0f}" for c in cs)  # noqa: B023, E731
            add("step2b1", f"the rules, {sets[w]}", row(f"{names[fam]}, today's Phase I", *[j("L0", 8.4, k) for k in keys], "–", "–", "–"))
            for (f, x, y), q in r.iterrows():
                if f == fam:
                    yaw = "/".join(pm(z.loc[(fam, x, y, c), "more_yaw"], 0) for c in cs)
                    add("step2b1", f"the rules, {sets[w]}", row(f"{names[fam]}, {x}, {y:g} m/s", *[j(x, y, k) for k in keys], f"{pm(q.worst_gain)}%", "yes" if q.meets else f"no: {q.fails}", yaw))
    if (HERE / "step2b1_tables/hypotheses.csv").exists():
        step2b1_both_sets(rd, v, names, line_of)


def step2b1_both_sets(rd, v, names, line_of):
    """Tables that need both sets of tracks."""
    lines, both, rl = ("L0", "L1", "L2"), ("dev", "val"), lambda d: d[d.family == "residual"]
    r = v.set_index(["set", "family", "line", "speed"])
    for fam in names:
        for x in lines:
            cell = [" / ".join("yes" if r.meets[w, fam, x, y] else "no" for w in both) + f" ({pm(r.worst_gain['dev', fam, x, y])} / {pm(r.worst_gain['val', fam, x, y])}%)" for y in (10.0, 12.0, 14.0)]
            add("step2b1", "verdicts", row(f"{names[fam]}, {x}", *cell))
    f = rd("first_broken").set_index(["set", "family", "line"])
    for fam in names:
        for w, label in zip(both, ("development", "validation")):
            q = [f.loc[(w, fam, x)] for x in lines]
            add("step2b1", "first broken", row(f"{names[fam]}, {label}", *["nothing up to 14 m/s" if pd.isna(z.first_broken_at) else f"{z.first_broken_at:g} m/s: {z.first_broken}" for z in q]))
    e, q = rd("controllers"), pd.concat([rd(f"{w}_pushes") for w in both], ignore_index=True)
    e = e.assign(starts=e.set.map({"dev": 400, "val": 600})).groupby(["family", "speed", "line"])[["starts", "raw", "screened"]].sum()
    q = q[q["where"] == "straight and approach"]
    q = q[q.controller.isin(["slip-mpc", "residual"])].assign(family=q.controller.map({"slip-mpc": "SlipMPC", "residual": "residual"}), failed=q.failed * q.runs / 100).groupby(["kind", "family", "speed", "line"])[["runs", "failed"]].sum()  # the table holds percent
    for fam in names:
        for y in (8.4, 10.0, 12.0, 14.0):
            starts = [" → ".join(f"{100 * e.loc[(fam, y, x), k] / e.loc[(fam, y, x), 'starts']:.1f}" for x in lines) for k in ("raw", "screened")]
            pushed = [" → ".join(f"{100 * q.loc[(k, fam, y, x), 'failed'] / q.loc[(k, fam, y, x), 'runs']:.1f}" for x in lines) for k in ("side", "yaw")]
            add("step2b1", "lines at the same speed", row(f"{names[fam]}, {y:g} m/s", *starts, *pushed))
    z = rd("steps_together")
    for st, g in z.groupby("step", sort=False):
        g = g.set_index("kind")
        add("step2b1", "steps together", row(st.replace("->", "→") + " m/s", f"{pm(g.gain.iloc[0])}%", *[f"{pm(g.points[k])} [{pm(g.lo[k])}, {pm(g.hi[k])}]" for k in g.index]))
        add("step2b1", "price", row(st.replace("->", "→") + " m/s", *[f"{g.price[k]:.2f}" for k in g.index]))
    d = pd.concat([rd(f"{w}_by_room") for w in both], ignore_index=True)
    order = {"35 cm on L1 and L2": "35 cm on L1 and L2, less on L0", "35 cm on L2 only": "35 cm on L2 only", "35 cm on every line": "35 cm on every line", "no wall within reach": "no wall within 1.5 m"}
    for kind in ("P2-raw", "yaw pushes"):
        q = rl(d)[(rl(d).kind == kind) & (rl(d).speed == 12)].groupby(["where", "line"])[["runs", "failed", "wall"]].sum()
        for k, label in order.items():
            if (k, "L0") in q.index:
                add("step2b1", f"where, {kind}", row(label, f"{q.runs[k, 'L0']:,}", *[f"{q.failed[k, x]:,} ({q.wall[k, x]:,})" for x in lines]))
    q = pd.concat([rd(f"{w}_avoided") for w in both], ignore_index=True)
    q = q[(q.a.map(line_of) == "L0") & (q.b.map(line_of) == "L2")].assign(speed=lambda x: x.a.str.extract(r"v([\d.]+)_")[0].astype(float))
    for kind, g in q.groupby("kind", sort=False):
        t = g.groupby("family")[["safe", "spin", "avoided"]].sum()
        y = rl(g).groupby("speed")[["safe", "avoided"]].sum()
        add("step2b1", "avoided", row(kind.capitalize(), *[f"{t.avoided[k]:,}: {100 * t.safe[k] / t.avoided[k]:.0f}% safe, {100 * t.spin[k] / t.avoided[k]:.0f}% spin" for k in names], " / ".join(f"{100 * a / b:.0f}" for a, b in zip(y.safe, y.avoided)) + "%"))
    k = {w: rl(rd(f"{w}_sector_kinds")).set_index(["line", "speed"]) for w in both}
    for x in lines:
        add("step2b1", "sectors, both", row(x, *[" / ".join(f"{pm(k[w].straight[x, y])}, {pm(k[w].corner[x, y])}" for w in both) for y in (10.0, 12.0, 14.0)]))
    k = {w: rl(rd(f"{w}_straights")).set_index(["line", "speed"]) for w in both}
    for y in (8.4, 10.0, 12.0, 14.0):
        add("step2b1", "straights", row(f"{y:g} m/s", *[f"{k['dev'].loc[('L2', y), c]:{n}} / {k['val'].loc[('L2', y), c]:{n}}" for c, n in (("reaches_top_percent", ".0f"), ("v_max", ".1f"), ("braking_begins_m", ".0f"), ("v_corner_entry", ".1f"))]))
    pretty = lambda t: re.sub(r"(?<![\w.])-(?=\d)", "−", t.replace("->", "→")).replace("dev:", "development:").replace("val:", "validation:").replace("(dev,", "(development,")  # noqa: E731
    for x in rd("hypotheses").itertuples():
        add("step2b1", "hypotheses", row(x.hypothesis, pretty(x.value), "yes" if x.shown else "no"))


C0_Y = {"Y1": "The grip and the steering are enough", "Y2": "The time to act is short", "Y3": "Braking adds little", "Y4": "The controller lacks steering speed, not angle",
        "Y5": "The line with room does not make the car less stable", "Y6": "A simple rule is not enough", "Y7": "The friction need not be known"}  # short forms of the protocol
C0_G = (0.03, 0.06, 0.1, 0.0, 0.05)  # [s] gain of the five forms of the rule, configs/phase2_step2c0.yaml


def step2c0():
    have = lambda n: (HERE / f"step2c0_tables/{n}.csv").exists()  # noqa: E731
    rd = lambda n: pd.read_csv(HERE / f"step2c0_tables/{n}.csv", keep_default_na=False, na_values=[""])  # noqa: E731
    fams, names = ("SlipMPC", "residual"), {"SlipMPC": "SlipMPC", "residual": "Residual"}
    ends = ("safe", "wall", "spin", "far from the line", "off track")
    label = {"safe": "Safe", "wall": "Wall", "spin": "Spin", "far from the line": "Far from the line", "off track": "Off the track"}
    if have("features"):
        d = rd("features")
        d = d[(d.line == "L1") & d.speed.notna()]
        for how in ("safe", "failed"):
            for fam in fams:
                z = d[(d.family == fam) & (d.how == how)]
                w = lambda k: (z[k] * z.runs).sum() / z.runs.sum()  # noqa: E731, B023
                add("step2c0", "at the limit", row(f"{names[fam]}, {how}", f"{z.runs.sum():,.0f}", *[f"{w(k):.0f}%" for k in ("rear_full", "front_full", "steer_angle_limit", "steer_rate_limit", "mpc_slack", "swings_0", "swings_1")], f"{100 - w('swings_0') - w('swings_1'):.0f}%"))
        for fam in fams:
            z = d[(d.family == fam) & (d.how == "failed")].set_index("speed")
            add("step2c0", "how it fails, by speed", row(names[fam], *[f"{z.swings_0[v]:.0f}%" for v in (8.4, 10.0, 12.0, 14.0)], *[f"{z.fail_t[v]:.2f} s" for v in (8.4, 10.0, 12.0, 14.0)]))
    if have("timeline_all"):
        d = rd("timeline_all").set_index(["family", "how", "k"])
        for how in ("safe", "failed"):
            for fam in fams:
                add("step2c0", "yaw moment", row(f"{names[fam]}, {how}", *[f"{d.moment[fam, how, k]:.1f} / {d.moment_best[fam, how, k]:.1f}" for k in ((2, 3) if how == "safe" else (2, 3, 4, 5, 6))], *(("", "", "") if how == "safe" else ())))
                add("step2c0", "what the MPC does not expect", row(f"{names[fam]}, {how}", *[pm(d.miss_tires[fam, how, k]) for k in (2, 3, 4, 5, 6)]))
    if have("before"):
        d = rd("before").set_index(["split", "value", "family"])
        for v, t in (("straight", "Middle of the straight"), ("approach", "10 m before the corner")):
            add("step2c0", "before the push", row(t, *[f"{d.failed['place', v, f]:.0f}%" for f in fams]))
        for v, t in (("False", "Up to 25% of the rear grip in use when it comes"), ("True", "More than 25%")):
            add("step2c0", "before the push", row(t, *[f"{d.failed['more than 25% of the rear grip in use', v, f]:.0f}%" for f in fams]))
    if have("separation"):
        d = rd("separation").pivot(index="signal", columns="k", values="percent")
        for k, t in (("rotation", "Extra yaw rate"), ("sideslip", "Sideslip"), ("rear", "Slip angle, rear"), ("front", "Slip angle, front"), ("use_r", "Grip used, rear"), ("use_f", "Grip used, front"), ("slack_max", "Slack of the MPC"), ("counter", "Wheels against the rotation"), ("sideways", "Distance from the line"), ("clearance", "Distance to the wall")):
            add("step2c0", "what tells first", row(t, *[f"{d.loc[k, i]:.0f}" for i in (1, 2, 3, 4, 5, 6)]))
    if have("changes"):
        d = rd("changes")
        d = d[(d.kind == "yaw") & (d.a == "L0") & (d.b == "L1")]
        for fam in fams:
            m = d[d.family == fam].pivot_table(index="how_a", columns="how_b", values="runs", aggfunc="sum", fill_value=0).reindex(index=ends, columns=ends, fill_value=0).astype(int)
            add("step2c0", f"endings, {names[fam]}", *[row(label[a], f"{m.loc[a].sum():,}", *[f"{m.loc[a, b]:,}" for b in ends]) for a in ends])
        w = d[d.how_a == "wall"].pivot_table(index=["family", "speed"], columns="how_b", values="runs", aggfunc="sum", fill_value=0).reindex(columns=ends, fill_value=0)
        for fam in fams:
            for v in (8.4, 10.0, 12.0, 14.0):
                x = w.loc[(fam, v)]
                add("step2c0", "after a wall hit on L0", row(f"{names[fam]}, {v:g} m/s", f"{x.sum():.0f}", *[f"{100 * x[b] / x.sum():.0f}%" for b in ("safe", "wall", "spin")], f"{100 * (x['far from the line'] + x['off track']) / x.sum():.0f}%"))
    if have("stability"):
        d = rd("stability")
        for q in d[(d.kind == "yaw") & (d.a == "L0") & (d.b == "L1")].itertuples():
            who = names[q.family] + ("" if pd.isna(q.speed) else f", {q.speed:g} m/s")
            add("step2c0", "spins with and without walls", row(who, f"{q.runs:,}", f"{q.spins_how_a:,} → {q.spins_how_b:,}", f"{pm(q.points_how)} [{pm(q.lo_how)}, {pm(q.hi_how)}]", f"{q.spins_open_a:,} → {q.spins_open_b:,}", f"{pm(q.points_open)} [{pm(q.lo_open)}, {pm(q.hi_open)}]", f"{q.of_these_open_spin} of {q.wall_to_spin}"))
    if have("open"):
        d = rd("open")
        g = d[d.kind == "yaw"].groupby(["family", "line"])[["runs", "wall", "wall_to_safe", "wall_to_spin", "wall_to_far from the line", "wall_to_off track"]].sum()
        for fam in fams:
            for x in ("L0", "L1", "L2"):
                q = g.loc[(fam, x)]
                add("step2c0", "wall hits driven on without the wall", row(f"{names[fam]}, {x}", f"{q.wall:,.0f} of {q.runs:,.0f}", *[f"{100 * q[k] / q.wall:.0f}%" for k in ("wall_to_safe", "wall_to_spin")], f"{100 * (q['wall_to_far from the line'] + q['wall_to_off track']) / q.wall:.0f}%"))
    est = rd("for_all")[lambda d: d.family == "all"].set_index("kind") if have("for_all") else None  # weighted: for all failed pushes on L1, not only the drawn ones
    w = lambda k: f"{est.percent[k]:.0f}% [{est.lo[k]:.0f}, {est.hi[k]:.0f}]"  # noqa: E731
    if have("together"):
        d = rd("together").set_index(["family", "a", "b"])
        for fam in fams:
            for x, y in (("wall", "safe"), ("wall", "wall"), ("wall", "spin"), ("spin", "spin"), ("safe", "safe")):
                q = d.loc[(fam, x, y)]
                two = lambda c, n: f"{pm(q[c + '_a'], n).lstrip('+')} / {pm(q[c + '_b'], n).lstrip('+')}"  # noqa: B023, E731
                add("step2c0", "the same push on both lines", row(f"{names[fam]}: {x} → {y}", f"{q.pushes:,.0f}", f"{q.both:.2f} s", f"{100 - q.parted:.0f}%", two("sideslip", 2), two("rotation", 1), two("use_r", 2)))
    if have("limits"):
        d = rd("limits").set_index(["limit", "family"])
        text = dict(instant="No delay and no rate limit", delay="No steering delay (20 ms)", rate="No steering rate limit (3.2 rad/s)", friction="Full friction", walls="No walls", angle="0.8 instead of 0.42 rad of steering angle") | {"slip limits": "MPC slip limits scaled by the true friction"}
        for k, t in text.items():
            if (k, "all") in d.index:
                x = d.loc[(k, "all")]
                add("step2c0", "limits", row(t, f"{x['count']:.0f} ({x.percent:.0f}% [{x.lo:.0f}, {x.hi:.0f}])", w(f"no limit: {k}"), *[f"{100 * d['count'][k, f] / d.n[k, f]:.0f}%" for f in fams], f"{x.lost:.0f} of {x.neighbours:.0f}"))
    if have("families") and have("search"):
        d, s = rd("families").set_index(["kind", "family"]), rd("search")
        s = s[s["assume"] == -1].set_index(["channels", "instant", "first", "family"])
        for k, t in (("R0", "R0, tiny random changes"), ("R1", "R1, steering pulse"), ("R2", "R2, braking"), ("throttle", "Accelerating (extra)"), ("R3", "R3, pulse and braking")):
            x = d.loc[(k, "all")]
            add("step2c0", "interventions", row(t, f"{x.tries:.0f}", f"{x['count']:.0f} ({x.percent:.0f}% [{x.lo:.0f}, {x.hi:.0f}])", w(k), *[f"{d.percent[k, f]:.0f}%" for f in fams], f"{x.of_16:.0f}%"))
        for ch, t in (("steer", "R4, search with steering"), ("both", "R4, search with both")):
            x = s.loc[(ch, False, 1, "all")]
            add("step2c0", "interventions", row(t, "search", f"{x['count']:.0f} ({x.percent:.0f}% [{x.lo:.0f}, {x.hi:.0f}])", w(f"search_{ch}"), *[f"{s.percent[ch, False, 1, f]:.0f}%" for f in fams], ""))
        x = rd("unions")[lambda d: d.kind.isin(["steering", "anything"])].set_index(["kind", "family"])
        for k, t in (("steering", "**Any of them with steering alone**"), ("anything", "**Any of them**")):
            q = x.loc[(k, "all")]
            add("step2c0", "interventions", row(t, "", f"{q['count']:.0f} ({q.percent:.0f}% [{q.lo:.0f}, {q.hi:.0f}])", w(k), *[f"{x.percent[k, f]:.0f}%" for f in fams], ""))
        late = rd("delay") if have("delay") else pd.DataFrame(columns=["family", "first", "percent"])
        late = late[late.family == "all"].set_index("first")
        for k in (-4, -2, 0, 1, 2, 3, 4, 6, 8):
            x = s.loc[("both", False, k, "all")]
            st = f"{s.percent['steer', False, k, 'all']:.0f}%" if ("steer", False, k, "all") in s.index else ""
            ru = f"{late.percent[k]:.0f}%" if k in late.index else ""
            add("step2c0", "timing", row(f"{50 * k:g} ms".replace("-", "−"), f"{x['count']:.0f} ({x.percent:.0f}% [{x.lo:.0f}, {x.hi:.0f}])", *[f"{s.percent['both', False, k, f]:.0f}%" for f in fams], st, ru))
        groups = [("8.4 m/s", "8.4 m/s"), ("10 m/s", "10 m/s"), ("12 m/s", "12 m/s"), ("14 m/s", "14 m/s"), ("friction 0.6", "Friction 0.6"), ("friction 0.65", "Friction 0.65"), ("friction 0.8", "Friction 0.8"), ("friction 1", "Friction 1.0")]
        for g, t in groups:
            add("step2c0", "search by group", row(t, f"{s.n['steer', False, 1, g]:.0f}", *[f"{s.percent[k + (g,)]:.0f}%" for k in (("steer", False, 1), ("both", False, 1), ("both", False, 2), ("both", False, 4), ("steer", True, 1))]))
        z = rd("search")
        z = z[(z.channels == "steer") & ~z.instant & (z["first"] == 2)].set_index(["assume", "family"])
        for g, t in (("friction 0.6", "0.6"), ("friction 0.65", "0.65"), ("friction 0.8", "0.8"), ("friction 1", "1.0"), ("all", "All")):
            add("step2c0", "what a car can know", row(t, f"{z.n[-1, g]:.0f}", *[f"{z.first_try[m, g]:.0f}" for m in (-1, 0.6, 1.0)]))
    if (HERE / "step2c0/friction.csv.gz").exists():
        d = pd.read_csv(HERE / "step2c0/friction.csv.gz")
        t = d.pivot_table(index="mu_scale", columns="wrong_by", values="saved", aggfunc="mean", margins=True, margins_name="All")
        for m in t.index:
            add("step2c0", "friction wrong by a little", row(m if m == "All" else f"{m:g}" if m != 1 else "1.0", d[d.mu_scale == m].case.nunique() if m != "All" else d.case.nunique(), *[f"{100 * t.loc[m, x]:.0f}%" for x in (-0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05)]))
    if have("skid"):
        d = rd("skid")[lambda x: x.friction == "all"].set_index(["signals", "stiffness", "seen_until"])
        for sig, st, t in (("exact signals", 1.0, "Exact signals"), ("small noise", 1.0, "Small noise"), ("small noise", 0.95, "Small noise, tires 5% stiffer than assumed"), ("small noise", 1.05, "Small noise, tires 5% softer than assumed"), ("medium noise", 1.0, "Medium noise")):
            add("step2c0", "the skid tells the friction", row(t, *[f"{d[c][sig, st, u]:.3f}" if d[c][sig, st, u] else "0" for u in (0.15, 0.2) for c in ("median_abs", "p90_abs")]))
    if have("braking"):
        for q in rd("braking").sort_values("accel", ascending=False).itertuples():
            add("step2c0", "braking with a pulse", row(f"{-q.accel:g} m/s²", f"{q.without:.1f}%", f"{q.with_:.1f}%", f"{pm(q.points)} [{pm(q.lo)}, {pm(q.hi)}]", f"{q.any_without} → {q.any_with} of {q.cases}"))
    if have("edge"):
        d = rd("edge").set_index(["bin", "road"])
        for b in ("up to 3.5", "3.5 to 4", "4 to 4.5", "above 4.5"):
            x, y = d.loc[(b, "slippery")], d.loc[(b, "good")]
            add("step2c0", "edge", row(b[0].upper() + b[1:] + " rad/s", f"{x.runs + y.runs:,.0f}", f"{x.failed:.0f}%", f"{y.failed:.0f}%", f"{x.steering:.0f} of {x.drawn:.0f}", f"{y.steering:.0f} of {y.drawn:.0f}"))
    if have("reasons"):
        d = rd("reasons")
        order = ["unstable: small random changes save it", "other steering would have done", "steering and braking would have done", "only with faster steering", "only at the push itself", "only before the push", "not found"]
        for k in order:
            z = d[d.reason == k]
            add("step2c0", "reasons", row(k[0].upper() + k[1:], len(z), *[int((z.family == f).sum()) for f in fams], *[int((z.stratum_speed == v).sum()) for v in (8.4, 10.0, 12.0, 14.0)]))
    if (HERE / "step2c0/rule.csv.gz").exists() and have("rule"):
        d, z = pd.read_csv(HERE / "step2c0/rule.csv.gz", keep_default_na=False), rd("rule").drop_duplicates("rule").set_index("rule")
        d["good"] = d.saved.where(d.role == "failed", d.failure == "").astype(bool)
        mu = pd.read_csv(HERE.parents[1] / "benchmarks/phase2_step2c0/cases.csv", keep_default_na=False).set_index("case").mu_scale
        for i, g in d.assign(mu=d.case.map(mu)).groupby("rule"):
            f, n = g[g.role == "failed"], g[g.role == "safe"]
            base = {"own": "the controller's steering", "line": "wheels where the car is moving"}[z.base[i]]
            extra = {0.0: "", 0.03: ", + 0.03 s", 0.05: ", + 0.05 s", 0.06: ", + 0.06 s", 0.1: ", + 0.1 s"}[C0_G[i % 5]]
            add("step2c0", "the settings of the rule", row(base[0].upper() + base[1:] + extra, "no" if pd.isna(z.accel[i]) else "yes", f"{f.good.sum()} ({100 * f.good.mean():.0f}%)", w(f"rule {i}"), *[f"{100 * f[f.mu == m].good.mean():.0f}%" for m in (0.6, 0.65, 0.8, 1.0)], f"{(~n.good).sum()} ({100 * (~n.good).mean():.0f}%)"))
    if have("rule_all"):
        d = rd("rule_all")
        z = d[(d.family == "all") | (d.speed == "all")]
        for q in pd.concat([z[(z.kind == k) & (z.braking == b)] for k in ("yaw", "side") for b in (False, True)]).itertuples():
            who = "all" if q.family == "all" else names[q.family]
            add("step2c0", "the rule on every push", row(f"{q.kind.capitalize()} pushes, {who}, {'with' if q.braking else 'without'} braking", f"{q.runs:,}", f"{q.failed_before:,} → {q.failed_with:,}", f"{pm(-q.removed, 0)}%", f"{q.saved:,}", f"{q.new:,}", f"{pm(q.points)} [{pm(q.lo)}, {pm(q.hi)}]"))
        z = d[(d.kind == "yaw") & ~d.braking & (d.family != "all") & (d.speed != "all")].assign(speed=lambda x: x.speed.astype(float)).set_index(["family", "speed"])
        y = rd("changes")[lambda x: (x.kind == "yaw") & (x.a == "L0") & (x.b == "L1") & (x.speed == 8.4)]  # L0 at 8.4 m/s: today's Phase I
        today = {f: 100 * g[g.how_a != "safe"].runs.sum() / g.runs.sum() for f, g in y.groupby("family")}
        for fam in fams:
            add("step2c0", "the rule by speed", row(names[fam], *[f"{100 * z.failed_before[fam, v] / z.runs[fam, v]:.0f} → {100 * z.failed_with[fam, v] / z.runs[fam, v]:.0f}%" for v in (8.4, 10.0, 12.0, 14.0)], f"{today[fam]:.0f}%"))
    if have("map_pilot"):
        d = rd("map_pilot").set_index(["speed", "mu_scale", "who"])
        for v in (8.4, 14.0):
            for m in (0.6, 1.0):
                add("step2c0", "map, pilot", row(f"{v:g} m/s, friction {m:.1f}", d.states[v, m, "slip-mpc"], *[f"{d.percent[v, m, w]:.0f}%" for w in ("slip-mpc", "slip-rl:0", "search, steer", "search, both")]))
    if have("hypotheses"):
        for q in rd("hypotheses").itertuples():
            add("step2c0", "hypotheses", row(q.hypothesis, C0_Y[q.hypothesis], re.sub(r"(?<![\w.])-(?=\d)", "−", q.value.replace("->", "→")), "yes" if q.shown else "no"))


# ------------------------------------------------------------------------------------------------ step 2C-1
def step2c1():
    rd = lambda n: pd.read_csv(HERE / f"step2c1_tables/{n}.csv", keep_default_na=False, na_values=[""], dtype={"error": str})  # noqa: E731
    have = lambda n: (HERE / f"step2c1_tables/{n}.csv").exists()  # noqa: E731
    err = {"-0.05": "0.05 too low", "-0.02": "0.02 too low", "0": "right", "+0.02": "0.02 too high", "+0.05": "0.05 too high"}
    main = [f"every 50 ms, {e}" for e in err]
    d = pd.read_csv(HERE / "step2c1/tuning.csv.gz", keep_default_na=False, dtype={"error": str})
    d["good"] = d.saved.astype(bool).where(d.role == "failed", d.failure == "")
    for arm, g in d.groupby("arm", sort=False):
        n = {(r, e): q for (r, e), q in g.groupby(["role", "error"]).good}
        add("step2c1", "designs", row(arm, *[n["failed", e].sum() for e in ("-0.05", "+0.05")], *[(~n["safe", e]).sum() for e in ("-0.05", "+0.05")]))
    if not have("scores"):
        return
    t, w = rd("scores").set_index("arm"), rd("weighted")[lambda x: x.family == "all"].set_index("arm")
    names = {"fixed rule": "Fixed rule of step 2C-0", "search": "Search of step 2C-0 (privileged)", **{a: f"New plan every 50 ms, friction {err[a.split(', ')[1]]}" for a in main},
             **{f"every {ms} ms, {e}": f"Every {ms} ms, friction {err[e]}" for ms in (100, 200) for e in ("-0.05", "0", "+0.05")}, **{f"one belief, always {m}": f"No estimate, always {'1.0' if m == '1' else m}" for m in ("0.6", "0.8", "1")}}
    for a, name in names.items():
        q, z = t.loc[a], w.loc[a]
        add("step2c1", "arms", row(name, f"{q.saved:.0f} ({q.percent:.0f}% [{q.lo:.0f}, {q.hi:.0f}])", f"{z.percent:.0f}% [{z.lo:.0f}, {z.hi:.0f}]", "not driven" if pd.isna(q.lost) else f"{q.lost:.0f}"))
    for e in ("-0.05", "+0.05"):
        q = t.loc[f"every 50 ms, {e}"]
        add("step2c1", "criterion", row(f"0.05 too {'low' if e[0] == '-' else 'high'}", f"{q.saved:.0f} of {q.failed:.0f}", f"{q.lost:.0f} of {q.safe:.0f}", "yes" if q.saved >= 94 and q.lost <= 6 else "no"))
    show = ["fixed rule", "every 50 ms, -0.05", "every 50 ms, 0", "every 50 ms, +0.05", "search"]
    who = {"slip-mpc": "SlipMPC", **{f"slip-rl:{i}": f"Residual s{i}" for i in range(3)}}
    for table, keys, label in (("family", ["family"], lambda k: "SlipMPC" if k[0] == "SlipMPC" else "Residual, all three"), ("speed", ["stratum_speed"], lambda k: f"{k[0]:g} m/s"), ("friction", ["stratum_mu"], lambda k: f"Friction {k[0]:g}" if k[0] < 1 else "Friction 1.0"), ("controller", ["controller"], lambda k: who[k[0]]),
                               ("family_speed", ["family", "stratum_speed"], lambda k: f"{'Residual' if k[0] == 'residual' else k[0]}, {k[1]:g} m/s")):
        for k, g in rd(f"by_{table}").groupby(keys):
            g = g.set_index("arm")
            add("step2c1", f"saved and lost by {table}", row(label(k), g.failed["fixed rule"], *[g.saved[a] for a in show], f"{g.safe['fixed rule']}", *[f"{g.lost[a]:.0f}" for a in show[:-1]]))
    for q in rd("pairs").itertuples():
        if q.other in ("fixed rule", "search") and q.arm in show:
            add("step2c1", "pairs", row(f"{err[q.arm.split(', ')[1]].capitalize()}, against the {q.other}", q.both, q.only_arm, q.only_other, q.neither))
    d = rd("left_over").pivot_table(index=["role", "end"], columns="error", values="runs", fill_value=0).astype(int)
    d.columns = [str(c) for c in d.columns]
    ends = {"spin": "Spin", "wall_collision": "Wall", "tracking": "Far from the line", "off_track": "Off the track", "solver": "MPC without a solution", "timeout": "Timeout", "safe, not back to normal": "Safe, but not back to normal"}
    for (role, end), q in d.iterrows():
        add("step2c1", f"endings, {role}", row(ends[end], *[q.get(e, 0) for e in err]))
    d = rd("whole_laps").set_index(["role", "error"])
    for role, name in (("failed", "Saved cars"), ("safe", "Neighbours that are still safe")):
        add("step2c1", "to the end of the lap", row(name, *[f"{d.finish[role, e]:.0f} of {d.cars[role, e]}" for e in err]))
    z = rd("pairs")[lambda x: x.other == "every 50 ms, 0"].set_index("arm")
    add("step2c1", "still saved with a wrong friction", row("A new plan every 50 ms", int(z.both.iloc[0] + z.only_other.iloc[0]), *[f"{100 * z.both[f'every 50 ms, {e}'] / (z.both + z.only_other)[f'every 50 ms, {e}']:.0f}%" for e in ("-0.05", "-0.02", "+0.02", "+0.05")]))
    f = pd.read_csv(HERE / "step2c0/friction.csv.gz").pivot_table(index="case", columns="wrong_by", values="saved", aggfunc="first").astype(float)
    add("step2c1", "still saved with a wrong friction", row("The plans of step 2C-0, driven to their end", len(f), *[f"{100 * f[e].mean():.0f}%" for e in (-0.05, -0.02, 0.02, 0.05)]))
    if have("after_projection"):
        z = rd("after_projection").set_index(["arm", "speed"])
        for v in (10.0, 12.0):
            two = [z.loc[(f"every 50 ms, {e}", v)] for e in ("-0.05", "+0.05")]
            r = z.loc[("fixed rule", v)]
            add("step2c1", "projection", row(f"{v:g} m/s", f"{r.before:.0f}%", *[f"{x.saved:.0f}% and {x.lost:.0f}%" for x in two], *[f"{x.projected:.0f}% [{x.lo:.0f}, {x.hi:.0f}]" for x in two], f"{r.projected:.0f}%, driven {r.driven:.0f}%"))
    if have("laps"):
        for q in rd("laps").sort_values(["family", "error"], ascending=[True, False]).itertuples():
            add("step2c1", "normal laps", row(f"{'Residual' if q.family == 'residual' else q.family}, {err[q.error]}", q.laps, q.acts, f"{q.failed_without} → {q.failed}", q.new, q.rescued))
    if have("seconds"):
        for q in rd("seconds").itertuples():
            add("step2c1", "computing time", row(q.what.capitalize(), f"{q.steps:,}", *[f"{x:.1f} ms" for x in (q.median, q.p95, q.p99, q.largest)]))
    if have("every"):
        for q in rd("every").sort_values(["kind", "speed", "error"], ascending=[False, True, False]).itertuples():
            add("step2c1", "every push", row(f"{q.kind.capitalize()} pushes, {q.speed:g} m/s, friction {err[q.error]}", f"{q.pushes:,}", f"{q.before:,} → {q.now:,}", f"{q.before_percent:.0f} → {q.now_percent:.0f}%" if q.kind == "yaw" else f"{q.before_percent:.1f} → {q.now_percent:.1f}%", f"{q.saved:,}", f"{q.new:,}",
                                                       f"{pm(q.points)} [{pm(q.lo)}, {pm(q.hi)}]"))
        z = rd("every_phase1")
        for (kind, v, c), g in z.groupby(["kind", "speed", "controller"]):
            g = g.set_index("error")
            add("step2c1", "against Phase I", row(f"{kind.capitalize()} pushes, {v:g} m/s, {who[c].lower()}", f"{g.before.iloc[0]:.1f}%", f"{g.now['-0.05']:.1f}%", f"{g.now['+0.05']:.1f}%", f"{g.phase1.iloc[0]:.1f}%", "yes" if (g.met.astype(str) == "True").all() else "no"))
        for (kind, v), g in rd("every_friction").groupby(["kind", "speed"]):
            g = g.set_index(["error", "mu_scale"])
            if kind == "yaw":
                add("step2c1", "every push by friction", row(f"{v:g} m/s", *[f"{g.before['-0.05', m]:.0f} → {g.now['-0.05', m]:.0f} / {g.now['+0.05', m]:.0f}%" for m in (0.6, 0.65, 0.8, 1.0)]))


def summary3():
    rd = lambda n: pd.read_csv(HERE / f"step2c1_tables/{n}.csv", dtype={"error": str})  # noqa: E731
    g, z = rd("by_family_speed").set_index(["family", "stratum_speed", "arm"]), rd("after_projection").set_index(["speed", "arm"])
    phase1 = json.loads((HERE / "step2c1_tables/after.json").read_text())["phase1_today_percent"]
    for v in (10.0, 12.0):
        a, b = [g.loc[("residual", v, f"every 50 ms, {e}")] for e in ("-0.05", "+0.05")]
        p, q = [z.loc[(v, f"every 50 ms, {e}")] for e in ("-0.05", "+0.05")]
        add("summary3", "residual", row(f"{v:g} m/s", f"{a.saved:.0f} and {b.saved:.0f} of {a.failed:.0f}", f"{a.lost:.0f} and {b.lost:.0f} of {a.safe:.0f}", f"{p.before:.0f}%", f"{p.projected:.0f} and {q.projected:.0f}%", f"{phase1:.0f}%"))


def summary():
    z = pd.read_csv(HERE / "step2a0_tables/room_starts.csv")
    for p, v in ((TEN, "10 m/s"), (FOURTEEN, "14 m/s")):
        for near, text in ((True, "yes"), (False, "no")):
            x = z[(z.plan == p) & (z.wall_within_10_m == near)].set_index("family")
            add("summary", "room", row(v, text, x.starts["residual"], *[f"{x.points[f]:+.1f} [{x.lo[f]:.1f}, {x.hi[f]:.1f}]" for f in ("SlipMPC", "residual")]))


# ------------------------------------------------------------------------------------------------ step 5
GROUP = {"new": "New geometry", "reverse": "New direction"}
ARMS = {"reference": "today's Phase I", "without_line": "12 m/s on L0", "slower": "10 m/s on L2", "candidate": "**12 m/s on L2**"}
WHO5 = {"slip-mpc": "SlipMPC", **{f"slip-rl:{i}": f"Residual s{i}" for i in range(3)}}
slashes = lambda x, n=None: " / ".join(str(int(v)) if n is None else f"{v:.{n}f}" for v in x)  # noqa: E731


def step5(folder=HERE / "step5_tables", name="step5"):
    if not (folder / "rules.csv").exists():
        return
    rd = lambda n: pd.read_csv(folder / f"{n}.csv", keep_default_na=False, na_values=[""])  # noqa: E731
    yes = lambda x: "yes" if x else "**no**"  # noqa: E731
    r = rd("rules")
    for q in r[r.group.isin(GROUP)].itertuples():
        ok = q.laps_ok and q.screened_ok and q.raw_ok and q.stints_ok and q.gain_ok
        add(name, "rules", row(f"{GROUP[q.group]}, s{q.controller[-1]}", f"{q.unsafe} ({q.unsafe_ref}) of {q.laps}", f"{q.screened} ({q.screened_ref}) of {q.starts:,}", f"{q.raw} ({q.raw_ref}) of {q.starts:,}", f"{q.failed_stints} ({q.failed_stints_ref}) of {q.stints}", f"{q.gain:.1f}%", yes(ok)))
    a = rd("arms")
    a = a[a.group.isin(GROUP)]
    for g in GROUP:
        for arm, label in ARMS.items():
            x = a[(a.group == g) & (a.arm == arm) & (a.controller != MPC)]
            if len(x):
                add(name, "arms", row(f"{GROUP[g]}: {label}", slashes(x.unsafe), slashes(x.screened), slashes(x.raw), slashes(x.failed_stints), "reference" if arm == "reference" else f"{slashes(x.gain, 1)}%"))
        for arm in ("reference", "candidate"):
            for q in a[(a.group == g) & (a.arm == arm) & (a.controller == MPC)].itertuples():
                add(name, "SlipMPC alone", row(f"{GROUP[g]}: {ARMS[arm].replace('**', '')}", f"{q.unsafe} of {q.laps}", f"{q.screened} of {q.starts:,}", q.raw, f"{q.failed_stints} of {q.stints}", "reference" if arm == "reference" else f"{q.gain:.1f}%"))
    t = rd("by_track")
    t = t[t.group.isin(GROUP) & (t.controller != MPC)]
    for (g, track, direction), x in t.groupby(["group", "track", "direction"]):
        z = {arm: x[x.arm == arm] for arm in ARMS}
        c, s = z["candidate"], z["slower"]
        add(name, "by track", row(f"{track}{', reverse' if direction == 'reverse' and g == 'new' else ''}", span(c.gain), f"{c.seconds.mean():.1f} s", span(s.gain), f"{z['reference'].unsafe.sum()} → {c.unsafe.sum()}", f"{c.raw_ref.sum()} → {c.raw.sum()}", f"{c.screened_ref.sum()} → {c.screened.sum()}"))
    f = rd("by_friction")
    f = f[f.group.isin(GROUP) & (f.controller != MPC)]
    for (g, mu), x in f[f.arm == "candidate"].groupby(["group", "mu_scale"]):
        n = x.starts.sum()
        add(name, "by friction", row(f"{GROUP[g]}, friction {mu:g}" if mu < 1 else f"{GROUP[g]}, friction 1.0", span(x.gain), f"{x.raw_ref.sum()} → {x.raw.sum()} of {n:,}", f"{x.screened_ref.sum()} → {x.screened.sum()}"))
    c = rd("changes")
    c = c[c.group.isin(GROUP)]
    for q in c[c.what == "candidate against reference"].itertuples():
        d = 0 if max(q.failed_a, q.failed_b) / q.runs > 0.2 else 1
        add(name, "against today", row(f"{GROUP[q.group]}: {q.kind}", f"{q.runs:,}", f"{q.failed_a:,} → {q.failed_b:,}", f"{100 * q.failed_a / q.runs:.{d}f} → {100 * q.failed_b / q.runs:.{d}f}%", f"{q.new:,} / {q.saved:,}", f"{pm(q.points)} [{pm(q.lo)}, {pm(q.hi)}]"))
    for g in GROUP:
        y = c[(c.group == g) & (c.kind == "yaw pushes") & c.what.str.startswith("candidate against reference, ")]
        if len(y):
            add(name, "yaw pushes by seed", row(GROUP[g], *[f"{100 * q.failed_a / q.runs:.0f} → {100 * q.failed_b / q.runs:.0f}%" for q in y.itertuples()]))
    for q in rd("questions").itertuples():
        if q.group in GROUP:
            add(name, "questions", row(f"{GROUP[q.group]}: {q.question}", "yes" if q.shown else "no", f"{pm(q.points)} [{pm(q.lo)}, {pm(q.hi)}]"))
    k = rd("consistency")
    for (g, arm), x in k[k.group.isin(GROUP) & (k.controller != MPC)].groupby(["group", "arm"], sort=False):
        add(name, "consistency", row(f"{GROUP[g]}: {ARMS[arm].replace('**', '')}", f"{slashes(x.sd_ms, 1)} ms", f"{x.sd_max_ms.max():.0f} ms", f"{x.worst_over_mean_ms.max():.0f} ms", f"{slashes(x.start_spread_ms, 0)} ms"))
    if (folder / "recovery.csv").exists():
        for q in rd("recovery").itertuples():
            if q.group in GROUP:
                add(name, "recovery", row(f"{GROUP[q.group]}: {ARMS[q.arm].replace('**', '')}, s{q.controller[-1]}", q.runs, q.no_reference, q.failed, q.not_recovered, f"{q.recovery_s_median:.2f} s", f"{q.time_lost_ms_mean:.0f} ms"))
    if (folder / "cost.csv").exists():
        z = rd("cost")
        for arm, who in ((x, y) for x in ("reference", "candidate") for y in (MPC, "slip-rl:2")):
            q = z[(z.arm == arm) & (z.controller == who)]
            if len(q):
                add(name, "computing time", row(f"{WHO5[who]}, {ARMS[arm].replace('**', '')}", q.laps.sum(), *[f"{x:.1f} ms" for x in (q["median"].max(), q.p99_worst.max(), q.slowest.max())]))
    for (g, arm), x in rd("stress").pipe(lambda d: d[d.group.isin(GROUP) & (d.controller != MPC) & d.arm.isin(["reference", "candidate"])]).groupby(["group", "arm"], sort=False):
        add(name, "friction 0.55", row(f"{GROUP[g]}: {ARMS[arm].replace('**', '')}", *[f"{q.unsafe} of {q.laps}" for q in x.itertuples()]))
    if (folder / "causes_by_plan.csv").exists():
        z = rd("causes_by_plan")
        for g in GROUP:
            for label, x in (("braking, planned faster than in Phase I", z[(z.group == g) & (z.plan == "faster, braking")]), ("everywhere else", z[(z.group == g) & (z.plan != "faster, braking")])):
                add(name, "where starts fail", row(f"{GROUP[g]}: {label}", f"{x.runs.sum():,}", *[x[arm].sum() for arm in ("reference", "without_line", "candidate", "slower")]))
        z = rd("causes_by_room")
        for label, x in (("Less than a quarter", z[z.short_share < 0.25]), ("A quarter or more", z[z.short_share >= 0.25])):
            add(name, "room", row(label, len(x), *[f"{x[f'{k}_reference'].sum()} → {x[f'{k}_candidate'].sum()} of {x[f'{k}_runs'].sum():,}" for k in ("raw", "screened")]))
        rank = {arm: z.short_share.corr(z[f"raw_{arm}"], method="spearman") for arm in ("reference", "candidate")}
        rate = z.groupby("group").apply(lambda x: pd.Series({arm: 100 * x[f"raw_{arm}"].sum() / x.raw_runs.sum() for arm in rank}), include_groups=False)
        share = z.groupby("group").short_share.agg(["min", "max"]) * 100
        add(name, "text", f"in {rate.candidate['used before']:.1f}% of the raw starts on the ten tracks used before, {rate.candidate['new']:.1f}% on the new geometries and {rate.candidate['reverse']:.1f}% in the new directions", f"{rate.reference['used before']:.1f}, {rate.reference['new']:.1f} and {rate.reference['reverse']:.1f}%",
            f"(rank correlation {rank['reference']:.1f})", f"({rank['candidate']:.1f})", f"for {share['min']['used before']:.0f} to {share['max']['used before']:.0f}% of the lap", f"On Shanghai it is {share['min']['new']:.0f}%, on Montreal {share['max']['new']:.0f}%")
        z = rd("causes_pushes")
        for g in GROUP:
            for kind in ("side", "yaw"):
                x = z[(z.group == g) & (z.kind == kind)].sort_values("mu_scale")
                add(name, "pushes by friction", row(f"{GROUP[g]}: {kind} pushes", *[f"{100 * r.reference / r.runs:.0f} → {100 * r.candidate / r.runs:.0f}%" for r in x.itertuples()]))
        q = rd("causes_corners").set_index(["track", "arm"])
        meters = lambda arm: sorted(q.brakes_m.xs(arm, level="arm").groupby("track").first())  # noqa: E731
        slide = lambda t, arm, who: q.loc[(t, arm)].reset_index().set_index("controller").slide_deg[who]  # noqa: E731
        lo, mid, hi = meters("reference"), meters("slower"), meters("candidate")
        add(name, "text", f"{lo[0]:.0f} and {lo[1]:.0f} m before these corners", f"{hi[1]:.0f} m before both", f"{mid[0]:.0f} and {mid[1]:.0f} m",
            *[f"{slide(t, 'candidate', 'slip-rl:1'):.0f}°, {slide(t, 'candidate', 'slip-rl:2'):.0f}° and {slide(t, 'candidate', MPC):.0f}°" for t in ("SaoPaulo", "YasMarina")])
        if round(hi[0]) != round(hi[1]):
            raise ValueError(hi)
    s = rd("sectors")
    s = -s[s.group.isin(GROUP) & (s.arm == "candidate") & (s.controller != MPC)].groupby("group").corners.mean()
    good = f[(f.arm == "candidate") & (f.mu_scale >= 0.8)]
    top = lambda kind, group, col: c[(c.what == "candidate against reference") & (c.kind == kind) & (c.group == group)][col].iloc[0]  # noqa: E731
    pct = lambda col: " and ".join(f"{100 * top('yaw pushes', g, col) / top('yaw pushes', g, 'runs'):.0f}" for g in GROUP)  # noqa: E731
    gain = [r[r.group == g].gain.mean() for g in GROUP]
    lost, laps = r[r.controller == "slip-rl:0"].unsafe.sum(), r[r.controller == "slip-rl:0"].laps.sum()
    if r[(r.controller != "slip-rl:0")].unsafe.sum():
        raise ValueError("another seed has unsafe laps")
    add(name, "text", f"The corners cost {s.min():.1f} to {s.max():.1f}% of the lap", f"fails in {good.raw.sum()} of {good.starts.sum():,} raw starts, and Phase I in {good.raw_ref.sum()}",
        f"{gain[0]:.1f}% on the new geometries and {gain[1]:.1f}% in the new directions", f"in {lost} of its {laps} laps",
        f"{top('P2-screened', 'new', 'failed_b')} failures instead of {top('P2-screened', 'new', 'failed_a')} in {top('P2-screened', 'new', 'runs'):,} screened starts", f"{top('P2-screened', 'reverse', 'failed_b')} instead of {top('P2-screened', 'reverse', 'failed_a')} in {top('P2-screened', 'reverse', 'runs'):,}",
        f"{pct('failed_b')}% of them fail, instead of {pct('failed_a')}%", f"{top('P2-screened', 'new', 'new')} new failures in P2-screened and {'none' if top('P2-screened', 'new', 'saved') == 0 else top('P2-screened', 'new', 'saved')} saved")


def phase2_summary():
    """The numbers that the last summary takes from the steps, as they stand in its text."""
    rd = lambda n: pd.read_csv(HERE / f"{n}.csv")  # noqa: E731
    e = rd("step2b1_tables/controllers")
    r, n = e[e.family == "residual"], {"dev": 400, "val": 600}
    gain = r.groupby(["set", "line", "speed"]).gain.mean()
    fails = lambda who, line, v: (lambda x: 100 * x.raw.sum() / x.set.map(n).sum())(e[(e.family == who) & (e.line == line) & (e.speed == v)])  # noqa: E731
    cost = [gain[w, "L0", 12.0] - gain[w, "L2", 12.0] for w in n]
    if f"{cost[0]:.1f}" != f"{cost[1]:.1f}":
        raise ValueError(cost)
    add("phase2_summary", "faster", f"{gain['dev', 'L0', 12.0]:.1f}% (development tracks) and {gain['val', 'L0', 12.0]:.1f}% (validation tracks)", f"{fails('residual', 'L0', 12.0):.1f} instead of {fails('residual', 'L0', 8.4):.1f}%",
        f"down to {fails('residual', 'L2', 12.0):.1f}%", f"{cost[0]:.1f} points of lap time", f"fails in {fails('SlipMPC', 'L2', 12.0):.1f}% of the starts")
    y = rd("step2b1_tables/frontier")
    ten = y[(y.controller != MPC) & (y.speed == 10.0) & (y.line == "L2")].yaw.mean()
    y = y[(y.controller != MPC) & (y.speed == 8.4)].groupby("line").yaw.mean()
    add("phase2_summary", "faster", f"{ten:.0f}% of the pushes that turn the car fail, instead of {y['L0']:.0f}%")
    add("phase2_summary", "faster", f"costs {-np.average([gain[w, 'L2', 8.4] for w in n], weights=[4, 6]):.1f}% lap time, and it brings the failed starts from {fails('residual', 'L0', 8.4):.1f} to {fails('residual', 'L2', 8.4):.1f}% and the failed yaw pushes from {y['L0']:.0f} to {y['L2']:.0f}%")
    c = rd("step1_tables/dev_contributions")
    c = c[c.change.str.contains("acceleration 4 to|braking 4 to")].gain
    m = json.loads((HERE / "step2c1_tables/verdict.json").read_text())["errors"]
    b, k = rd("step2c0_tables/braking").set_index("accel"), rd("step2a0_tables/best")
    k = k[(k.rules == "all") & (k.family == "residual") & k.set.str.startswith("D:")].gain.item()
    more = [gain[w, "L2", 14.0] - gain[w, "L2", 12.0] for w in n]
    x = rd("step2b0_val_tables/expectations").set_index("expectation").value["V2"]
    a = json.loads((HERE / "step2c1_tables/after.json").read_text())
    add("phase2_summary", "did not work", f"{c.min():.1f} to {c.max():.1f}% each", f"{k:.1f}% on the development tracks", f"{np.average(more, weights=[4, 6]):.1f}% more, but one of three seeds",
        f"{b.without[-8]:.0f}% without braking, {b.with_[-8]:.0f}% with 8 m/s²", f"Saves {m[0]['saved']} and {m[1]['saved']} of 173 failed pushes, but loses {m[0]['lost']} and {m[1]['lost']} of 134 safe ones",
        f"Only {100 * (115 - min(z['saved'] for z in m)) / 173:.0f} points more", f"({x:.0f}% instead of 80%)")
    if a["step2c0"] != 117:
        raise ValueError(a["step2c0"])
    if (HERE / "step5_tables/rules.csv").exists():
        t, c = rd("step5_tables/rules"), rd("step5_tables/changes")
        w, k, a = c[(c.what == "candidate against reference") & (c.kind == "yaw pushes")].set_index("group"), rd("step5_tables/causes_by_room"), rd("step5_tables/arms")
        q, a = rd("step5_tables/questions").set_index(["question", "group"]).points, a[(a.arm == "slower") & (a.controller != MPC) & a.group.isin(GROUP)].gain
        z, rate = rd("step5_tables/causes_by_plan"), lambda arm: 100 * k.groupby("group")[f"raw_{arm}"].sum() / k.groupby("group").raw_runs.sum()
        half = z[z.plan == "faster, braking"].candidate.sum() / z.candidate.sum()
        if not 0.45 < half < 0.55:
            raise ValueError(half)
        both = lambda x, n=0: " and ".join(f"{abs(x[g]):.{n}f}" for g in GROUP)  # noqa: E731
        add("phase2_summary", "final", f"{both(100 * w.failed_b / w.runs)}%, instead of {both(100 * w.failed_a / w.runs)}% with Phase I", f"{a.min():.1f} to {a.max():.1f}% faster than Phase I", f"{both(q['the line helps'], 1)} points more of the starts fail", f"it is {both(q['the residual helps'], 1)} points more",
            f"in {rate('candidate').min():.1f} to {rate('candidate').max():.1f}% of the raw starts everywhere", f"Phase I fails in {rate('reference')['used before']:.1f}% there", f"has more room and fails in {rate('reference')['new']:.1f}%")
        for g, label in GROUP.items():
            z = t[t.group == g]
            add("phase2_summary", "final", row(label, span(z.gain), f"{z.unsafe_ref.sum()} → {z.unsafe.sum()} of {z.laps.sum()}", f"{z.screened_ref.sum()} → {z.screened.sum()} of {z.starts.sum():,}", f"{z.raw_ref.sum()} → {z.raw.sum()} of {z.starts.sum():,}", f"{z.failed_stints_ref.sum()} → {z.failed_stints.sum()} of {z.stints.sum()}"))


def results_page():
    """Section I of docs/results.md: the selected configuration on the tracks used for the choice and in the final test."""
    rd = lambda n: pd.read_csv(HERE / f"{n}.csv")  # noqa: E731
    e, k, t, w = rd("step2b1_tables/controllers"), rd("step5_tables/causes_by_room"), rd("step5_tables/rules"), rd("step5_tables/changes")
    a = rd("step5_tables/arms")
    e, a = e[(e.family == "residual") & (e.line == "L2")], a[(a.arm == "slower") & (a.controller != MPC)]
    y = rd("step2b1_tables/frontier")
    yaw = lambda line, v: y[(y.controller != MPC) & (y.line == line) & (y.speed == v)].yaw.mean()  # noqa: E731
    w = w[(w.what == "candidate against reference") & (w.kind == "yaw pushes")].set_index("group")
    fast, ten = e[e.speed == 12.0], e[e.speed == 10.0]
    add("results", "Phase II", row("12 m/s: faster by", span(fast.gain), *[span(t[t.group == g].gain) for g in GROUP]),
        row("12 m/s: failed starts, raw", *[f"{q.raw_reference.sum()} → {q.raw_candidate.sum()} of {q.raw_runs.sum():,}" for q in (k[k.group == g] for g in ("used before", *GROUP))]),
        row("12 m/s: failed starts, screened", *[f"{q.screened_reference.sum()} → {q.screened_candidate.sum()} of {q.screened_runs.sum():,}" for q in (k[k.group == g] for g in ("used before", *GROUP))]),
        row("12 m/s: failed yaw pushes", f"{yaw('L0', 8.4):.0f} → {yaw('L2', 12.0):.0f}%", *[f"{100 * w.failed_a[g] / w.runs[g]:.0f} → {100 * w.failed_b[g] / w.runs[g]:.0f}%" for g in GROUP]),
        row("10 m/s: faster by", span(ten.gain), *[span(a[a.group == g].gain) for g in GROUP]))
    add("results", "Phase II, unsafe laps", *[f"{t[t.group == g].unsafe_ref.sum()} → {t[t.group == g].unsafe.sum()} of {t[t.group == g].laps.sum()}" for g in GROUP])


def readme():
    """The numbers of the final test in the main README."""
    t = pd.read_csv(HERE / "step5_tables/rules.csv")
    new = t[t.group == "new"]
    if t[t.unsafe > 0].controller.nunique() != 1:
        raise ValueError("unsafe laps of more than one seed")
    add("readme", "final test", f"{t.groupby('group').gain.mean().min():.0f}–{t.groupby('group').gain.mean().max():.0f}% faster than the recommended controller", f"Unsafe laps: {t.unsafe.sum()} of {t.laps.sum()}, all from one of three seeds, against {t.unsafe_ref.sum()}",
        f"Failed disturbed starts on the two new maps: {new.screened.sum()} of {new.starts.sum():,}, against {new.screened_ref.sum()}")


REPORTS = {"summary": ("phase2_decision_summary.md", summary), "step15": ("phase2_step15.md", step15), "step2a0": ("phase2_step2a0.md", step2a0), "step2a1": ("phase2_step2a1.md", step2a1), "step2b0": ("phase2_step2b0.md", step2b0),
           "step2b0_val": ("phase2_step2b0_val.md", step2b0_val), "step2b1": ("phase2_step2b1.md", step2b1),
           "step2c0": ("phase2_step2c0.md", step2c0), "step2c1": ("phase2_step2c1.md", step2c1), "summary3": ("phase2_decision_summary_3.md", summary3), "step5": ("phase2_step5.md", step5),
           "phase2_summary": ("phase2_summary.md", phase2_summary), "results": ("results.md", results_page), "readme": ("../README.md", readme)}

if __name__ == "__main__":
    bad = 0
    for name, (doc, build) in REPORTS.items():
        if (asked := [a for a in sys.argv[1:] if a in REPORTS]) and name not in asked:
            continue
        build()
        text = (DOCS / doc).read_text().replace("**", "")
        for table, rows in out.get(name, {}).items():
            missing = [r for r in rows if r.replace("**", "") not in text]
            bad += len(missing)
            print(f"{name}, {table}: {len(rows) - len(missing)} of {len(rows)} rows found")
            for r in rows if "--print" in sys.argv else missing:
                print("   ", r)
    sys.exit(bool(bad))
