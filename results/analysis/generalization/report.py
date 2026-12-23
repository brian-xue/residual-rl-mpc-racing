"""Tables and verdicts of docs/generalization_plan.md.

    .venv/bin/python results/analysis/generalization/report.py val     # validation: Experiments 1-4 before the freeze
    .venv/bin/python results/analysis/generalization/report.py test    # final test
"""

import json
import sys

import numpy as np
import pandas as pd
from common import FREEZE, KEY, OUT, SEEDS, safe
from scipy.stats import binomtest

FROZEN = [f"R/s{k}" for k in SEEDS]
out = []


def say(title, x):
    out.append(f"## {title}\n{x if isinstance(x, str) else x.to_string(float_format=lambda v: f'{v:.4f}')}")


def load(s):
    d = pd.read_csv(OUT / f"laps_{s}.csv")
    d["safe"] = safe(d)
    d["stress"] = d.mu_scale < 0.6
    return d


def arms_table(d):
    m = d[~d.stress]
    g, x = m.groupby("arm"), m[m.a_lat == 8].groupby("arm")
    bad = m[~m.safe]
    return pd.DataFrame(dict(laps=g.size(), unsafe=g.safe.agg(lambda z: int((~z).sum())), crash=g.outcome.agg(lambda z: int(z.isin(["spin", "wall_collision"]).sum())),
                             bad_tracks=bad.groupby("arm").track.nunique().reindex(g.size().index, fill_value=0),
                             stress_unsafe=d[d.stress].groupby("arm").safe.agg(lambda z: int((~z).sum())), stress_laps=d[d.stress].groupby("arm").size(),
                             rms_ey=g.rms_ey.mean(), max_ey=g.max_ey.max(), viol=x.lat_viol.sum() / x.n.sum(), peak=x.lat_peak.mean(),
                             dsteer=g.dsteer_rms.mean(), res_abs=g.res_abs.mean(), fails=g.fails.sum(), solve_p99_ms=g.solve_p99.median()))


def paired(d, arm, base):
    """Lap-time gain of ``arm`` over ``base`` [%] (positive = faster) on main cells safe for both: overall and by track."""
    m = d[~d.stress & d.safe]
    a, b = (m[m.arm == x].set_index(KEY).lap_time for x in (arm, base))
    i = a.index.intersection(b.index)
    z = 100 * (1 - a[i] / b[i])
    return z.mean(), z.groupby(level="track").mean(), len(i)


def gains(d, arms, base):
    r = {}
    for a in arms:
        m, t, n = paired(d, a, base)
        r[a] = dict(mean=m, cells=n, worst=t.min(), best=t.max(), **t.round(2).to_dict())
    return pd.DataFrame(r).T


def failures(d):
    b = d[~d.safe]
    if not len(b):
        return "none"
    why = np.where(b.outcome != "completed", b.outcome, np.where(b.off > 0, "off_track", np.where(b.max_ey > 0.5, "lateral_error", "solver")))
    return b.assign(why=why, s=b.fail_s.round(0)).groupby(["arm", "track", "a_lat", "mu_scale", "why"]).agg(laps=("s", "size"), s_min=("s", "min"), s_max=("s", "max"), max_ey=("max_ey", "max"))


def perturbed(which, base="SE"):
    from perturb import level
    p = pd.read_csv(OUT / f"perturb_{which}.csv")
    p["level"] = level(p)
    p["fail"] = ~safe(p)
    p["far"] = p.fail | (p.end_ey.abs() > 0.15)
    g = p.groupby(["arm", "level"])
    say(f"{which}: perturbed starts, failure rate and |e_y| > 0.15 m after 3 s", pd.concat([g.fail.mean().unstack(), g.far.mean().unstack().add_prefix("far_")], axis=1)
        .assign(P12=p[p.level != "P3"].groupby("arm").fail.mean(), n=p.groupby(["arm", "level"]).size().unstack().P1))
    say(f"{which}: perturbed failures by mu", p.groupby(["arm", "level", "mu_scale"]).fail.sum().unstack())
    id_ = ["track", "start_s", "ey0"]
    F = p.pivot_table(index=["level"] + id_, columns="arm", values="fail", aggfunc="first").astype(bool)
    rows = []
    for a in F.columns.drop(base):
        for lev, f in F.groupby(level="level"):
            w, l_ = int((f[base] & ~f[a]).sum()), int((~f[base] & f[a]).sum())
            rows.append(dict(arm=a, level=lev, fixed=w, broken=l_, diff_pts=100 * (l_ - w) / len(f), p=binomtest(w, w + l_).pvalue if w + l_ else 1.0))
    t = pd.DataFrame(rows).set_index(["arm", "level"])
    say(f"{which}: perturbed, paired against {base} (fixed: {base} fails and the arm does not)", t)
    rate = g.fail.mean().unstack()
    fr = [a for a in FROZEN if a in rate.index]
    med = rate.loc[fr].median()
    u = t.diff_pts.unstack().loc[fr]
    better = ((u <= -2) & (t.p.unstack().loc[fr] < 0.05)).sum() >= 2
    say(f"{which}: robustness verdict", str({"as_robust": bool((med <= rate.loc[base] + 0.02).all() and med.P1 <= 0.01),
        "more_robust": bool(better.any() and not (u.median() >= 2).any()), "median_seed": med.round(4).to_dict(), base: rate.loc[base].round(4).to_dict()}))
    return p, F


def generalizes(d, seen):
    t, s = arms_table(d), arms_table(seen)
    n = int(t.laps["SE"])
    G = gains(d, FROZEN, "SE")
    r, b = t.loc[FROZEN], t.loc["SE"]
    un, us = r.unsafe.sum() / r.laps.sum(), s.loc[FROZEN].unsafe.sum() / s.loc[FROZEN].laps.sum()
    c = {"1_safe": bool(r.unsafe.median() <= b.unsafe and (r.unsafe <= b.unsafe + 0.02 * n).all()), "2_no_gap": bool(un <= us + 0.03),
         "3_not_slower": bool(G["mean"].median() >= -0.2 and G.worst.min() >= -1.0),
         "4_cap": bool(((r.viol <= b.viol + 0.01) & (r.peak <= b.peak + 0.05)).all())}
    helps = int((r.unsafe <= b.unsafe - 0.02 * n).sum()) >= 2 or int((G["mean"] >= 0.5).sum()) >= 2
    return {**c, "generalizes": all(c.values()), "helps": all(c.values()) and helps, "unsafe_rate_here": round(un, 4), "unsafe_rate_seen": round(us, 4)}


def versus(d, tuned):
    """Experiment 3 verdict: each frozen seed against the retuned SlipMPC."""
    t, n = arms_table(d), 0.02 * arms_table(d).laps["SE"]
    rows = {}
    for a in FROZEN:
        g = paired(d, a, tuned)[0]
        du = int(t.unsafe[a] - t.unsafe[tuned])
        rows[a] = dict(unsafe_diff=du, gain_pct=g, residual_better=(du <= -n and g >= -0.2) or (du <= 0 and g >= 0.5),
                       tuned_better=(du >= n and g <= 0.2) or (du >= 0 and g <= -0.5))
    r = pd.DataFrame(rows).T
    v = "residual better" if r.residual_better.astype(int).sum() >= 2 else "retuned SlipMPC better" if r.tuned_better.astype(int).sum() >= 2 else "no meaningful difference"
    say("Experiment 3: frozen residual against retuned SlipMPC (gain > 0: residual faster)", r.to_string() + f"\nverdict: {v}")


def main(which):
    d, seen = load(which), load("seen")
    fz = json.loads(FREEZE.read_text()) if FREEZE.exists() else {}
    sel = json.loads((OUT / "tune_selected.json").read_text()) if (OUT / "tune_selected.json").exists() else {}
    tuned = fz.get("tuned") or (("SE:" + sel["C"][0] if sel["C"][0] != "pub" else "SE") if "C" in sel else None)
    say(f"{which}: arms, main cells (stress = mu/mu0 0.55)", arms_table(d))
    say("seen tracks: arms, main cells", arms_table(seen))
    arms = [a for a in d.arm.unique() if a != "SE"]
    say(f"{which}: paired lap-time gain over S-E [%], by track", gains(d, arms, "SE"))
    if which == "val" and tuned:
        import perturb
        p = pd.read_csv(OUT / "perturb_val.csv")
        p = p[pd.Series(perturb.level(p)) != "P3"]
        p12 = float((~safe(p)).groupby(p.arm).mean().loc[FROZEN].median())
        t = arms_table(d)
        med, g = t.unsafe[FROZEN].median(), gains(d, FROZEN, tuned)["mean"].median()
        trig = dict(unsafe=bool(med >= 3), perturbed=bool(p12 >= 0.05), tuned_ahead=bool(g <= -0.5 or med - t.unsafe[tuned] >= 3))
        say("Experiment 4 trigger", str({**trig, "median_unsafe": med, "median_P12": round(p12, 4), "gain_over_tuned": round(g, 3), "retrain": any(trig.values())}))
    say(f"{which}: failures", failures(d))
    say(f"{which}: unsafe main laps by track", d[~d.stress].groupby(["arm", "track"]).safe.agg(lambda z: int((~z).sum())).unstack())
    say(f"{which}: unsafe laps by mu (a_lat 8)", d[d.a_lat == 8].groupby(["arm", "mu_scale"]).safe.agg(lambda z: int((~z).sum())).unstack())
    say(f"{which}: Experiment 2 verdict", str(generalizes(d, seen)))
    if tuned and tuned in set(d.arm):
        versus(d, tuned)
    perturbed(which)
    txt = "\n\n".join(out) + "\n"
    (OUT / f"report_{which}.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
