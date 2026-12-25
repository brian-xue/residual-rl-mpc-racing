"""Tables and figures of docs/phase2_step1.md from the saved step 1 runs. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step1_analysis.py

Verdicts come from the frozen pilot.score. Everything else only describes the runs, and part of it was added after the development
results were known (the comparison with SlipMPC's Phase I level, the per-friction optimum, the wall distances, the undisturbed laps).
The friction-switched plan and the sum over all ten tracks came after validation.
"""

import argparse
import functools
import pathlib
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pilot import bench, score
from pilot.sim import NOMINAL_PARAMS

HERE = pathlib.Path(__file__).parent
REF = bench.reference_plan()
DESCRIPTIVE = ("v10_a4_b4",)  # driven on validation for information only
ORANGE, BLUE, INK, MUTED, GRID = "#eb6834", "#2a78d6", "#222222", "#6b6b6b", "#e4e4e1"  # controllers as in pilot.replay
STACK = ("#4a34b0", "#a08cf0", "#00806a", "#3fc4a6")  # sector figure: one hue per limit, darker = the first step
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
def contributions(runs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(every plan, effect of each limit), per family. Gains are single laps against the same controller on the Phase I plan, mean over the
    seeds; failures are rates in percent, so effects on them are percentage points."""
    laps, p2, val = main(runs["laps"]), score.p2_sets(main(runs["p2"])), {}
    for fam in score.FAMILIES:
        cs = [c for c in laps.controller.unique() if (c == "slip-mpc") == (fam == "SlipMPC")]
        for p, lim in bench.plans().items():
            if p in set(laps.plan) and cs:
                sel = lambda d: d[(d.plan == p) & d.controller.isin(cs)]  # noqa: E731
                t = {q: laps[laps.plan == q].groupby("track").plan_time.first() for q in (p, REF)}
                val[fam, lim["v_cap"], lim["a_acc"], lim["a_dec"]] = dict(planned=100 * float((1 - t[p] / t[REF]).mean()), gain=np.mean([score.pace(score.pick(laps, REF, c), score.pick(laps, p, c))["percent"] for c in cs]),
                                                                       unsafe_laps=100 * float((~sel(laps).safe).mean()), screened=100 * float((~sel(p2["screened"]).safe).mean()), raw=100 * float((~sel(p2["raw"]).safe).mean()))
    d = pd.DataFrame(val).T.rename_axis(["family", "v_cap", "a_acc", "a_dec"])
    g, (lo, hi), rows = bench.spec()["plans"], bench.spec()["plans"]["a_acc"], []
    at = lambda *k: d.loc[k] if k in d.index else d.iloc[0] * np.nan  # noqa: E731
    for fam in d.index.unique("family"):
        rows += [dict(family=fam, change=f"top speed {g['v_cap'][0]:g} to {v:g} m/s", **(at(fam, v, lo, lo) - at(fam, g["v_cap"][0], lo, lo))) for v in g["v_cap"][1:]]
        for v in g["v_cap"]:
            b = at(fam, v, lo, lo)
            acc, brk, both = at(fam, v, hi, lo) - b, at(fam, v, lo, hi) - b, at(fam, v, hi, hi) - b
            rows += [dict(family=fam, change=f"{n} 4 to 4.94 m/s² at {v:g} m/s", **x) for n, x in (("acceleration", acc), ("braking", brk), ("both", both), ("interaction", both - acc - brk))]
    return d.reset_index(), pd.DataFrame(rows)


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


def budget(runs) -> pd.DataFrame:
    """Every residual seed on every plan, judged by what SlipMPC does on the Phase I plan: how much faster can the car go at SlipMPC's
    own level of safety? Same limits as the selection, other reference. Describes the envelope; selects nothing."""
    rows = []
    for p in runs["laps"].plan.unique():
        g = pd.DataFrame([score.gates({k: runs[k] for k in ("laps", "p2")}, p, c, REF, "slip-mpc") for c in runs["laps"].controller.unique() if c != "slip-mpc"])
        rows.append(dict(plan=p, unsafe="/".join(map(str, g.unsafe)), unsafe_ref=g.unsafe_ref[0], laps_ok=g.laps_ok.all(), screened="/".join(map(str, g.screened)), screened_ref=g.screened_ref[0],
                         screened_ok=g.screened_ok.all(), raw="/".join(map(str, g.raw)), raw_ref=g.raw_ref[0], raw_ok=g.raw_ok.all(), gain=g.lap_gain.min()))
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


def rates(runs, by) -> pd.DataFrame:
    """Failed disturbed starts [%] per family, set and ``by``. Every friction level has its own draws, so compare plans, not levels."""
    d = main(runs["p2"])
    d = d.assign(family=np.where(d.controller == "slip-mpc", "SlipMPC", "residual"))
    t = {(k, fam): 100 * (~x.safe).groupby([x.plan, x[by]], sort=False).mean().unstack() for k, y in score.p2_sets(d).items() for fam, x in y.groupby("family")}
    return pd.concat(t, axis=1).loc[list(d.plan.unique())]


def per_grip(runs) -> pd.DataFrame:
    """Diagnostic only: the fastest plan that meets the laps and P2 limits within ONE friction level. 1 point is a single draw here."""
    sub = {k: main(runs[k]) for k in ("laps", "p2")}
    rows = []
    for fam in score.FAMILIES:
        cs = [c for c in sub["laps"].controller.unique() if (c == "slip-mpc") == (fam == "SlipMPC")]
        for mu in bench.spec()["mu_scale"]["main"]:
            r = {k: d[d.mu_scale == mu] for k, d in sub.items()}
            g = pd.DataFrame([score.gates(r, p, c, REF) for p in r["laps"].plan.unique() if p != REF for c in cs])
            g = g.groupby("plan", sort=False).agg(ok=("laps_ok", "all"), screened=("screened_ok", "all"), raw=("raw_ok", "all"), gain=("lap_gain", "min"))
            best = lambda d: f"{d.gain.idxmax()} ({d.gain.max():.1f}%)" if len(d) else "none"  # noqa: E731
            rows.append({"family": fam, "mu_scale": mu, "laps + P2-screened": best(g[g.ok & g.screened]), "and P2-raw": best(g[g.ok & g.screened & g.raw])})
    return pd.DataFrame(rows)


def switched(runs, above=0.8) -> pd.DataFrame:
    """Diagnostic only: the Phase I plan below friction ``above`` and a faster fixed plan from there on, as if the true friction were known.
    Put together from runs that exist, because every run has one constant friction. ``gain`` is for the faster part."""
    d, rows = {k: main(runs[k]) for k in ("laps", "p2")}, []
    for fast in runs["laps"].plan.unique():
        if fast == REF:
            continue
        mix = {k: pd.concat([x[x.plan == REF], x[(x.plan == REF) & (x.mu_scale < above)].assign(plan="mix"), x[(x.plan == fast) & (x.mu_scale >= above)].assign(plan="mix")]) for k, x in d.items()}
        for fam in score.FAMILIES:
            cs = [c for c in d["laps"].controller.unique() if (c == "slip-mpc") == (fam == "SlipMPC")]
            g = pd.DataFrame([score.gates(mix, "mix", c, REF) for c in cs])
            hi = mix["laps"][mix["laps"].mu_scale >= above]
            row = {"fast_plan": fast, "family": fam, "gain": min(score.pace(score.pick(hi, REF, c), score.pick(hi, "mix", c))["percent"] for c in cs)}
            for k in ("unsafe", "screened", "raw"):
                row |= {k: "/".join(map(str, g[k])), f"{k}_ref": "/".join(map(str, g[f"{k}_ref"])), f"{k}_ok": bool(g[{"unsafe": "laps"}.get(k, k) + "_ok"].all())}
            rows.append(row)
    return pd.DataFrame(rows)


def all_tracks(dev, val, plan="v10_a4_b4") -> pd.DataFrame:
    """Development and validation together, which no rule asks for: failures on the Phase I plan and on ``plan``."""
    rows = []
    for k in ("laps", "P2-screened", "P2-raw"):
        d = pd.concat([main(r["laps"]) if k == "laps" else score.p2_sets(main(r["p2"]))[k[3:]] for r in (dev, val)])
        for c in d.controller.unique():
            m = score.paired(score.pick(d, REF, c), score.pick(d, plan, c))
            new, back = int((m.safe_ref & ~m.safe).sum()), int((~m.safe_ref & m.safe).sum())
            half = 196 * np.sqrt(max(new + back - (new - back) ** 2 / len(m), 0)) / len(m)
            rows.append(dict(set=k, controller=c, runs=len(m), failed_ref=int((~m.safe_ref).sum()), failed=int((~m.safe).sum()), new_failures=new, newly_safe=back, rise_points=100 * (new - back) / len(m), interval_95=half))
    return pd.DataFrame(rows)


def screened_draws(runs) -> pd.DataFrame:
    """Every raw draw that failed the fixed-action screen: what it is, and how many of the controllers saved it on the first and last plan."""
    d = bench.load_scenarios()["p2_draws"]
    p = runs["p2"]
    x = d[~d.screened & d.track.isin(p.track.unique())].assign(plans_failed=lambda y: y.failed_screen.str.split().map(len))
    for name in (REF, p.plan.unique()[-1]):
        n = p[p.plan == name].groupby(["track", "scenario"]).safe.sum().rename(f"saved_{name}")
        x = x.merge(n, left_on=["track", "draw"], right_index=True)
    return x[["track", "draw", "mu_scale", "s", "ey0", "epsi0", "dv0", "wall_m", "plans_failed", *[c for c in x if c.startswith("saved_")]]]


@functools.lru_cache
def line_clearance(track):
    """(positions, wall clearance of a car standing on the line there, lap length)."""
    tk = bench.bench_track(track)
    ref, k = tk.ref, np.arange(0, tk.ref.n, 5)
    return ref.s[k], np.array([tk.geo.wall_clearance(ref.x[i], ref.y[i], ref.psi[i]) for i in k]), ref.length


def by_clearance(runs, ahead=10.0, near=0.3) -> pd.DataFrame:
    """Failed disturbed starts [%], split by whether the line comes closer than ``near`` to a wall in the next ``ahead`` metres.
    Both numbers were fixed on the development tracks, before any validation result existed."""
    d = main(runs["p2"])
    x = d.drop_duplicates(["track", "scenario"])[["track", "scenario", "start_s"]]
    lo = []
    for r in x.itertuples():
        s, c, length = line_clearance(r.track)
        lo.append(c[np.mod(s - r.start_s, length) <= ahead].min())
    d = d.merge(x.assign(close=np.array(lo) < near).drop(columns="start_s"), on=["track", "scenario"]).assign(family=lambda y: np.where(y.controller == "slip-mpc", "SlipMPC", "residual"))
    rows = []
    for k, q in score.p2_sets(d).items():
        for (p, fam, close), g in q.groupby(["plan", "family", "close"], sort=False):
            rows.append({"set": k, "plan": p, "family": fam, "line": f"{'closer than' if close else 'at least'} {near:g} m", "draws": g.groupby(["track", "scenario"]).ngroups, "runs": len(g), "failed": int((~g.safe).sum()), "percent": 100 * float((~g.safe).mean())})
    return pd.DataFrame(rows).sort_values(["set", "family", "line"], kind="stable").reset_index(drop=True)


def near_walls(runs, plans) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(new failures per plan, set and family; how close the line is to a wall per track). ``line_wall``: smallest clearance of a car on the
    line within 2 m of the place of the failure. New: safe on the Phase I plan, failed on this one."""
    clear, share = {}, []
    for t in runs["laps"].track.unique():
        tk, (s, c, length) = bench.bench_track(t), line_clearance(t)
        clear[t], k = (s, c, length), np.arange(0, tk.ref.n, 5)
        fast = bench.speeds(bench.with_plan(tk, bench.plans()["v10_a4_b4"]))[0][k] > bench.plans()[REF]["v_cap"]
        share.append(dict(track=t, clearance_min=c.min(), clearance_median=np.median(c), near_share=100 * (c < 0.3).mean(), near_share_above_phase1_speed=100 * (c[fast] < 0.3).mean()))
    at = lambda t, s: clear[t][1][np.abs((clear[t][0] - s + clear[t][2] / 2) % clear[t][2] - clear[t][2] / 2) <= 2.0].min()  # noqa: E731
    rows = []
    for k, d in score.p2_sets(main(runs["p2"])).items():
        for p in plans:
            m = pd.concat([score.paired(score.pick(d, REF, c), score.pick(d, p, c)).assign(c=c) for c in d.controller.unique()])
            m = m[m.safe_ref & ~m.safe].assign(line_wall=lambda x: [at(*z) for z in zip(x.track, x.fail_s)], family=lambda x: np.where(x.c == "slip-mpc", "SlipMPC", "residual"))
            for fam, x in m.groupby("family"):
                w = x[x.failure == "wall_collision"]
                rows.append({"set": k, "plan": p, "family": fam, "new_failures": len(x), "draws": x.groupby(["track", "scenario"]).ngroups, "wall_hits": len(w), "hits_where_line_is_near": int((w.line_wall < 0.3).sum()),
                             "median_time_s": x.time_s.median()})
    return pd.DataFrame(rows), pd.DataFrame(share)


def recoveries(runs) -> pd.DataFrame:
    rows = []
    for k, d in score.p2_sets(runs["recovery"]).items():
        for (p, c), g in d.groupby(["plan", "controller"], sort=False):
            rows.append(dict(set=k, plan=p, controller=c, **score.recovery(g)))
    return pd.DataFrame(rows)


def new_failures(runs) -> pd.DataFrame:
    """Every run whose outcome differs from the same controller's on the Phase I plan: newly failed or newly safe."""
    out = []
    for k in ("laps", "P2-screened", "P2-raw"):
        d = main(runs["laps"]) if k == "laps" else score.p2_sets(main(runs["p2"]))[k[3:]]
        for p in d.plan.unique():
            for c in d.controller.unique() if p != REF else ():
                m = score.paired(score.pick(d, REF, c), score.pick(d, p, c))
                m = m[m.safe != m.safe_ref]
                out.append(m[["track", "mu_scale", "scenario", "failure", "fail_sector", "time_s"]].assign(set=k, plan=p, controller=c, change=np.where(m.safe, "newly safe", "new failure")))
    return pd.concat(out, ignore_index=True)[["set", "plan", "controller", "change", "track", "mu_scale", "scenario", "failure", "fail_sector", "time_s"]]


def undisturbed(runs) -> pd.DataFrame:
    """The undisturbed laps driven beside the recovery laps: up to 27 more start positions per track. Unsafe ones, per friction level."""
    d = main(runs["recovery"]).drop_duplicates(["plan", "controller", "track", "scenario"]).assign(twin=lambda x: x.twin_safe.astype(bool))
    n = d.groupby(["plan", "controller"], sort=False).twin.agg(laps="size", unsafe=lambda x: int((~x).sum()))
    k = d[~d.twin].groupby(["plan", "controller", "mu_scale"]).size().unstack(fill_value=0).add_prefix("unsafe_")
    where = d[~d.twin].assign(w=lambda x: x.track + " from " + x.start_s.round().astype(int).astype(str) + " m").groupby(["plan", "controller"]).w.agg(", ".join).rename("where")
    return n.join(k).join(where).fillna({c: 0 for c in k}).reset_index()


def normal_laps(dev, val, more, mu=0.6) -> pd.DataFrame:
    """All undisturbed laps at the lowest friction, unsafe of driven: the three standard starts, the laps beside the recovery runs, and
    the 16 extra starts per development track."""
    rows = []
    for split, r in (("dev", dev), ("val", val)):
        twin = r["recovery"].drop_duplicates(["plan", "controller", "track", "scenario"])
        parts = {"standard starts": r["laps"], "beside recovery runs": twin.assign(safe=twin.twin_safe.astype(bool)), **({"extra starts": more} if split == "dev" else {})}
        for name, d in parts.items():
            d = d[(d.mu_scale == mu) & d.plan.isin([REF, "v10_a4_b4", "v14_a4_b4"])]
            rows += [dict(split=split, starts=name, plan=p, controller=c, laps=len(g), unsafe=int((~g.safe).sum())) for (p, c), g in d.groupby(["plan", "controller"], sort=False)]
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


def remaining(runs, plan, fast) -> pd.DataFrame:
    """Per sector of ``plan``, in ms per lap: what driving loses against its own plan, what the fastest tested plan drives faster (same
    controllers), and what a higher corner cap would save (planner only: 80% of the grip at friction 0.8 and 1.0, if it were known)."""
    a, b = sectors(runs, [plan]), sectors(runs, [fast], plan)
    out = a[["track", "sector", "length", "plan_time", "time"]].assign(tracking=1e3 * a.late).merge(b[["track", "sector", "gain"]].assign(straight_line=1e3 * b.gain).drop(columns="gain"), on=["track", "sector"])
    g = bench.load_scenarios()["gates"]
    for mu in (0.8, 1.0):
        col = {}
        for t in out.track.unique():
            tk = bench.with_plan(bench.bench_track(t), bench.plans()[plan])
            ref, x = tk.ref, g[g.track == t]
            k = np.searchsorted(np.r_[0.0, np.mod(x.s.to_numpy()[1:] - x.s.iloc[0], ref.length)], np.mod(ref.s - x.s.iloc[0], ref.length), side="right") - 1
            grip = 0.8 * mu * NOMINAL_PARAMS["mu"] * 9.81
            dt = ref.ds / bench.speeds(tk)[0] - ref.ds / tk.plan(grip, None, True)
            col.update({(t, n): 1e3 * float(dt[k == i].sum()) for i, n in enumerate(x.sector)})
        out[f"corner_cap_{mu:g}"] = [col[key] for key in zip(out.track, out.sector)]
    return out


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
    out = out.assign(order=[order[k] for k in zip(out.track, out.sector)]).sort_values(["plan", "order"]).drop(columns="order")
    return out.assign(cum_gain=out.groupby(["plan", "track"]).gain.cumsum())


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
            ok = {p: score.disturbances(score.pick(d, REF, c), score.pick(d, p, c))["ok"] for p in d.plan.unique()}
            for keep, kw in ((True, dict(fc=color(c), ec="white", lw=1.2, label=NAMES[c])), (False, dict(fc="white", ec=color(c), lw=1.6))):
                pts = [(lap[p, c], f[p, c]) for p in ok if ok[p] == keep]
                ax.scatter(*np.array(pts).reshape(-1, 2).T, s=52, marker=MARK[c], zorder=4 if keep else 3, **kw)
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
    h, n = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], ls="", marker="o", ms=7, mfc=MUTED, mec=MUTED), plt.Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=MUTED, mew=1.6)]
    axes[0].legend(h, [*n, "within 1 point of its Phase I rate", "more than that"], frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def failure_map(runs, plans, path, title):
    """Where laps (X) and P2-screened starts (dots) fail, one row per plan. Dot area: number of failed runs at that place."""
    tr = list(runs["laps"].track.unique())
    fig, axes = plt.subplots(len(plans), len(tr), figsize=(3.3 * len(tr), 3.0 * len(plans)), squeeze=False)
    laps, p2 = main(runs["laps"]), main(score.p2_sets(runs["p2"])["screened"])
    for row, p in zip(axes, plans):
        for ax, t in zip(row, tr):
            ref = bench.bench_track(t).ref
            ax.plot(np.r_[ref.x, ref.x[0]], np.r_[ref.y, ref.y[0]], color="#c9c9c5", lw=3, zorder=1, solid_joinstyle="round")
            n = {}
            for c, off in (("slip-mpc", 1), ("residual", -1)):
                pickc = lambda d: d[(d.plan == p) & (d.track == t) & ~d.safe & ((d.controller == "slip-mpc") == (c == "slip-mpc"))]  # noqa: E731
                n[c] = [len(pickc(p2)), len(pickc(laps))]
                for d, m in ((pickc(p2), "o"), (pickc(laps), "X")):
                    if len(d):
                        g = d.assign(at=(d.fail_s / 10).round() * 10 % ref.length).groupby("at").size()
                        x, y, psi = np.array([ref.pose_at(s) for s in g.index]).T
                        w = 0.022 * np.ptp(np.r_[ref.x, ref.y]) * off  # SlipMPC left of the line, residual right of it
                        ax.scatter(x - w * np.sin(psi), y + w * np.cos(psi), s=26 * g if m == "o" else 60, marker=m, color=color(c), ec="white", lw=0.9, zorder=3 if m == "o" else 4)
            ax.set_aspect("equal"), ax.set_axis_off()
            a, b = n["slip-mpc"], n["residual"]
            ax.set_title(f"{t}, {bench.plans()[p]['v_cap']:g} m/s", fontsize=10, color=INK, loc="left", pad=12)
            ax.text(0, 1.0, f"starts {a[0]} / {b[0]}, laps {a[1]} / {b[1]}", transform=ax.transAxes, fontsize=8.5, color=MUTED)
    dot = lambda m, c: plt.Line2D([], [], ls="", marker=m, ms=8, mfc=c, mec="white")  # noqa: E731
    fig.legend([dot("o", ORANGE), dot("o", BLUE), dot("X", ORANGE), dot("X", BLUE)], ["disturbed starts: SlipMPC (1 run each)", "residual (3 seeds each)", "normal laps: SlipMPC", "residual"],
               ncol=4, frameon=False, fontsize=9, labelcolor=INK, loc="lower center")
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=125)
    plt.close(fig)


def sector_figure(near, far, path, title):
    """Per sector of the Phase I lap: time that a higher top speed saves (driven) and that a higher corner limit would save (planner only).
    ``near`` and ``far``: ``remaining`` with the 10 m/s plan and with the fastest one."""
    tr = list(far.track.unique())
    fig, axes = plt.subplots(len(tr), 1, figsize=(11, 2.25 * len(tr)), squeeze=False)
    top = 1.08 * (far.straight_line + far.corner_cap_1).max() / 1e3
    for ax, t in zip(axes[:, 0], tr):
        a, b = near[near.track == t], far[far.track == t]
        x, base = np.arange(len(b)), np.zeros(len(b))
        for y, col in zip((a.straight_line, b.straight_line.to_numpy() - a.straight_line.to_numpy(), b["corner_cap_0.8"], b.corner_cap_1 - b["corner_cap_0.8"]), STACK):
            y = np.maximum(np.asarray(y), 0) / 1e3
            ax.bar(x, y, bottom=base, width=0.66, color=col, ec="white", lw=0.8, zorder=3)
            base += y
        ax.set_xticks(x, b.sector, fontsize=7.5)
        ax.set_ylim(0, top)
        sums = [z / 1e3 for z in (a.straight_line.sum(), b.straight_line.sum(), b["corner_cap_0.8"].sum(), b.corner_cap_1.sum())]
        ax.set_title(f"{t}, {b.time.sum():.1f} s:  top speed {sums[0]:.1f} to {sums[1]:.1f} s,  corner limit {sums[2]:.1f} to {sums[3]:.1f} s,  tracking {round(b.tracking.sum() / 1e3, 2) + 0.0:.2f} s", fontsize=9.5, color=INK, loc="left")
        ax.set_ylabel("s per lap", fontsize=8.5, color=MUTED)
        ax.margins(x=0.01)
        _style(ax)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in STACK]
    fig.legend(h, ["10 m/s (driven)", "up to 14 m/s and 4.94 m/s² (driven)", "corner limit for friction 0.8 (planner only)", "for friction 1.0 (planner only)"], ncol=4, frameon=False, fontsize=9, labelcolor=INK, loc="lower center")
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.035, 1, 0.985))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def named(names, f, *args) -> dict:
    r = f(*args)
    return dict(zip(names, r if isinstance(r, tuple) else (r,)))


def tables(runs, split) -> list[tuple]:
    """(names, function, arguments) of every table. They do not depend on each other."""
    plans, tracks, sel = list(runs["laps"].plan.unique()), list(runs["laps"].track.unique()), bench.spec()["selection"]
    listed = score.read_shortlist(HERE / "step1_shortlist.txt") if split == "val" else None  # only its plans can be selected; it is empty
    out = [(("text",), score.select_text, runs, REF, split, listed, DESCRIPTIVE if split == "val" else ()), (("same_plan",), matched, runs), (("changes",), changes, runs), (("new_failures",), new_failures, runs), (("against_slipmpc",), budget, runs), (("rates_friction",), rates, runs, "mu_scale"),
           (("rates_track",), rates, runs, "track"), (("per_grip",), per_grip, runs), (("switched",), switched, runs), (("screened_out",), score.screened_out, runs["p2"]), (("screened_draws",), screened_draws, runs),
           (("near_walls", "line_clearance"), near_walls, runs, [p for p in plans if p != REF]), (("by_clearance",), by_clearance, runs), (("inputs_outside", "inputs_outside_groups"), outside, runs), (("failure_places",), places, runs, plans)]
    if split == "dev":
        out.append((("plans", "contributions"), contributions, runs))
    if "recovery" in runs:
        out += [(("recovery",), recoveries, runs), (("undisturbed",), undisturbed, runs)]
    if "stints" in runs:
        driven = list(runs["stints"].plan.unique())
        out += [(("verdicts", "comparisons"), score.judge, runs, REF, bench.spec()["min_gain_percent"] if split == "dev" else sel["min_validation_gain_percent"]), (("sectors",), sectors, runs, driven),
                (("plan_limits",), limits_share, driven, tracks), *[((f"remaining_{p}",), remaining, runs, REF, p) for p in ("v10_a4_b4", "v14_a4.94_b4.94") if p in driven]]
    return out


def main_(dev, val, out, figures):
    out.mkdir(parents=True, exist_ok=True), figures.mkdir(parents=True, exist_ok=True)
    for split, folders in (("dev", dev), ("val", val)):
        if not folders:
            continue
        runs = gather(folders)
        with ProcessPoolExecutor(6) as ex:
            got = {k: v for f in [ex.submit(named, *t) for t in tables(runs, split)] for k, v in f.result().items()}
        print(f"\n######## {split}\n{got.pop('text')}")
        for name, d in got.items():
            d.to_csv(out / f"{split}_{name}.csv", index=not isinstance(d.index, pd.RangeIndex), float_format="%.4g")
            print(f"\n== {split}_{name}\n{(d[d.mu_scale == 'all'] if name == 'changes' else d.head(20) if name == 'new_failures' else d).round(2).to_string()}")
        tracks, some = {"dev": "development", "val": "validation"}[split], [p for p in (REF, "v10_a4_b4", "v14_a4_b4") if p in set(runs["laps"].plan)]
        if split == "dev":
            frontier(runs, figures / "step1_dev_frontier.png", "Faster plans and disturbed starts, development tracks")
        failure_map(runs, some, figures / f"step1_{split}_failures.png", f"Where runs fail as the top speed rises, {tracks} tracks (failed runs: SlipMPC / residual)")
        if "remaining_v14_a4.94_b4.94" in got:
            sector_figure(got["remaining_v10_a4_b4"], got["remaining_v14_a4.94_b4.94"], figures / f"step1_{split}_sectors.png", "Where the Phase I lap could be faster, per sector (S straight, C corner)")
    if dev and val:
        a, b = gather(dev), gather(val)
        for name, d in (("all_tracks", all_tracks(a, b)), ("normal_laps", normal_laps(a, b, bench.load(HERE / "step1_dev_starts")["laps"]))):
            d.to_csv(out / f"{name}.csv", index=False, float_format="%.4g")
            print(f"\n== {name}\n{d.round(2).to_string()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev", nargs="*", default=[HERE / d for d in ("step1_dev", "step1_dev_stints", "step1_dev_stints_v10", "step1_dev_stints_v14", "step1_dev_recovery")])
    ap.add_argument("--val", nargs="*", default=[HERE / d for d in ("step1_val", "step1_val_recovery")])
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "step1_tables")
    ap.add_argument("--figures", type=pathlib.Path, default=pathlib.Path("docs/assets/phase2"))
    a = ap.parse_args()
    main_(a.dev, a.val, a.out, a.figures)
