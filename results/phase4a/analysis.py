"""Phase IV-A: what the saved runs and the branches say (docs/phase4a.md). Written and frozen before the branches were driven.

    PYTHONPATH=. uv run python results/phase4a/analysis.py            # reads results/phase4a/, writes results/phase4a/tables/

Development, validation and historical final runs are never added up. ``weight`` makes the random part of the sample stand for all saved runs of its set;
cases that are only there as a match have weight 0 and count nowhere but in ``matched``. Intervals: 95% bootstrap over corners (pushes) or starts.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from pilot import counterfactual as cf

HERE = pathlib.Path(__file__).parent
C = cf.spec()
R, BEST, SEEDS, MUS = C["rules"], C["sample"]["best_fixed"], C["seeds"], (0.6, 0.65, 0.8, 1.0)
CATS = ["both succeed", "RL rescues", "RL causes failure", "both fail"]
CLASSES = {(True, False): "helpful", (False, True): "harmful", (True, True): "not needed", (False, False): "no difference"}  # (original safe, residual off safe)
GROUPS = {  # rows of the pairing table: kinds are different questions, so they are not added up either
    "normal laps": lambda d: d.kind.eq("laps") & d.mu_scale.isin(MUS), "normal laps, friction 0.55": lambda d: d.kind.eq("laps") & ~d.mu_scale.isin(MUS), "16 more starts, friction 0.6": lambda d: d.kind.eq("more"),
    "flying-lap runs": lambda d: d.kind.eq("stints") & d.mu_scale.isin(MUS), "P2-raw": lambda d: d.kind.eq("p2") & d.raw.eq(True), "P2-screened": lambda d: d.kind.eq("p2") & d.screened.eq(True),
    **{f"{p} pushes, {n}": (lambda d, p=p, n=n: d.push.eq(p) & d.level.eq(n)) for p in ("side", "yaw") for n in ("moderate", "strong")}, "all pushes": lambda d: d.kind.eq("pushes"),
}


# ------------------------------------------------------------------------------------------------ intervals
def cluster(d: pd.DataFrame) -> pd.Series:
    """Runs that belong together: at one corner, or from one start."""
    return d.track + d.direction + d.corner.where(d.kind == "pushes", d.mu_scale.astype(str) + "#" + d.scenario.astype(str))


def ratio(num, den, groups, n=None, seed=0) -> tuple[float, float, float]:
    """100 * sum(num) / sum(den) with its bootstrap interval over ``groups``."""
    t = pd.DataFrame(dict(a=np.asarray(num, float), b=np.asarray(den, float), g=np.asarray(groups))).groupby("g")[["a", "b"]].sum().to_numpy()
    if not len(t) or t[:, 1].sum() <= 0:
        return (np.nan,) * 3
    pick = np.random.default_rng(seed).multinomial(len(t), np.full(len(t), 1 / len(t)), size=n or R["bootstrap"])
    x = pick @ t
    x = x[x[:, 1] > 0]
    return 100 * t[:, 0].sum() / t[:, 1].sum(), *(float(q) for q in np.percentile(100 * x[:, 0] / x[:, 1], [2.5, 97.5]))


def auc(x, one, w) -> float:
    """How often a run of the first group has the larger value than one of the second, ties half: 0.5 says nothing, 0 and 1 tell them apart."""
    ok = np.isfinite(x)
    x, one, w = x[ok], one[ok], w[ok]
    a, b = w * one, w * ~one
    if a.sum() <= 0 or b.sum() <= 0:
        return np.nan
    _, i = np.unique(x, return_inverse=True)
    pa, pb = np.bincount(i, a), np.bincount(i, b)
    return float((pa * (np.cumsum(pb) - pb / 2)).sum() / (a.sum() * b.sum()))


def auc_interval(x, one, w, groups, n=1000) -> tuple[float, float, float]:
    _, g = np.unique(groups, return_inverse=True)
    pick = np.random.default_rng(0).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), size=n)
    v = [auc(x, one, w * p[g]) for p in pick]
    return auc(x, one, w), *(float(q) for q in np.nanpercentile(v, [2.5, 97.5]))


# ------------------------------------------------------------------------------------------------ 1. the saved runs, side by side
def pairing(p: pd.DataFrame, by=()) -> pd.DataFrame:
    rows = []
    for name, f in GROUPS.items():
        for key, d in p[f(p)].groupby(["set", "seed", *by]):
            n = d.category.value_counts()
            pts = ratio(d.safe_mpc.astype(int) - d.safe.astype(int), np.ones(len(d)), cluster(d))
            rows.append(dict(zip(("set", "seed", *by), key), kind=name, runs=len(d), **{c: int(n.get(c, 0)) for c in CATS}, failed_mpc=int((~d.safe_mpc).sum()), failed_rl=int((~d.safe).sum()), points=pts[0], lo=pts[1], hi=pts[2]))
    return pd.DataFrame(rows)


def hindsight_saved(s: pd.DataFrame) -> pd.DataFrame:
    """Choosing between whole saved runs after they have ended. The options reach a push in slightly different states, so this is not yet about an intervention."""
    rows = []
    for name, f in GROUPS.items():
        for where, d in s[f(s)].groupby("set"):
            t = d.pivot(index=cf.SCENARIO, columns="seed", values="safe")
            if not {*SEEDS} <= set(t.columns):
                continue
            best = ~t[BEST]
            options = {**{f"seed {i}": [i] for i in SEEDS}, **({"SlipMPC": [-1], "best of SlipMPC and the best seed": [-1, BEST], "best of SlipMPC and all seeds": [-1, *SEEDS]} if -1 in t else {}), "best of all seeds": SEEDS}
            for o, who in options.items():
                bad = ~t[who].any(axis=1)
                rows.append(dict(set=where, kind=name, option=o, hindsight=len(who) > 1, runs=len(t), failed=int(bad.sum()), best_fixed_failed=int(best.sum()), saved=int((best & ~bad).sum()), lost=int((~best & bad).sum())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ 2. the branches
def load(folder: pathlib.Path, parts) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(cases with ``row`` values, one row per run, the course of the runs)"""
    cases = cf.cases_table()
    read = lambda n: pd.concat([pd.read_csv(folder / f"{p}_{n}.csv.gz", low_memory=False, keep_default_na=False, na_values=[""]) for p in parts], ignore_index=True)  # noqa: E731
    runs, series = read("runs"), read("series")
    runs[["instant", "rule", "failure"]] = runs[["instant", "rule", "failure"]].fillna("")
    cases = cases[cases.set.isin(parts)].copy()
    cases["cluster"] = cluster(cases)
    return cases, runs, series.assign(flags=series["flags"].fillna(""))


def wide(cases, runs) -> pd.DataFrame:
    """One row per case and instant, a column per variant: was that run safe? ``other seeds`` are named by their seed."""
    o = runs[runs.variant == "original"].set_index("id")
    t = runs[runs.variant != "original"].pivot(index=["id", "instant"], columns="variant", values="safe").reset_index()
    t["original"], t["violation"] = t.id.map(o.safe), t.id.map(o.t_violation)
    return cases.merge(t, on="id", validate="one_to_many")


OPTIONS = {  # name: variants among which hindsight chooses; one variant alone is a rule that could be followed without knowing anything
    "residual off": ["off"], "residual halved": ["half"], "residual x 1.5": ["more"], "off or half, hindsight": ["original", "off", "half"], "nudge left or right, hindsight": ["original", "nudge_left", "nudge_right"],
    "off, half or another seed, hindsight": ["original", "off", "half", "seed0", "seed1", "seed2"],
}


def what_branches_do(w: pd.DataFrame) -> pd.DataFrame:
    rows, w = [], w[w.weight > 0].assign(all="all")
    w["what"] = np.where(w.kind == "pushes", w.push + " pushes", np.where(w.kind == "p2", "disturbed starts", np.where(w.mu_scale.isin(MUS), "laps", "laps, friction 0.55")))
    both = pd.concat([w, w[w.kind == "pushes"].assign(what="all pushes")])
    both = pd.concat([both.assign(who=both.seed.map(lambda s: f"seed {s}")), both.assign(who="all seeds")])
    for (where, what, who, instant), d in both.groupby(["set", "what", "who", "instant"]):
        bad, g = ~d.original.astype(bool), d.cluster
        options = {**OPTIONS, **{f"residual of seed {s}": [f"seed{s}"] for s in SEEDS if who != "all seeds" and who != f"seed {s}"}}
        for name, cols in options.items():
            cols = [c for c in cols if c in d and d[c].notna().any()]
            if not [c for c in cols if c != "original"]:
                continue
            ok = d[cols].eq(True).any(axis=1)
            save, lose, net = ratio(d.weight * (bad & ok), d.weight * bad, g), ratio(d.weight * (~bad & ~ok), d.weight * ~bad, g), ratio(d.weight * ((bad & ok).astype(int) - (~bad & ~ok).astype(int)), d.weight * bad, g)
            rows.append(dict(set=where, what=what, who=who, instant=instant, option=name, failed=int(bad.sum()), saved=int((bad & ok).sum()), safe=int((~bad).sum()), lost=int((~bad & ~ok).sum()), saved_share=save[0], saved_lo=save[1], saved_hi=save[2],
                             lost_share=lose[0], lost_lo=lose[1], lost_hi=lose[2], net_share=net[0], net_lo=net[1], net_hi=net[2], failure_rate=100 * (d.weight * bad).sum() / d.weight.sum(), new_failure_rate=100 * (d.weight * ~ok).sum() / d.weight.sum()))
    return pd.DataFrame(rows)


def by_category(w: pd.DataFrame) -> pd.DataFrame:
    """The four groups of the saved runs, branched. Counts of driven cases, not weighted."""
    d = w[w.weight > 0]
    d = d.assign(what=np.where(d.kind == "pushes", "pushes", np.where(d.kind == "p2", "disturbed starts", "laps")))
    names = [v for v in ("off", "half", "seed0", "seed1", "seed2", "more", "nudge_left", "nudge_right") if v in d]
    rows = []
    for key, g in d.groupby(["set", "what", "instant", "category"]):
        rows.append(dict(zip(("set", "what", "instant", "category"), key), cases=len(g), original=int(g.original.sum()), **{n: f"{int(g[n].eq(True).sum())}/{int(g[n].notna().sum())}" for n in names}))
    return pd.DataFrame(rows)


def matched(w: pd.DataFrame) -> pd.DataFrame:
    """Every failure beside the most similar safe run: how often does a change save the one, and how often does it lose the other?"""
    first, rows = w[w.instant.isin(["onset", "lead"])], []
    first = first.assign(what=np.where(first.kind == "pushes", first.push + " pushes", np.where(first.kind == "p2", "disturbed starts", "laps")))
    m = first[first.match_of != ""].assign(of=lambda d: d.match_of.str.split(" ")).explode("of")
    for v in ("off", "half"):
        x = first[~first.original.astype(bool) & first.anchor_m.isna()].merge(m[["of", "original", v]], left_on="case", right_on="of", suffixes=("", "_match"))
        x = x[x[v].notna() & x[f"{v}_match"].notna()]
        for key, g in x.groupby(["set", "what"]):
            rows.append(dict(set=key[0], what=key[1], change=v, pairs=len(g), failure_saved=int(g[v].eq(True).sum()), match_lost=int(g[f"{v}_match"].eq(False).sum())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ 3. what is different when the residual hurts
def features(cases, runs, series) -> pd.DataFrame:
    """The first 0.3 s after the push begins, in the run as it was, up to the first violation. ``slide``, ``friction``: only the simulator knows them."""
    o = runs[runs.variant == "original"].set_index("id")
    at = runs[runs.instant == "onset"].groupby("id")["at"].first()
    n, rows = round(C["window_s"] / cf.TS), []
    push = cases[cases.kind == "pushes"].set_index("id")
    for i, g in series[(series.variant == "original") & series.id.isin(push.index)].groupby("id"):
        if i not in at:
            continue
        k0, g = int(at[i]), g.set_index("k")
        end = o.t_violation[i]
        w = g[(g.index >= k0) & (g.index < k0 + n) & (g.t - g.t[k0] < (end if end == end else np.inf))]
        a, b = g.loc[k0], g.loc[k0 + C["branch"]["after_steps"]]
        turn, asks, res = -np.sign(w.excess), w.delta_mpc - w.steer_line, w[[f"res{s}" for s in SEEDS]]
        rows.append(dict(
            id=i, speed=a.v, over_plan=a.v - a.v_plan, curvature=abs(a.kappa), friction=push.mu_scale[i], accel=a.a_mpc, line_error=abs(b.e_y), rotation=abs(b.excess), sideslip=abs(b.beta), slide_front=w.slide_front.max(), slide_rear=w.slide_rear.max(),
            residual_size=w.delta_res.abs().mean(), residual_counters=(turn * w.delta_res).mean(), mpc_counters=(turn * asks).mean(), residual_against_mpc=(-np.sign(asks) * w.delta_res).mean(), servo_limited=w["flags"].str.contains("steer_rate").mean(),
            mpc_step_limited=w["flags"].str.contains("steer_step").mean(), planned_slack=w.slack.max(), planned_line_error=w.plan_ey.max(), planned_rear_slip=w.plan_alpha_rear.max(), prediction_error=w.miss_yaw_rate.abs().mean(),
            disagreement=(res.max(axis=1) - res.min(axis=1)).mean(), signs_differ=(np.sign(res).nunique(axis=1) > 1).mean(), outside_training=(w.outside > 0).mean()))
    return pd.DataFrame(rows)


def classes(w: pd.DataFrame) -> pd.DataFrame:
    """What the residual did for every push, by the branch at its begin: helpful, harmful, not needed, or no difference (the car fails either way)."""
    d = w[(w.instant == "onset") & (w.kind == "pushes")].copy()
    d["class"] = [CLASSES[bool(a), bool(b)] for a, b in zip(d.original, d.off)]
    return d


def contrasts(k: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """AUC of every feature on dev and val. ``pivotal``: harmful against helpful. ``danger``: all failures against all safe runs. A feature that is as good at
    the second says that the car is in trouble, not that the residual is to blame. ``confirmed``: both intervals of ``pivotal`` on the same side of 0.5."""
    d, rows = k[k.weight > 0].merge(f, on="id"), []
    for name in [c for c in f if c != "id"]:
        row = dict(feature=name)
        for where in ("dev", "val"):
            x = d[d.set == where]
            p = x[x["class"].isin(["helpful", "harmful"])]
            v = auc_interval(p[name].to_numpy(float), p["class"].eq("harmful").to_numpy(), p.weight.to_numpy(), p.cluster.to_numpy())
            q = x[~x.original.astype(bool)]
            row.update({f"{where}_harmful": p[p["class"] == "harmful"][name].median(), f"{where}_helpful": p[p["class"] == "helpful"][name].median(), f"{where}_pivotal": v[0], f"{where}_lo": v[1], f"{where}_hi": v[2],
                        f"{where}_danger": auc(x[name].to_numpy(float), ~x.original.to_numpy(bool), x.weight.to_numpy()), f"{where}_among_failures": auc(q[name].to_numpy(float), q["class"].eq("harmful").to_numpy(), q.weight.to_numpy())})
        row["confirmed"] = bool((row["dev_lo"] > 0.5 and row["val_lo"] > 0.5) or (row["dev_hi"] < 0.5 and row["val_hi"] < 0.5))
        rows.append(row)
    return pd.DataFrame(rows)


EVENTS = {"MPC plans too much slip": "plan_slip", "servo at full speed": "steer_rate", "rear slip above the MPC's limit": "slip_rear", "rear tires slide": "slide_rear", "front tires slide": "slide_front", "steering at full lock": "steer_angle",
          "MPC step at its limit": "steer_step", "input outside training": "policy_range"}


def before_violation(k: pd.DataFrame, runs, series) -> pd.DataFrame:
    """Failed pushes: in how many of them something happened between the push and the first violation, and how long before it (median)."""
    o, d = runs[runs.variant == "original"].set_index("id"), k[~k.original.astype(bool) & (k.weight > 0)]
    s, rows = series[(series.variant == "original") & series.id.isin(d.id)], []
    at, g = runs[runs.instant == "onset"].groupby("id")["at"].first(), dict(list(s.groupby("id")))
    for c in d.to_dict("records"):
        x = g[c["id"]]
        t = x.t - x.t[x.k == at[c["id"]]].iloc[0]
        end = o.t_violation[c["id"]]
        x, t = x[(t >= 0) & (t <= end)], t[(t >= 0) & (t <= end)]
        first = {e: t[x["flags"].str.split(" ").map(lambda v, f=f: f in v)].min() for e, f in EVENTS.items()}
        first["residual turns with the skid"] = t[(np.sign(x.excess) * x.delta_res > 0.01) & (t > 0.05)].min()
        rows.append({"set": c["set"], "class": c["class"], "violation": end, **first})
    e = pd.DataFrame(rows)
    out = []
    for (where, cl), x in e.groupby(["set", "class"]):
        for name in [*EVENTS, "residual turns with the skid"]:
            v = x[name]
            out.append(dict(set=where, **{"class": cl}, event=name, failures=len(x), happened=int(v.notna().sum()), after_push=v.median(), before_violation=(x.violation - v).median(), violation_after=x.violation.median()))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ 4. what could be known in time
def known(cases, runs, series) -> pd.DataFrame:
    """What a controller has measured or computed 0.1 s after the push began, before it acts. No friction, no tires, not told of the push. Signs: against the rotation."""
    at, rows = runs[runs.instant == "onset"].groupby("id")["at"].first(), []
    ids = set(cases[cases.kind == "pushes"].id) & set(at.index)
    for i, g in series[(series.variant == "original") & series.id.isin(ids)].groupby("id"):
        g = g.set_index("k")
        k = int(at[i])
        old, x = g.loc[k], g.loc[k + C["branch"]["after_steps"]]
        q, res = np.sign(x.excess) or 1.0, [x[f"res{s}"] for s in SEEDS]
        rows.append(dict(id=i, v=x.v, over_plan=x.v - x.v_plan, curvature=abs(x.kappa), into_curve=q * x.kappa, accel=x.a_mpc, line_error=abs(x.e_y), line_side=q * x.e_y, rotation=abs(x.excess), sideslip=abs(x.beta), sideslip_side=q * x.beta, wheels=-q * (x.delta - x.steer_line),
                         mpc=-q * (x.delta_mpc - x.steer_line), residual=-q * x.delta_res, slack=x.slack, plan_ey=x.plan_ey, plan_slip=x.plan_alpha_rear, surprise=abs(old.miss_yaw_rate), disagreement=max(res) - min(res), outside=float(x.outside > 0)))
    return pd.DataFrame(rows).fillna(0.0)


def logistic(X, y, w, ridge) -> np.ndarray:
    """Weights of a logistic regression, the constant last and without penalty."""
    X, w = np.c_[X, np.ones(len(X))], w / w.mean()

    def f(b):
        z = X @ b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        return (w * (np.logaddexp(0, z) - y * z)).sum() + ridge / 2 * (b[:-1] ** 2).sum(), X.T @ (w * (p - y)) + ridge * np.r_[b[:-1], 0]

    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=5000)).x


ARMS = ["original", "off", "half"]


def selector(w: pd.DataFrame, x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A choice made once, 0.1 s after the push began, between going on, residual off and residual halved: the one that a model from the development tracks
    calls most likely to stay safe. Its choices are looked up among the branches, nothing is driven with it. So this is a projection, not a controller."""
    d = w[(w.instant == "after") & (w.kind == "pushes") & (w.weight > 0)].merge(x, on="id")
    names = [c for c in x if c != "id"]
    fit = d[d.set == "dev"]
    m, s = fit[names].mean(), fit[names].std().replace(0, 1)
    Z = lambda q: ((q[names] - m) / s).to_numpy(float)  # noqa: E731
    beta = {a: logistic(Z(fit), fit[a].astype(float).to_numpy(), fit.weight.to_numpy(), C["selector"]["ridge"]) for a in ARMS}
    p = np.stack([1 / (1 + np.exp(-(np.c_[Z(d), np.ones(len(d))] @ beta[a]))) for a in ARMS], 1)
    d = d.assign(choice=[ARMS[i] for i in p.argmax(1)], **{f"p_{a}": p[:, i] for i, a in enumerate(ARMS)})
    d["chosen_safe"] = [bool(getattr(r, r.choice)) for r in d.itertuples()]
    rows = []
    for (where, who), g in pd.concat([d.assign(who=d.seed.map(lambda q: f"seed {q}")), d.assign(who="all seeds")]).groupby(["set", "who"]):
        bad, how = ~g.original.astype(bool), {"selector": g.chosen_safe, "hindsight": g[ARMS].eq(True).any(axis=1), "always off": g.off.eq(True), "always half": g.half.eq(True)}
        for name, ok in how.items():
            ok = ok.astype(bool)
            a, b, c = ratio(g.weight * (bad & ok), g.weight * bad, g.cluster), ratio(g.weight * (~bad & ~ok), g.weight * ~bad, g.cluster), ratio(g.weight * ((bad & ok).astype(int) - (~bad & ~ok).astype(int)), g.weight * bad, g.cluster)
            rows.append(dict(set=where, who=who, how=name, fitted_here=where == "dev" and name == "selector", failed=int(bad.sum()), saved=int((bad & ok).sum()), safe=int((~bad).sum()), lost=int((~bad & ~ok).sum()), changed_share=100 * (g.weight * (g.choice != "original")).sum() / g.weight.sum() if name == "selector" else np.nan,
                             saved_share=a[0], saved_lo=a[1], saved_hi=a[2], lost_share=b[0], lost_lo=b[1], lost_hi=b[2], net_share=c[0], net_lo=c[1], net_hi=c[2], failure_rate=100 * (g.weight * bad).sum() / g.weight.sum(), new_failure_rate=100 * (g.weight * ~ok).sum() / g.weight.sum()))
    return pd.DataFrame(rows), pd.DataFrame({a: beta[a] for a in ARMS}, index=[*names, "constant"]).reset_index(names="input"), d[["id", "set", "seed", "weight", *ARMS, "choice", "chosen_safe", *[f"p_{a}" for a in ARMS]]]


# ------------------------------------------------------------------------------------------------ 5. the rules
def verdict(b: pd.DataFrame, s: pd.DataFrame) -> dict:
    """Is Phase IV-B justified? Pushes of the validation tracks with the best fixed policy (docs/phase4a.md)."""
    q = b[(b.set == "val") & (b.what == "all pushes") & (b.who == f"seed {BEST}") & (b.instant == "after")].set_index("option").saved_share
    z = s[(s.set == "val") & (s.who == f"seed {BEST}") & (s.how == "selector")].iloc[0]
    room, chance = float(q["off or half, hindsight"]), float(q["nudge left or right, hindsight"])
    out = dict(room=dict(saved_share=room, needed=R["room_share"], controls=chance, needed_over_controls=R["room_over_controls"], met=bool(room >= R["room_share"] and room - chance >= R["room_over_controls"])),
               signal=dict(net_share=float(z.net_share), interval=[float(z.net_lo), float(z.net_hi)], needed=R["signal_share"], met=bool(z.net_share >= R["signal_share"] and z.net_lo > 0)),
               harm=dict(lost_share=float(z.lost_share), interval=[float(z.lost_lo), float(z.lost_hi)], allowed=R["harm_points"], met=bool(z.lost_share <= R["harm_points"])))
    out["phase_4b_justified"] = all(out[k]["met"] for k in ("room", "signal", "harm"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=pathlib.Path, default=HERE)
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "tables")
    ap.add_argument("--parts", nargs="+", default=list(C["sets"]))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (cf.DIR / "protocol.json").exists() and (bad := cf.changed()):
        print("warning: changed since the freeze: " + ", ".join(bad), file=sys.stderr)
    s = pd.concat([cf.saved(x) for x in a.parts], ignore_index=True)
    p = cf.pairs(s)
    cases, runs, series = load(a.runs, a.parts)
    if not runs.same_before.astype(bool).all():
        raise SystemExit("error: a branch is not the same run before the branch")
    w = wide(cases, runs)
    k, f = classes(w), features(cases, runs, series)
    b = what_branches_do(w)
    sel, model, chosen = selector(w, known(cases, runs, series))
    tables = dict(pairs=pairing(p), pairs_by_friction=pairing(p, ["mu_scale"]), hindsight_saved=hindsight_saved(s), branches=b, by_category=by_category(w), matched=matched(w), features=k[["id", "set", "seed", "category", "class", "weight"]].merge(f, on="id"),
                  contrasts=contrasts(k, f), before_violation=before_violation(k, runs, series), selector=sel, selector_model=model, selector_choices=chosen,
                  classes=k[k.weight > 0].groupby(["set", "seed", "push", "class"]).agg(cases=("id", "size"), stands_for=("weight", "sum")).reset_index())
    for n, t in tables.items():
        t.to_csv(a.out / f"{n}.csv", index=False, float_format="%.6g")
    if {"dev", "val"} <= set(a.parts):
        v = verdict(b, sel)
        (a.out / "verdict.json").write_text(json.dumps(v, indent=1) + "\n")
        print(json.dumps(v, indent=1))
    return tables


if __name__ == "__main__":
    main()
