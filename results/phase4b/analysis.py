"""Phase IV-B: what an intervention still saves, by the time it comes (docs/phase4b.md). Written and frozen before the branches were driven.

    PYTHONPATH=. uv run python results/phase4b/analysis.py            # reads results/phase4b/, writes results/phase4b/tables/

Development, validation and historical final pushes are never added up. ``weight`` makes the cases stand for all saved pushes of their set, as in Phase IV-A;
strong yaw pushes have more cases and use ``weight_strong``. A push that breaks a rule before the intervention stays in every count as not saved.
Intervals: bootstrap over corners, 95% if nothing else is said. All delays share the same cases and the same resamples, so differences are paired.
"""

import argparse
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
import run as study  # noqa: E402

from pilot import counterfactual as cf  # noqa: E402

_s = importlib.util.spec_from_file_location("phase4a_analysis", HERE.parent / "phase4a/analysis.py")
old = importlib.util.module_from_spec(_s)
_s.loader.exec_module(old)

C, R, DELAYS = study.C, study.C["rules"], study.DELAYS
CHANGES, NUDGES = list(C["changes"]), list(C["controls"])
LATER = [d for d in DELAYS if d >= C["first_possible_ms"]]
HINDSIGHT = {"off or half": ["off", "half"], "two nudges": ["left3", "right3"], "four changes": CHANGES, "four nudges": NUDGES, "changes or nudges": CHANGES + NUDGES}  # the best of these and of going on, known afterwards
FELT = ["rotation", "rotation_step", "slip_step", "miss_yaw_rate_now", "miss_slip_now"]
WIDE = [0.625, 99.375]  # percentiles of the interval of the rules
assert np.isclose(WIDE[1] - WIDE[0], R["interval"])


# ------------------------------------------------------------------------------------------------ the pushes, and who counts how much
def load(folder: pathlib.Path, parts):
    read = lambda n: pd.concat([pd.read_csv(folder / f"{p}_{n}.csv.gz", low_memory=False, keep_default_na=False, na_values=[""]) for p in parts], ignore_index=True)  # noqa: E731
    d = study.cases_table()
    d = d[d.set.isin(parts)].reset_index(drop=True)
    return d.assign(cluster=d.track + d.direction + d.corner), read("runs"), read("course"), read("undisturbed")


def grid(d: pd.DataFrame, runs: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """(cases with ``was``: safe as it was; safe[case, delay, variant]). Every place of the grid has to be there."""
    names = CHANGES + NUDGES
    o = runs[runs.delay_ms < 0].set_index("case")
    t = runs[runs.delay_ms >= 0].pivot(index="case", columns=["delay_ms", "variant"], values="safe").reindex(index=d.case, columns=pd.MultiIndex.from_product([DELAYS, names]))
    if t.isna().any().any() or not d.case.isin(o.index).all():
        raise SystemExit("error: runs are missing")
    return d.assign(was=o.safe.reindex(d.case).astype(bool).to_numpy(), violation=o.t_violation.reindex(d.case).to_numpy(float)), t.to_numpy().astype(bool).reshape(len(d), len(DELAYS), len(names))


def groups(d: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{name: (which cases, their weights)}. "yaw, strong" has the additional cases."""
    w, s, yaw = d.weight.to_numpy(float), d.weight_strong.to_numpy(float), (d.push == "yaw").to_numpy()
    size, mu, left = d.level.to_numpy(), d.mu_scale.to_numpy(float), (d.side > 0).to_numpy()
    out = {"all pushes": (w > 0, w), "yaw": (yaw & (w > 0), w), "side": (~yaw & (w > 0), w), "yaw, strong": (s > 0, s), "yaw, moderate": (yaw & (size == "moderate") & (w > 0), w), "side, strong": (~yaw & (size == "strong") & (w > 0), w), "side, moderate": (~yaw & (size == "moderate") & (w > 0), w)}
    for m in sorted(set(mu)):
        out |= {f"friction {m:g}": ((mu == m) & (w > 0), w), f"yaw, friction {m:g}": (yaw & (mu == m) & (w > 0), w), f"yaw, strong, friction {m:g}": ((mu == m) & (s > 0), s)}
    return out | {"yaw, to the left": (yaw & left & (w > 0), w), "yaw, to the right": (yaw & ~left & (w > 0), w)}


class Shares:
    """100 * sum(w * x) / sum(w * of) for many ``x`` at once, over the same resamples of corners."""

    def __init__(self, cluster, w, of, n=None, seed=0):
        names, self.g = np.unique(np.asarray(cluster), return_inverse=True)
        self.w, self.of = np.asarray(w, float), np.asarray(of, float)
        self.pick = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=n or R["bootstrap"]) if len(names) else np.zeros((1, 0))
        self.n = len(names)

    def _sum(self, x):
        return np.bincount(self.g, self.w * np.asarray(x, float), self.n)

    def draws(self, x) -> tuple[float, np.ndarray]:
        a, b = self._sum(x), self._sum(self.of)
        if b.sum() <= 0:
            return np.nan, np.full(1, np.nan)
        q = self.pick @ b
        return 100 * a.sum() / b.sum(), 100 * (self.pick @ a)[q > 0] / q[q > 0]

    def __call__(self, x, ends=(2.5, 97.5)) -> tuple[float, float, float]:
        v, z = self.draws(x)
        return v, *(float(e) for e in np.percentile(z, ends))


# ------------------------------------------------------------------------------------------------ 1. saved and lost, by delay
def options(ok: np.ndarray, was: np.ndarray) -> dict[str, np.ndarray]:
    """{option: safe[case, delay]} for the single variants, which need no future, and for the choices in hindsight."""
    names = CHANGES + NUDGES
    return {**{n: ok[:, :, i] for i, n in enumerate(names)}, **{f"hindsight: {h}": was[:, None] | ok[:, :, [names.index(v) for v in vs]].any(axis=2) for h, vs in HINDSIGHT.items()}}


def window(d, ok) -> pd.DataFrame:
    rows = []
    for where in d.set.unique():
        for name, (inside, w) in groups(d).items():
            m = inside & (d.set == where).to_numpy()
            if not m.any():
                continue
            was, x, g = d.was.to_numpy()[m], w[m], d.cluster[m]
            bad, fine = Shares(g, x, ~was, 4000), Shares(g, x, was, 4000)
            for o, safe in options(ok[m], was).items():
                for j, ms in enumerate(DELAYS):
                    s, y = safe[:, j], safe[:, j]
                    a, b, c = bad(~was & s), fine(was & ~s), bad((~was & s).astype(int) - (was & ~s).astype(int))
                    rows.append(dict(set=where, pushes=name, delay_ms=ms, option=o, failed=int((~was).sum()), saved=int((~was & s).sum()), safe=int(was.sum()), lost=int((was & ~s).sum()), saved_share=a[0], saved_lo=a[1], saved_hi=a[2], lost_share=b[0], lost_lo=b[1], lost_hi=b[2],
                                     net_share=c[0], net_lo=c[1], net_hi=c[2], failure_rate=100 * (x * ~was).sum() / x.sum(), new_failure_rate=100 * (x * ~y).sum() / x.sum()))
    return pd.DataFrame(rows)


def differences(d, ok) -> pd.DataFrame:
    """Paired differences of the shares of failed pushes saved in hindsight: between delays, and between changes and nudges at one delay."""
    rows = []
    for where in d.set.unique():
        for name in ("all pushes", "yaw", "yaw, strong"):
            inside, w = groups(d)[name]
            m = inside & (d.set == where).to_numpy()
            was = d.was.to_numpy()[m]
            s, o = Shares(d.cluster[m], w[m], ~was), options(ok[m], was)
            v = {(h, ms): s.draws(~was & o[f"hindsight: {h}"][:, j]) for h in HINDSIGHT for j, ms in enumerate(DELAYS)}

            def add(what, delay, a, b):
                z = v[a][1] - v[b][1]
                rows.append(dict(set=where, pushes=name, what=what, delay_ms=delay, points=v[a][0] - v[b][0], **dict(zip(("lo", "hi", "wide_lo", "wide_hi"), map(float, np.percentile(z, [2.5, 97.5, *WIDE]))))))  # noqa: B023

            for ms in DELAYS:
                add("four changes minus four nudges", ms, ("four changes", ms), ("four nudges", ms))
                add("off or half minus two nudges", ms, ("off or half", ms), ("two nudges", ms))
            for h in ("four changes", "four nudges", "off or half"):
                for a, b in [*zip(DELAYS, DELAYS[1:]), (DELAYS[0], DELAYS[-1]), (DELAYS[1], DELAYS[-1])]:
                    add(f"{h}: {a} minus {b} ms", b, (h, a), (h, b))
    return pd.DataFrame(rows)


def overlap(d, ok) -> pd.DataFrame:
    """Failed pushes at each delay: saved by a change, by a nudge, by both kinds or by none; and is what saves at one delay still what saves at the next?"""
    rows, names = [], CHANGES + NUDGES
    for where in d.set.unique():
        for name in ("all pushes", "yaw, strong"):
            inside, w = groups(d)[name]
            m = inside & (d.set == where).to_numpy() & ~d.was.to_numpy()
            x, z = w[m], ok[m]
            a, b = z[:, :, :len(CHANGES)], z[:, :, len(CHANGES):]
            for j, ms in enumerate(DELAYS):
                c, n = a[:, j].any(1), b[:, j].any(1)
                share = lambda q: 100 * (x * q).sum() / x.sum()  # noqa: B023, E731
                row = dict(set=where, pushes=name, delay_ms=ms, failed=int(m.sum()), too_late=share(d.violation.to_numpy()[m] < ms / 1000), both=share(c & n), only_changes=share(c & ~n), only_nudges=share(~c & n), neither=share(~c & ~n), saved_by_one_change_only=share(a[:, j].sum(1) == 1))
                if j + 1 < len(DELAYS):
                    for k, y in (("changes", a), ("nudges", b)):  # case by case and variant by variant
                        was, now = y[:, j], y[:, j + 1]
                        row |= {f"{k}_saved": float((x[:, None] * was).sum()), f"{k}_still_saved_next": 100 * (x[:, None] * (was & now)).sum() / max((x[:, None] * was).sum(), 1e-12), f"{k}_new_next": 100 * (x[:, None] * (~was & now)).sum() / max((x[:, None] * now).sum(), 1e-12)}
                rows.append(row)
    return pd.DataFrame(rows).assign(variants=len(names))


# ------------------------------------------------------------------------------------------------ 2. when a push, and the danger, can be noticed
def thresholds(calm: pd.DataFrame) -> pd.Series:
    """Alarm levels from the undisturbed runs on the development tracks, one second after their start and later."""
    x = calm[(calm.set == "dev") & (calm.k >= 20)]
    return x.groupby(study.PLACE)[FELT].agg(lambda v: v.abs().max()).quantile(C["noticed"]["runs"]) * C["noticed"]["margin"]


def alarms(d, course, level) -> np.ndarray:
    """[case, delay]: has any signal been above its level at a control instant after the push began, up to this delay?"""
    x = course[course.run == "original"]
    x = x.assign(hit=(x[FELT].abs() > level).any(axis=1))
    return np.stack([x[(x.after > 0) & (x.after * 50 <= ms)].groupby("case").hit.any().reindex(d.case, fill_value=False).to_numpy(bool) for ms in DELAYS], 1)


def noticed(d, course, calm, level) -> tuple[pd.DataFrame, pd.DataFrame]:
    seen, rows, x = alarms(d, course, level), [], course[course.run == "original"]
    for where in d.set.unique():
        for name, (inside, w) in groups(d).items():
            m = inside & (d.set == where).to_numpy()
            if m.any():
                for j, ms in enumerate(DELAYS):
                    s = Shares(d.cluster[m], w[m], np.ones(m.sum()), 2000)(seen[m, j])
                    one = {n: 100 * (w[m] * (x[(x.after > 0) & (x.after * 50 <= ms)].assign(h=lambda q, n=n: q[n].abs() > level[n]).groupby("case").h.any().reindex(d.case[m], fill_value=False).to_numpy(bool))).sum() / w[m].sum() for n in FELT} if name in ("all pushes", "yaw", "side") else {}  # noqa: B023
                    rows.append(dict(set=where, pushes=name, delay_ms=ms, noticed=s[0], lo=s[1], hi=s[2], **one))
    c = calm[calm.k >= 20]
    c = c.assign(hit=(c[FELT].abs() > level).any(axis=1)).groupby(study.PLACE).hit.any().groupby("set").agg(["size", "sum"]).reset_index()
    return pd.DataFrame(rows), c.rename(columns=dict(size="undisturbed_runs", sum="false_alarms")).assign(**level.to_dict())


def median(x, w) -> float:
    """Weighted; an empty value counts as larger than all others, because it stands for "not within the time looked at"."""
    x, w = np.where(np.isnan(np.asarray(x, float)), np.inf, np.asarray(x, float)), np.asarray(w, float)
    if not w.sum():
        return np.nan
    i = np.argsort(x, kind="stable")
    return float(x[i][np.searchsorted(np.cumsum(w[i]), w.sum() / 2)])


STATE = dict(rotation="rotation", sideslip="beta", rear_slip="now_slide_rear", front_slip="now_slide_front", rear_grip_used="now_tire_use_rear", front_grip_used="now_tire_use_front", mpc_slack="slack", wheels="wheels", residual="delta_res", line_error="e_y")


def states(d, ok, course) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The car at each delay, before anything is changed. Pushes that were safe, failed ones that a change at this moment saves, and the other failed ones.

    Medians, and how well each number tells failed from safe, and saved from not saved, among pushes of the same kind, size and friction (AUC, 0.5: not at all)."""
    x = course[(course.run == "original")]
    x = x.assign(wheels=x.delta - x.steer_line, servo=x["flags"].fillna("").str.contains("steer_rate"))
    rows, tell, any_change = [], [], ok[:, :, :len(CHANGES)].any(2)
    for where in d.set.unique():
        for name in ("yaw", "side", "yaw, strong"):
            inside, w = groups(d)[name]
            m = inside & (d.set == where).to_numpy()
            for j, ms in enumerate(DELAYS):
                q = x[x.after == ms // 50].set_index("case").reindex(d.case[m])
                here = q.k.notna().to_numpy()
                g = np.where(d.was[m], "safe as it was", np.where(any_change[m, j], "failed, a change saves it", "failed, no change saves it"))
                for k in ("safe as it was", "failed, a change saves it", "failed, no change saves it"):
                    s = (g == k) & here
                    if s.any():
                        z, y = q[s], w[m][s]
                        rows.append(dict(set=where, pushes=name, delay_ms=ms, group=k, cases=int(s.sum()), **{n: median(z[c].abs(), y) for n, c in STATE.items()}, rear_slides=100 * (y * (z.now_slide_rear > 1)).sum() / y.sum(), front_slides=100 * (y * (z.now_slide_front > 1)).sum() / y.sum(), servo_at_full_speed=100 * (y * z.servo.astype(bool)).sum() / y.sum()))
                same = (d.push + d.level + d.mu_scale.astype(str))[m].to_numpy()
                for n, c in STATE.items():
                    v = q[c].abs().to_numpy(float)
                    row = dict(set=where, pushes=name, delay_ms=ms, number=n)
                    for what, one, among in (("fails", ~d.was[m].to_numpy(), here), ("saved_if_failed", any_change[m, j], here & ~d.was[m].to_numpy())):
                        a = b = 0.0
                        for u in np.unique(same):
                            i = among & (same == u)
                            r, n1 = old.auc(v[i], one[i], w[m][i]), (w[m][i] * one[i]).sum() * (w[m][i] * ~one[i]).sum() / max(w[m][i].sum(), 1e-12)
                            if r == r:
                                a, b = a + r * n1, b + n1
                        row[what] = a / b if b else np.nan
                    tell.append(row)
    return pd.DataFrame(rows), pd.DataFrame(tell)


# ------------------------------------------------------------------------------------------------ 3. from the command to the wheels to the car, and which limit it is
def chains(d, runs) -> pd.DataFrame:
    """Medians of ``run.chain``, for every change and nudge and for the four changes together. Pushes where the change came before the first violation."""
    q, rows = runs[(runs.delay_ms >= 0) & ~runs.too_late.astype(bool)].merge(d, on="case", suffixes=("", "_case")), []
    q = pd.concat([q, q[q.variant.isin(CHANGES)].assign(variant="four changes"), q[q.variant.isin(NUDGES)].assign(variant="four nudges")])
    for (where, push, ms, v), g in q[q.weight > 0].groupby(["set", "push", "delay_ms", "variant"]):
        w = g.weight.to_numpy()
        rows.append(dict(set=where, push=push, delay_ms=ms, variant=v, runs=len(g), **{n: median(g[n], w) for n in ("command_gap", "wheels_ms", "wheels_seen_ms", "wheels_100", "turn_100")}, seen_within_100ms=100 * (w * (g.wheels_seen_ms <= 100)).sum() / w.sum()))
    return pd.DataFrame(rows)


def limits(d, ok, x: pd.DataFrame) -> pd.DataFrame:
    """PHYSICALLY RELAXED or PRIVILEGED: failed pushes saved if from this delay on a limit is lifted for the unchanged seed 2, or if the best steering is known.
    ``over_changes``: this minus what the four changes save in hindsight, paired."""
    rows, e = [], d[d.set != "final"]
    keep = (d.set != "final").to_numpy()
    t = {w: x[x.what == w].pivot(index="case", columns="delay_ms", values="safe").reindex(index=e.case, columns=DELAYS) for w in [*C["limits"], "search"]}
    for where in e.set.unique():
        for name in ("all pushes", "yaw", "side", "yaw, moderate", "yaw, strong"):
            inside, w = groups(e)[name]
            m = inside & (e.set == where).to_numpy()
            was, g, y = e.was.to_numpy()[m], e.cluster[m], w[m]
            bad, fine, hind = Shares(g, y, ~was), Shares(g, y, was), options(ok[keep][m], was)["hindsight: four changes"]
            for what, z in t.items():
                for j, ms in enumerate(DELAYS):
                    s = z[ms].to_numpy()[m]
                    if pd.isna(s[~was]).any():
                        raise SystemExit("error: runs are missing in limits.csv.gz")
                    s = pd.Series(s).eq(True).to_numpy()
                    a, b, c = bad(~was & s), fine(was & ~s) if what != "search" else (np.nan,) * 3, bad((~was & s).astype(int) - (~was & hind[:, j]).astype(int))
                    rows.append(dict(set=where, pushes=name, delay_ms=ms, what=what, failed=int((~was).sum()), saved=int((~was & s).sum()), saved_share=a[0], saved_lo=a[1], saved_hi=a[2], lost_share=b[0], over_changes=c[0], over_lo=c[1], over_hi=c[2]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ 4. what could be decided in time
def known(course: pd.DataFrame, ms: int) -> pd.DataFrame:
    """What the controller has measured or computed at this delay, before it acts: the 19 numbers of Phase IV-A, the residuals of the other two seeds, and which way
    the car turns. No friction, no tires, not told of the push. Signs: against the rotation."""
    x = course[(course.run == "original") & (course.after == ms // 50)].set_index("case")
    q, res = np.sign(x.rotation).replace(0, 1.0), x[["res0", "res1", "res2"]]
    return pd.DataFrame(dict(v=x.v, over_plan=x.v - x.v_plan, curvature=x.kappa.abs(), into_curve=q * x.kappa, accel=x.a_mpc, line_error=x.e_y.abs(), line_side=q * x.e_y, rotation=x.rotation.abs(), sideslip=x.beta.abs(), sideslip_side=q * x.beta, wheels=-q * (x.delta - x.steer_line),
                             mpc=-q * (x.delta_mpc - x.steer_line), residual=-q * x.delta_res, slack=x.slack, plan_ey=x.plan_ey, plan_slip=x.plan_alpha_rear, surprise=x.miss_yaw_rate_now.abs(), disagreement=res.max(axis=1) - res.min(axis=1), outside=(x.outside > 0).astype(float),
                             seed0=-q * x.res0, seed1=-q * x.res1, to_the_left=q)).fillna(0.0)


def chances(X, Y, w, fit, on) -> np.ndarray:
    """P(safe) of every arm for the cases ``on``, from one logistic regression per arm on the cases ``fit``."""
    m, s = X[fit].mean(0), X[fit].std(0)
    Z = (X - m) / np.where(s > 0, s, 1.0)
    b = [old.logistic(Z[fit], Y[fit, a].astype(float), w[fit], C["selector"]["ridge"]) for a in range(Y.shape[1])]
    return np.stack([1 / (1 + np.exp(-(np.c_[Z[on], np.ones(on.sum())] @ q))) for q in b], 1)


def selector(d, ok, course, seen) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One decision at each delay from 50 ms on: go on, or one of the four changes (or, as a control, of the four nudges). A projection: the choices are looked up
    among the recorded branches, nothing is driven with them. It is only allowed to change something once the push has raised an alarm.

    Fitted on dev. ``plain`` takes the arm with the best chance, ``cautious`` changes only for a gain above the margin that kept the harm on dev small, where every
    track was judged by a model from the other three. The numbers for dev are from those models, never from a model that has seen the track."""
    use = (d.weight > 0).to_numpy()
    d, ok, seen = d[use].reset_index(drop=True), ok[use], seen[use]
    names, w, was, dev, rows, tell = CHANGES + NUDGES, d.weight.to_numpy(float), d.was.to_numpy(), (d.set == "dev").to_numpy(), [], []
    for ms in LATER:
        j, F = DELAYS.index(ms), known(course, ms).reindex(d.case)
        X, late = F.fillna(0.0).to_numpy(float), F.isna().all(axis=1).to_numpy()
        left = F.to_the_left.fillna(1.0).to_numpy() > 0
        against = {n: np.where(left, ok[:, j, names.index(f"right{n}")], ok[:, j, names.index(f"left{n}")]) for n in (3, 6)}
        along = {n: np.where(left, ok[:, j, names.index(f"left{n}")], ok[:, j, names.index(f"right{n}")]) for n in (3, 6)}
        arms = {"changes": np.c_[was, *(ok[:, j, i] for i in range(len(CHANGES)))], "nudges": np.c_[was, against[3], along[3], against[6], along[6]]}
        for kind, Y in arms.items():
            P = np.full(Y.shape, np.nan)
            for t in sorted(d.track[dev].unique()):
                P[dev & (d.track == t)] = chances(X, Y, w, dev & (d.track != t).to_numpy(), dev & (d.track == t).to_numpy())
            P[~dev] = chances(X, Y, w, dev, ~dev)
            best = 1 + P[:, 1:].argmax(1)
            gain, may = P[np.arange(len(d)), best] - P[:, 0], seen[:, j] & ~late

            def result(margin):
                go = may & (gain > margin)  # noqa: B023
                return go, np.where(go, Y[np.arange(len(d)), best], was)  # noqa: B023

            harm = lambda s, at: 100 * (w * (at & was & ~s)).sum() / (w * (at & was)).sum()  # noqa: E731
            margin = next((q for q in C["selector"]["margins"] if harm(result(q)[1], dev) <= R["harm_points"]), C["selector"]["margins"][-1])
            for how, q in (("plain", 0.0), ("cautious", margin)):
                go, s = result(q)
                for where in d.set.unique():
                    m = (d.set == where).to_numpy()
                    bad, fine = Shares(d.cluster[m], w[m], ~was[m]), Shares(d.cluster[m], w[m], was[m])
                    net = (~was & s).astype(int) - (was & ~s).astype(int)
                    a, b, c, e = bad((~was & s)[m]), fine((was & ~s)[m]), bad(net[m]), bad(net[m], WIDE)
                    rows.append(dict(set=where, delay_ms=ms, among=kind, how=how, margin=q, changed_share=100 * (w * go)[m].sum() / w[m].sum(), failed=int((~was[m]).sum()), saved=int((~was & s)[m].sum()), safe=int(was[m].sum()), lost=int((was & ~s)[m].sum()), saved_share=a[0], saved_lo=a[1], saved_hi=a[2],
                                     lost_share=b[0], lost_lo=b[1], lost_hi=b[2], net_share=c[0], net_lo=c[1], net_hi=c[2], net_wide_lo=e[1], net_wide_hi=e[2], failure_rate=100 * (w * ~was)[m].sum() / w[m].sum(), new_failure_rate=100 * (w * ~s)[m].sum() / w[m].sum()))
            for where in d.set.unique():  # are the two things there that it has to know?
                m = (d.set == where).to_numpy() & ~late
                if kind == "changes":
                    v = old.auc_interval(-P[m, 0], ~was[m], w[m], d.cluster[m].to_numpy())
                    tell.append(dict(set=where, delay_ms=ms, question="will it fail as it is?", arm="", cases=int(m.sum()), auc=v[0], lo=v[1], hi=v[2]))
                for i, n in enumerate(CHANGES if kind == "changes" else ["against 0.03", "along 0.03", "against 0.06", "along 0.06"], 1):
                    p = m & (Y[:, i] != was)
                    if (Y[p, i]).any() and (~Y[p, i]).any():
                        v = old.auc_interval((P[:, i] - P[:, 0])[p], Y[p, i], w[p], d.cluster[p].to_numpy())
                        tell.append(dict(set=where, delay_ms=ms, question="does this save it or lose it, if it matters?", arm=n, cases=int(p.sum()), auc=v[0], lo=v[1], hi=v[2]))
    return pd.DataFrame(rows), pd.DataFrame(tell)


# ------------------------------------------------------------------------------------------------ 5. the rules, the expectations, and Phase IV-A once more
def verdict(t: dict[str, pd.DataFrame]) -> dict:
    """Is Phase IV-C justified? Pushes of the validation tracks (docs/phase4b.md). ``t``: the tables."""
    w, f, s = (t[n][t[n].set == "val"] for n in ("window", "differences", "selector"))
    out = {}
    for ms in LATER:
        h = w[(w.pushes == "all pushes") & (w.delay_ms == ms)].set_index("option").saved_share
        q = f[(f.pushes == "all pushes") & (f.delay_ms == ms) & (f.what == "four changes minus four nudges")].iloc[0]
        z = s[(s.delay_ms == ms) & (s.among == "changes") & (s.how == "cautious")].iloc[0]
        a = float(h["hindsight: four changes"])
        out[str(ms)] = dict(room=dict(saved_share=a, needed=R["room_share"], over_nudges=float(q.points), interval=[float(q.wide_lo), float(q.wide_hi)], needed_over_nudges=R["room_over_controls"], met=bool(a >= R["room_share"] and q.points >= R["room_over_controls"] and q.wide_lo > 0)),
                            signal=dict(net_share=float(z.net_share), interval=[float(z.net_wide_lo), float(z.net_wide_hi)], needed=R["signal_share"], met=bool(z.net_share >= R["signal_share"] and z.net_wide_lo > 0)),
                            harm=dict(lost_share=float(z.lost_share), allowed=R["harm_points"], met=bool(z.lost_share <= R["harm_points"])))
    good = [int(ms) for ms, v in out.items() if all(v[k]["met"] for k in ("room", "signal", "harm"))]
    return dict(delays=out, room_at_first_possible=out[str(C["first_possible_ms"])]["room"]["met"], delays_that_meet_all=good, phase_4c_justified=bool(good))


def expected(t: dict[str, pd.DataFrame]) -> dict:
    """W1 to W7 of the protocol: the numbers on both sets, and whether each counts as shown."""
    f, e, both = t["differences"], {}, ("dev", "val")
    diff = lambda s, what, ms: f[(f.set == s) & (f.pushes == "all pushes") & (f.what == what) & (f.delay_ms == ms)].iloc[0]  # noqa: E731
    w1, a, b = ([diff(s, x, y) for s in both] for x, y in (("four changes: 0 minus 200 ms", 200), ("four changes: 0 minus 50 ms", 50), ("four changes: 50 minus 100 ms", 100)))
    w3 = [diff(s, "four changes minus four nudges", 0) for s in both]
    c, l, n, k = t["chains"], t["limits"], t["noticed"], t["signals"]
    w4 = [float(c[(c.set == s) & (c.push == "yaw") & (c.delay_ms == 50) & (c.variant == "four changes")].wheels_seen_ms.iloc[0]) for s in both]
    lim = lambda s, what, ms: l[(l.set == s) & (l.pushes == "all pushes") & (l.what == what) & (l.delay_ms == ms)].iloc[0]  # noqa: E731
    w5, w7 = [lim(s, "instant", 100) for s in both], [float(lim(s, "search", 50).saved_share) for s in both]
    seen = [float(n[(n.set == s) & (n.pushes == "yaw") & (n.delay_ms == 50)].noticed.iloc[0]) for s in both]
    danger = [[float(k[(k.set == s) & (k.question == "will it fail as it is?") & (k.delay_ms == ms)].auc.iloc[0]) for ms in (50, 200)] for s in both]
    e["W1"] = dict(points=[float(x.points) for x in w1], lo=[float(x.lo) for x in w1], shown=bool(all(x.lo > 0 for x in w1)))
    e["W2"] = dict(first=[float(x.points) for x in a], first_lo=[float(x.lo) for x in a], second=[float(x.points) for x in b], shown=bool(all(x.lo > 0 and x.points > y.points for x, y in zip(a, b))))
    e["W3"] = dict(points=[float(x.points) for x in w3], shown=bool(all(x.points < R["room_over_controls"] for x in w3)))
    e["W4"] = dict(wheels_seen_ms=w4, shown=bool(all(x >= 50 for x in w4)))
    e["W5"] = dict(over_changes=[float(x.over_changes) for x in w5], lo=[float(x.over_lo) for x in w5], shown=bool(all(x.over_lo > 0 for x in w5)))
    e["W6"] = dict(noticed=seen, danger_50_200=danger, shown=bool(all(x >= 95 for x in seen) and all(x < y for x, y in danger)))
    e["W7"] = dict(saved_share=w7, shown=bool(all(x >= 50 for x in w7)))
    return e


def against_phase_4a(d, runs) -> pd.DataFrame:
    """The branches that Phase IV-A had driven already, at 0 and 100 ms: do they end the same way?"""
    names, rows = {"off": "off", "half": "half", "seed0": "seed0", "seed1": "seed1", "nudge_left": "left3", "nudge_right": "right3", "original": "original"}, []
    ids = cf.cases_table().set_index("id")["case"]
    for where in [s for s in d.set.unique() if s != "final"]:
        a = pd.read_csv(HERE.parent / f"phase4a/{where}_runs.csv.gz", low_memory=False, keep_default_na=False, na_values=[""])
        a = a.assign(case=a.id.map(ids), variant=a.variant.map(names), delay_ms=a.instant.map({"onset": 0, "after": 100}).fillna(-1).astype(int))
        x = runs.merge(a[a.variant.notna()], on=["case", "variant", "delay_ms"], suffixes=("", "_4a"))
        same = (x.safe.astype(bool) == x.safe_4a.astype(bool)) & (x.steps == x.steps_4a) & np.isclose(x.t_violation, x.t_violation_4a, equal_nan=True) & np.isclose(x.max_ey, x.max_ey_4a, rtol=1e-5) & np.isclose(x.beta_max, x.beta_max_4a, rtol=1e-5)
        rows.append(dict(set=where, compared=len(x), different=int((~same).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=pathlib.Path, default=HERE)
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "tables")
    ap.add_argument("--parts", nargs="+", default=["dev", "val", "final"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (study.DIR / "protocol.json").exists() and (bad := study.changed()):
        print("warning: changed since the freeze: " + ", ".join(bad), file=sys.stderr)
    d, runs, course, calm = load(a.runs, a.parts)
    if not runs.same_before.astype(bool).all():
        raise SystemExit("error: a branch is not the same run before the branch")
    d, ok = grid(d, runs)
    level = thresholds(calm)
    see, false = noticed(d, course, calm, level)
    car, tell = states(d, ok, course)
    sel, signals = selector(d, ok, course, alarms(d, course, level))
    t = dict(window=window(d, ok), differences=differences(d, ok), overlap=overlap(d, ok), noticed=see, false_alarms=false, states=car, states_auc=tell, chains=chains(d, runs), limits=limits(d, ok, pd.read_csv(a.runs / "limits.csv.gz", keep_default_na=False, na_values=[""])), selector=sel, signals=signals,
             against_phase4a=against_phase_4a(d, runs))
    for n, x in t.items():
        x.to_csv(a.out / f"{n}.csv", index=False, float_format="%.6g")
    v = dict(**verdict(t), expected=expected(t))
    (a.out / "verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    print(json.dumps(v, indent=1))
    print(t["against_phase4a"].to_string(index=False))


if __name__ == "__main__":
    main()
