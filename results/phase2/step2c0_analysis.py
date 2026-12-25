"""Tables and figures of docs/phase2_step2c0.md, from results/phase2/step2c0/ and the pushes of step 2B-1. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step2c0_analysis.py            # every table and figure for which the runs are there

``signals_*.csv.gz`` (every push, every 50 ms) are too large for git; ``step2c0_run.py audit`` makes them again. Hypotheses Y1 to Y7: configs/phase2_step2c0.yaml.
"""

import json
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
import step2b1_analysis as b1  # noqa: E402
import step2c0_run as run  # noqa: E402
from step15_analysis import CASE, GRID, INK, MUTED, interval  # noqa: E402

FIG, OUT = HERE.parents[1] / "docs/assets/phase2", HERE / "step2c0_tables"
C, R = run.C, run.C["rules"]
FAMS, BLUE, ORANGE, SEARCH, GREY = ("SlipMPC", "residual"), "#2a78d6", "#eb6834", "#8c1d5b", "#8a8a84"
AIDS = ["line", "speed", "track", "corner", "place", "controller", "mu_scale", "kind", "level", "side"]


def read(name: str, folder=None) -> pd.DataFrame | None:
    p = (folder or run.OUT) / f"{name}.csv.gz"
    if not p.exists():
        return None
    d = pd.read_csv(p, low_memory=False)
    d = d.fillna({c: "" for c in ("failure", "why", "before", "action") if c in d})
    if "failure" in d:
        d["safe"] = d.failure == ""
    if "saved" in d:  # a failed push is saved if the car is safe and back to normal; a safe neighbour is lost if it is not safe
        d["good"] = np.where(d.role == "failed", d.saved, d.safe) if "role" in d else d.saved
    if "controller" in d:
        d["family"] = d.controller.map(b1.family)
    return d


def cases() -> pd.DataFrame:
    return pd.read_csv(run.DIR / "cases.csv", keep_default_na=False)


def with_cases(d: pd.DataFrame) -> pd.DataFrame:
    """Adds the place, the size and the stratum of every drawn case."""
    c = cases()[["case", "pair", "family", "stratum_speed", "stratum_mu", "track", "corner", "place", "controller", "speed", "mu_scale", "level", "side", "failure"]].rename(columns=dict(failure="before"))
    return d.drop(columns=[x for x in ("track", "family") if x in d]).merge(c, on="case", validate="many_to_one")


def share(d: pd.DataFrame, col: str) -> dict:
    """Mean of a yes/no column in percent, with a bootstrap interval over the corners."""
    lo, hi = interval(d.assign(num_=d[col].astype(float), den_=1.0), "num_", "den_")
    return dict(n=len(d), count=int(d[col].sum()), percent=100 * float(d[col].mean()), lo=lo, hi=hi)


# ------------------------------------------------------------------------------------------------ what happens in a failed push
def aligned(d: pd.DataFrame) -> pd.DataFrame:
    """Signs so that positive is the way the car was pushed: rotation, sideslip that comes with it, travel, turning that the MPC did not expect, and steering against it."""
    z = d.side
    return d.assign(rotation=d.dr * z, sideslip=-d.slip * z, travel=d.course * z, sideways=d.e_y * z, counter_cmd=-(d.delta_cmd - d.steer_line) * z, counter=-(d.delta - d.steer_line) * z, counter_mpc=-(d.delta_mpc - d.steer_line) * z, counter_res=-d.delta_res * z, miss_tires=d.miss_tires * z, miss_all=d.miss_all * z,
                    rear=d.alpha_r.abs(), front=d.alpha_f.abs(), how=np.where(d.failure == "", "safe", "failed"))


LOOK = ["v", "rotation", "sideslip", "travel", "sideways", "counter_cmd", "counter", "counter_mpc", "counter_res", "accel_cmd", "a_x", "a_y", "rear", "front", "use_f", "use_r", "moment", "moment_best", "slack_max", "miss_tires", "miss_all", "clearance"]


def timeline(d: pd.DataFrame, by=("family", "speed", "how")) -> pd.DataFrame:
    """Median and quartiles of every signal at every control instant. Runs that have ended are no longer in it: ``runs``."""
    g = aligned(d).groupby([*by, "k"])[LOOK]
    t = pd.concat({"median": g.median(), "q1": g.quantile(0.25), "q3": g.quantile(0.75)}, axis=1)
    t.columns = [f"{b}" if a == "median" else f"{b}_{a}" for a, b in t.columns]
    return t.assign(runs=g.size()).reset_index()


def separation(d: pd.DataFrame, signals=("rotation", "sideslip", "travel", "sideways", "rear", "front", "use_r", "use_f", "slack_max", "counter", "clearance"), ks=(1, 2, 3, 4, 5, 6, 8, 10)) -> pd.DataFrame:
    """How well one signal at one instant tells failed from safe runs: the chance that it is larger in a failed than in a safe run with the
    same controller family, speed, friction and size of the push. 50: not at all. Runs that have ended by then are left out."""
    a, rows = aligned(d), []
    for k in ks:
        q = a[a.k == k]
        for s in signals:
            won = pairs = 0.0
            for _, g in q.groupby(["family", "speed", "mu_scale", "level"]):
                x, bad = g[s].abs().to_numpy(), (g.how == "failed").to_numpy()
                n = int(bad.sum()) * int((~bad).sum())
                if n:
                    r = pd.Series(x).rank().to_numpy()
                    won, pairs = won + r[bad].sum() - bad.sum() * (bad.sum() + 1) / 2, pairs + n
            rows.append(dict(k=k, t=k * 0.05, signal=s, percent=100 * won / pairs if pairs else np.nan, pairs=int(pairs)))
    return pd.DataFrame(rows)


def warnings_(d: pd.DataFrame, calm: pd.DataFrame, signals=("dr", "slip", "course", "alpha_r", "alpha_f", "use_r", "use_f", "e_y", "delta_cmd", "slack_max")) -> pd.DataFrame:
    """When a signal first leaves the range of 99% of the undisturbed runs with the same speed and friction, times the margin."""
    top, rows = calm.groupby(["speed", "mu_scale"])[list(signals)].quantile(C["warning"]["runs"]) * C["warning"]["margin"], []
    d = d[d.k >= 0]
    ids = d.groupby(AIDS, sort=False).ngroup()
    for s in signals:
        lim = d[["speed", "mu_scale"]].merge(top[s].reset_index(), on=["speed", "mu_scale"], how="left")[s].to_numpy()
        hit = d.assign(i=ids, over=d[s].abs().to_numpy() > np.maximum(lim, 1e-9))
        first = hit[hit.over].groupby("i").k.min()
        t = hit.drop_duplicates("i").set_index("i")[["family", "failure"]].assign(first=first)
        for (fam, bad), g in t.groupby(["family", t.failure != ""]):
            rows.append(dict(signal=s, family=fam, how="failed" if bad else "safe", runs=len(g), leaves_percent=100 * g["first"].notna().mean(), median_t=0.05 * g["first"].median(), **{f"by_{k}": 100 * (g["first"] <= k).mean() for k in (1, 2, 3, 4)}))
    return pd.DataFrame(rows)


def features(a: pd.DataFrame) -> pd.DataFrame:
    """Failed and safe pushes: what was at its limit in the first 0.7 s, and how often the rotation has turned round."""
    a = a.assign(how=np.where(a.failure == "", "safe", "failed"))
    f = lambda x: pd.Series(dict(runs=len(x), sideslip_max=x.beta_max.median(), rotation_max=x.max_dr.median(), rear_full=100 * (x.use_r >= 0.99).mean(), front_full=100 * (x.use_f >= 0.99).mean(), steer_angle_limit=100 * (x.angle_limited > 0).mean(), steer_rate_limit=100 * (x.rate_limited > 0).mean(),  # noqa: E731
                                 mpc_slack=100 * (x.slack > 0.01).mean(), residual_limit=100 * (x.residual_full > 0).mean(), lag=x["lag"].median(), swings_0=100 * (x.swings == 0).mean(), swings_1=100 * (x.swings == 1).mean(), swings_2_more=100 * (x.swings >= 2).mean(), fail_t=x.fail_t.median(), fail_m=x.fail_m.median()))
    return pd.concat([a.groupby(["family", "speed", "how"]).apply(f, include_groups=False).reset_index(), a.groupby(["family", "mu_scale", "how"]).apply(f, include_groups=False).reset_index(),
                      a[a.failure != ""].groupby(["family", "failure"]).apply(f, include_groups=False).reset_index().rename(columns=dict(failure="how"))], ignore_index=True)


def before(d: pd.DataFrame) -> pd.DataFrame:
    """How often a push fails by where it comes and by the share of the rear grip that the car uses in the moment it comes, with the acceleration it asks for."""
    z = d[d.k == 0].assign(bad=lambda x: x.failure != "", busy=lambda x: x.use_r > 0.25)
    rows = [dict(split=name, value=v, family=fam, runs=len(g), failed=100 * g.bad.mean(), use_r_failed=g[g.bad].use_r.median(), use_r_safe=g[~g.bad].use_r.median(), accel_failed=g[g.bad].accel_cmd.median(), accel_safe=g[~g.bad].accel_cmd.median())
            for name, by in (("place", "place"), ("more than 25% of the rear grip in use", "busy")) for (fam, v), g in z.groupby(["family", by])]
    return pd.DataFrame(rows)


def together(a: pd.DataFrame, b: pd.DataFrame, apart=(0.5, 0.05)) -> pd.DataFrame:
    """The same pushes on two lines, by how they end on them: when the two runs part (yaw rate deviation by more than ``apart[0]`` rad/s or sideslip by more than
    ``apart[1]`` rad), when the first of them is over, and the state of both in the last instant that both have. Signals reach to 0.6 s after the push begins."""
    ids, cols = [x for x in AIDS if x != "line"], ["rotation", "sideslip", "use_r", "use_f", "counter"]
    a, b = (aligned(x)[[*ids, "k", "failure", *cols]] for x in (a, b))
    m = a[a.k >= 0].merge(b, on=[*ids, "k"], suffixes=("_a", "_b"))
    m["apart"] = ((m.rotation_a - m.rotation_b).abs() > apart[0]) | ((m.sideslip_a - m.sideslip_b).abs() > apart[1])
    how = lambda x: x.map(lambda f: "safe" if f == "" else {"wall_collision": "wall", "spin": "spin"}.get(f, "other"))  # noqa: E731
    m = m.sort_values([*ids, "k"]).assign(a=how(m.failure_a), b=how(m.failure_b))
    g = m.groupby(ids, sort=False)
    last = g.last().assign(parts=g.apply(lambda x: 0.05 * x.k[x.apart].min() if x.apart.any() else np.nan, include_groups=False), both=0.05 * g.k.max())
    last["family"] = np.where(last.index.get_level_values("controller") == "slip-mpc", "SlipMPC", "residual")
    rows = [dict(family=f, a=x, b=y, pushes=len(z), parted=100 * z.parts.notna().mean(), parts=z.parts.median(), both=z.both.median(), **{f"{c}_{q}": z[f"{c}_{q}"].median() for c in cols for q in "ab"},
                 rear_full_a=100 * (z.use_r_a >= 0.99).mean(), rear_full_b=100 * (z.use_r_b >= 0.99).mean()) for (f, x, y), z in last.groupby(["family", "a", "b"])]
    return pd.DataFrame(rows).sort_values(["family", "pushes"], ascending=[True, False])


# ------------------------------------------------------------------------------------------------ how a push ends on two lines, with and without walls
def pushes() -> pd.DataFrame:
    return run.saved_pushes()


def changes(p: pd.DataFrame) -> pd.DataFrame:
    """The same push on two lines, per family and speed: how it ends on a and on b."""
    p, rows = p.assign(how=b1.endings(p)), []
    for a, b in (("L0", "L1"), ("L1", "L2"), ("L0", "L2")):
        m = p[p.line == a].merge(p[p.line == b], on=["controller", "family", "speed", *CASE], suffixes=("_a", "_b"), validate="one_to_one")
        rows.append(m.groupby(["kind", "family", "speed", "how_a", "how_b"]).size().reset_index(name="runs").assign(a=a, b=b))
    return pd.concat(rows, ignore_index=True)


def open_track(p: pd.DataFrame) -> pd.DataFrame:
    """Every push without walls: runs that hit no wall are what they were, the others come from the diagnostic runs."""
    w = pd.concat([d for x in run.families.LINES if (d := read(f"walls_{x}")) is not None], ignore_index=True)
    w = w.assign(open=b1.endings(w))
    m = p.assign(how=b1.endings(p)).merge(w[[*AIDS, "open", "outcome", "spin_t"]], on=AIDS, how="left", validate="one_to_one")
    if len(m[m.how == "wall"]) != m.open.notna().sum() or (m[m.how == "wall"].open.isna()).any():
        raise ValueError("the runs without walls are not those that hit a wall")
    return m.assign(open=m.open.fillna(m.how))


def open_shares(o: pd.DataFrame) -> pd.DataFrame:
    g = o.groupby(["kind", "family", "line", "speed"])
    t = g.agg(runs=("how", "size"), wall=("how", lambda x: (x == "wall").sum()), spin=("how", lambda x: (x == "spin").sum()), safe=("how", lambda x: (x == "safe").sum()), open_spin=("open", lambda x: (x == "spin").sum()), open_safe=("open", lambda x: (x == "safe").sum()))
    h = o[o.how == "wall"].groupby(["kind", "family", "line", "speed"]).open.value_counts().unstack(fill_value=0).reindex(columns=["safe", "spin", "far from the line", "off track", "other"], fill_value=0).add_prefix("wall_to_")
    return t.join(h).fillna(0).reset_index()


def stability(o: pd.DataFrame, a: str, b: str, by=("kind", "family")) -> pd.DataFrame:
    """Spins on line b against line a, the same pushes: as driven, and without walls. And of the pushes that hit a wall on a and spin on b: how many spin on a without walls."""
    m, rows = o[o.line == a].merge(o[o.line == b], on=["controller", "family", "speed", *CASE], suffixes=("_a", "_b"), validate="one_to_one"), []
    for k, g in m.groupby(list(by)):
        z = dict(zip(by, k))
        for name in ("how", "open"):
            d = g.assign(num_=(g[f"{name}_b"] == "spin").astype(float) - (g[f"{name}_a"] == "spin"), den_=1.0)
            lo, hi = interval(d, "num_", "den_")
            z |= {f"spins_{name}_a": int((g[f"{name}_a"] == "spin").sum()), f"spins_{name}_b": int((g[f"{name}_b"] == "spin").sum()), f"points_{name}": 100 * d.num_.mean(), f"lo_{name}": lo, f"hi_{name}": hi}
        q = g[(g.how_a == "wall") & (g.how_b == "spin")]
        rows.append(dict(a=a, b=b, **z, runs=len(g), wall_to_spin=len(q), of_these_open_spin=int((q.open_a == "spin").sum())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ interventions
def lifted(d: pd.DataFrame) -> pd.DataFrame:
    """The unchanged controller with one limit lifted from the push on: failed pushes that become safe, safe neighbours that fail."""
    d, rows = with_cases(d), []
    for (x, fam), g in [*d.groupby(["limit", "family"]), *(((x, "all"), g) for x, g in d.groupby("limit"))]:
        s = share(g[g.role == "failed"], "good")
        n = g[g.role == "safe"]
        rows.append(dict(limit=x, family=fam, **s, neighbours=len(n), lost=int((~n.good).sum()), whole_lap=int((g.whole_lap == True).sum())))  # noqa: E712
    return pd.DataFrame(rows)


def best_of(n: int, good: int, k: int) -> float:
    """Chance that ``k`` different ones drawn from ``n`` tries hold at least one of the ``good`` ones."""
    return 1.0 if n - good < k else 1.0 - math.comb(n - good, k) / math.comb(n, k)


def by_family(d: pd.DataFrame) -> pd.DataFrame:
    """R0 to R3 with hindsight: the share of failed pushes that at least one action of a family saves; the same for 16 tries; and for a whole lap."""
    d, rows = with_cases(d[d.role == "failed"].rename(columns=dict(family="kind_"))), []
    for (k, fam), g in [*d.groupby(["kind_", "family"]), *(((k, "all"), g) for k, g in d.groupby("kind_"))]:
        one = g.groupby(["case", "track", "corner"]).agg(tries=("good", "size"), good=("good", "sum"), lap=("whole_lap", lambda x: bool((x == True).any()))).reset_index()  # noqa: E712
        one["any"] = one.good > 0
        rows.append(dict(kind=k, family=fam, tries=int(one.tries.max()), **share(one, "any"), whole_lap=int(one.lap.sum()), of_16=100 * float(np.mean([best_of(a, b, min(16, a)) for a, b in zip(one.tries, one.good)])), every_try=100 * float(g.good.mean())))
    return pd.DataFrame(rows)


def by_action(d: pd.DataFrame) -> pd.DataFrame:
    """Every single action on all cases: failed pushes it saves, safe neighbours it loses."""
    t = d[d.family != "R0"].groupby(["family", "action", "role"]).good.mean().unstack().reset_index()
    return t.assign(saved=100 * t.failed, lost=100 * (1 - t.safe)).assign(net=lambda x: x.saved - x.lost).drop(columns=["failed", "safe"]).sort_values("net", ascending=False)


def braking(d: pd.DataFrame) -> pd.DataFrame:
    """The same pulses with and without braking, on the failed pushes: every single one, and at least one of the twelve."""
    ids = ["steer", "against", "straight"]
    d = with_cases(d[(d.role == "failed") & d.family.isin(["R1", "R3"])].rename(columns=dict(family="kind_")))
    d = d.merge(d[d.kind_ == "R3"][ids].drop_duplicates(), on=ids).assign(accel=lambda x: x.accel.fillna(0).where(x.kind_ == "R3", 0))
    base, rows = d[d.kind_ == "R1"], []
    for a, g in d[d.kind_ == "R3"].groupby("accel", sort=False):
        m = base.merge(g, on=["case", *ids], suffixes=("", "_brake"), validate="one_to_one")
        lo, hi = interval(m.assign(num_=m.good_brake.astype(float) - m.good, den_=1.0), "num_", "den_")
        one = m.groupby("case")[["good", "good_brake"]].any()
        rows.append(dict(accel=a, runs=len(m), without=100 * m.good.mean(), with_=100 * m.good_brake.mean(), points=100 * (m.good_brake.mean() - m.good.mean()), lo=lo, hi=hi, any_without=int(one.good.sum()), any_with=int(one.good_brake.sum()), cases=len(one)))
    return pd.DataFrame(rows)


def pulse_grid(d: pd.DataFrame) -> pd.DataFrame:
    d = with_cases(d[(d.role == "failed") & (d.family == "R1")].rename(columns=dict(family="kind_")))
    return d.groupby(["level", "steer", "against", "straight"]).good.agg(runs="size", saved="sum").reset_index().assign(percent=lambda x: 100 * x.saved / x.runs)


def own_command(d: pd.DataFrame, sig: pd.DataFrame) -> pd.DataFrame:
    """The steering of the controller itself against the pulses that would have saved the car: too little, too much, too short, too long, wrong way."""
    d = with_cases(d[(d.role == "failed") & (d.family == "R1")].rename(columns=dict(family="kind_")))
    good = d[d.good].groupby("case").agg(least=("steer", "min"), most=("steer", "max"), shortest=("against", "min"), longest=("against", "max"))
    ids = ["speed", "track", "corner", "place", "controller", "mu_scale", "level", "side"]
    s = aligned(sig[(sig.line == C["line"])]).merge(cases()[cases().role == "failed"][["case", *ids]], on=ids)
    s = s[s.k >= 1].sort_values(["case", "k"])
    own = s.groupby("case").agg(first=("counter_cmd", lambda x: float(x.iloc[:2].mean())), lasts=("counter_cmd", lambda x: int(np.argmax(np.r_[x.to_numpy() < 0.05, True]))))
    m = good.join(own, how="left")
    return m.assign(wrong_way=m["first"] < 0, too_little=m["first"] < 0.75 * m.least, too_much=m["first"] > 1.25 * m.most, too_short=m.lasts < m.shortest, too_long=m.lasts > m.longest + 1).reset_index()


def searched(q: pd.DataFrame) -> pd.DataFrame:
    """What the search saves, by the interval in which it begins, the commands that it has, and the family. ``assume``: -1 if it knows friction and push."""
    d, rows = with_cases(q.rename(columns=dict(first="from_")).assign(assume=lambda x: x["assume"].fillna(-1))), []
    for (ch, inst, m, k), g in d.groupby(["channels", "instant", "assume", "from_"]):
        for fam, z in [("all", g), *g.groupby("family"), *((f"{v:g} m/s", z) for v, z in g.groupby("stratum_speed")), *((f"friction {v:g}", z) for v, z in g.groupby("stratum_mu"))]:
            rows.append(dict(channels=ch, instant=inst, assume=m, first=k, t=0.05 * k, family=fam, **share(z, "good"), first_try=int(z.first_try.sum()), whole_lap=int(z.whole_lap.sum())))
    return pd.DataFrame(rows)


def by_case(act: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    """One row per drawn failed push: is it saved by at least one try of each kind, all from interval 1 unless the name says otherwise?"""
    act, q = act[act.role == "failed"], q[q["assume"].isna()]
    t = act.groupby(["case", "family"]).good.any().unstack()
    t["luck"] = act[act.family == "R0"].groupby("case").good.mean()
    z = {k: g.set_index("case").good for k, g in q.groupby(["channels", "instant", "first"])}
    t["search_steer"], t["search_both"], t["search_instant"] = z["steer", False, 1], z["both", False, 1], z["steer", True, 1]
    t["steering"] = t.R1 | t.search_steer
    t["anything"] = t.steering | t.R2 | t.R3 | t.throttle | t.search_both
    t["at_push"] = z["both", False, 0]
    t["foreseen"] = pd.concat([z["both", False, k] for k in C["search"]["first"] if k < 0], axis=1).any(axis=1)
    return with_cases(t.reset_index())


def unions(c: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([dict(kind=k, family=f, **share(g, k)) for k in ("steering", "anything", "search_steer", "search_both", "search_instant", "at_push", "foreseen") for f, g in [("all", c), *c.groupby("family"), *((f"{v:g} m/s", z) for v, z in c.groupby("stratum_speed")), *((f"friction {v:g}", z) for v, z in c.groupby("stratum_mu"))]])


def reasons(c: pd.DataFrame) -> pd.DataFrame:
    """One reason per failed push, the first that applies. "Not found" only means that nothing tried here has saved it."""
    rules = [("unstable: small random changes save it", c.luck >= R["placebo"]), ("other steering would have done", c.steering), ("steering and braking would have done", c.anything),
             ("only with faster steering", c.search_instant), ("only at the push itself", c.at_push), ("only before the push", c.foreseen)]
    why = pd.Series("not found", index=c.index)
    for text, yes in reversed(rules):
        why[yes.astype(bool)] = text
    return c.assign(reason=why)


def edge(sig: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    """ADDED AFTER THE RESULTS. By the yaw rate deviation at the end of the push: how many pushes fail, and how many of the drawn failed ones steering alone saves."""
    q = aligned(sig)
    q = q[q.k == 2].assign(bad=lambda x: x.failure != "", bin=lambda x: pd.cut(x.rotation, [-9, 3.5, 4.0, 4.5, 99], labels=["up to 3.5", "3.5 to 4", "4 to 4.5", "above 4.5"]), road=lambda x: np.where(x.mu_scale < 0.7, "slippery", "good"))
    ids = ["speed", "track", "corner", "place", "controller", "mu_scale", "level", "side"]
    z = cases().merge(q[[*ids, "bin", "road"]], on=ids).merge(c[["case", "steering"]], on="case")
    return pd.DataFrame([dict(bin=b, road=r, runs=len(g), failed=100 * g.bad.mean(), drawn=int(((z.bin == b) & (z.road == r)).sum()), steering=int(z[(z.bin == b) & (z.road == r)].steering.sum())) for (b, r), g in q.groupby(["bin", "road"], observed=True)])


def for_all(c: pd.DataFrame, others: dict, draws=4000) -> pd.DataFrame:
    """ADDED AFTER THE RESULTS. The drawn cases weigh every family, speed and friction level alike; here each of these strata weighs as much as it has failed
    pushes on the line. ``others``: more yes/no columns by case. Bootstrap interval over the drawn cases of each stratum."""
    n = pd.read_csv(run.families.ROOT / "benchmarks/phase2_step2c0/strata.csv").set_index(["family", "speed", "mu_scale"]).failed
    c, rng, rows = c.assign(**{k: c.case.map(v).astype(bool) for k, v in others.items()}), np.random.default_rng(1), []
    for k in ("R0", "R1", "R2", "throttle", "R3", "search_steer", "search_both", "steering", "anything", "search_instant", *others):
        for fam, g in [("all", c), *c.groupby("family")]:
            h = [(n[i], z[k].to_numpy(float)) for i, z in g.groupby(["family", "stratum_speed", "stratum_mu"])]
            w = sum(a for a, _ in h)
            boot = sum(a * x[rng.integers(0, len(x), (draws, len(x)))].mean(axis=1) for a, x in h) / w
            rows.append(dict(kind=k, family=fam, failed=w, percent=100 * sum(a * x.mean() for a, x in h) / w, lo=100 * np.quantile(boot, 0.025), hi=100 * np.quantile(boot, 0.975)))
    return pd.DataFrame(rows)


def rule_scores(d: pd.DataFrame) -> pd.DataFrame:
    """Every setting of the fixed rule on the drawn cases, for both halves of the tracks."""
    d = d.assign(half=np.where(d.track.isin(run.HALVES[0]), " + ".join(run.HALVES[0]), " + ".join(run.HALVES[1])))
    t = d.groupby(["rule", "half", "role"]).good.mean().unstack().reset_index()
    t = t.assign(saved=100 * t.failed, lost=100 * (1 - t.safe)).drop(columns=["failed", "safe"])
    return t.merge(pd.DataFrame(run.rules()).rename_axis("rule").reset_index(), on="rule")


def rule_on_all(d: pd.DataFrame) -> pd.DataFrame:
    """The fixed rule on every push of the line, by a setting that other tracks have chosen."""
    d, rows = d.assign(was=d.before == ""), []
    for (kind, brake), g in d.groupby(["kind", "braking"]):
        for (fam, v), z in [(("all", "all"), g), *(((f, "all"), x) for f, x in g.groupby("family")), *g.groupby(["family", "speed"])]:
            lo, hi = interval(z.assign(num_=z.was.astype(float) - z.safe, den_=1.0), "num_", "den_")
            a, b = int((~z.was).sum()), int((~z.safe).sum())
            rows.append(dict(kind=kind, braking=brake, family=fam, speed=v, runs=len(z), failed_before=a, failed_with=b, saved=int((~z.was & z.safe).sum()), saved_whole_lap=int((z.whole_lap == True).sum()), saved_and_back=int((~z.was & z.saved).sum()), new=int((z.was & ~z.safe).sum()),  # noqa: E712
                             points=100 * (z.was.mean() - z.safe.mean()), lo=lo, hi=hi, removed=100 * (a - b) / a if a else np.nan, acted=100 * (z.acted > 0).mean()))
    return pd.DataFrame(rows)


def recovery_map(d: pd.DataFrame) -> pd.DataFrame:
    """Share of the states of the grid from which the car comes back."""
    return d.groupby(["speed", "mu_scale", "who"]).agg(states=("good", "size"), back=("good", "sum"), spin=("failure", lambda x: (x == "spin").sum()), wall=("failure", lambda x: (x == "wall_collision").sum()), tracking=("failure", lambda x: x.isin(["tracking", "off_track"]).sum())).reset_index().assign(percent=lambda x: 100 * x.back / x.states)


# ------------------------------------------------------------------------------------------------ hypotheses
def hypotheses(t: dict) -> pd.DataFrame:
    s, out = t["search"][t["search"]["assume"] == -1].set_index(["channels", "instant", "first", "family"]), []
    w = t["unions"][t["unions"].family == "all"].set_index("kind")
    a, c, b, z = w.loc["steering"], w.loc["anything"], s.loc[("both", False, 1, "all")], s.loc[("both", False, R["late"]["interval"], "all")]
    out.append(dict(hypothesis="Y1", shown=a.percent >= 100 * R["authority"], value=f"steering alone saves {a['count']:.0f} of {a.n:.0f} ({a.percent:.0f}% [{a.lo:.0f}, {a.hi:.0f}])"))
    out.append(dict(hypothesis="Y2", shown=z["count"] <= R["late"]["share"] * b["count"], value=f"from interval 1: {b['count']:.0f}, from interval {R['late']['interval']}: {z['count']:.0f} of {b.n:.0f}"))
    out.append(dict(hypothesis="Y3", shown=c.percent - a.percent < R["brake_points"], value=f"with braking or accelerating {c['count']:.0f}, steering alone {a['count']:.0f} of {c.n:.0f} ({c.percent - a.percent:+.1f} points)"))
    x = t["limits"][t["limits"].family == "all"].set_index("limit")
    out.append(dict(hypothesis="Y4", shown=x.percent["instant"] >= 100 * R["limits"]["instant"] and x.percent["angle"] <= 100 * R["limits"]["angle"], value=f"instant steering saves {x['count']['instant']} of {x.n['instant']} ({x.percent['instant']:.0f}%), a larger angle {x['count']['angle']}"))
    y = t["stability"][(t["stability"].a == "L0") & (t["stability"].b == "L1") & (t["stability"].kind == "yaw") & t["stability"].speed.isna()]
    out.append(dict(hypothesis="Y5", shown=bool((y.points_open < R["stability_points"]).all()), value="spins without walls, L1 against L0: " + ", ".join(f"{q.family} {q.points_open:+.1f} [{q.lo_open:+.1f}, {q.hi_open:+.1f}] points" for q in y.itertuples())))
    if "rule_all" in t:
        q = t["rule_all"][(t["rule_all"].family == "all")].set_index(["kind", "braking"])
        best = q.loc["yaw"].removed.idxmax()
        out.append(dict(hypothesis="Y6", shown=q.loc[("yaw", best)].removed < 100 * R["rule"]["saved"],
                        value=f"{'with' if best else 'without'} braking: {q.loc[('yaw', best)].failed_before:,.0f} -> {q.loc[('yaw', best)].failed_with:,.0f} failed yaw pushes ({-q.loc[('yaw', best)].removed:+.0f}%), side pushes {q.loc[('side', best)].points:+.1f} points"))
    k = C["search"]["blind"]["first"]
    u, v = s.loc[("steer", False, k, "all")], t["search"][(t["search"]["assume"] >= 0) & (t["search"].family == "all")].set_index("assume")
    out.append(dict(hypothesis="Y7", shown=v.first_try.max() >= R["blind"] * u.first_try, value=f"from interval {k}, steering alone, first try: {u.first_try:.0f} of {u.n:.0f} with all knowledge; " + ", ".join(f"{q.first_try:.0f} believing friction {m:.1f}" for m, q in v.iterrows())))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ figures
def tidy(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def fig_signals(t: pd.DataFrame, path):
    """Failed against safe pushes in the first half second, one column per family: rotation, sideslip, steering against it, rear grip."""
    rows = [("rotation", "Extra yaw rate\n[rad/s]"), ("sideslip", "Sideslip [rad]"), ("counter", "Wheels against\nthe rotation [rad]"), ("use_r", "Rear grip used")]
    fig, axes = plt.subplots(len(rows), 2, figsize=(8.6, 8.4), sharex=True, sharey="row", layout="constrained")
    for j, fam in enumerate(FAMS):
        for i, (s, label) in enumerate(rows):
            ax = axes[i, j]
            tidy(ax)
            ax.axvspan(0, 0.1, color="#efeeea", lw=0)
            for how, ls in (("safe", "--"), ("failed", "-")):
                g = t[(t.family == fam) & (t.how == how) & t.k.between(0, 10)]
                col = ORANGE if fam == "SlipMPC" else BLUE
                ax.fill_between(0.05 * g.k, g[f"{s}_q1"], g[f"{s}_q3"], color=col, alpha=0.12 if how == "safe" else 0.25, lw=0)
                ax.plot(0.05 * g.k, g[s], color=col, lw=2, ls=ls, label=how)
            if i == 0:
                ax.set_title(fam if fam == "SlipMPC" else "Residual, three seeds", loc="left", fontsize=10.5, color=INK)
                ax.legend(frameon=False, fontsize=9)
            if j == 0:
                ax.set_ylabel(label, fontsize=9.5, color=INK)
            if i == len(rows) - 1:
                ax.set_xlabel("time after the push begins [s]", fontsize=9, color=INK)
    fig.savefig(path, dpi=150)


def fig_saved(t: dict, path):
    """Left: what each kind of intervention saves with hindsight. Right: how fast the chance goes."""
    fig, (l, r) = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained", width_ratios=[1.15, 1])
    f, s = t["families"][t["families"].family == "all"].set_index("kind"), t["search"][(t["search"].family == "all") & (t["search"]["assume"] == -1)].set_index(["channels", "instant", "first"])
    bars = [("R0: tiny random changes", f.percent["R0"], "#c4c3bd"), ("R1: steering pulse", f.percent["R1"], GREY), ("R2: braking", f.percent["R2"], GREY), ("R3: pulse and braking", f.percent["R3"], GREY),
            ("R4: search, steering", s.percent[("steer", False, 1)], SEARCH), ("R4: search, both", s.percent[("both", False, 1)], SEARCH)]
    for i, (name, v, col) in enumerate(bars[::-1]):
        l.barh(i, v, color=col, height=0.62)
        l.text(v + 1.2, i, f"{v:.0f}%", va="center", fontsize=9, color=INK)
    l.set_yticks(range(len(bars)), [b[0] for b in bars[::-1]], fontsize=9.5, color=INK)
    l.set_xlim(0, 108)
    l.set_title("Failed yaw pushes that at least one try saves", loc="left", fontsize=10.5, color=INK)
    l.set_xlabel(f"% of {f.n['R1']:.0f} failed pushes", fontsize=9, color=INK)
    for ax in (l, r):
        tidy(ax)
    l.grid(axis="y", visible=False)
    q = t["search"][(t["search"].family == "all") & (t["search"].channels == "both") & (t["search"]["assume"] == -1)].sort_values("first")
    r.fill_between(1000 * q.t, q.lo, q.hi, color=SEARCH, alpha=0.15, lw=0)
    r.plot(1000 * q.t, q.percent, color=SEARCH, lw=2, marker="o", ms=5, label="search, both channels")
    if "delay" in t:
        d = t["delay"][t["delay"].family == "all"]
        r.plot(1000 * d.t, d.percent, color=INK, lw=2, marker="s", ms=5, label="one fixed rule")
    r.axvspan(0, 100, color="#efeeea", lw=0)
    r.axvline(50, color=MUTED, lw=1, ls=":")
    r.text(56, 97, "first seen here", fontsize=8.5, color=INK)
    r.set_ylabel("%", fontsize=9, color=INK)
    r.set_ylim(0, 104)
    r.set_xlabel("first changed command, after the push begins [ms]", fontsize=9, color=INK)
    r.set_title("... by when it begins", loc="left", fontsize=10.5, color=INK)
    r.legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(path, dpi=150)


def fig_examples(d: pd.DataFrame, path):
    """Drawn cases as they were and with the found steering: path, yaw rate and front wheels."""
    look = {"as it was": (ORANGE, "-"), "search, steering": (SEARCH, "-"), "rule": (INK, "--"), "undisturbed": (GREY, ":")}
    names = list(dict.fromkeys(d.case))
    c = cases().set_index("case")
    fig, axes = plt.subplots(4, len(names), figsize=(4.1 * len(names), 9.2), layout="constrained", squeeze=False)
    for j, n in enumerate(names):
        z, q = d[d.case == n], c.loc[n]
        base = z[(z.run == "undisturbed")].iloc[0]
        rot = np.array([[math.cos(base.yaw), math.sin(base.yaw)], [-math.sin(base.yaw), math.cos(base.yaw)]])
        for run_, g in z.groupby("run", sort=False):
            col, ls = look[run_]
            col = (ORANGE if q.controller == "slip-mpc" else BLUE) if run_ == "as it was" else col  # the colour of its controller
            how = f": {b1.HOW[g.failure.iloc[0]] if g.failure.iloc[0] else 'safe'}" if run_ in ("as it was", "rule") else ""
            g = g[g.t.between(-0.05, 1.5)]
            xy = rot @ np.vstack([g.x - base.x, g.y - base.y])
            axes[0, j].plot(xy[0], xy[1], color=col, ls=ls, lw=2, label=run_ + how)
            for i, (s, k) in enumerate((("yaw_rate", 1.0), ("slip", 1.0), ("delta", 1.0)), 1):
                axes[i, j].plot(g.t, k * g[s], color=col, ls=ls, lw=1.8)
        who = "SlipMPC" if q.controller == "slip-mpc" else f"residual s{q.controller[-1]}"
        axes[0, j].set_title(f"{q.track} {q.corner}, {q.place}, {who}\n{q.speed:g} m/s, friction {q.mu_scale:g}", loc="left", fontsize=10, color=INK)
        axes[0, j].legend(facecolor="white", framealpha=0.85, edgecolor="none", fontsize=8)
        axes[0, j].set_xlabel("along the track [m]", fontsize=8.5, color=INK)
        axes[3, j].set_xlabel("time after the push begins [s]", fontsize=8.5, color=INK)
        for i in range(4):
            tidy(axes[i, j])
            if i:
                axes[i, j].axvspan(0, 0.1, color="#efeeea", lw=0)
    for i, label in enumerate(("sideways [m]", "yaw rate [rad/s]", "sideslip [rad]", "front wheels [rad]")):
        axes[i, 0].set_ylabel(label, fontsize=9.5, color=INK)
    fig.savefig(path, dpi=150)


def fig_map(d: pd.DataFrame, path):
    """States from which the car comes back, per speed and friction level. Columns: SlipMPC, residual (share of the seeds), the two searches."""
    combos = [(v, m) for v in sorted(d.speed.unique()) for m in sorted(d.mu_scale.unique())]
    seeds = [w for w in d.who.unique() if w.startswith("slip-rl")]
    cols = [("SlipMPC", ["slip-mpc"], ORANGE), ("Residual, share of seeds" if len(seeds) > 1 else f"Residual, s{seeds[0][-1]}", seeds, BLUE),
            ("Search, steering", ["search, steer"], SEARCH), ("Search, steering and acceleration", ["search, both"], SEARCH)]
    fig, axes = plt.subplots(len(combos), len(cols), figsize=(10.6, 1.95 * len(combos) + 0.4), sharex=True, sharey=True, layout="constrained")
    for i, (v, m) in enumerate(combos):
        for j, (title, who, col) in enumerate(cols):
            ax = axes[i, j]
            g = d[(d.speed == v) & (d.mu_scale == m) & d.who.isin(who)].groupby(["beta", "dr"]).good.mean().unstack()
            ax.pcolormesh(g.columns, g.index, g.to_numpy(), cmap=LinearSegmentedColormap.from_list("share", ["#efeeea", col]), vmin=0, vmax=1, shading="nearest", edgecolors="white", linewidth=1.5)
            for side in ax.spines.values():
                side.set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8, length=0)
            ax.set_xticks([-6, -4, -2, 0, 2, 4, 6])
            ax.set_title((title + "\n" if i == 0 else "") + f"{(g.to_numpy()).sum():.3g} of {g.size}", loc="left", fontsize=9.5, color=INK)
            if j == 0:
                ax.set_ylabel(f"{v:g} m/s, friction {m:g}\nsideslip [rad]", fontsize=9, color=INK)
            if i == len(combos) - 1:
                ax.set_xlabel("extra yaw rate [rad/s]", fontsize=9, color=INK)
    fig.savefig(path, dpi=150)


# ------------------------------------------------------------------------------------------------ all of it
def main():
    OUT.mkdir(exist_ok=True)
    t, p = {}, pushes()
    t["changes"] = changes(p)
    a = [d for x in C["audit_lines"] if (d := read(f"audit_{x}")) is not None]
    sig = {x: d for x in C["audit_lines"] if (d := read(f"signals_{x}", run.BIG)) is not None}
    if a:
        t["features"] = pd.concat([features(d).assign(line=d.line.iloc[0]) for d in a], ignore_index=True)
    if sig:
        t["timeline"] = pd.concat([timeline(d).assign(line=x) for x, d in sig.items()], ignore_index=True)
        t["timeline_all"] = timeline(sig[C["line"]], ("family", "how"))
        t["separation"] = separation(sig[C["line"]])
        t["before"] = before(sig[C["line"]])
        if "L0" in sig:
            t["together"] = together(sig["L0"], sig["L1"])
        t["warnings"] = warnings_(sig[C["line"]], read(f"undisturbed_{C['line']}"))
        fig_signals(t["timeline_all"], FIG / "step2c0_signals.png")
    if all((run.OUT / f"walls_{x}.csv.gz").exists() for x in run.families.LINES):
        o = open_track(p)
        t["open"] = open_shares(o)
        t["stability"] = pd.concat([stability(o, x, y, by) for x, y in (("L0", "L1"), ("L1", "L2"), ("L0", "L2")) for by in (("kind", "family"), ("kind", "family", "speed"))], ignore_index=True)
    if (d := read("limits")) is not None:
        t["limits"] = lifted(d)
    act = pd.read_csv(run.OUT / "actions.csv.gz", low_memory=False).fillna(dict(failure="")) if (run.OUT / "actions.csv.gz").exists() else None
    if act is not None:
        act["safe"] = act.failure == ""
        act["good"] = np.where(act.role == "failed", act.saved, act.safe)
        t["families"], t["actions"], t["braking"], t["pulses"] = by_family(act), by_action(act), braking(act), pulse_grid(act)
        if sig:
            t["own_command"] = own_command(act, sig[C["line"]])
    if (q := read("search")) is not None:
        t["search"] = searched(q)
        if act is not None:
            c = by_case(act, q)
            t["unions"], t["reasons"] = unions(c), reasons(c)
            if sig:
                t["edge"] = edge(sig[C["line"]], c)
            z, y = read("rule"), read("limits")
            t["for_all"] = for_all(c, {**({f"rule {i}": g.set_index("case").good for i, g in z[z.role == "failed"].groupby("rule")} if z is not None else {}),
                                       **({f"no limit: {i}": g.set_index("case").good for i, g in y[(y.role == "failed") & (y.limit != "none")].groupby("limit")} if y is not None else {})})
    if (d := read("rule")) is not None:
        t["rule"] = rule_scores(d)
    if (d := read("rule_delay")) is not None:
        d = with_cases(d[d.role == "failed"].merge(pd.DataFrame(run.rules()).rename_axis("rule").reset_index()[["rule", "accel"]], on="rule").rename(columns=dict(first="from_")))
        d = d[d.accel.isna()]
        t["delay"] = pd.DataFrame([dict(first=k, t=0.05 * k, family=f, **share(z, "good")) for k, g in d.groupby("from_") for f, z in [("all", g), *g.groupby("family")]])
    if (d := read("rule_all")) is not None:
        t["rule_all"] = rule_on_all(d)
    for k in ("map_pilot", "map"):
        if (d := read(k)) is not None:
            t[k] = recovery_map(d)
    if (d := next((x for k in ("map", "map_pilot") if (x := read(k)) is not None), None)) is not None:  # the full map if there is one
        fig_map(d, FIG / "step2c0_map.png")
    if "families" in t and "search" in t:
        fig_saved(t, FIG / "step2c0_saved.png")
    if (d := read("examples")) is not None:
        fig_examples(d, FIG / "step2c0_examples.png")
    if all(k in t for k in ("unions", "limits", "stability")):
        t["hypotheses"] = hypotheses(t)
    for k, d in t.items():
        d.to_csv(OUT / f"{k}.csv", index=False, float_format="%.4g")
        print(f"\n== {k}\n{d.head(40).round(2).to_string(index=False)}")
    if (run.OUT / "chosen.json").exists():
        print(json.dumps(json.loads((run.OUT / "chosen.json").read_text())))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main()
