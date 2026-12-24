"""Tables and figures of docs/phase2_step2b1.md, from the saved runs of steps 1, 1.5, 2B-0 and 2B-1. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step2b1_analysis.py --sets dev          # after the development tracks: the formal candidates
    PYTHONPATH=. uv run python results/phase2/step2b1_analysis.py                     # everything

"Today's Phase I" is the Phase I plan on the Phase I line (L0), same controller. Rules and hypotheses: configs/phase2_step2b1.yaml.
"""

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
from step15_analysis import CASE, CTL, GRID, INK, MUTED, RL, interval, main_set  # noqa: E402

from pilot import bench, families, room, score  # noqa: E402

FIG, OUT, NEW = HERE.parents[1] / "docs/assets/phase2", HERE / "step2b1_tables", HERE / "step2b1"
R, PLANS, LINES = families.spec()["rules"], families.spec()["plans"], families.LINES
REF, FAST = PLANS[0], PLANS[1:]
SPEED = {p: float(p[1:].split("_")[0]) for p in PLANS}
ORDER = [families.plan_on(x, p) for x in LINES for p in PLANS]
MUS = bench.spec()["mu_scale"]["main"]
FAMS = {"SlipMPC": ["slip-mpc"], "residual": list(RL)}
KEY = ["plan", "controller", "track", "direction", "mu_scale", "scenario"]
LIMITS = {"dev": 4, "val": 6}  # 1 percentage point of the disturbed starts
SOURCES = {"dev": ["step1_dev", "step1_dev_stints", "step1_dev_stints_v10", "step1_dev_stints_v14", "step2b0"], "val": ["step1_val", "step2b0_val"]}
STARTS = {"dev": ["step1_dev_starts/laps", "step2b0/laps_more_starts"], "val": ["step2b0_val/laps_more_starts"]}
PUSHES = {"dev": ["step15/pushes", "step2b0/pushes"], "val": ["step2b0_val/pushes_old", "step2b0_val/pushes"]}
STRAIGHT = ("straight", "approach")
HOW = {"": "safe", "wall_collision": "wall", "spin": "spin", "tracking": "far from the line", "off_track": "off track"}
ENDS = ("safe", "wall", "spin", "far from the line", "off track", "other")
family = lambda c: "SlipMPC" if c == "slip-mpc" else "residual"  # noqa: E731
failed = lambda x: int((~x.astype(bool)).sum())  # noqa: E731
name = lambda plan: "{} at {:g} m/s".format((s := families.split(plan))[0], SPEED[s[1]])  # noqa: E731


# ------------------------------------------------------------------------------------------------ the runs
def tag(d: pd.DataFrame) -> pd.DataFrame:
    s = d.plan.map({p: families.split(p) for p in ORDER})
    return d.assign(line=s.str[0], speed=s.str[1].map(SPEED), family=d.controller.map(family), safe=d.safe.astype(bool))


def once(d: pd.DataFrame, key) -> pd.DataFrame:
    """Runs that were driven twice, with the frozen and with the fast solver code, have to agree. One of them is kept."""
    twice = d[d.duplicated(key, keep=False)].sort_values(key)
    cols = [c for c in ("failure", "lap_time_exact", "lap1", "lap5", "max_ey", "progress_m") if c in d]
    a, b = twice[~twice.duplicated(key)][cols], twice[twice.duplicated(key)][cols]
    for c in cols:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if not (np.allclose(x, y, rtol=1e-7, equal_nan=True) if x.dtype.kind == "f" else (x == y).all()):
            raise ValueError(f"the same runs differ in {c}")
    return d.drop_duplicates(key)


def load(where: str, new=NEW) -> dict:
    """All plans on all lines for one set of tracks."""
    parts = [bench.load(p) for p in [*(HERE / x for x in SOURCES[where]), *(new / f"{where}_{x}" for x in LINES)] if p.exists()]
    out = {}
    for k in ("laps", "p2", "stints", "inputs"):
        d = pd.concat([p[k] for p in parts if k in p], ignore_index=True)
        d = d[d.plan.isin(ORDER)]
        out[k] = tag(once(d, KEY)) if "safe" in d else d
    read = lambda fs, stem: pd.concat([pd.read_csv(p, low_memory=False) for p in [*(HERE / f"{x}.csv.gz" for x in fs), *(new / f"{where}_{x}/{stem}.csv.gz" for x in LINES)] if p.exists()], ignore_index=True)  # noqa: E731
    d = read(STARTS[where], "laps_more_starts")
    out["more"] = tag(once(d[d.plan.isin(ORDER)], KEY).assign(failure=lambda x: x.failure.fillna("")))
    d = read(PUSHES[where], "pushes").fillna(dict(failure="", twin_failure="", corner="", place=""))
    out["pushes"] = tag(once(main_set(d[d.plan.isin(ORDER)]), ["plan", "controller", *CASE]))
    for k, key in (("sectors", ["lap", "sector"]), ("profile", ["sector"])):
        d = pd.concat([p[k] for p in parts if k in p], ignore_index=True)
        out[k] = d[d.plan.isin(ORDER) & d.mu_scale.isin(MUS)].drop_duplicates(["plan", "controller", "track", "direction", "mu_scale", *key])
    return out


# ------------------------------------------------------------------------------------------------ the rules
def against_today(runs: dict, where: str) -> pd.DataFrame:
    """Every controller on every line and plan against itself on today's Phase I, and against the counts of each residual seed there."""
    runs = {**runs, "laps": runs["laps"][runs["laps"].mu_scale.isin(MUS)]}
    rows, yaw = [], push_changes(runs["pushes"], [(REF, p) for p in ORDER if p != REF], CTL, "yaw", ci=False).set_index(["b", "controller"]).points
    side = push_changes(runs["pushes"], [(REF, p) for p in ORDER if p != REF], CTL, "side", ci=False).set_index(["b", "controller"]).points
    for p in ORDER:
        for c in CTL:
            if any(score.pick(runs[k], p, c).empty for k in ("laps", "p2", "stints")):
                continue
            g = score.gates(runs, p, c, REF)
            k = [score.gates(runs, p, c, REF, r) for r in RL]
            line, plan = families.split(p)
            rows.append(dict(set=where, line=line, speed=SPEED[plan], family=family(c), **g, more_unsafe=g["unsafe"] - g["unsafe_ref"], more_screened=g["screened"] - g["screened_ref"], more_raw=g["raw"] - g["raw_ref"], more_stints=g["failed_stints"] - g["failed_stints_ref"],
                             common=all(x["laps_ok"] and x["screened_ok"] and x["raw_ok"] and x["stints_ok"] for x in k), more_yaw=0.0 if p == REF else yaw.get((p, c), np.nan), more_side=0.0 if p == REF else side.get((p, c), np.nan)))
    return pd.DataFrame(rows)


def verdict(each: pd.DataFrame) -> pd.DataFrame:
    """One row per set, line, speed and family. ``fails``: every rule that is broken, and by how much."""
    out = []
    for (where, line, speed, fam), g in each.groupby(["set", "line", "speed", "family"], sort=False):
        if (line, speed) == ("L0", SPEED[REF]):
            continue
        checks = {"unsafe laps": g.laps_ok.all(), "P2-screened": g.screened_ok.all(), "P2-raw": g.raw_ok.all(), "flying-lap runs": g.stints_ok.all()}
        if speed > SPEED[REF]:
            checks["gain"] = bool(g.gain.min() >= R["min_gain_percent"][where])
        spare = {"P2-screened": LIMITS[where] - g.more_screened.max(), "P2-raw": LIMITS[where] - g.more_raw.max(), "unsafe laps": -g.more_unsafe.max(), "flying-lap runs": -g.more_stints.max()}
        out.append(dict(set=where, line=line, speed=speed, family=fam, meets=all(checks.values()), fails=", ".join(k for k, ok in checks.items() if not ok), worst_gain=g.gain.min(), mean_gain=g.gain.mean(), **{f"spare_{k}": int(v) for k, v in spare.items()},
                        common=bool(g.common.all()), more_yaw=g.more_yaw.max(), keeps_yaw=bool((g.more_yaw <= R["material_points"] + 1e-9).all()), screened=int(g.screened.sum()), raw=int(g.raw.sum())))
    return pd.DataFrame(out)


def candidates(v: pd.DataFrame) -> pd.DataFrame:
    """The formal candidates: faster than 8.4 m/s and within the rules on the development tracks."""
    return v[(v.set == "dev") & v.meets & (v.speed > SPEED[REF])][["family", "line", "speed", "worst_gain"]].reset_index(drop=True)


def eligible(v: pd.DataFrame, formal: pd.DataFrame, fam: str):
    """(line, speed) of the fastest eligible configuration, or None. Gains within ``same_gain_points`` are equal; then fewer failures decide."""
    d = v[(v.set == "val") & (v.family == fam) & v.meets].merge(formal[formal.family == fam][["line", "speed"]], on=["line", "speed"])
    if d.empty:
        return None
    d = d[d.worst_gain >= d.worst_gain.max() - R["same_gain_points"]].sort_values(["screened", "raw", "speed"], kind="stable")
    return d.line.iloc[0], float(d.speed.iloc[0])


def operating_points(v: pd.DataFrame, each: pd.DataFrame, formal: pd.DataFrame) -> pd.DataFrame:
    r = v[v.family == "residual"]
    both = r[r.speed > SPEED[REF]].groupby(["line", "speed"]).agg(sets=("set", "nunique"), meets=("meets", "all"), yaw=("keeps_yaw", "all"), gain=("worst_gain", "min")).reset_index()
    ok, out = both[(both.sets == 2) & both.meets & both.yaw], []
    if len(ok):
        z = ok.sort_values("gain").iloc[-1]
        out.append(dict(point="conservative", line=z.line, speed=z.speed, why="meets the rules and keeps yaw robustness on both sets"))
    else:
        z = each[(each.family == "residual") & (each.speed == SPEED[REF])].groupby("line").more_yaw.mean()
        out.append(dict(point="conservative", line=z.idxmin(), speed=SPEED[REF], why="nothing above 8.4 m/s keeps yaw robustness; fewest failed yaw pushes at 8.4 m/s"))
    b = eligible(v, formal, "residual")
    out.append(dict(point="balanced", line=b[0] if b else None, speed=b[1] if b else np.nan, why="fastest eligible configuration"))
    s = each[each.family == "residual"].groupby(["line", "speed"]).agg(sets=("set", "nunique"), unsafe=("unsafe", "sum"), stints=("failed_stints", "sum"), gain=("gain", "min")).reset_index()
    s = s[(s.sets == 2) & (s.unsafe == 0) & (s.stints == 0)].sort_values("gain")
    out.append(dict(point="aggressive", line=s.line.iloc[-1], speed=s.speed.iloc[-1], why="fastest with every normal lap and flying lap safe"))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ the same start or push on two plans
def boot(values: pd.DataFrame, strata, n=R["bootstrap"]) -> tuple[float, float]:
    """95% interval of the mean of ``diff`` in percent; one row per start, resampled within the strata."""
    rng = np.random.default_rng(0)
    z = [g.to_numpy(float) for _, g in values.groupby(strata).diff_]
    total = sum(g[rng.integers(0, len(g), (n, len(g)))].sum(1) for g in z) / len(values)
    return tuple(np.percentile(100 * total, [2.5, 97.5]))


def start_changes(p2: pd.DataFrame, pairs, controllers, kind: str, ci=True) -> pd.DataFrame:
    """Failed disturbed starts of one set, plan b against plan a, start by start. ``pairs`` may hold lists of plans that are taken together."""
    d, rows = score.p2_sets(p2)[kind], []
    for a, b in pairs:
        many = [(a, b)] if isinstance(a, str) else list(zip(a, b))
        for c in controllers:
            cs = FAMS.get(c, [c])
            q = [d[(d.plan == x) & d.controller.isin(cs)].merge(d[(d.plan == y) & d.controller.isin(cs)], on=["controller", "track", "mu_scale", "scenario"], suffixes=("_a", "_b"), validate="one_to_one") for x, y in many]
            m = pd.concat(q, ignore_index=True)
            if m.empty:
                continue
            one = m.assign(diff_=m.safe_a.astype(int) - m.safe_b.astype(int)).groupby(["track", "mu_scale", "scenario"]).diff_.mean().reset_index()
            lo, hi = boot(one, ["track", "mu_scale"]) if ci else (np.nan, np.nan)
            rows.append(dict(kind=f"P2-{kind}", a=a if isinstance(a, str) else a[0], b=b if isinstance(b, str) else b[0], controller=c, runs=len(m), failed_a=failed(m.safe_a), failed_b=failed(m.safe_b), new=int((m.safe_a & ~m.safe_b).sum()), saved=int((~m.safe_a & m.safe_b).sum()),
                             points=100 * one.diff_.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def push_changes(p: pd.DataFrame, pairs, controllers, kind: str, places=STRAIGHT, ci=True) -> pd.DataFrame:
    """The same for pushes, where both runs have a safe reference. Interval: bootstrap over the corners."""
    d, rows = p[(p.kind == kind) & p.place.isin(places)], []
    for a, b in pairs:
        many = [(a, b)] if isinstance(a, str) else list(zip(a, b))
        for c in controllers:
            cs = FAMS.get(c, [c])
            m = pd.concat([d[(d.plan == x) & d.controller.isin(cs)].merge(d[(d.plan == y) & d.controller.isin(cs)], on=[*CASE, "controller"], suffixes=("_a", "_b"), validate="one_to_one") for x, y in many], ignore_index=True)
            m = m[(m.twin_failure_a == "") & (m.twin_failure_b == "")]
            if m.empty:
                continue
            m = m.assign(net=m.safe_a.astype(int) - m.safe_b.astype(int), n=1)
            lo, hi = interval(m, "net", "n") if ci else (np.nan, np.nan)
            rows.append(dict(kind=f"{kind} pushes", a=a if isinstance(a, str) else a[0], b=b if isinstance(b, str) else b[0], controller=c, runs=len(m), failed_a=failed(m.safe_a), failed_b=failed(m.safe_b), new=int((m.safe_a & ~m.safe_b).sum()), saved=int((~m.safe_a & m.safe_b).sum()),
                             points=100 * m.net.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def all_changes(runs: dict, pairs, controllers=(*CTL, "residual"), ci=True) -> pd.DataFrame:
    return pd.concat([*(start_changes(runs["p2"], pairs, controllers, k, ci) for k in ("raw", "screened")), *(push_changes(runs["pushes"], pairs, controllers, k, ci=ci) for k in ("side", "yaw"))], ignore_index=True)


def line_pairs(plans=PLANS):
    return [(families.plan_on(x, p), families.plan_on(y, p)) for x, y in (("L0", "L1"), ("L1", "L2"), ("L0", "L2")) for p in plans]


def speed_pairs():
    return [(families.plan_on(x, a), families.plan_on(x, b)) for x in LINES for a, b in zip(PLANS, PLANS[1:])]


def both_sets(runs: dict) -> dict:
    return {k: pd.concat([r[k] for r in runs.values()], ignore_index=True) for k in ("p2", "pushes", "stints", "laps")}


# ------------------------------------------------------------------------------------------------ speed: what a step costs
def gain_steps(runs: dict) -> pd.DataFrame:
    """Flying laps, plan b against plan a, in percent of today's Phase I lap: the difference of the two gains."""
    rows = []
    for a, b in speed_pairs():
        for c in CTL:
            g = {p: 0.0 if p == REF else score.pace(score.pick(runs["stints"], REF, c), score.pick(runs["stints"], p, c))["percent"] for p in (a, b) if not score.pick(runs["stints"], p, c).empty}
            if len(g) == 2:
                rows.append(dict(a=a, b=b, controller=c, gain=g[b] - g[a]))
    d = pd.DataFrame(rows)
    r = d[d.controller.isin(RL)].groupby(["a", "b"], sort=False).gain.mean().reset_index().assign(controller="residual")
    return pd.concat([d, r], ignore_index=True)


def steps(runs: dict) -> pd.DataFrame:
    """8.4 -> 10 -> 12 -> 14 m/s on each line: lap time won, failures added in points, and points per percent of lap time."""
    d = all_changes(runs, speed_pairs()).merge(gain_steps(runs), on=["a", "b", "controller"])
    return d.assign(price=d.points / d.gain)


# ------------------------------------------------------------------------------------------------ how runs end
def endings(d: pd.DataFrame) -> pd.Series:
    return d.failure.map(HOW).fillna("other")


def transitions(runs: dict, pairs) -> pd.DataFrame:
    """The same start or push on two lines: how it ends on a, and on b."""
    rows = []
    sets = dict(raw=(score.p2_sets(runs["p2"])["raw"].assign(kind="disturbed starts"), ["controller", "track", "mu_scale", "scenario"]), pushes=(runs["pushes"][runs["pushes"].place.isin(STRAIGHT) & (runs["pushes"].twin_failure == "")].assign(kind=lambda x: x.kind + " pushes"), ["controller", *CASE]))
    for d, key in sets.values():
        d = d.assign(how=endings(d))
        for a, b in pairs:
            m = d[d.plan == a].merge(d[d.plan == b], on=[*dict.fromkeys([*key, "kind", "family"])], suffixes=("_a", "_b"), validate="one_to_one")
            t = m.groupby(["kind", "family", "how_a", "how_b"]).size().reset_index(name="runs")
            rows.append(t.assign(a=a, b=b))
    return pd.concat(rows, ignore_index=True)


def avoided(t: pd.DataFrame) -> pd.DataFrame:
    """Of the runs that hit a wall on line a and none on line b: how they end on b."""
    w = t[(t.how_a == "wall") & (t.how_b != "wall")]
    g = w.pivot_table(index=["kind", "family", "a", "b"], columns="how_b", values="runs", aggfunc="sum", fill_value=0).reindex(columns=[e for e in ENDS if e != "wall"], fill_value=0)
    return g.assign(avoided=g.sum(axis=1), safe_percent=100 * g.safe / g.sum(axis=1)).reset_index()


# ------------------------------------------------------------------------------------------------ is there a wall?
def rooms(where: str) -> pd.DataFrame:
    """Every disturbed start: the least room of each line in the next 10 m, to the closer side."""
    c, out = room.spec()["line"], []
    for t in families.spec()["tracks"][where]:
        d = bench.load_scenarios()["p2_draws"]
        d, row = d[d.track == t], {}
        for x in LINES:
            tk = families.track_on(x, t)
            near, n = np.minimum(*room.room(tk)), int(round(c["ahead_m"] / tk.ref.ds))
            at = d if x == "L0" else room.on_line(tk, d)
            row[f"room_{x}"] = [float(near[(int(tk.ref.idx(s)) + np.arange(n + 1)) % tk.ref.n].min()) for s in at.s]
        v = bench.speeds(bench.with_plan(bench.bench_track(t), bench.plans()[FAST[0]]))[0]
        out.append(pd.DataFrame(dict(set=where, track=t, scenario=d.draw, fast=v[bench.bench_track(t).ref.idx(d.s.to_numpy())] > SPEED[REF] + 1e-3, **row)))
    return pd.concat(out, ignore_index=True)


def push_rooms(p: pd.DataFrame) -> pd.DataFrame:
    """The same for the places of the pushes on the straight and before the corner."""
    c, out = room.spec()["line"], []
    at = p[p.place.isin(STRAIGHT)].drop_duplicates(["track", "corner", "place", "line"])
    for (t, x), g in at.groupby(["track", "line"]):
        tk = families.track_on(x, t)
        near, n = np.minimum(*room.room(tk)), int(round(c["ahead_m"] / tk.ref.ds))
        out.append(g[["track", "corner", "place", "line"]].assign(room=[float(near[(int(tk.ref.idx(s)) + np.arange(n + 1)) % tk.ref.n].min()) for s in g.s]))
    return pd.concat(out).pivot(index=["track", "corner", "place"], columns="line", values="room").add_prefix("room_").reset_index()


def by_room(runs: dict, r: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    """Failed raw starts and pushes by where the closest wall is: which line has at least 35 cm of room in the next 10 m. ``wall``: failures that end at one."""
    need, out = families.spec()["line"]["room_m"] - 1e-9, []
    near = lambda x: np.select([x.room_L0 >= room.CAP - 1e-9, x.room_L0 >= need, x.room_L1 >= need], ["no wall within reach", "35 cm on every line", "35 cm on L1 and L2"], "35 cm on L2 only")  # noqa: E731
    d = score.p2_sets(runs["p2"])["raw"].assign(kind="P2-raw")
    out.append(d.merge(r.assign(where=near(r))[["track", "scenario", "where"]], on=["track", "scenario"], validate="many_to_one"))
    d = runs["pushes"][runs["pushes"].place.isin(STRAIGHT) & (runs["pushes"].twin_failure == "")].drop(columns="where", errors="ignore")
    out.append(d.assign(kind=d.kind + " pushes").merge(q.assign(where=near(q))[["track", "corner", "place", "where"]], on=["track", "corner", "place"], validate="many_to_one"))
    d = pd.concat([x.assign(hit=endings(x) == "wall")[["kind", "family", "where", "line", "speed", "safe", "hit"]] for x in out], ignore_index=True)
    t = d.groupby(["kind", "family", "where", "line", "speed"]).agg(runs=("safe", "size"), failed=("safe", failed), wall=("hit", "sum")).reset_index()
    return t.assign(percent=100 * t.failed / t.runs)


# ------------------------------------------------------------------------------------------------ hypotheses
def hypotheses(runs: dict, r: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    """H1 to H6 of the protocol. Needs both sets."""
    out, al = [], both_sets(runs)
    l1, l2 = ([families.plan_on(x, p) for p in FAST] for x in ("L1", "L2"))
    one = {w: start_changes(runs[w]["p2"], [(l1, l2)], ["residual"], "raw").iloc[0] for w in runs}
    out.append(dict(hypothesis="H1", shown=all(x.hi < 0 for x in one.values()), value="; ".join(f"{w}: {x.failed_a} -> {x.failed_b} of {x.runs}, {x.points:+.2f} [{x.lo:.2f}, {x.hi:.2f}] points" for w, x in one.items())))
    slow = {}
    for w in runs:
        for p in PLANS:
            for c in CTL:
                g = [0.0 if q == REF else score.pace(score.pick(runs[w]["stints"], REF, c), score.pick(runs[w]["stints"], q, c))["percent"] for q in (families.plan_on("L1", p), families.plan_on("L2", p))]
                slow[w, p, c] = g[0] - g[1]
    k = max(slow, key=slow.get)
    out.append(dict(hypothesis="H2", shown=slow[k] <= R["max_cost_points"], value=f"largest cost {slow[k]:.2f} points ({k[0]}, {SPEED[k[1]]:g} m/s, {k[2]}); mean {np.mean(list(slow.values())):.2f}"))
    b = al["p2"].merge(r[["track", "scenario", "room_L1"]], on=["track", "scenario"], validate="many_to_one")
    b = b[b.raw & (b.family == "residual")]
    near = b.room_L1 < families.spec()["line"]["room_m"] - 1e-9
    n = {q: (failed(b[near & b.plan.isin(q)].safe), failed(b[b.plan.isin(q)].safe)) for q in (tuple(l1), tuple(l2))}
    drop = [x - y for x, y in zip(n[tuple(l1)], n[tuple(l2)])]
    out.append(dict(hypothesis="H3", shown=drop[1] > 0 and drop[0] / drop[1] >= 0.8, value=f"{drop[0]} of the net drop of {drop[1]} at starts where L1 has less than 35 cm"))
    a = avoided(transitions(al, [(families.plan_on("L0", p), families.plan_on("L2", p)) for p in PLANS]))
    for kind, g in a.groupby("kind", sort=False):
        s, n = g.safe.sum(), g.avoided.sum()
        out.append(dict(hypothesis=f"H4, {kind}", shown=s / n >= 2 / 3, value=f"{s} of {n} avoided wall hits end safely ({100 * s / n:.0f}%): " + ("mostly recoveries" if s / n >= 2 / 3 else "mostly other failures" if s / n <= 1 / 3 else "both")))
    z, prices = steps_together(al), {}
    for kind in ("P2-raw", "P2-screened", "yaw pushes"):
        x = z[z.kind == kind].set_index("step")
        prices[kind] = (x.price["10 -> 12"], x.price["12 -> 14"])
    out.append(dict(hypothesis="H5", shown=all(b_ > a_ for a_, b_ in prices.values()), value="; ".join(f"{k}: {a_:.2f} -> {b_:.2f} points per percent" for k, (a_, b_) in prices.items())))
    ok, text = True, []
    for w in runs:
        x = push_changes(runs[w]["pushes"], [(l1, l2)], ["residual"], "yaw").iloc[0]
        y = push_changes(runs[w]["pushes"], [(families.plan_on("L2", REF), families.plan_on("L2", PLANS[-1]))], ["residual"], "yaw").iloc[0]
        ok &= abs(x.points) < R["material_points"] and y.points >= 10
        text.append(f"{w}: L2 against L1 {x.points:+.2f} [{x.lo:.2f}, {x.hi:.2f}], 8.4 -> 14 m/s on L2 {y.points:+.1f}")
    out.append(dict(hypothesis="H6", shown=bool(ok), value="; ".join(text)))
    return pd.DataFrame(out)


def steps_together(al: dict) -> pd.DataFrame:
    """The steps in speed on L1 and L2 together, residual, all tracks: what H5 compares."""
    rows = []
    for a, b in zip(PLANS, PLANS[1:]):
        pair = [([families.plan_on(x, a) for x in ("L1", "L2")], [families.plan_on(x, b) for x in ("L1", "L2")])]
        d = pd.concat([*(start_changes(al["p2"], pair, ["residual"], k) for k in ("raw", "screened")), *(push_changes(al["pushes"], pair, ["residual"], k) for k in ("side", "yaw"))])
        g = gain_steps(al)
        g = g[(g.controller == "residual") & g.a.isin(pair[0][0])].gain.mean()
        rows.append(d.assign(step=f"{SPEED[a]:g} -> {SPEED[b]:g}", gain=g, price=d.points / g))
    return pd.concat(rows, ignore_index=True)


def better(runs: dict, h: pd.DataFrame) -> pd.DataFrame:
    """Is L2 better than L1? H1 and H2, and not worse in any other category (residual, 10 to 14 m/s together)."""
    l1, l2 = ([families.plan_on(x, p) for p in FAST] for x in ("L1", "L2"))
    s, rows = h.set_index("hypothesis").shown, []
    for w, r in runs.items():
        for k, label in (("laps", "unsafe laps"), ("stints", "failed flying-lap runs")):
            d = r[k][r[k].mu_scale.isin(MUS) & (r[k].family == "residual")]
            a, b = (failed(d[d.plan.isin(x)].safe) for x in (l1, l2))
            rows.append(dict(set=w, category=label, L1=a, L2=b, worse=b > a))
        for x in (start_changes(r["p2"], [(l1, l2)], ["residual"], "screened").iloc[0], *(push_changes(r["pushes"], [(l1, l2)], ["residual"], k).iloc[0] for k in ("side", "yaw"))):
            rows.append(dict(set=w, category=x.kind, L1=x.failed_a, L2=x.failed_b, points=x.points, lo=x.lo, hi=x.hi, worse=bool(x.points >= R["material_points"] and x.lo > 0)))
    d = pd.DataFrame(rows)
    return d.assign(L2_is_better=bool(s["H1"] and s["H2"] and not d.worse.any()))


# ------------------------------------------------------------------------------------------------ reported without a rule
def undisturbed(runs: dict) -> pd.DataFrame:
    """Unsafe laps from normal starts, at the stress level and from the 16 extra starts, and where they happen."""
    rows = []
    s = bench.spec()["mu_scale"]["stress"]
    for label, d in (("normal laps", runs["laps"][runs["laps"].mu_scale.isin(MUS)]), ("friction 0.55", runs["laps"][runs["laps"].mu_scale.isin(s)]), ("16 extra starts at friction 0.6", runs["more"]), ("flying-lap runs", runs["stints"])):
        for (line, speed, c), g in d.groupby(["line", "speed", "controller"]):
            bad = g[~g.safe]
            rows.append(dict(what=label, line=line, speed=speed, controller=c, runs=len(g), unsafe=len(bad), where=", ".join(f"{t} {x} {h} ({n})" for (t, x, h), n in bad.assign(h=endings(bad)).groupby(["track", "fail_sector", "h"], dropna=False).size().items())))
    return pd.DataFrame(rows)


def push_shares(runs: dict) -> pd.DataFrame:
    """Failed pushes in percent by how they end, over runs with a safe reference."""
    d = runs["pushes"][runs["pushes"].twin_failure == ""]
    rows = []
    for where, places in (("straight and approach", STRAIGHT), ("corner", ("entry", "apex", "exit"))):
        q = d[d.place.isin(places)]
        if q.empty:
            continue
        q = pd.concat([q, q[q.family == "residual"].assign(controller="residual")]).assign(how=lambda x: endings(x))
        t = q.groupby(["kind", "line", "speed", "controller"]).how.value_counts(normalize=True).unstack().reindex(columns=list(ENDS)).fillna(0)
        rows.append((100 * t).assign(where=where, runs=q.groupby(["kind", "line", "speed", "controller"]).size(), failed=100 - 100 * t.safe).reset_index())
    return pd.concat(rows, ignore_index=True)


def by_group(runs: dict, by: str) -> pd.DataFrame:
    """Failed raw and screened starts and pushes, L1 against L2, per track or friction level: is a gain broad or local?"""
    d = [x.assign(kind=f"P2-{k}") for k, x in score.p2_sets(runs["p2"]).items()] + [runs["pushes"][runs["pushes"].place.isin(STRAIGHT) & (runs["pushes"].twin_failure == "")].assign(kind=lambda x: x.kind + " pushes")]
    d = pd.concat([x[["kind", "family", by, "line", "speed", "safe"]] for x in d], ignore_index=True)
    return d.groupby(["kind", "family", by, "speed", "line"]).safe.agg(runs="size", failed=failed).unstack("line").reset_index().pipe(lambda x: x.set_axis([c[0] if not c[1] else f"{c[0]}_{c[1]}" for c in x.columns], axis=1))


def by_corner(runs: dict, pairs=(("L0", "L1"), ("L1", "L2"))) -> pd.DataFrame:
    """Where a line saves and where it costs, residual, 10 to 14 m/s together: disturbed starts by the sector in which they failed, pushes by their corner."""
    d = score.p2_sets(runs["p2"])["raw"].assign(kind="disturbed starts", place_=lambda x: x.fail_sector.fillna(""))
    q = runs["pushes"][runs["pushes"].place.isin(STRAIGHT) & (runs["pushes"].twin_failure == "")].assign(kind=lambda x: x.kind + " pushes", place_=lambda x: x.corner)
    rows = []
    for a, b in pairs:
        for x, key in ((d, ["kind", "controller", "track", "mu_scale", "scenario", "speed"]), (q, ["controller", *CASE, "speed"])):
            x = x[(x.family == "residual") & (x.speed > SPEED[REF])]
            m = x[x.line == a].merge(x[x.line == b], on=key, suffixes=("_a", "_b"), validate="one_to_one")
            m = m[m.safe_a != m.safe_b]
            m = m.assign(at=np.where(m.safe_a, m.place__b, m.place__a), saved=m.safe_b.astype(int), new=m.safe_a.astype(int))
            rows.append(m.groupby(["kind", "track", "at"])[["saved", "new"]].sum().reset_index().assign(a=a, b=b))
    t = pd.concat(rows, ignore_index=True)
    return t.assign(net=t.saved - t.new).sort_values(["a", "kind", "net"], ascending=[True, True, False], kind="stable")


def spread_of(t: pd.DataFrame) -> pd.DataFrame:
    """Is the net gain broad? Places that gain and lose, and the share of the net gain that the best three places make."""
    g = t.groupby(["a", "b", "kind"])
    return g.apply(lambda x: pd.Series(dict(net=x.net.sum(), places=len(x), better=(x.net > 0).sum(), worse=(x.net < 0).sum(), tracks_better=(x.groupby("track").net.sum() > 0).sum(), best_three=x.net.nlargest(3).sum())), include_groups=False).reset_index()


def inputs(runs: dict) -> pd.DataFrame:
    """Policy inputs outside the range seen in training: the largest share of steps of any single input."""
    d = runs["inputs"]
    g = d.groupby(["plan", "controller", "input"])[["steps", "below", "above"]].sum()
    s = (100 * (g.below + g.above) / g.steps).reset_index(name="percent").sort_values("percent", ascending=False).drop_duplicates(["plan", "controller"])
    return s.assign(line=s.plan.map(lambda p: families.split(p)[0]), speed=s.plan.map(lambda p: SPEED[families.split(p)[1]])).sort_values(["controller", "line", "speed"])


def first_broken(v: pd.DataFrame) -> pd.DataFrame:
    """Going up in speed on one line: the first top speed that breaks a rule, and which. Until then: the least that is left of any allowance."""
    out = []
    for (where, line, fam), g in v.groupby(["set", "line", "family"], sort=False):
        g = g.sort_values("speed")
        bad, ok = g[~g.meets], g[g.meets]
        out.append(dict(set=where, line=line, family=fam, fastest_within=float(ok.speed.max()) if len(ok) else np.nan, first_broken_at=float(bad.speed.iloc[0]) if len(bad) else np.nan, first_broken=bad.fails.iloc[0] if len(bad) else "",
                        spare_screened=int(ok["spare_P2-screened"].iloc[-1]) if len(ok) else np.nan, spare_raw=int(ok["spare_P2-raw"].iloc[-1]) if len(ok) else np.nan))
    return pd.DataFrame(out)


def fastest_each(each: pd.DataFrame) -> pd.DataFrame:
    """Per controller, set and line: the highest top speed within its own rules, and the highest one within the common budget."""
    d = each[(each.speed > SPEED[REF])].copy()
    d["common"] = d.common.astype(bool)  # against the counts of every residual seed on today's Phase I
    d["own"] = d[["laps_ok", "screened_ok", "raw_ok", "stints_ok"]].all(axis=1) & (d.gain >= d.set.map(R["min_gain_percent"]))
    g = d.groupby(["set", "line", "controller"], sort=False)
    return pd.DataFrame([dict(zip(("set", "line", "controller"), k), own=x[x.own].speed.max(), gain=x[x.own].gain.max(), common=x[x.common & x.own].speed.max()) for k, x in g])


def sector_times(runs: dict) -> pd.DataFrame:
    """Flying laps: time won against today's Phase I in every sector [ms], mean over friction. Same gates on the map for every line and plan."""
    key = ["controller", "track", "mu_scale", "sector"]
    t = runs["sectors"].groupby(["plan", *key]).sector_time.mean().rename("time").reset_index()
    m = t.merge(t[t.plan == REF].drop(columns="plan"), on=key, suffixes=("", "_ref")).assign(won=lambda x: 1e3 * (x.time_ref - x.time))
    s = m.plan.map({p: families.split(p) for p in ORDER})
    m = m.assign(line=s.str[0], speed=s.str[1].map(SPEED), family=m.controller.map(family), kind=np.where(m.sector.str[0] == "S", "straight", "corner"))
    return m.groupby(["line", "speed", "family", "track", "sector", "kind"]).agg(time=("time", "mean"), time_ref=("time_ref", "mean"), won=("won", "mean")).reset_index()


def sector_kinds(t: pd.DataFrame) -> pd.DataFrame:
    """The same per lap: how much is won on the straights and how much in the corners, mean over tracks, in percent of today's lap."""
    g = t.groupby(["line", "speed", "family", "track", "kind"]).won.sum().unstack().reset_index()
    g = g.merge(t.groupby(["line", "speed", "family", "track"]).time_ref.sum().rename("lap").reset_index())
    for k in ("straight", "corner"):
        g[k] = 100 * g[k] / (1e3 * g.lap)
    return g.groupby(["line", "speed", "family"])[["straight", "corner"]].mean().reset_index().assign(together=lambda x: x.straight + x.corner)


def on_straights(runs: dict) -> pd.DataFrame:
    """Flying laps, straights only: highest speed, where braking begins before the next corner, and speed at the corner's entry; residual and SlipMPC."""
    d = runs["profile"][runs["profile"].sector.str[0] == "S"]
    s = d.plan.map({p: families.split(p) for p in ORDER})
    d = d.assign(line=s.str[0], speed=s.str[1].map(SPEED), family=d.controller.map(family))
    d = d.assign(reaches=d.v_max >= d.speed - 0.05)
    return d.groupby(["family", "line", "speed"]).agg(straights=("sector", "size"), v_max=("v_max", "mean"), reaches_top_percent=("reaches", lambda x: 100 * x.mean()), braking_begins_m=("drop_m", "mean"), v_corner_entry=("v_out", "mean")).reset_index()


# ------------------------------------------------------------------------------------------------ figure
COLOR = {"L0": "#8a8a84", "L1": "#4a3aa7", "L2": "#0f7f78"}
MARK = {"L0": "o", "L1": "D", "L2": "s"}


def fig_frontier(each: pd.DataFrame, shares: pd.DataFrame, path):
    """Lap time won against failures, one line per line family with a point per top speed. Columns: controllers. Rows: what fails."""
    cols = [("slip-mpc", "SlipMPC"), *((c, f"Residual s{c[-1]}") for c in RL), ("worst", "Residual, worst seed")]
    n = {"dev": 400, "val": 600}
    d = each.assign(raw_n=each.set.map(n)).groupby(["line", "speed", "controller"]).agg(gain=("gain", "mean"), raw=("raw", "sum"), screened=("screened", "sum"), n=("raw_n", "sum")).reset_index()
    d = d.assign(raw=100 * d.raw / d.n, screened=100 * d.screened / d.n).merge(shares, on=["line", "speed", "controller"])
    rows = [("raw", "P2-raw"), ("screened", "P2-screened"), ("side", "Side pushes"), ("yaw", "Yaw pushes")]
    worst = d[d.controller.isin(RL)].groupby(["line", "speed"]).agg(gain=("gain", "min"), **{k: (k, "max") for k, _ in rows}).reset_index()
    d = pd.concat([d, worst.assign(controller="worst")], ignore_index=True)
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(13, 9.4), sharex=True, sharey="row", layout="constrained")
    for i, (k, title) in enumerate(rows):
        for j, (c, who) in enumerate(cols):
            ax = axes[i, j]
            today = d[(d.controller == c) & (d.line == "L0") & (d.speed == SPEED[REF])][k].iloc[0]
            ax.axhline(today, color=MUTED, lw=1, ls=":")
            for x in LINES:
                z = d[(d.controller == c) & (d.line == x)].sort_values("speed")
                ax.plot(z.gain, z[k], color=COLOR[x], lw=2, marker=MARK[x], ms=6.5, mec="white", mew=1, label=x)
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8.5)
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(who, loc="left", fontsize=10.5, color=INK)
            if i == j == 0:
                z = d[(d.controller == c) & (d.line == "L0")].sort_values("speed")
                for x, y, v in zip(z.gain, z[k], z.speed):
                    ax.annotate(f"{v:g} m/s" if v == z.speed.iloc[0] else f"{v:g}", (x, y), xytext=(-4, -15) if v == z.speed.iloc[0] else (-4, 7), textcoords="offset points", ha="left" if v == z.speed.iloc[0] else "center", fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel(f"{title}\nfailed, %", fontsize=9.5, color=INK)
            if i == len(rows) - 1:
                ax.set_xlabel("lap time won, %", fontsize=9, color=INK)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend([*h, plt.Line2D([], [], color=MUTED, lw=1, ls=":")], [f"{x} ({y})" for x, y in zip(lab, ("Phase I line", "35 cm where it is fast", "35 cm at every wall"))] + ["today's Phase I"], loc="outside lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def all_tracks(each: pd.DataFrame) -> pd.DataFrame:
    return each.assign(tracks=each.set.map({k: len(v) for k, v in families.spec()["tracks"].items()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(NEW))
    ap.add_argument("--sets", nargs="+", default=["dev", "val"], choices=("dev", "val"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--figures", default=str(FIG))
    o = ap.parse_args()
    out, new = pathlib.Path(o.out), pathlib.Path(o.runs)
    runs = {w: load(w, new) for w in o.sets}
    each = pd.concat([against_today(r, w) for w, r in runs.items()], ignore_index=True)
    v = verdict(each)
    t = dict(controllers=each, verdict=v, first_broken=first_broken(v), fastest_each=fastest_each(each))
    out.mkdir(exist_ok=True)
    if "dev" in runs:
        formal = candidates(v)
        t["candidates"] = formal
    for w, r in runs.items():
        t[f"{w}_lines"], t[f"{w}_steps"] = all_changes(r, line_pairs()), steps(r)
        t[f"{w}_undisturbed"], t[f"{w}_pushes"] = undisturbed(r), push_shares(r)
        t[f"{w}_by_track"], t[f"{w}_by_friction"], t[f"{w}_inputs"] = by_group(r, "track"), by_group(r, "mu_scale"), inputs(r)
        near = rooms(w)
        t[f"{w}_rooms"], t[f"{w}_by_room"] = near, by_room(r, near, push_rooms(r["pushes"]))
        tr = transitions(r, line_pairs())
        t[f"{w}_transitions"], t[f"{w}_avoided"] = tr, avoided(tr)
        t[f"{w}_by_corner"] = (at := by_corner(r))
        t[f"{w}_spread"] = spread_of(at)
        t[f"{w}_sectors"] = (sec := sector_times(r))
        t[f"{w}_sector_kinds"], t[f"{w}_straights"] = sector_kinds(sec), on_straights(r)
    if len(runs) == 2:
        al, r = both_sets(runs), pd.concat([t["dev_rooms"], t["val_rooms"]])
        t["steps_together"], t["hypotheses"] = steps_together(al), (h := hypotheses(runs, r, None))
        t["better"], t["points"] = better(runs, h), operating_points(v, each, formal)
        t["eligible"] = pd.DataFrame([dict(family=k, line=(e := eligible(v, formal, k)) and e[0], speed=e and e[1]) for k in FAMS])
        q = al["pushes"][al["pushes"].place.isin(STRAIGHT) & (al["pushes"].twin_failure == "")]
        s = (100 * (~q.safe).groupby([q.line, q.speed, q.controller, q.kind]).mean()).unstack("kind").reset_index()
        t["frontier"] = s
        fig_frontier(each, s, pathlib.Path(o.figures) / "step2b1_frontier.png")
    for k, d in t.items():
        d.to_csv(out / f"{k}.csv", index=False, float_format="%.5g")
        print(f"\n== {k}\n{d.round(2).to_string(index=False)}" if len(d) <= 60 else f"\n== {k}: {len(d)} rows")
    (out / "sets.json").write_text(json.dumps(o.sets) + "\n")


if __name__ == "__main__":
    main()
