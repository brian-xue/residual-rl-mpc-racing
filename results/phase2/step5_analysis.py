"""Verdict and tables of the final evaluation, Phase II, step 5 (docs/phase2_step5.md). Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step5_analysis.py

FROZEN with the protocol, before the final tracks were opened (benchmarks/phase2_step5/protocol.json). The rules are in configs/phase2_step5.yaml,
the counting is that of ``pilot.score``. ``verdict`` and ``recommendation`` hold for the saved runs whatever they show.
"""

import argparse
import pathlib

import numpy as np
import pandas as pd

from pilot import bench, families, final, score

HERE = pathlib.Path(__file__).parent
RUNS, OUT = HERE / "step5", HERE / "step5_tables"
S = final.spec()
R, RL, MPC = S["rules"], list(S["judged"]), "slip-mpc"
NAME = {arm: families.plan_on(a["line"], a["plan"]) for arm, a in S["arms"].items()}  # arm -> name of its plan in the tables
ARM = {v: k for k, v in NAME.items()}
MUS = bench.spec()["mu_scale"]["main"]
START = ["track", "direction", "mu_scale", "scenario"]
PUSH = ["track", "direction", "corner", "place", "mu_scale", "kind", "level", "side"]
failed = lambda x: int((~x.astype(bool)).sum())  # noqa: E731


def load(runs=RUNS, scenarios=final.DIR) -> tuple[dict, dict]:
    """(all tables with their group and arm, manifest of the scenarios)."""
    m, folder = final.load(scenarios)[0], pathlib.Path(runs)
    group = {(c["track"], c["direction"]): c["group"] for c in m["cases"]}
    parts = [bench.load(folder / x) for x in final.LINES if (folder / x / "laps.csv.gz").exists()]
    out = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True) for k in bench.TABLES if any(k in p for p in parts)}
    if there := [f for x in final.LINES if (f := folder / x / "pushes.csv.gz").exists()]:
        out["pushes"] = pd.concat([pd.read_csv(f, low_memory=False) for f in there], ignore_index=True).fillna(dict(failure="", twin_failure=""))
    if (folder / "cost.csv.gz").exists():
        out["cost"] = pd.read_csv(folder / "cost.csv.gz")
    return {k: d.assign(group=[group[i] for i in zip(d.track, d.direction)], arm=d.plan.map(ARM), **({"safe": d.safe.astype(bool)} if "safe" in d else {})) for k, d in out.items()}, m


def pick(d, arm=None, who=None, **kw):
    """Rows of one arm, of one controller or several, and of any other column."""
    if arm is not None:
        d = d[d.arm == arm]
    if who is not None:
        d = d[d.controller.isin([who] if isinstance(who, str) else who)]
    for k, v in kw.items():
        d = d[d[k] == v]
    return d


# ------------------------------------------------------------------------------------------------ the rules
def against_reference(sub: dict, arm: str, c: str) -> dict:
    """One controller on one arm against itself on today's Phase I, on any part of the runs."""
    assert bench.spec()["p2"]["max_increase_points"] == R["max_increase_points"]
    g, side = score.gates(sub, NAME[arm], c, NAME["reference"]), lambda k: (pick(sub[k], "reference", c), pick(sub[k], arm, c))
    s, seconds = score.safety(*side("laps")), score.pace(*side("stints"))["seconds"]
    n = {k: len(pick(d[d.mu_scale.isin(MUS)], arm, c)) for k, d in sub.items() if k in ("laps", "stints")}
    p2 = score.p2_sets(pick(sub["p2"], arm, c))
    return dict(arm=arm, controller=c, laps=n["laps"], unsafe_ref=g["unsafe_ref"], unsafe=g["unsafe"], newly_lost=len(s["lost"]), newly_rescued=len(s["rescued"]), laps_ok=g["laps_ok"], starts=len(p2["screened"]), screened_ref=g["screened_ref"], screened=g["screened"], screened_ok=g["screened_ok"],
                raw_ref=g["raw_ref"], raw=g["raw"], raw_ok=g["raw_ok"], stints=n["stints"], failed_stints_ref=g["failed_stints_ref"], failed_stints=g["failed_stints"], stints_ok=g["stints_ok"],
                gain=g["gain"], seconds=seconds, gain_ok=bool(g["gain"] >= R["min_gain_percent"]), cells=g["cells"], cells_total=g["cells_total"], missing=g["missing"], sd_rise_ms=g["sd_rise_ms"], sd_flag=bool(g["sd_rise_ms"] > R["max_sd_rise_ms"]))


def rules(runs: dict, m: dict, arm="candidate", who=RL) -> pd.DataFrame:
    """Every rule for every seed in every group."""
    out = []
    for g in m["groups"]:
        sub = {k: runs[k][runs[k].group == g] for k in ("laps", "p2", "stints")}
        if len(sub["laps"]):
            out += [dict(group=g, **against_reference(sub, arm, c)) for c in who if len(pick(sub["laps"], arm, c))]
    return pd.DataFrame(out)


def complete(m: dict, group: str) -> bool:
    """Were scenarios possible for every track and direction that the protocol names?"""
    g = m["groups"][group]
    return {(t, d) for t in g["tracks"] for d in g["directions"]} == {(c["track"], c["direction"]) for c in m["cases"] if c["group"] == group}


def status(x: pd.DataFrame, is_complete=True) -> str:
    """One group. Every seed has to meet every rule."""
    if not is_complete:
        return "incomplete"
    if not (x.laps_ok & x.screened_ok & x.stints_ok & x.gain_ok).all():
        return "not passed"
    return "passed" if x.raw_ok.all() else "only P2-raw missed"


def recommendation(by_group: dict) -> str:
    """What the protocol says for these results. The weaker group decides."""
    s = set(by_group.values())
    if s == {"passed"}:
        return "new default"
    return "faster option, Phase I stays the default" if s <= {"passed", "only P2-raw missed"} else "experimental, Phase I stays the default"


def verdict(runs: dict, m: dict) -> tuple[pd.DataFrame, dict, str]:
    each = rules(runs, m)
    by = {g: status(each[each.group == g], complete(m, g)) for g in m["groups"] if g != "known"}
    return each, by, recommendation(by)


# ------------------------------------------------------------------------------------------------ the same start or push twice
def interval(d: pd.DataFrame, unit: list, strata: list) -> tuple[float, float]:
    """95% bootstrap interval of the mean of ``net`` in points. Whole units (starts, corners) are drawn again within the strata, so that all runs of
    one start or corner stay together. It describes these tracks and seeds, nothing more."""
    g, rng, num, den = d.groupby([*strata, *unit]).net.agg(["sum", "size"]).reset_index(), np.random.default_rng(0), 0.0, 0.0
    for _, x in g.groupby(strata):
        w = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), R["bootstrap"])
        num, den = num + w @ x["sum"].to_numpy(float), den + w @ x["size"].to_numpy(float)
    return tuple(np.percentile(100 * num / den, [2.5, 97.5]))


def compare(a: pd.DataFrame, b: pd.DataFrame, key: list, unit: list, strata: list) -> dict:
    """Runs b against runs a. ``points`` > 0: b fails more often."""
    m = a.merge(b, on=key, suffixes=("_a", "_b"), validate="many_to_one")
    if len(m) != len(a):
        raise ValueError("the two sets of runs differ")
    m = m.assign(net=m.safe_a.astype(int) - m.safe_b.astype(int))
    lo, hi = interval(m, unit, strata)
    return dict(runs=len(m), failed_a=failed(m.safe_a), failed_b=failed(m.safe_b), new=int((m.net > 0).sum()), saved=int((m.net < 0).sum()), points=100 * m.net.mean(), lo=lo, hi=hi)


def both_usable(a, b, key):
    """Pushes for which the undisturbed run is safe on both sides."""
    ok = a[a.twin_failure == ""][key].merge(b[b.twin_failure == ""][key], on=key)
    return a.merge(ok, on=key), b.merge(ok, on=key)


def changes(runs: dict, m: dict) -> pd.DataFrame:
    """Failed disturbed starts and pushes: what the selected configuration changes, and what its parts contribute."""
    rows = []
    pairs = [("candidate against reference", ("reference", RL), ("candidate", RL)), *((f"candidate against reference, {c}", ("reference", c), ("candidate", c)) for c in RL),
             ("candidate against the same speed on L0", ("without_line", RL), ("candidate", RL)), ("candidate against 10 m/s", ("slower", RL), ("candidate", RL)), ("10 m/s against reference", ("reference", RL), ("slower", RL)),
             ("SlipMPC against the residual, candidate", ("candidate", RL), ("candidate", MPC)), ("SlipMPC against the residual, reference", ("reference", RL), ("reference", MPC))]
    for g in m["groups"]:
        for what, (aa, ca), (ab, cb) in pairs:
            same = cb != MPC  # the same controller on both sides, or SlipMPC against each seed
            for kind in ("raw", "screened"):
                d = score.p2_sets(runs["p2"][runs["p2"].group == g])[kind]
                a, b = pick(d, aa, ca), pick(d, ab, cb)
                if len(a) and len(b):
                    key = [*START, "controller"] if same else START
                    rows.append(dict(group=g, what=what, kind=f"P2-{kind}", **compare(a[[*key, "safe"]], b[[*key, "safe"]], key, ["scenario"], ["track", "direction", "mu_scale"])))
            for kind in ("side", "yaw") if "pushes" in runs else ():
                d = runs["pushes"][(runs["pushes"].group == g) & (runs["pushes"].kind == kind)]
                a, b = pick(d, aa, ca), pick(d, ab, cb)
                if len(a) and len(b) and same:
                    key = [*PUSH, "controller"]
                    a, b = both_usable(a, b, key)
                    rows.append(dict(group=g, what=what, kind=f"{kind} pushes", **compare(a[[*key, "safe"]], b[[*key, "safe"]], key, ["corner"], ["track", "direction"])))
    return pd.DataFrame(rows)


def questions(c: pd.DataFrame, m: dict) -> pd.DataFrame:
    """The three questions of the protocol that do not enter the verdict."""
    rows = []
    for g in m["groups"]:
        at = lambda what, kind: next(iter(c[(c.group == g) & (c.what == what) & (c.kind == kind)].itertuples()), None)  # noqa: B023, E731
        if x := at("candidate against the same speed on L0", "P2-raw"):
            rows.append(dict(group=g, question="the line helps", shown=x.hi < 0, points=x.points, lo=x.lo, hi=x.hi))
        if x := at("SlipMPC against the residual, candidate", "P2-raw"):
            rows.append(dict(group=g, question="the residual helps", shown=x.lo > 0, points=x.points, lo=x.lo, hi=x.hi))
        y = [at(f"candidate against reference, {s}", "yaw pushes") for s in RL]
        if all(y):
            w = max(y, key=lambda z: z.points)
            rows.append(dict(group=g, question="keeps yaw robustness", shown=w.points <= R["yaw_points"], points=w.points, lo=w.lo, hi=w.hi))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ for information
def parts(runs: dict, by: list) -> pd.DataFrame:
    """The numbers behind the rules for every arm and controller, per track, direction or friction level."""
    out = []
    for k, _ in runs["laps"][runs["laps"].mu_scale.isin(MUS)].groupby(by):
        sub = {x: runs[x][np.logical_and.reduce([runs[x][c] == v for c, v in zip(by, k)])] for x in ("laps", "p2", "stints")}
        out += [dict(zip(by, k)) | against_reference(sub, a, c) for a in NAME for c in (*RL, MPC) if len(pick(sub["laps"], a, c))]
    return pd.DataFrame(out)


def consistency(runs: dict, by=()) -> pd.DataFrame:
    """Spread of the five flying laps of a run, its worst lap, and the spread of normal laps over the three starts."""
    key, rows = ["group", *by, "arm", "controller"], []
    for k, d in runs["stints"].groupby(key):
        w = dict(zip(key, k))
        rows.append(w | score.consistency(d, pick(runs["laps"], w["arm"], w["controller"], **{x: w[x] for x in ("group", *by)})))
    return pd.DataFrame(rows)


def recovery(runs: dict) -> pd.DataFrame:
    """A lap after a disturbed start against the same lap without it: the first 20 raw draws of every track and direction."""
    return pd.DataFrame([dict(group=g, arm=a, controller=c, **score.recovery(d[d.raw])) for (g, a, c), d in runs["recovery"].groupby(["group", "arm", "controller"])])


def push_shares(runs: dict) -> pd.DataFrame:
    d = runs["pushes"][runs["pushes"].twin_failure == ""]
    d = pd.concat([d, d.assign(controller="residual")])
    t = d.groupby(["group", "kind", "arm", "controller"]).safe.agg(runs="size", failed=failed).reset_index()
    return t.assign(percent=100 * t.failed / t.runs)


def sectors(runs: dict) -> pd.DataFrame:
    """Flying laps: where the time is won against today's Phase I, in percent of its lap. Same gates on the map."""
    key = ["group", "track", "direction", "controller", "mu_scale", "sector"]
    t = runs["sectors"][runs["sectors"].mu_scale.isin(MUS)].groupby(["arm", *key]).sector_time.mean().rename("time").reset_index()
    x = t.merge(t[t.arm == "reference"].drop(columns="arm"), on=key, suffixes=("", "_ref")).assign(won=lambda x: x.time_ref - x.time, kind=lambda x: np.where(x.sector.str[0] == "S", "straights", "corners"))
    lap = x.groupby(["arm", *key[:-1]]).time_ref.sum().rename("lap")
    w = x.groupby(["arm", *key[:-1], "kind"]).won.sum().unstack().join(lap).reset_index()
    for k in ("straights", "corners"):
        w[k] = 100 * w[k] / w.lap
    return w.groupby(["group", "arm", "controller"])[["straights", "corners"]].mean().reset_index()


def inputs(runs: dict) -> pd.DataFrame:
    """Policy inputs outside the range seen in training: the largest share of the steps of any one input."""
    g = runs["inputs"].groupby(["group", "arm", "controller", "input"])[["steps", "below", "above"]].sum()
    s = (100 * (g.below + g.above) / g.steps).rename("percent").reset_index()
    return s.sort_values("percent", ascending=False).drop_duplicates(["group", "arm", "controller"]).sort_values(["group", "arm", "controller"])


def stress(runs: dict) -> pd.DataFrame:
    d = runs["laps"][~runs["laps"].mu_scale.isin(MUS)]
    return d.groupby(["group", "arm", "controller"]).safe.agg(laps="size", unsafe=failed).reset_index()


def unsafe_runs(runs: dict) -> pd.DataFrame:
    """Every unsafe run from a normal start, one by one."""
    d = pd.concat([runs[k][~runs[k].safe] for k in ("laps", "stints")], ignore_index=True)
    return d[["group", "kind", "arm", "controller", "track", "direction", "mu_scale", "scenario", "failure", "fail_sector", "fail_progress"]]


def places(runs: dict) -> pd.DataFrame:
    """Failed raw starts by where they fail."""
    d = score.p2_sets(runs["p2"])["raw"]
    return d[~d.safe].groupby(["group", "track", "direction", "fail_sector", "arm", "controller"]).size().rename("failed").reset_index()


def cost(runs: dict) -> pd.DataFrame:
    """Computing time per control step [ms] over laps of this group: the middle lap, and the worst one."""
    g = runs["cost"].groupby(["group", "arm", "controller"])
    return g.agg(laps=("steps", "size"), steps=("steps", "sum"), median=("step_ms_median", "median"), p99=("step_ms_p99", "median"), p99_worst=("step_ms_p99", "max"), slowest=("step_ms_max", "max"), solver=("solve_ms_median", "median")).reset_index()


def geometry(m: dict) -> pd.DataFrame:
    return pd.DataFrame([dict(track=x["track"], line=k, generated=x["generated"], shift_max_m=x["shift_max_m"], points_without_room=len(x["no_room_at_s"]), **g) for x in m["lines"] for k, g in x["geometry"].items()])


def everything(runs: dict, m: dict) -> dict:
    each, by, say = verdict(runs, m)
    c = changes(runs, m)
    return dict(rules=each, verdict=pd.DataFrame([dict(group=k, status=v, recommendation=say) for k, v in by.items()]), changes=c, questions=questions(c, m), arms=pd.concat([rules(runs, m, a, [*RL, MPC]) for a in NAME], ignore_index=True),
                by_track=parts(runs, ["group", "track", "direction"]), by_friction=parts(runs, ["group", "mu_scale"]), consistency=consistency(runs), consistency_by_track=consistency(runs, ("track", "direction")), sectors=sectors(runs), inputs=inputs(runs), stress=stress(runs), unsafe=unsafe_runs(runs), places=places(runs),
                geometry=geometry(m), **({"recovery": recovery(runs)} if "recovery" in runs else {}), **({"pushes": push_shares(runs)} if "pushes" in runs else {}), **({"cost": cost(runs)} if "cost" in runs else {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--scenarios", default=str(final.DIR))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    runs, m = load(a.runs, pathlib.Path(a.scenarios))
    t, out = everything(runs, m), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, d in t.items():
        d.to_csv(out / f"{k}.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.max_rows", 200)
    print(t["rules"].drop(columns=["arm"]).round(2).to_string(index=False))
    print()
    print(t["verdict"].to_string(index=False))
    print()
    print(t["questions"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
