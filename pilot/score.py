"""Scores of the Phase II benchmark, from the tables of ``pilot.bench`` (rules: docs/phase2_plan.md, "What counts as improvement?").

Every comparison is paired: the same controller, track, friction and scenario on two plans, or two controllers on one plan.
Gains are positive for faster laps. They are averaged within each track and friction level first, then over those cells.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from .bench import spec

CELL = ["track", "direction", "mu_scale"]
KEY = [*CELL, "scenario"]


def _main(d):
    return d[d.mu_scale.isin(spec()["mu_scale"]["main"])]


def pick(d: pd.DataFrame, plan: str, controller: str) -> pd.DataFrame:
    return d[(d.plan == plan) & (d.controller == controller)]


def paired(ref: pd.DataFrame, cand: pd.DataFrame) -> pd.DataFrame:
    m = ref.merge(cand, on=KEY, suffixes=("_ref", ""), validate="one_to_one")
    if len(m) != len(ref) or len(m) != len(cand):
        raise ValueError(f"the two sets of runs differ: {len(ref)} and {len(cand)} runs, {len(m)} in common")
    return m


def safety(ref, cand) -> dict:
    """Unsafe runs per main friction level; ``ok`` if none has more than the reference. Changes are listed one by one."""
    m = _main(paired(ref, cand))
    by = m.groupby("mu_scale").agg(runs=("safe", "size"), unsafe_ref=("safe_ref", lambda x: int((~x).sum())), unsafe=("safe", lambda x: int((~x).sum())))
    where = lambda d, w: [f"{r.track} {r.mu_scale:g} #{r.scenario}: {getattr(r, 'failure' + w)}" for r in d.itertuples()]  # noqa: E731
    return dict(by_mu=by, unsafe_ref=int(by.unsafe_ref.sum()), unsafe=int(by.unsafe.sum()), runs=len(m), ok=bool((by.unsafe <= by.unsafe_ref).all()),
                lost=where(m[m.safe_ref & ~m.safe], ""), rescued=where(m[~m.safe_ref & m.safe], "_ref"))


def disturbances(ref, cand) -> dict:
    m = _main(paired(ref, cand))
    by = m.groupby("mu_scale").agg(runs=("safe", "size"), failed_ref=("safe_ref", lambda x: int((~x).sum())), failed=("safe", lambda x: int((~x).sum())))
    rise = 100.0 * (int(by.failed.sum()) - int(by.failed_ref.sum())) / len(m)
    return dict(by_mu=by, failed_ref=int(by.failed_ref.sum()), failed=int(by.failed.sum()), runs=len(m), rise_points=rise, ok=rise <= spec()["p2"]["max_increase_points"] + 1e-9)


def _timed(d):
    c = [f"lap{i + 1}" for i in range(spec()["stints"]["timed_laps"])]
    return d.assign(pace=d[c].mean(axis=1, skipna=False) if set(c) <= set(d) else d.lap_time_exact)


def pace(ref, cand) -> dict:
    """Mean gain over runs that are safe on both sides. Single laps use the lap time, stints the mean of the five timed laps."""
    m = _main(paired(_timed(ref), _timed(cand)))
    both = m[m.safe_ref & m.safe].assign(seconds=lambda d: d.pace_ref - d.pace, percent=lambda d: 100 * (d.pace_ref - d.pace) / d.pace_ref)
    cells = both.groupby(CELL)[["seconds", "percent"]].mean()
    n = m.groupby(CELL).ngroups
    missing = sorted(set(m.groupby(CELL).groups) - set(cells.index))
    return dict(seconds=float(cells.seconds.mean()), percent=float(cells.percent.mean()), cells=len(cells), cells_total=n, pairs=len(both), pairs_total=len(m),
                missing=[f"{t} {d} {mu:g}" for t, d, mu in missing], progress=bool(cells.percent.mean() >= spec()["min_gain_percent"]) if len(cells) else False)


def consistency(stints: pd.DataFrame, laps: pd.DataFrame | None = None) -> dict:
    """Within-run spread of the timed laps (sample standard deviation), worst lap, and the spread of single laps over the starts."""
    c = [f"lap{i + 1}" for i in range(spec()["stints"]["timed_laps"])]
    d = _main(stints)
    ok = d[d.safe]
    sd = ok[c].std(axis=1, ddof=1)
    out = dict(stints=len(d), failed=int((~d.safe).sum()), sd_ms=1e3 * float(sd.mean()) if len(ok) else np.nan, sd_max_ms=1e3 * float(sd.max()) if len(ok) else np.nan,
               cv_percent=100 * float((sd / ok[c].mean(axis=1)).mean()) if len(ok) else np.nan,
               worst_over_mean_ms=1e3 * float((ok[c].max(axis=1) - ok[c].mean(axis=1)).max()) if len(ok) else np.nan)
    if laps is not None:
        g = _main(laps)
        g = g[g.safe].groupby(CELL).lap_time_exact
        full = g.size() == spec()["laps"]["starts"]
        out["start_spread_ms"] = 1e3 * float((g.max() - g.min())[full].mean()) if full.any() else np.nan
    return out


def recovery(d: pd.DataFrame) -> dict:
    d = _main(d)
    t = d[d.twin_safe.astype(bool)]
    rec = t[t.safe & (t.recovered == True)]  # noqa: E712  (object column: True, False or missing)
    done = t[t.safe]
    return dict(runs=len(d), no_reference=len(d) - len(t), failed=int((~t.safe).sum()), not_recovered=int(len(done) - len(rec)),
                recovery_s_median=float(rec.recovery_s.astype(float).median()) if len(rec) else np.nan, recovery_s_max=float(rec.recovery_s.astype(float).max()) if len(rec) else np.nan,
                time_lost_ms_mean=1e3 * float(done.time_lost.astype(float).mean()) if len(done) else np.nan, time_lost_ms_max=1e3 * float(done.time_lost.astype(float).max()) if len(done) else np.nan)


def failures(d: pd.DataFrame) -> pd.DataFrame:
    """Where runs end, most frequent place first."""
    f = d[~d.safe]
    return f.groupby(["track", "fail_sector", "failure"], dropna=False).agg(runs=("safe", "size"), mu=("mu_scale", lambda x: "/".join(f"{v:g}" for v in sorted(set(x)))),
                                                                          controllers=("controller", lambda x: ", ".join(sorted(set(x))))).sort_values("runs", ascending=False).reset_index()


def fail_for_all(d: pd.DataFrame) -> pd.Series:
    """Per plan: disturbed starts that no controller survives. They say more about the start than about a controller."""
    d = _main(d)
    bad = ~d.groupby(["plan", *KEY], sort=False).safe.any()
    return bad.groupby("plan", sort=False).sum()


def table(runs: dict, ref_plan: str) -> pd.DataFrame:
    """One line per plan and controller, each against the same controller on ``ref_plan``."""
    first = next(d for k, d in runs.items() if k != "sectors")
    rows = []
    for p in first.plan.unique():
        for c in first.controller.unique():
            r = dict(plan=p, controller=c)
            if "laps" in runs:
                a, b = pick(runs["laps"], ref_plan, c), pick(runs["laps"], p, c)
                s, g = safety(a, b), pace(a, b)
                r.update({"unsafe laps": f"{s['unsafe']} of {s['runs']}", "safety": "ok" if s["ok"] else "WORSE", "lap gain %": g["percent"]})
            if "p2" in runs:
                q = disturbances(pick(runs["p2"], ref_plan, c), pick(runs["p2"], p, c))
                r.update({"P2 failed": f"{q['failed']} of {q['runs']}", "P2 rise": q["rise_points"], "P2": "ok" if q["ok"] else "WORSE"})
            if "stints" in runs:
                a, b = pick(runs["stints"], ref_plan, c), pick(runs["stints"], p, c)
                g, k = pace(a, b), consistency(b, pick(runs["laps"], p, c) if "laps" in runs else None)
                r.update({"failed stints": f"{k['failed']} of {k['stints']}", "flying gain %": g["percent"], "cells": f"{g['cells']}/{g['cells_total']}", "lap sd ms": k["sd_ms"],
                          "worst sd ms": k["sd_max_ms"], **({"start spread ms": k["start_spread_ms"]} if "start_spread_ms" in k else {})})
            if "recovery" in runs:
                k = recovery(pick(runs["recovery"], p, c))
                r.update({"recovery failed": f"{k['failed']} of {k['runs'] - k['no_reference']}", "no reference": k["no_reference"], "not recovered": k["not_recovered"], "recovery s": k["recovery_s_median"], "lost ms": k["time_lost_ms_mean"]})
            rows.append(r)
    return pd.DataFrame(rows)


def report(folder, ref_plan) -> str:
    runs = {k: pd.read_csv(f) for k in ("laps", "p2", "recovery", "stints", "sectors") if (f := pathlib.Path(folder) / f"{k}.csv").exists()}
    if not runs:
        raise ValueError(f"no results in {folder}")
    for d in runs.values():
        if ref_plan not in set(d.plan):
            raise ValueError(f"the reference plan {ref_plan} is not in these results")
        if "failure" in d:
            d["failure"] = d.failure.fillna("")
    out = [f"each line against the same controller on {ref_plan}; main friction levels only", table(runs, ref_plan).round(2).to_string(index=False)]
    for k, d in runs.items():
        if k != "sectors" and (~d.safe).any():
            out += ["", f"failed {k}, by place", failures(d).to_string(index=False)]
    if "p2" in runs:
        out += ["", f"P2 starts that fail for every controller ({runs['p2'].controller.nunique()} driven), per plan", fail_for_all(runs["p2"]).to_string()]
    if "laps" in runs and (st := runs["laps"][~runs["laps"].mu_scale.isin(spec()["mu_scale"]["main"])]).size:
        out += ["", "stress level, reported only", st.groupby(["plan", "controller"], sort=False).safe.agg(["sum", "size"]).to_string()]
    return "\n".join(out)
