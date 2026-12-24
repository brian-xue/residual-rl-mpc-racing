"""Scores of the Phase II benchmark, from the tables of ``pilot.bench`` (rules: docs/phase2_plan.md, "What counts as improvement?").

Every comparison is paired: the same controller, track, friction and scenario on two plans, or two controllers on one plan.
Gains are positive for faster laps. They are averaged within each track and friction level first, then over those cells.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from .bench import load, plans, spec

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


def p2_sets(d: pd.DataFrame) -> dict:
    """The two sets of disturbed starts. They share the draws that pass the fixed-action screen."""
    return {"raw": d[d.raw], "screened": d[d.screened]} if "raw" in d else {"raw": d}


def _where(d, suffix=""):
    return [f"{r.track} {r.mu_scale:g} #{r.scenario}: {getattr(r, 'failure' + suffix)}" for r in d.itertuples()]


def safety(ref, cand) -> dict:
    """Unsafe runs per main friction level; ``ok`` if none has more than the reference. Changes are listed one by one."""
    m = _main(paired(ref, cand))
    by = m.groupby("mu_scale").agg(runs=("safe", "size"), unsafe_ref=("safe_ref", lambda x: int((~x).sum())), unsafe=("safe", lambda x: int((~x).sum())))
    return dict(by_mu=by, unsafe_ref=int(by.unsafe_ref.sum()), unsafe=int(by.unsafe.sum()), runs=len(m), ok=bool((by.unsafe <= by.unsafe_ref).all()),
                lost=_where(m[m.safe_ref & ~m.safe]), rescued=_where(m[~m.safe_ref & m.safe], "_ref"))


def disturbances(ref, cand) -> dict:
    """Failed disturbed starts of ONE set, paired. An empirical criterion on a finite sample, not a proof of equal safety."""
    m = _main(paired(ref, cand))
    by = m.groupby("mu_scale").agg(runs=("safe", "size"), failed_ref=("safe_ref", lambda x: int((~x).sum())), failed=("safe", lambda x: int((~x).sum())))
    rise = 100.0 * (int(by.failed.sum()) - int(by.failed_ref.sum())) / len(m)
    return dict(by_mu=by, failed_ref=int(by.failed_ref.sum()), failed=int(by.failed.sum()), runs=len(m), rise_points=rise, ok=rise <= spec()["p2"]["max_increase_points"] + 1e-9,
                lost=_where(m[m.safe_ref & ~m.safe]), rescued=_where(m[~m.safe_ref & m.safe], "_ref"))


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


def screened_out(d: pd.DataFrame) -> pd.DataFrame:
    """What the controllers did with the raw draws that failed the fixed-action screen."""
    x = _main(d[d.raw & ~d.screened])
    out = x.groupby(["plan", "controller"], sort=False).agg(draws=("safe", "size"), survived=("safe", "sum")).reset_index()
    return out.assign(failed=out.draws - out.survived)


def failures(d: pd.DataFrame) -> pd.DataFrame:
    """Where runs end, most frequent place first."""
    f = d[~d.safe]
    return f.groupby(["track", "fail_sector", "failure"], dropna=False).agg(runs=("safe", "size"), mu=("mu_scale", lambda x: "/".join(f"{v:g}" for v in sorted(set(x)))),
                                                                          controllers=("controller", lambda x: ", ".join(sorted(set(x))))).sort_values("runs", ascending=False).reset_index()


def fail_for_all(d: pd.DataFrame) -> pd.Series:
    """Per plan: disturbed starts that no driven controller survives."""
    d = _main(d)
    bad = ~d.groupby(["plan", *KEY], sort=False).safe.any()
    return bad.groupby("plan", sort=False).sum()


# ------------------------------------------------------------------------------------------------ selection (docs/phase2_plan.md, step 1B)
def gates(runs: dict, plan: str, controller: str, ref_plan: str, ref_controller: str | None = None) -> dict:
    """One controller and plan against one Phase I reference: single-lap safety per friction level, both P2 sets, stints, and pace."""
    rc = ref_controller or controller
    side = lambda k: (pick(runs[k], ref_plan, rc), pick(runs[k], plan, controller))  # noqa: E731
    s, (a, b) = safety(*side("laps")), side("stints") if "stints" in runs else (None, [])
    lap = pace(*side("laps"))["percent"]
    raw, screened = (disturbances(*(p2_sets(d)[k] for d in side("p2"))) for k in ("raw", "screened"))
    out = dict(plan=plan, controller=controller, reference=rc, unsafe=s["unsafe"], unsafe_ref=s["unsafe_ref"], laps_ok=s["ok"], screened=screened["failed"], screened_ref=screened["failed_ref"],
                screened_ok=screened["ok"], raw=raw["failed"], raw_ref=raw["failed_ref"], raw_ok=raw["ok"], screened_rate=screened["failed"] / screened["runs"], lap_gain=lap)
    if not len(b):  # stints are driven only for plans that pass the laps and P2-screened for one family at least
        return dict(out, failed_stints="-", failed_stints_ref="-", stints_ok=False, gain=np.nan, cells=0, cells_total=0, missing="not driven", sd_rise_ms=np.nan)
    g, c0, c1 = pace(a, b), consistency(a), consistency(b)
    return dict(out, failed_stints=c1["failed"], failed_stints_ref=c0["failed"], stints_ok=c1["failed"] <= c0["failed"], gain=g["percent"], cells=g["cells"], cells_total=g["cells_total"],
                missing=", ".join(g["missing"]), sd_rise_ms=c1["sd_ms"] - c0["sd_ms"])


FAMILIES = ("SlipMPC", "residual")


def judge(runs: dict, ref_plan: str, min_gain: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per plan and family, all single comparisons). Families: SlipMPC against its own Phase I reference, and the
    residual, where one plan must pass for every policy seed.

    qualified:  laps, P2-screened, P2-raw and stints all pass, and every seed gains at least ``min_gain`` percent
    trade-off:  the same without P2-raw. Faster, but does not keep Phase I robustness as a whole system
    otherwise:  the first rule that fails
    ``common``: does SlipMPC also meet the limits set by EACH residual seed's Phase I reference? (one safety budget for both families)"""
    ctl = [c for c in spec()["controllers"] if c in set(runs["laps"].controller)]
    members = dict(zip(FAMILIES, ([c for c in ctl if c == "slip-mpc"], [c for c in ctl if c != "slip-mpc"])))
    single, rows = [], []
    for p in runs["laps"].plan.unique():
        for fam, cs in members.items():
            if not cs:
                continue
            g = pd.DataFrame([gates(runs, p, c, ref_plan) for c in cs])
            single.append(g.assign(budget="own"))
            worst = float(g.gain.min()) if g.gain.notna().all() else np.nan
            checks = [("fails laps", g.laps_ok.all()), ("fails P2-screened", g.screened_ok.all()), ("fails stints", g.stints_ok.all()), ("gain too small", worst >= min_gain)]
            status = "reference" if p == ref_plan else next((n for n, ok in checks if not ok), "qualified" if g.raw_ok.all() else "trade-off")
            row = dict(plan=p, family=fam, status=status, worst_gain=worst, mean_gain=float(g.gain.mean()), lap_gain=float(g.lap_gain.min()), unsafe="/".join(map(str, g.unsafe)), screened="/".join(map(str, g.screened)),
                       raw="/".join(map(str, g.raw)), failed_stints="/".join(map(str, g.failed_stints)), cells="/".join(f"{x.cells}of{x.cells_total}" for x in g.itertuples()),
                       sd_flag=bool((g.sd_rise_ms > spec()["selection"]["max_sd_rise_ms"]).any()), screened_rate=float(g.screened_rate.mean()), v_cap=plans()[p]["v_cap"])
            if fam == "SlipMPC" and members["residual"]:
                k = pd.DataFrame([gates(runs, p, cs[0], ref_plan, r) for r in members["residual"]])
                single.append(k.assign(budget="common"))
                row["common"] = bool((k.laps_ok & k.screened_ok & k.raw_ok & k.stints_ok).all())
                row["common_without_raw"] = bool((k.laps_ok & k.screened_ok & k.stints_ok).all())
            rows.append(row)
    return pd.DataFrame(rows), pd.concat(single, ignore_index=True)


def next_stints(runs: dict, ref_plan: str) -> list[str]:
    """Plans whose stints are driven after the laps and P2: the reference and every plan that passes both for at least one family."""
    j, _ = judge({k: runs[k] for k in ("laps", "p2")}, ref_plan, -np.inf)
    return [ref_plan, *j[~j.status.isin(["reference", "fails laps", "fails P2-screened"])].plan.unique()]


def shortlist(judged: pd.DataFrame, family: str) -> list[str]:
    """Plans that go to validation: qualified ones by worst-seed gain, then trade-off candidates while places are left. The fastest
    passing plan at ``always_v_cap`` replaces the last one if it is missing. SlipMPC's fastest plan within the common budget too."""
    c, d = spec()["selection"], judged[judged.family == family].sort_values("worst_gain", ascending=False, kind="stable")
    d = pd.concat([d[d.status == "qualified"], d[d.status == "trade-off"]])
    out = list(d.plan[: c["shortlist"]])
    must = [x for x in (d[d.v_cap == c["always_v_cap"]], d[d.common == True] if "common" in d else d[:0]) if len(x)]  # noqa: E712
    keep = {x.plan.iloc[0] for x in must}
    for p in keep - set(out):
        if len(out) >= c["shortlist"]:
            out.remove(next(q for q in reversed(out) if q not in keep))
        out.append(p)
    return out


def winner(judged: pd.DataFrame, family: str, statuses=("qualified",), eligible=None) -> str | None:
    """Largest worst-seed gain; ties by fewer P2-screened failures, then lower top speed. ``eligible``: only these plans (the frozen shortlist)."""
    d = judged[(judged.family == family) & judged.status.isin(statuses)]
    d = d if eligible is None else d[d.plan.isin(eligible)]
    return None if d.empty else d.assign(g=-d.worst_gain).sort_values(["g", "screened_rate", "v_cap"]).plan.iloc[0]


def fastest(judged: pd.DataFrame, family: str) -> tuple[str | None, str | None]:
    """The fastest plan under two different questions, the reference plan included:

    own:     it keeps this family's own Phase I failure counts, within the limits
    common:  it keeps those of EVERY residual seed on the Phase I plan. The same for the residual; stricter for SlipMPC, which may miss it
             even on the Phase I plan (None)"""
    own = winner(judged, family, ("reference", "qualified"))
    if family == "residual" or "common" not in judged:
        return own, own
    return own, winner(judged[judged.common == True], family, tuple(judged.status.unique()))  # noqa: E712


def read_shortlist(path) -> dict[str, list[str]]:
    """{family: plans} from the frozen output of ``select --stage dev``: the line "shortlist for validation" below each family."""
    out, fam = {}, None
    for line in pathlib.Path(path).read_text().splitlines():
        head, _, rest = line.partition(":")
        if head in FAMILIES:
            fam = head
        elif head == "shortlist for validation" and fam:
            out[fam] = [] if rest.strip() == "none" else [x.strip() for x in rest.split(",")]
    if set(out) != set(FAMILIES) or (unknown := {p for ps in out.values() for p in ps} - set(plans())):
        raise ValueError(f"{path} holds no complete shortlist" + (f": unknown plan {sorted(unknown)}" if set(out) == set(FAMILIES) else ""))
    return out


def roles(driven, ref_plan: str, listed: dict, descriptive=()) -> dict[str, str]:
    """{plan: role} on validation. Only plans of the frozen shortlist can be selected. Any other plan has to be named as descriptive, so
    that a comparison made for information can never turn into a selection."""
    names = {p for ps in listed.values() for p in ps}
    if both := sorted(names & set(descriptive)):
        raise ValueError(f"on the frozen shortlist, so not only descriptive: {', '.join(both)}")
    if extra := [p for p in driven if p not in names | {ref_plan, *descriptive}]:
        raise ValueError(f"driven on validation but neither on the frozen shortlist nor named as descriptive: {', '.join(extra)}")
    return {p: "reference" if p == ref_plan else "shortlisted" if p in names else "descriptive" for p in driven}


def select_text(runs: dict, ref_plan: str, stage: str, listed: dict | None = None, descriptive=()) -> str:
    """``listed`` (validation): the frozen shortlist per family, see ``read_shortlist``. ``descriptive``: plans driven for information."""
    c = spec()["selection"]
    if stage == "val":
        if listed is None:
            raise ValueError("selection on validation needs the shortlist frozen after development")
        role = roles(runs["laps"].plan.unique(), ref_plan, listed, descriptive)
    if "stints" not in runs:
        return "stints to drive next: " + " ".join(next_stints(runs, ref_plan))
    j, _ = judge(runs, ref_plan, spec()["min_gain_percent"] if stage == "dev" else c["min_validation_gain_percent"])
    out = []
    for fam in j.family.unique():
        d = j[j.family == fam].dropna(axis=1, how="all").drop(columns=["family", "screened_rate", "v_cap"])
        if stage == "val":
            d.insert(1, "role", [role[p] if role[p] != "shortlisted" or p in listed[fam] else "shortlisted for the other family" for p in d.plan])
        out += [f"{fam}: failure counts per seed; gain = flying laps, worst seed, against the same controller on {ref_plan}", d.round(2).to_string(index=False)]
        if stage == "dev":
            out += [f"shortlist for validation: {', '.join(shortlist(j, fam)) or 'none'}"]
        else:
            pick_ = lambda *s: winner(j, fam, s, listed[fam])  # noqa: E731
            why = "none of the shortlist qualifies" if listed[fam] else "the shortlist is empty"
            out += [f"selected: {pick_('qualified') or f'none ({why}), keep {ref_plan}'}; fastest trade-off candidate: {pick_('trade-off') or 'none'}"]
            if missing := [p for p in listed[fam] if p not in role]:
                out += [f"incomplete: on the shortlist but not driven: {', '.join(missing)}"]
        if stage == "dev":  # on validation the first question is the selection itself
            own, common = fastest(j, fam)
            out += [f"fastest plan within its own Phase I limits: {own}", f"fastest plan within the limits of every residual seed on {ref_plan}: {common or f'none, not even {ref_plan}'}"]
        out += [""]
    return "\n".join(out)


def table(runs: dict, ref_plan: str) -> pd.DataFrame:
    """One line per plan and controller, each against the same controller on ``ref_plan``."""
    first = next(d for k, d in runs.items() if "safe" in d)
    rows = []
    for p in first.plan.unique():
        for c in first.controller.unique():
            r = dict(plan=p, controller=c)
            if "laps" in runs:
                a, b = pick(runs["laps"], ref_plan, c), pick(runs["laps"], p, c)
                s, g = safety(a, b), pace(a, b)
                r.update({"unsafe laps": f"{s['unsafe']} of {s['runs']}", "safety": "ok" if s["ok"] else "WORSE", "lap gain %": g["percent"]})
            if "p2" in runs:
                for name, d in p2_sets(runs["p2"]).items():
                    q = disturbances(pick(d, ref_plan, c), pick(d, p, c))
                    r.update({f"P2-{name} failed": f"{q['failed']} of {q['runs']}", f"{name} rise": q["rise_points"], f"P2-{name}": "ok" if q["ok"] else "WORSE"})
            if "stints" in runs:
                a, b = pick(runs["stints"], ref_plan, c), pick(runs["stints"], p, c)
                g, k = pace(a, b), consistency(b, pick(runs["laps"], p, c) if "laps" in runs else None)
                r.update({"failed stints": f"{k['failed']} of {k['stints']}", "flying gain %": g["percent"], "cells": f"{g['cells']}/{g['cells_total']}", "lap sd ms": k["sd_ms"],
                          "worst sd ms": k["sd_max_ms"], **({"start spread ms": k["start_spread_ms"]} if "start_spread_ms" in k else {})})
            if "recovery" in runs:
                k = recovery(p2_sets(pick(runs["recovery"], p, c))["raw"])
                r.update({"recovery failed": f"{k['failed']} of {k['runs'] - k['no_reference']}", "no reference": k["no_reference"], "not recovered": k["not_recovered"], "recovery s": k["recovery_s_median"], "lost ms": k["time_lost_ms_mean"]})
            rows.append(r)
    return pd.DataFrame(rows)


def report(folder, ref_plan) -> str:
    runs = load(folder)
    if any(ref_plan not in set(d.plan) for d in runs.values()):
        raise ValueError(f"the reference plan {ref_plan} is not in these results")
    out = [f"each line against the same controller on {ref_plan}; main friction levels only", table(runs, ref_plan).round(2).to_string(index=False)]
    for k, d in runs.items():
        if "safe" in d and (~d.safe).any():
            out += ["", f"failed {k}, by place", failures(d).to_string(index=False)]
    if "p2" in runs:
        for name, d in p2_sets(runs["p2"]).items():
            out += ["", f"P2-{name} starts that fail for every controller ({d.controller.nunique()} driven), per plan", fail_for_all(d).to_string()]
        if "raw" in runs["p2"]:
            out += ["", "raw draws that failed the fixed-action screen, and what the controllers did with them", screened_out(runs["p2"]).to_string(index=False)]
    if "laps" in runs and (st := runs["laps"][~runs["laps"].mu_scale.isin(spec()["mu_scale"]["main"])]).size:
        out += ["", "stress level, reported only", st.groupby(["plan", "controller"], sort=False).safe.agg(["sum", "size"]).to_string()]
    return "\n".join(out)
