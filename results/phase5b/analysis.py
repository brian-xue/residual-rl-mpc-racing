"""Tables of docs/phase5b.md, from the raw results of replay.py, driving.py, timing.py and afterwards.py.

    PYTHONPATH=. uv run python results/phase5b/analysis.py                        # raw/ -> tables/
    PYTHONPATH=. uv run python results/phase5b/analysis.py --raw runs/phase5b     # a run of your own, printed only

The rules for the criteria, the hypotheses and the recommendations are those of configs/phase5b.yaml. Everything here is measured. Statistics and names of the
stages come from the analyses of the performance baseline and of Phase V-A, which are not changed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backends as V  # noqa: E402

A5 = V.load("phase5a_analysis", "results/phase5a/analysis.py")
B, C = A5.B, V.C
US, stats, md, num, kind = B.US, B.stats, B.md, B.num, B.kind
LETTERS = list(V.BACKENDS)
NAMES = {"A": "A: FastSlipMPC", "B": "B: shifted start", "C": "C: without limits first", "D": "D: C with a shifted start"}
RESIDUAL = {"none": "MPC only", "numpy": "with the residual, NumPy", "sb3": "with the residual, SB3"}
STEP = [*B.STEP, "mpc/attempt", "mpc/start"]
INTERVAL = [*STEP, *B.REST, "plant"]
GROUPS = {"Attempt without limits": ["mpc/attempt"], **{k: ([*v, "mpc/start"] if k == "OSQP: update" else v) for k, v in A5.GROUPS.items()}}
WAYS = {"dense": "dense KKT system (the reference)", "banded": "banded KKT system, LAPACK", "condensed": "condensed, NumPy and LAPACK", "recursion": "Riccati recursion, NumPy", "compiled": "Riccati recursion, compiled with Numba"}
STARTS = {"as it is (A)": "where OSQP stopped (A)", "repeat": "shifted, last stage repeated (B)", "rollout": "shifted, last stage rolled out", "last (C)": "last solution, not shifted (C)",
          "shifted": "last solution, shifted (D)", "shifted, rollout": "the same, last stage rolled out", "attempt": "the attempt that was rejected"}
SETS = ["laps without the residual", "laps with the residual", "hard cases"]


def read(raw: pathlib.Path) -> dict:
    """All raw tables. Times of steps and stages in us, and in every step what the solver did (notes)."""
    D = {f.name.split(".")[0]: pd.read_csv(f, low_memory=False, keep_default_na=False, na_values=["", "nan"]) for f in sorted(raw.glob("*.csv*"))}
    n = D["notes"].rename(columns={"run": "scenario"})
    s = D["steps"]
    s["interval"] = s.interval.where(s.interval >= 0)
    s[["act", "solve", "interval"]] *= US
    D["steps"] = s.merge(n, on=["backend", "residual", "scenario", "step"], how="left", validate="many_to_one")
    h = D["hard_steps"]
    h[["act", "solve"]] *= US
    D["hard_steps"] = h.merge(D["notes"].rename(columns={"run": "case"}), on=["backend", "residual", "case", "step"], how="left", validate="many_to_one")
    g = D["stages"]
    g[[*INTERVAL, "probe", *[c for c in g if c.startswith("osqp_") and c.endswith("_time")]]] *= US
    g["step_us"], g["interval_us"] = g[STEP].sum(axis=1), g[INTERVAL].sum(axis=1)
    return D


def laps_of(D, backend, residual, part="laps") -> pd.DataFrame:
    """Steps without the first one of a lap: OSQP is set up there."""
    s = D["steps"]
    return s[(s.part == part) & (s.backend == backend) & (s.residual == residual) & (s.step > 0)]


# ---------------------------------------------------------------------------------------------------------------- level 1: offline
def ways(D) -> pd.DataFrame:
    e = D["choose_ways"].groupby("way")[["inputs_off", "gradient", "dynamics", "other_verdict"]].agg(dict(inputs_off="max", gradient="max", dynamics="max", other_verdict="sum"))
    t = D["choose_times"].groupby("way")[["median_us", "p99_us"]].median()
    return t.join(e).loc[list(WAYS)].reset_index()


def starts(D) -> pd.DataFrame:
    s, rows = D["choose_starts"], []
    for which in ("all", *SETS):
        for sel in ("all steps", "rejected steps"):
            x = s[((s["set"] == which) | (which == "all")) & ((s.rejected == 1) | (sel == "all steps"))]
            rows.append(dict(set=which, steps=sel, n=len(x), **{k: x[k].mean() for k in STARTS if sel == "rejected steps" or k in ("as it is (A)", "repeat", "rollout")}))
    return pd.DataFrame(rows)


def replayed(D) -> pd.DataFrame:
    """Every solver against the exact solution and against A, on the same QPs."""
    s = D["replay_solutions"].merge(D["replay_problems"][["set", "run", "step", "room"]], on=["set", "run", "step"])
    s["how"] = np.where(s.code == 0, "accepted", "OSQP")
    rows = []
    for which in (*SETS, "all"):
        for k in LETTERS:
            for how in ("all", "accepted", "OSQP"):
                x = s[((s["set"] == which) | (which == "all")) & (s.solver == k) & ((s.how == how) | (how == "all"))]
                if not len(x):
                    continue
                rows.append(dict(set=which, solver=k, how=how, problems=len(x), solved=int(x.solved.sum()), iterations=x.iterations.mean(), iterations_max=int(x.iterations.max()), out_of_iterations=int((x.iterations >= 4000).sum()), unpolished=int(((x.iterations > 0) & (x.polished != 1)).sum()),
                                 inexact=int((x.steer_exact > 1e-6).sum()), **{f"{c}_max": x[c].max() for c in ("steer_exact", "accel_exact", "x_exact", "steer_a", "accel_a", "x_a", "violation", "stationary", "complementary", "objective_off")},
                                 steer_a_p99=np.percentile(x.steer_a, 99)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------- levels 2 and 3: driving
def what_differs(d) -> pd.DataFrame:
    """Every run against A with the same policy backend, in seven ways, each by itself. The rules are those of Phase V-A after its review."""
    return A5.what_differs(d.rename(columns={"failure": "failure"}).assign(variant=np.where(d.backend == "A", "original", d.backend)))


def same_driving(D) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(numbers per comparison and backend, every run of the hard cases that differs in more than its commands)."""
    laps, p1 = D["driving_laps"], D["driving_phase1"]
    laps = laps.assign(comparison="twelve laps", case=laps.policy.astype(str) + " " + laps.by + " " + laps.scenario, mu_scale=np.nan)
    p1 = p1.assign(comparison="Phase I", case=p1.controller + " " + p1.track + " " + p1[["a_lat", "mu_scale", "start", "perturbed"]].astype(str).agg(" ".join, axis=1))
    rec = [D[f"driving_recorded_{p}"].assign(comparison="recorded hard cases") for p in ("sb3", "numpy")]
    rec = [x.assign(failure=x.failure.fillna(""), saved_failure=x.saved_failure.fillna("")) for x in rec]
    rows, others = [], []
    for name, parts in (("twelve laps", [laps[laps.by == p] for p in ("none", "sb3", "numpy")]), ("Phase I", [p1[p1.by == p] for p in ("none", "sb3", "numpy")]), ("recorded hard cases", [rec[0][rec[0].by == "none"], rec[0][rec[0].by == "sb3"], rec[1]])):
        for d in parts:
            d = d.reset_index(drop=True)
            if "failure" not in d:
                d = d.assign(failure=d.outcome, time_s=0.0)
                d["time_s"] = np.where(d.backend == "A", 0.0, d.end_t_off)
            f = what_differs(d)
            d = d.join(f.add_prefix("other_"))
            others.append(d[(name == "recorded hard cases") & f.drop(columns="steering").any(axis=1)])
            for b in LETTERS:
                x = d[d.backend == b]
                rows.append(dict(comparison=name, by=x.by.iloc[0], backend=b, runs=len(x), other_end=int((x.other_outcome | x.other_verdict).sum()), **{f"other_{k}": int(x[f"other_{k}"].sum()) for k in f},
                                 solver_failures=int(x.solver_failures.sum()), steps=int(x.steps.sum()), accepted=int(x.accepted.sum()), accepted_percent=100 * x.accepted.sum() / x.steps.sum(), iterations_per_step=x.iterations.sum() / x.steps.sum(),
                                 iterations_per_solve=x.iterations.sum() / max(x.solves.sum(), 1), unpolished=int(x.unpolished.sum()),
                                 **{f"{k}_{q}": g(x[k]) for k in ("steer_off", "accel_off", "position_off", "end_t_off") for q, g in (("median", np.median), ("p99", lambda y: np.percentile(y, 99)), ("max", np.max))}))
    return pd.DataFrame(rows), pd.concat(others, ignore_index=True)


def against_exact(D) -> pd.DataFrame:
    """The hard cases that B, C or D changes (afterwards.py): how each of the four ends them, against the same run with every QP solved exactly, and what set B, C and D apart from A."""
    d, rows = D["differences"].assign(failure=D["differences"].failure.fillna("")), []
    x = d[d.backend == "exact"].set_index(["case", "by"])
    for b in LETTERS:
        y = d[d.backend == b].set_index(["case", "by"]).loc[x.index]
        end = (y.outcome != x.outcome) | (y.failure != x.failure) | (y.safe != x.safe)
        other = dict(other_end=int(end.sum()), other_verdict=int((y.safe != x.safe).sum()), other_time=int((y.time_s != x.time_s).sum()), inexact_steps=int(y.inexact.sum()), error_max=y.error_max.max())
        z = y[y.first_t.notna()]
        a, own = z.first_error_a > 1e-6, z.first_error > 1e-6
        if b != "A":
            # OSQP's solution there: polishing failed, or stopped at the limit of the iterations
            bad = (a & ((z.first_polished_a != 1) | (z.first_iterations_a >= 4000))) | (own & ((z.first_polished != 1) | (z.first_iterations >= 4000)))
            other.update(apart=len(z), by_a_only=int((a & ~own).sum()), by_it_only=int((own & ~a).sum()), by_both=int((a & own).sum()), osqp_inexact=int(bad.sum()), after_accepted=int((z.first_code == 0).sum()), slip_median=z.first_slip.median())
        rows.append(dict(backend=b, runs=len(y), cases=y.index.get_level_values(0).nunique(), **other))
    return pd.DataFrame(rows)


def deviations(D) -> tuple[pd.DataFrame, dict]:
    """(one row per case and backend, the policy backend with the larger distance; what holds for all runs), for the runs that end alike and are far apart (deviations.py)."""
    d = D["deviations"]
    wrong = lambda x, s: (x[f"first_polished{s}"] != 1) | (x[f"first_iterations{s}"] >= 4000)  # noqa: E731, OSQP's answer: not polished, or stopped at its limit
    one = (d[["first_alone", "worst_alone"]].sub(d.position_off, axis=0).abs().min(axis=1) / d.position_off) < 0.05
    J = dict(runs=len(d), cases=int(d.case.nunique()), begins_in_accepted=int((d.first_code == 0).sum()), begins_with_inexact_osqp=int(np.where(d.first_error_a > d.first_error, wrong(d, "_a"), wrong(d, "")).sum()), before_max=float(d.first_before.max()),
             attempts_only_max=float(d.attempts_only.max()), accepted_error_max=float(d.accepted_error.max()), one_step_is_enough=int(one.sum()), a_further_from_exact=int((d.from_exact_a > d.from_exact).sum()))
    return d.loc[d.groupby(["case", "backend"]).position_off.idxmax()].sort_values("position_off", ascending=False).reset_index(drop=True), J


def acceptance(D) -> pd.DataFrame:
    """How many steps need no limit, by kind of run and friction."""
    rows = []
    d = D["driving_laps"]
    for b in ("C", "D"):
        for (r, who), x in d[d.backend == b].groupby(["by", "policy"]):
            for k, y in (*x.groupby(kind(x.scenario)), ("all", x)):
                rows.append(dict(runs="twelve laps", by=r, policy=who, backend=b, kind=k, steps=int(y.steps.sum()), accepted_percent=100 * y.accepted.sum() / y.steps.sum()))
        x = D["driving_recorded_sb3"]
        x = x[x.backend == b]
        for by in ("set", "kind", "mu_scale"):
            for k, y in x.groupby(by):
                rows.append(dict(runs=f"recorded hard cases, by {by}", by="sb3 or none", backend=b, kind=str(k), steps=int(y.steps.sum()), accepted_percent=100 * y.accepted.sum() / y.steps.sum()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------------------------------- timing
def latency(D) -> pd.DataFrame:
    """Control step, control interval and lap. ``own``: of the medians over the processes, the program without the computer's interruptions."""
    rows = []
    for r in RESIDUAL:
        for b in LETTERS:
            a, w = laps_of(D, b, r), D["laps"][(D["laps"].part == "laps") & (D["laps"].backend == b) & (D["laps"].residual == r)]
            for which in ("all", "normal", "low", "pushes"):
                x, y = (d if which == "all" else d[kind(d.scenario) == which] for d in (a, w))
                who = dict(backend=b, residual=r, laps=which)
                for what, c in (("control step", "act"), ("control interval", "interval")):
                    own = x.groupby(["scenario", "step"])[c].median().dropna()
                    rows.append({**who, "what": what, "unit": "us", **stats(x[c].dropna()), "p99_own": np.percentile(own, 99), "max_own": own.max(), "over_10_ms": int((x[c] > 1e4).sum())})
                rows.append({**who, "what": "lap", "unit": "ms", **stats(y.wall_ms)})
                rows.append({**who, "what": "times real time", "unit": "", **stats(y.lap_time * 1e3 / y.wall_ms)})
    return pd.DataFrame(rows)


def gains(D) -> pd.DataFrame:
    """How many times as fast: the old time divided by the new one. Laps: the mean over the laps, each with its median over the processes."""
    rows = []
    for r in RESIDUAL:
        w = D["laps"][(D["laps"].part == "laps") & (D["laps"].residual == r)].pivot_table(index=["scenario", "round"], columns="backend", values="wall_ms")
        for which in ("all", "normal", "low", "pushes"):
            x = w if which == "all" else w[kind(w.index.get_level_values(0).to_series()).to_numpy() == which]
            m = x.groupby("scenario").median()
            for new, old in (("B", "A"), ("C", "A"), ("D", "A"), ("C", "B"), ("D", "B"), ("D", "C")):
                q, by_round = m[old] / m[new], (x[old] / x[new]).groupby("round").mean()
                a, b = (d if which == "all" else d[kind(d.scenario) == which] for d in (laps_of(D, old, r), laps_of(D, new, r)))
                own = [d.groupby(["scenario", "step"]).act.median() for d in (a, b)]
                rows.append(dict(residual=r, laps=which, new=new, old=old, lap=q.mean(), lap_smallest=q.min(), lap_largest=q.max(), round_smallest=by_round.min(), round_largest=by_round.max(),
                                 **{f"step_{k}": stats(a.act)[k] / stats(b.act)[k] for k in ("median", "mean", "p95", "p99")}, step_p99_own=np.percentile(own[0], 99) / np.percentile(own[1], 99), step_max_own=own[0].max() / own[1].max()))
    return pd.DataFrame(rows)


def fallback(D) -> pd.DataFrame:
    """Steps that C and D solve without limits, and those that they give to OSQP. Every step counts with its median over the processes, and is compared with the same step of A."""
    rows = []
    parts = [("twelve laps", r, D["steps"][(D["steps"].part == "laps") & (D["steps"].residual == r) & (D["steps"].step > 0)].rename(columns={"scenario": "run"})) for r in RESIDUAL]
    parts.append(("recorded hard cases", "numpy", D["hard_steps"][D["hard_steps"].step > 0].rename(columns={"case": "run"})))
    for where, r, s in parts:
        own = s.groupby(["backend", "run", "step"]).agg(act=("act", "median"), solve=("solve", "median"), code=("code", "first"), iterations=("iterations", "first"))
        t = {b: own.loc[b] for b in LETTERS}
        both = t["C"].index[t["C"].code != 0].intersection(t["D"].index[t["D"].code != 0])
        for b in LETTERS:
            for what, at in (("all", t[b].index), ("accepted", t[b].index[t[b].code == 0]), ("rejected", t[b].index[t[b].code > 0]), ("rejected by C and D", both)):
                if len(at) and not (b in "AB" and what in ("accepted", "rejected")):
                    x = t[b].loc[t[b].index.intersection(at)]
                    j = x.index.intersection(t["A"].index)
                    rows.append(dict(where=where, residual=r, backend=b, steps=what, **{k: v for k, v in stats(x.act).items() if k not in ("sd", "p999")}, solve_mean=x.solve.mean(), solve_median=x.solve.median(), iterations=x.iterations.mean(), iterations_max=int(x.iterations.max()),
                                     same_step_a_mean=t["A"].loc[j].act.mean(), same_step_a_iterations=t["A"].loc[j].iterations.mean(), longer_than_a_percent=100 * (x.loc[j].act.mean() / t["A"].loc[j].act.mean() - 1)))
    return pd.DataFrame(rows)


def hard_runs(D) -> pd.DataFrame:
    """The sample of the recorded hard cases: computing time of a whole run, and the slowest steps."""
    w, s = D["hard"].groupby(["backend", "case"]).wall_ms.median().unstack(0), D["hard_steps"]
    s = s[s.step > 0]
    rows = []
    for b in LETTERS:
        x = s[s.backend == b]
        own = x.groupby(["case", "step"]).act.median()
        rows.append(dict(backend=b, runs=len(w), gain_mean=(w["A"] / w[b]).mean(), gain_total=w["A"].sum() / w[b].sum(), slower=int((w[b] > w["A"]).sum()), **{k: v for k, v in stats(x.act).items() if k not in ("sd", "p999")}, p99_own=np.percentile(own, 99), max_own=own.max(), over_10_ms=int((own > 1e4).sum())))
    return pd.DataFrame(rows)


def spread(D) -> pd.DataFrame:
    m = D["steps"][D["steps"].step > 0].groupby(["part", "backend", "residual", "round"]).act.median()
    h = D["hard_steps"][D["hard_steps"].step > 0].groupby(["part", "backend", "residual", "round"]).act.median()
    m = pd.concat([m, h]).groupby(["part", "backend", "residual"])
    return pd.DataFrame(dict(processes=m.size(), median_us=m.median(), smallest_us=m.min(), largest_us=m.max(), spread_percent=(m.max() / m.min() - 1) * 100)).reset_index()


def breakdown(D) -> pd.DataFrame:
    """Where the time of a control interval goes, from the laps with marks. ``rejected_us``: in steps that were given to OSQP after an attempt."""
    rows = []
    for r in T_STAGES:
        for b in LETTERS:
            s = D["stages"][(D["stages"].backend == b) & (D["stages"].residual == r) & (D["stages"].step > 0)]
            no = s[(s.osqp_iter > 0) & (b in "CD")]
            for name, cols in {"Control interval": INTERVAL, "Control step": STEP, "OSQP": ["mpc/update", "mpc/start", "mpc/solve"], "Solver, all of it": ["mpc/attempt", "mpc/update", "mpc/start", "mpc/solve"], **GROUPS}.items():
                x = s[cols].sum(axis=1)
                rows.append(dict(residual=r, backend=b, part=name, mean_us=x.mean(), median_us=x.median(), share_of_interval=x.mean() / s.interval_us.mean(), rejected_us=no[cols].sum(axis=1).mean() if len(no) else np.nan))
    return pd.DataFrame(rows)


def slow(D) -> pd.DataFrame:
    """What makes slow steps slow: the slowest 1% against a typical step, each step with its median over the processes, as in Phase V-A."""
    rows, osqp = [], ["mpc/update", "mpc/start", "mpc/solve"]
    for r in T_STAGES:
        for b in LETTERS:
            s = D["stages"][(D["stages"].backend == b) & (D["stages"].residual == r) & (D["stages"].step > 0)]
            own = s.groupby(["scenario", "step"])[["step_us", "osqp_iter", *osqp]].median()
            most, typ = own[own.step_us >= np.percentile(own.step_us, 99)], B.typical(own)
            rows.append(dict(residual=r, backend=b, typical_us=typ.step_us.mean(), slowest_us=most.step_us.mean(), osqp_typical_us=typ[osqp].sum(axis=1).mean(), osqp_slowest_us=most[osqp].sum(axis=1).mean(), iterations_typical=typ.osqp_iter.mean(), iterations_slowest=most.osqp_iter.mean()))
    t = pd.DataFrame(rows)
    return t.assign(osqp_share_of_difference=(t.osqp_slowest_us - t.osqp_typical_us) / (t.slowest_us - t.typical_us))


T_STAGES = C["timing"]["stages"]["residual"]


def solver(D) -> pd.DataFrame:
    """Setup, update and solve of OSQP, and its iterations, per call and per control step."""
    rows, s = [], D["stages"]
    for (r, b), x in s.groupby(["residual", "backend"]):
        first, later = x[x.step == 0], x[x.step > 0]
        asked = later[later.osqp_iter > 0]
        rows.append(dict(residual=r, backend=b, setup_us=first["mpc/update"].median(), steps=len(later) // x["round"].nunique(), calls=len(asked) // x["round"].nunique(), attempt_us=later["mpc/attempt"].median() if b in "CD" else np.nan, update_us=asked["mpc/update"].median(),
                         start_us=asked["mpc/start"].median(), solve_us=asked["mpc/solve"].median(), solve_mean_us=asked["mpc/solve"].mean(), solve_max_us=asked.groupby(["scenario", "step"])["mpc/solve"].median().max(), iterations_per_call=asked.osqp_iter.mean(), iterations_per_step=later.osqp_iter.mean(),
                         iterations_max=int(later.osqp_iter.max()), solver_per_step_us=later[["mpc/attempt", "mpc/update", "mpc/start", "mpc/solve"]].sum(axis=1).mean()))
    return pd.DataFrame(rows)


def paced(D) -> pd.DataFrame:
    """One lap in real time, asleep between the steps, and the same lap back to back."""
    rows = []
    for b in LETTERS:
        for how, part in (("back to back", "laps"), ("in real time", "paced")):
            s = laps_of(D, b, "numpy", part)
            s, w = s[s.scenario == "Spielberg pushes"], D["laps"][(D["laps"].part == part) & (D["laps"].backend == b)]
            rows.append(dict(backend=b, how=how, processes=s["round"].nunique(), **stats(s.act), over_10_ms=int((s.act > 1e4).sum()), late_ms_max=w.late_ms_max.max() if part == "paced" else np.nan))
    return pd.DataFrame(rows)


def cold(D) -> pd.DataFrame:
    loading = ["interpreter", "import numpy", "import scipy", "import pilot", "config", "track", "controller", "wall distances", "simulation"]
    d = D["cold"]
    p = d.pivot_table(index=["part", "backend", "run"], columns="step", values="ms")
    one = d.groupby(["part", "backend", "run"]).first()
    s = pd.DataFrame(dict(ready_ms=p[loading].sum(axis=1), new_mpc_ms=p["controller"] + p["simulation"], first_step_ms=one.act1_ms, second_step_ms=one.act2_ms, first_command_ms=p[loading].sum(axis=1) + one.act1_ms, footprint_mb=d.groupby(["part", "backend", "run"]).footprint_mb.last()))
    return s.reset_index().melt(["part", "backend", "run"], var_name="what").groupby(["part", "backend", "what"], sort=False).value.agg(["size", "median", "min", "max"]).reset_index()


# ------------------------------------------------------------------------------------------------------------------------ verdicts
def criteria(D, T) -> dict:
    """{backend: {criterion: found, limit, met}}. All of them are about correctness."""
    c, out = C["criteria"], {}
    p, s = D["replay_problems"], D["replay_solutions"].merge(D["replay_problems"], on=["set", "run", "step"])
    same = T["same_driving"].set_index(["comparison", "by", "backend"])
    a = s[s.solver == "A"]
    for b in "BCD":
        x = s[s.solver == b]
        y, n = x[x.code == 0], dict(ours=int((x.steer_exact > 1e-6).sum()), a=int((a.steer_exact > 1e-6).sum()))
        f = {}
        if len(y):
            false = int(((y.room <= 0) | (y.limits + y.steps + y.slip > 0)).sum())
            f["false_acceptance"] = dict(found=false, of=len(y), met=false <= c["false_acceptance"])
            v = float(max(y.steer_exact.max(), y.accel_exact.max()))
            f["accepted_command"] = dict(found=v, met=v <= c["accepted_command"])
            q = y.assign(objective_off=y.objective_off.abs())
            v, w = float(y[["stationary", "complementary"]].max().max()), float(q.violation.max())
            f["accepted_kkt"] = dict(found=v, violation=w, met=v <= c["accepted_kkt"] and w <= C["accept"]["dynamics"])
        missed = int((a.set_index(["set", "run", "step"]).solved & ~x.set_index(["set", "run", "step"]).solved).sum())
        f["not_solved"] = dict(found=missed, of=len(x), met=missed <= c["not_solved"])
        f["inexact_ratio"] = dict(found=n["ours"] / n["a"], **n, met=n["ours"] <= c["inexact_ratio"] * n["a"])
        f["inexact_command"] = dict(found=float(x.steer_exact.max()), a=float(a.steer_exact.max()), met=float(x.steer_exact.max()) <= c["inexact_command"])
        changed = int(D["replay_runs"].changed.sum())
        f["inputs_changed"] = dict(found=changed, of=int(D["replay_runs"].given.sum()), met=changed <= c["inputs_changed"])
        for key, name in (("laps", "twelve laps"), ("phase1", "Phase I")):
            v = same.loc[name].xs(b, level="backend")
            n = int(v[["other_outcome", "other_verdict", "other_solver_failures", "other_steps", "other_lap_time"]].sum().sum())
            f[key] = dict(found=n, of=int(v.runs.sum()), met=n <= c[key])
        v = same.loc["recorded hard cases"].xs(b, level="backend")
        worst = {by: 100 * float(q.other_end) / float(w) for by, q, w in (("sb3", v.loc[["none", "sb3"]].sum(), v.loc[["none", "sb3"]].runs.sum()), ("numpy", v.loc["numpy"], v.loc["numpy"].runs))}
        f["recorded_percent"] = dict(found=max(worst.values()), **worst, runs={k: int(x) for k, x in v.other_end.items()}, verdicts={k: int(x) for k, x in v.other_verdict.items()}, met=max(worst.values()) <= c["recorded_percent"])
        ref, more = pd.concat([D["driving_recorded_sb3"], D["driving_recorded_numpy"]]), 0
        r = ref.pivot_table(index=["case", "by"], columns="backend", values="solver_failures")
        more = int((r[b] > r["A"]).sum())
        f["recorded_failures"] = dict(found=more, met=more <= c["recorded_failures"])
        out[b] = f
    out["margin"] = dict(gain=float(D["gains"].gain.max()), needed=10 * float(D["gains"].gain.max()) * C["accept"]["gradient"], used=C["chosen"]["margin"], met=C["chosen"]["margin"] >= 10 * float(D["gains"].gain.max()) * C["accept"]["gradient"])
    assert len(p) * 4 == len(D["replay_solutions"])
    return out


def unstable(T) -> list[tuple]:
    """Variants whose processes differ by more than configs/phase5b.yaml, "stable", allows: (part, backend, residual). A spread that is not a number is not stable either."""
    s = T["spread"]
    return list(s[~(s.spread_percent <= C["stable"]["spread_percent"])][["part", "backend", "residual"]].itertuples(index=False, name=None))


def recommend(T, J) -> dict:
    """The rules of configs/phase5b.yaml, "recommend", in their order. Before them come two rules that stand elsewhere in that file. The margin of the attempt
    ("accept") is a correctness criterion of C and D, the two that use it. And times that are not stable are "used for no verdict" ("stable"): not for a good one
    and not for a bad one. Then the answer is "no verdict", and the times have to be measured again. A comparison needs both of its sides to be stable."""
    g, out, shaky = T["gains"][T["gains"].laps == "all"].set_index(["residual", "new", "old"]), {}, set(unstable(T))
    measured = set(T["spread"][["part", "backend", "residual"]].itertuples(index=False, name=None))
    doubtful = lambda *backends: [" ".join(k) for b in backends for r in RESIDUAL for k in [("laps", b, r)] if k in shaky or k not in measured]  # noqa: E731
    for b in "BCD":
        x = g.xs((b, "A"), level=("new", "old"))
        missed = [k for k, v in J["criteria"][b].items() if not v["met"]] + (["margin"] if b in "CD" and not J["criteria"]["margin"]["met"] else [])
        right, bad = not missed, doubtful("A", b)
        tail = {r: dict(p99=float(1 / v.step_p99), largest=float(1 / v.step_max_own)) for r, v in x.iterrows()}
        slow = [f"{k}, {r}" for r, v in tail.items() for k, q in v.items() if q > 1.05]
        laps = {r: float(v) for r, v in x.lap.items()}
        says = "default" if right and min(laps.values()) >= 1.10 and not slow else "optional" if right and min(laps.values()) >= 1.05 else "research" if min(laps.values()) >= 1.05 else "not worth it"
        out[b] = dict(correct=right, missed=missed, laps=laps, longer=tail, tail_longer=slow, unstable=bad, by_the_rule="no verdict" if bad else says)
    adds = {r: float(g.loc[(r, "D", "C"), "lap"]) for r in RESIDUAL}
    out["D"]["adds_to_C"] = adds
    if out["D"]["by_the_rule"] != "no verdict" and out["C"]["correct"]:  # is there a better one that has to be chosen instead of D?
        if out["C"]["unstable"]:
            out["D"].update(unstable=out["C"]["unstable"], by_the_rule="no verdict")
        elif max(adds.values()) < 1.02 and out["C"]["by_the_rule"] in ("default", "optional"):
            out["D"]["by_the_rule"] = "not worth it"
    adds = {r: float(g.loc[(r, "C", "B"), "lap"]) for r in RESIDUAL}
    out["B"]["C_against_it"] = adds
    return out


def hypotheses(D, T) -> dict:
    g = T["gains"].set_index(["residual", "laps", "new", "old"])
    lap = lambda b, r="numpy", which="all", old="A": float(g.loc[(r, which, b, old), "lap"])  # noqa: E731
    out = {"H1": dict(laps=lap("B"), mpc_only=lap("B", "none")), "H2": dict(laps=lap("C"), mpc_only=lap("C", "none"))}
    out["H1"]["holds"], out["H2"]["holds"] = 1.10 <= out["H1"]["laps"] <= 1.25, 1.65 <= out["H2"]["laps"] <= 2.6
    s = T["same_driving"].set_index(["comparison", "by", "backend"]).accepted_percent
    x = D["driving_recorded_sb3"]
    x = x[x.backend == "C"]
    with_, without, hard = float(s.loc[("twelve laps", "numpy", "C")]), float(s.loc[("twelve laps", "none", "C")]), 100 * float(x.accepted.sum() / x.steps.sum())
    r = T["replayed"].set_index(["set", "solver", "how"]).problems
    seed2 = 100 * float(r.loc[("laps with the residual", "C", "accepted")] / r.loc[("laps with the residual", "C", "all")])
    out["H3"] = dict(residual_all_policies=with_, residual_policy_2=seed2, mpc_only=without, hard=hard, holds=bool(min(with_, seed2) >= 98 and without >= 96.5 and hard < 90))
    f = T["fallback"].set_index(["where", "residual", "backend", "steps"])
    tail = {r: (1 / float(g.loc[(r, "all", "C", "A"), "step_p99"]) - 1) * 100 for r in ("none", "numpy")}
    longer = {r: float(f.loc[("twelve laps", r, "C", "rejected"), "longer_than_a_percent"]) for r in ("none", "numpy")}
    out["H4"] = dict(p99_percent=tail, rejected_percent=longer, holds=bool(max(abs(v) for v in tail.values()) <= 5 and max(longer.values()) <= 5))
    v = {b: float(f.loc[("recorded hard cases", "numpy", b, "rejected by C and D"), "mean"]) for b in "ACD"}
    out["H5"] = dict(ratio=v["C"] / v["D"], us=v, holds=bool(v["C"] / v["D"] >= 1.10))
    p, calm = lap("C", which="pushes"), min(lap("C", which="normal"), lap("C", which="low"))
    out["H6"] = dict(pushes=p, calm=calm, holds=bool(1.5 <= p < calm))
    d = T["same_driving"][T["same_driving"].comparison == "recorded hard cases"]
    m = d[d.backend != "A"].assign(by=d.by.replace({"none": "sb3"})).groupby(["by", "backend"])[["other_verdict", "other_end"]].sum()
    out["H7"] = dict(verdicts=int(m.other_verdict.sum()), ends={f"{b}, {by}": int(v) for (by, b), v in m.other_end.items()}, holds=bool(m.other_verdict.sum() == 0 and m.other_end.max() <= 3))
    q = T["breakdown"]
    q = q[(q.backend == "C") & (q.residual == "numpy")].set_index("part").share_of_interval
    largest = q[list(GROUPS)].idxmax()
    out["H8"] = dict(osqp=float(q["OSQP"]), linearise=float(q["Linearise and discretise 20 stages"]), largest=largest, holds=bool(q["OSQP"] < 0.10 and q["Linearise and discretise 20 stages"] > 0.35 and largest.startswith("Linearise")))
    t = T["paced"].set_index(["backend", "how"])["median"]
    out["H9"] = dict(ratio=float(t["A", "in real time"] / t["C", "in real time"]), holds=bool(t["A", "in real time"] / t["C", "in real time"] >= 1.5))
    return out


def consistent(D) -> dict:
    """Is everything about the same runs? The notes against the timed runs, the laps against Phase V-A, A in the recorded runs against what Phase V-A saved."""
    n = D["notes_runs"].set_index(["backend", "residual", "run"]).digest
    t = pd.concat([D["laps"][D["laps"].part.isin(["laps", "stages", "paced"])].rename(columns={"scenario": "run"}), D["hard"].rename(columns={"case": "run"})])
    other = int((n.loc[list(zip(t.backend, t.residual, t.run))].to_numpy() != t.digest.to_numpy()).sum())
    old = pd.read_csv(V.ROOT / "results/phase5a/raw/same_recorded.csv.xz", low_memory=False)
    bad = {}
    for p, v in (("sb3", "fast"), ("numpy", "all")):
        a = D[f"driving_recorded_{p}"]
        a = a[a.backend == "A"].set_index("case")
        o = old[old.variant == v].set_index("case").loc[a.index]
        k = ["safe", "outcome", "solver_failures", "lap_time", "max_ey", "time_s", "steps"]
        eq = (a[k] == o[k]) | (a[k].isna() & o[k].isna())
        bad[p] = dict(runs=len(a), other=int((~eq.all(axis=1)).sum() + (a.failure.fillna("") != o.failure.fillna("")).sum()))
    return dict(timed_runs=len(t), not_as_noted=other, a_against_phase5a=bad)


# ------------------------------------------------------------------------------------------------------------ tables of the report
def report(D, T, J) -> dict:
    """Every table of docs/phase5b.md with measured numbers in it. tests/test_phase5b.py looks for them there."""
    out, L = {}, T["latency"].set_index(["residual", "backend", "laps", "what"])
    G, F, f2, pc = T["gains"].set_index(["residual", "laps", "new", "old"]), T["fallback"].set_index(["where", "residual", "backend", "steps"]), lambda x: f"{x:.2f}×", lambda x, d=0: f"{x:+.{d}f}%"
    e = lambda x: "0" if x == 0 else f"{x:.1e}"  # noqa: E731
    met = lambda v: "met" if v["met"] else "**not met**"  # noqa: E731
    S = T["same_driving"].set_index(["comparison", "by", "backend"])

    rows = []
    for r in ("none", "numpy"):
        for b in LETTERS:
            x, w = L.loc[(r, b, "all", "control step")], L.loc[(r, b, "all", "lap")]
            rows.append([RESIDUAL[r], NAMES[b], f"**{num(x['median'])}**", num(x.p95), num(x.p99), num(x.max_own), f"{w['median'] / 1e3:.2f} s", "" if b == "A" else f"**{f2(G.loc[(r, 'all', b, 'A')].lap)}**"])
    out["short"] = md(["", "", "Step, median, µs", "p95", "p99", "largest that comes back", "A lap of about a minute", "Laps against A"], rows)

    w = T["ways"].set_index("way")
    out["ways"] = md(["Way to compute the attempt", "Whole attempt, checks included, µs", "Largest error of the inputs", "Largest gradient", "Accurate enough"],
                     [[WAYS[k], num(x.median_us), e(x.inputs_off) if k != "dense" else "–", e(x.gradient) if k != "dense" else "–", "–" if k == "dense" else "yes" if x.inputs_off <= C["choose"]["implementation"]["accuracy"] and x.gradient <= C["accept"]["gradient"] else "no"] for k, x in w.iterrows()])

    s = T["starts"].set_index(["set", "steps"])
    out["starts"] = md(["Where OSQP begins", "All steps", "Steps with a limit: laps, MPC only", "laps with the residual", "hard cases"],
                       [[n, num(s.loc[("all", "all steps"), k]), *(num(s.loc[(q, "rejected steps"), k]) for q in SETS)] for k, n in STARTS.items()])

    r = T["replayed"].set_index(["set", "solver", "how"])
    rows = [["QPs", *(f"{r.loc[('all', b, 'all')].problems:,.0f}" for b in LETTERS)], ["solved without limits", "–", "–", *(f"{r.loc[('all', b, 'accepted')].problems:,.0f}" for b in "CD")], ["not solved", *(f"{r.loc[('all', b, 'all')].problems - r.loc[('all', b, 'all')].solved:.0f}" for b in LETTERS)]]
    for k, n in (("iterations", "Iterations of OSQP per QP"), ("unpolished", "Solutions whose polishing failed"), ("out_of_iterations", "OSQP stopped at its limit of 4,000 iterations"), ("inexact", "Steering command more than 1e-6 rad from the exact one")):
        rows.append([n, *(num(r.loc[("all", b, "all"), k]) if k == "iterations" else f"{r.loc[('all', b, 'all'), k]:,.0f}" for b in LETTERS)])
    for k, n in (("steer_exact_max", "Largest error of the steering command, rad"), ("accel_exact_max", "of the acceleration command, m/s²"), ("violation_max", "Largest violation of a constraint"), ("stationary_max", "Largest residual of stationarity"), ("complementary_max", "of complementarity"), ("steer_a_max", "Largest steering difference from A, rad")):
        rows.append([n, *(e(r.loc[("all", b, "all"), k]) for b in LETTERS)])
    out["replay"] = md(["The same QPs", *(NAMES[b] for b in LETTERS)], rows)
    x = r.loc[("all", "C", "accepted")]
    out["accepted"] = md(["The accepted solutions of the replay against the exact ones", ""], [["Accepted", f"{x.problems:,.0f}"], ["of them false: a limit matters in the exact solution", f"{J['criteria']['C']['false_acceptance']['found']}"], ["Largest error of a command", e(max(x.steer_exact_max, x.accel_exact_max))],
                                                                                         ["of the whole solution", e(x.x_exact_max)], ["Largest KKT residual, multipliers included", e(max(x.stationary_max, x.complementary_max, x.violation_max))]])

    rows = []
    for (name, by), v in S.groupby(level=[0, 1], sort=False):
        for b in "BCD":
            x = v.loc[(name, by, b)]
            rows.append([name if name != "Phase I" else "352 laps of Phase I", {"none": "none", "sb3": "SB3", "numpy": "NumPy"}[by], b, f"{x.runs:,.0f}", *(f"{x[f'other_{k}']:.0f}" for k in ("outcome", "verdict", "solver_failures", "steps", "end_time", "lap_time", "steering")), e(x.steer_off_p99), e(x.steer_off_max), e(x.position_off_max)])
    out["same"] = md(["Runs", "Residual", "", "Compared", "Outcome or failure", "Verdict", "Solver failures", "Steps", "End time", "Lap time", "Steering by > 1e-4 rad", "Steering difference, p99, rad", "largest", "Largest distance, m"], rows)

    d = D["differences"].assign(failure=D["differences"].failure.fillna(""))
    o = d[d.backend == "A"].set_index(["case", "by"])
    d = d.join(o[["outcome", "failure", "safe"]].add_suffix("_a"), on=["case", "by"])
    who = d[(d.backend != "exact") & ((d.outcome != d.outcome_a) | (d.failure != d.failure_a) | (d.safe != d.safe_a))].case.unique()
    d, rows = d.set_index(["case", "by", "backend"]), []
    says = lambda x: f"{'safe' if x.safe else (x.failure or x.outcome).replace('_', ' ')}{'' if x.outcome == 'running' else f', {x.time_s:.2f} s'}"  # noqa: E731
    for c in sorted(who):
        for by in ("sb3", "numpy"):
            if (c, by, "A") in d.index:
                v = {b: says(d.loc[(c, by, b)]) for b in (*LETTERS, "exact")}
                rows.append([c, f"{d.loc[(c, by, 'A')].mu_scale:g}", {"sb3": "SB3", "numpy": "NumPy"}[by], v["exact"], *(v[b] if v[b].split(",")[0] == v["exact"].split(",")[0] else f"**{v[b]}**" for b in LETTERS)])
    out["changed"] = md(["Hard case", "Friction", "Residual", "Every QP solved exactly", *LETTERS], rows)
    x = T["against_exact"].set_index("backend")
    out["exact"] = md([f"{x.runs.iloc[0]} runs in {x.cases.iloc[0]} cases", *LETTERS], [[n, *(f"{x.loc[b, k]:,.0f}" if pd.notna(x.loc[b, k]) else "–" for b in LETTERS)] for k, n in (("other_end", "Ends otherwise than with exact solutions"), ("other_verdict", "Another verdict"), ("other_time", "Another time at the end"), ("inexact_steps", "Steps with an inexact steering command"),
                                                                                       ("apart", "A solver sets the run apart from A"), ("by_a_only", "... because A is inexact"), ("by_it_only", "... because the other one is"), ("by_both", "... because both are"), ("after_accepted", "... in a step that was solved without limits"))])

    rows = []
    for r in RESIDUAL:
        for b in LETTERS:
            x, y, w, t = (L.loc[(r, b, "all", k)] for k in ("control step", "control interval", "lap", "times real time"))
            rows.append([RESIDUAL[r], b, f"**{num(x['median'])}**", num(x["mean"]), num(x.p95), num(x.p99), num(x["max"]), num(x.p99_own), num(x.max_own), num(y["median"]), f"{w['median'] / 1e3:.2f} s", f"{t['median']:.0f}×"])
    x = T["deviations"][T["deviations"].position_off > 0.1]
    out["deviations"] = md(["Hard case", "", "Farthest apart, m", "Steering, rad", "Inexact steps: A", "the other", "Largest error in one step, rad", "at", "Slip there", "Iterations there: A", "the other", "This one step alone, m", "All accepted attempts, m"],
                           [[y.case, y.backend, f"**{y.position_off:.3f}**", f"{y.steer_off:.3f}", y.inexact_a, y.inexact, e(max(y.worst_error_a, y.worst_error)), f"{y.worst_t:.2f} s", f"{np.degrees(y.worst_slip):.0f}°", num(y.worst_iterations_a), num(y.worst_iterations), f"{y.worst_alone:.3f}", "–" if pd.isna(y.attempts_only) else e(y.attempts_only)] for y in x.itertuples()])
    out["latency"] = md(["Rust plant, µs", "", "Step, median", "mean", "p95", "p99", "largest", "p99 that comes back", "largest that comes back", "Interval, median", "Lap, median", "Real time"], rows)

    rows = []
    for r in RESIDUAL:
        for new, old in (("B", "A"), ("C", "A"), ("D", "A"), ("D", "C")):
            g = G.loc[(r, "all", new, old)]
            rows.append([RESIDUAL[r], f"{new} against {old}", f"**{f2(g.lap)}**", f"{g.lap_smallest:.2f} to {g.lap_largest:.2f}", f"{g.round_smallest:.2f} to {g.round_largest:.2f}", f2(g.step_median), f2(g.step_p95), f2(g.step_p99), f2(g.step_p99_own), f2(g.step_max_own)])
    out["gains"] = md(["", "", "Laps", "single laps", "single rounds", "Step, median", "p95", "p99", "p99 that comes back", "largest that comes back"], rows)

    a, rows = T["acceptance"], []
    for r in ("none", "numpy"):
        for k, n in (("normal", "friction 1.0"), ("low", "friction 0.65"), ("pushes", "pushes, friction 0.8 and 1.0")):
            q = a[(a.runs == "twelve laps") & (a.by == r) & (a.backend == "C") & (a.kind == k) & (a.policy.astype(str) == ("none" if r == "none" else str(V.RELEASED)))].accepted_percent.iloc[0]
            rows.append([RESIDUAL[r], n, f"{q:.1f}%", *(f2(G.loc[(r, k, b, "A")].lap) for b in "BCD"), *(num(L.loc[(r, b, k, "control step")].p99) for b in LETTERS)])
    out["kinds"] = md(["", "Laps", "Accepted by C", "Laps: B against A", "C", "D", "Step, p99, µs: A", "B", "C", "D"], rows)

    rows = []
    for where, r in (("twelve laps", "none"), ("twelve laps", "numpy"), ("recorded hard cases", "numpy")):
        for b in LETTERS:
            for what in ("accepted", "rejected by C and D"):
                if (where, r, b, what) in F.index:
                    x = F.loc[(where, r, b, what)]
                    rows.append([f"{where}, {RESIDUAL[r]}" if where == "twelve laps" else where, "accepted" if what == "accepted" else "rejected", b, f"{x.n:,.0f}", num(x["median"]), num(x["mean"]), num(x.p95), num(x.p99), num(x["max"]), num(x.iterations) if what != "accepted" else "–", pc(x.longer_than_a_percent) if b != "A" else "–"])
    out["fallback"] = md(["Control step, µs", "Attempt", "", "Steps", "median", "mean", "p95", "p99", "largest", "Iterations", "Mean against the same steps of A"], rows)

    out["hard"] = md(["One in 20 recorded hard cases, NumPy", "Runs", "Computing time, all runs", "mean of the runs", "Runs slower than A", "Step, median, µs", "p95", "p99 that comes back", "largest that comes back", "Steps over 10 ms"],
                     [[NAMES[x.backend], x.runs, "" if x.backend == "A" else f"**{f2(x.gain_total)}**", "" if x.backend == "A" else f2(x.gain_mean), x.slower, num(x["median"]), num(x.p95), num(x.p99_own), num(x.max_own), x.over_10_ms] for _, x in T["hard_runs"].iterrows()])

    v = T["solver"].set_index(["residual", "backend"])
    rows = []
    for k, n in (("setup_us", "Setup, in the first step of a lap"), ("attempt_us", "Attempt without limits, checks included"), ("update_us", "Update of OSQP, per call"), ("start_us", "Start of OSQP, per call"), ("solve_us", "Solve, median of the calls"), ("solve_mean_us", "mean"), ("solve_max_us", "largest that comes back"), ("solver_per_step_us", "**All of the solver, mean of all steps**")):
        rows.append([n, *(num(v.loc[(r, b), k]) if not (k == "attempt_us" and b in "AB") and not (k == "start_us" and b == "A") else "–" for r in ("none", "numpy") for b in LETTERS)])
    for k, n in (("calls", "Calls of OSQP in the twelve laps"), ("iterations_per_call", "Iterations per call"), ("iterations_per_step", "per control step"), ("iterations_max", "largest")):
        rows.append([n, *(f"{v.loc[(r, b), k]:,.0f}" if k in ("calls", "iterations_max") else num(v.loc[(r, b), k]) for r in ("none", "numpy") for b in LETTERS)])
    out["solver"] = md(["µs", *(f"{'MPC only: ' if r == 'none' and b == 'A' else 'with the residual: ' if b == 'A' else ''}{b}" for r in ("none", "numpy") for b in LETTERS)], rows)

    q = T["breakdown"].set_index(["residual", "backend", "part"])
    rows = [[n if n not in ("Control interval", "Control step") else f"**{n}**", *(x for b in LETTERS for x in (num(q.loc[("numpy", b, n)].mean_us), f"{100 * q.loc[('numpy', b, n)].share_of_interval:.1f}%")), num(q.loc[("numpy", "C", n)].rejected_us)] for n in ("Control interval", "Control step", *GROUPS)]
    out["breakdown"] = md(["Mean, µs", *(x for b in LETTERS for x in (b, "")), "C, steps with a rejected attempt"], rows)

    out["slow"] = md(["", "", "Typical step, µs", "Slowest 1%, µs", "OSQP's share of the difference", "Iterations, typical", "Iterations, slowest 1%"],
                     [[RESIDUAL[x.residual], x.backend, num(x.typical_us), num(x.slowest_us), f"{100 * x.osqp_share_of_difference:.0f}%", f"{x.iterations_typical:.0f}", f"{x.iterations_slowest:.0f}"] for x in T["slow"].itertuples()])

    p = T["paced"].set_index(["backend", "how"])
    out["paced"] = md(["One lap with pushes, NumPy, µs", *(f"{h}: {k}" for h in ("back to back", "in real time") for k in ("median", "p95", "p99"))], [[NAMES[b], *(num(p.loc[(b, h), k]) for h in ("back to back", "in real time") for k in ("median", "p95", "p99"))] for b in LETTERS])

    c = T["cold"].set_index(["part", "backend", "what"])["median"]
    out["cold"] = md(["Fresh process, median", "A", "D", "Nothing compiled yet: A", "D"], [[n, *(f"{c[x, b, k] / (1 if u != 's' else 1e3):.{d}f} {u}" for x in ("cold", "first_ever") for b in ("A", "D"))] for k, n, u, d in
                                                                                       (("ready_ms", "Loading, until the first control step", "s", 2), ("first_step_ms", "First control step", "ms", 1), ("second_step_ms", "Second control step", "ms", 2), ("footprint_mb", "Memory after a lap", "MB", 0))])

    K = J["criteria"]
    show = dict(false_acceptance=("Accepted, though a limit matters", lambda f: f"{f['found']} of {f['of']:,}"), accepted_command=("Largest error of an accepted command", lambda f: e(f["found"])), accepted_kkt=("Largest KKT residual of an accepted solution", lambda f: e(f["found"])), not_solved=("QPs that only A solves", lambda f: f"{f['found']}"),
                inexact_ratio=("Inexact steering commands, against A", lambda f: f"{f['found']:.2f}× ({f['ours']} and {f['a']})"), inexact_command=("Largest error of a steering command, rad", lambda f: e(f["found"])), inputs_changed=("Inputs changed by a solver", lambda f: f"{f['found']} of {f['of']:,}"),
                laps=("Twelve laps: other outcome, verdict, failures, steps or lap time", lambda f: f"{f['found']} of {f['of']}"), phase1=("352 laps of Phase I: the same", lambda f: f"{f['found']} of {f['of']}"), recorded_percent=("Recorded runs with another outcome or verdict", lambda f: f"{f['sb3']:.2f}% SB3, {f['numpy']:.2f}% NumPy"),
                recorded_failures=("Recorded runs with more solver failures", lambda f: f"{f['found']}"))
    lim = lambda k: f"{C['criteria'][k]}{'%' if k == 'recorded_percent' else '×' if k == 'inexact_ratio' else ''}"  # noqa: E731
    out["criteria"] = md(["Criterion", "Limit", "B", "C", "D"], [[n, lim(k), *(("–" if k not in K[b] else fn(K[b][k]) + ("" if K[b][k]["met"] else ", **not met**")) for b in "BCD")] for k, (n, fn) in show.items()])
    h = J["hypotheses"]
    x = lambda v: f"{v:.2f} times"  # noqa: E731
    found = dict(H1=f"{x(h['H1']['laps'])}, MPC only {h['H1']['mpc_only']:.2f}", H2=f"{x(h['H2']['laps'])}, MPC only {h['H2']['mpc_only']:.2f}",
                 H3=f"{h['H3']['residual_policy_2']:.1f}% with policy 2, {h['H3']['residual_all_policies']:.1f}% with all three, {h['H3']['mpc_only']:.1f}% MPC only, {h['H3']['hard']:.1f}% in the hard cases",
                 H4=f"p99 {pc(h['H4']['p99_percent']['numpy'])}, MPC only {pc(h['H4']['p99_percent']['none'])}; rejected steps {pc(h['H4']['rejected_percent']['numpy'])} and {pc(h['H4']['rejected_percent']['none'])}", H5=x(h["H5"]["ratio"]), H6=f"{h['H6']['pushes']:.2f} with pushes, {h['H6']['calm']:.2f} at least without",
                 H7=f"{h['H7']['verdicts']} verdicts; other outcomes: " + ", ".join(f"{k} {v}" for k, v in h["H7"]["ends"].items()), H8=f"OSQP {100 * h['H8']['osqp']:.0f}%, linearising {100 * h['H8']['linearise']:.0f}%", H9=x(h["H9"]["ratio"]))
    out["hypotheses"] = md(["", "Expected", "Measured", ""], [[k, C["hypotheses"][k]["claim"], found[k], "holds" if h[k]["holds"] else "**does not hold**"] for k in C["hypotheses"]])
    return out


def everything(D) -> tuple[dict, dict, dict]:
    """(tables, verdicts, tables of the report as Markdown)."""
    same, others = same_driving(D)
    far, about = deviations(D)
    T = dict(ways=ways(D), starts=starts(D), replayed=replayed(D), same_driving=same, other_endings=others, against_exact=against_exact(D), deviations=far, acceptance=acceptance(D), latency=latency(D), gains=gains(D), fallback=fallback(D), hard_runs=hard_runs(D), spread=spread(D), breakdown=breakdown(D), slow=slow(D), solver=solver(D), paced=paced(D), cold=cold(D))
    J = dict(consistent=consistent(D), criteria=criteria(D, T), deviations=about)
    J.update(hypotheses=hypotheses(D, T), recommend=recommend(T, J), unstable=[" ".join(x) for x in unstable(T)])
    return T, J, report(D, T, J)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", default=str(HERE / "raw"))
    a = ap.parse_args()
    raw = pathlib.Path(a.raw).resolve()
    T, J, R = everything(read(raw))
    for name, t in R.items():
        print(f"\n{name}\n\n{t}")
    print(json.dumps(J, indent=1, default=float))
    if raw == HERE / "raw":
        out = HERE / "tables"
        out.mkdir(exist_ok=True)
        for name, t in T.items():
            t.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
        (out / "checks.json").write_text(json.dumps(J, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
