"""Tables of docs/phase5c.md, from the raw results of the programs next to this file.

    PYTHONPATH=. uv run python results/phase5c/analysis.py                        # raw/ -> tables/
    PYTHONPATH=. uv run python results/phase5c/analysis.py --raw runs/phase5c     # a run of your own, printed only

The rules for the criteria, the hypotheses and the recommendations are those of configs/phase5c.yaml. Where that file leaves a word open ("about", "largely"), the number that is used is
in ``hypotheses`` below. It was written before the timed run. Everything here is measured. Statistics, stages and comparisons are those of the baseline and of Phases V-A and V-B.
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
import labels  # noqa: E402

A5B = V.load("phase5b_analysis", "results/phase5b/analysis.py")
A5, B, C = A5B.A5, A5B.B, V.C
stats, md, num, kind, laps_of = A5B.stats, A5B.md, A5B.num, A5B.kind, A5B.laps_of
LETTERS, OTHERS = list(V.BACKENDS), ["S", "F", "H"]
NAMES = {"C": "C: equality (Phase V-B)", "S": "S: structured", "F": "F: structured-fused", "H": "H: C with another step of the differences"}
RESIDUAL = {"none": "MPC only", "numpy": "with the residual, NumPy"}
WAYS = {"today": "today: 7 differences, `expm`", "N1": "N1: exact derivatives, `expm`", "N2": "N2: closed form, NumPy", "S": "**S: closed form, compiled**", "T_4": "T_4: Taylor, degree 4 (RK4)", "T_6": "T_6", "T_8": "T_8", "T_12": "T_12",
        "E eigenvalues": "E: by eigenvalues", "E inverse": "E: by the inverse of S"}
EXACT, APPROXIMATE = ("today", "N1", "N2", "S"), ("T_4", "T_6", "T_8", "T_12")
STEP = [*A5B.STEP, "mpc/fused"]
INTERVAL = [*STEP, *B.REST, "plant"]
A5B.STEP, A5B.INTERVAL = STEP, INTERVAL  # ``read`` adds these up. Phase V-B had no stage "mpc/fused"
FUSED = "Delay to attempt, one call"
GROUPS = {FUSED: ["mpc/fused"], **A5B.GROUPS}
PLAIN = {"Linearise and discretise 20 stages": "stages", "Delay compensation": "delay", "Residual: observation": "observation"}
pairs = (("S", "C"), ("F", "C"), ("F", "S"))


def read(raw: pathlib.Path) -> dict:
    """All raw tables. Refuses hard cases whose label is not that of the controller that drove them (labels.py)."""
    D = A5B.read(raw)
    labels.check(D)
    return D


def p99(x) -> float:
    return float(np.percentile(x, 99)) if len(x) else np.nan


# -------------------------------------------------------------------------------------------------------------------- prototypes and accuracy
def prototypes(D) -> pd.DataFrame:
    """Median and range over the rounds, and what a control step saves against today."""
    t = D["prototypes"].groupby(["part", "block"], sort=False).us.agg(["median", "min", "max", "size"]).reset_index().rename(columns=dict(size="rounds", block="way"))
    today = t[t.way == "today"].set_index("part")["median"]
    return t.assign(saves_us=[today.get(p, np.nan) - m if p in today else np.nan for p, m in zip(t.part, t["median"])])


def go_on(D) -> pd.DataFrame:
    """The rule "go_on" of the plan, with C's 305 us per control interval from Phase V-B."""
    t = D["prototypes"].groupby(["part", "block"]).us.median()
    parts = [p for p in ("20 stages", "delay") if p in t.index.get_level_values(0)]
    rows = []
    for w in WAYS:
        us = sum(t[p, w] for p in parts)
        rows.append(dict(way=w, both_us=us, saves_us=sum(t[p, "today"] for p in parts) - us))
    d = pd.DataFrame(rows).set_index("way")
    d["share_of_interval"] = d.saves_us / 305
    d["enough"] = d.saves_us >= 0.05 * 305
    best = d.loc["S", "saves_us"]
    d["goes_on"] = [w == "S" or (d.enough[w] and w in APPROXIMATE and d.saves_us[w] >= best + 0.05 * 305) for w in d.index]  # nothing else is as exact and as fast as S
    return d.reset_index()


def accuracy(D) -> pd.DataFrame:
    d = D["accuracy_points"]
    d = d.assign(where=np.where(d["where"] == "built", "built: " + d.kind.fillna(""), d["where"]))
    q = d.groupby(["way", "where"])
    t = q[["entry", "delay"]].agg(["median", "max"])
    t.columns = ["_".join(c) for c in t.columns]
    return t.assign(points=q.size() // len(C["accuracy"]["intervals"])).reset_index()


def against_today(D) -> dict:
    """On every recorded point: is S closer to the reference than today's code? And how many times?"""
    d = D["accuracy_points"].reset_index()
    d = d[d["where"] == "recorded"]
    assert d.groupby("way").size().nunique() == 1
    x = {w: d[d.way == w].sort_values(["T", "v", "a", "beta", "r"]).reset_index(drop=True) for w in ("today", "S")}
    out = dict(points=len(x["S"]))
    for c in ("entry", "delay"):
        a, b = x["today"][c], x["S"][c]
        times = a / b.clip(lower=2**-53)
        out[c] = dict(worse=int((b > a).sum()), times_median=float(times.median()), times_min=float(times.min()), under_1000=int((times < 1000).sum()))
    return out


def horizon(D) -> pd.DataFrame:
    t = D["accuracy_horizon"].groupby("way")[["stage_1", "stage_10", "stage_20", "largest"]].agg(["median", "max"])
    t.columns = ["_".join(c) for c in t.columns]
    return t.reset_index()


def problems(D) -> pd.DataFrame:
    """The same control problems with both dynamics."""
    d, rows = D["problems"], []
    for name, g in [*d.groupby("set"), ("all", d)]:
        row = dict(set=name, problems=len(g), **{f"{c}_max": g[c].max() for c in ("state", "Phi", "Gam", "w", "steer", "accel")}, steer_p99=g.steer.quantile(0.99), steer_median=g.steer.median(), other_code=int((g.code_C != g.code_S).sum()))
        for k in "CS":
            row.update({f"accepted_{k}": int((g[f"code_{k}"] == 0).sum()), f"iterations_{k}": int(g[f"iterations_{k}"].sum()), f"inexact_{k}": int((g[f"inexact_{k}"] > 1e-6).sum()), f"inexact_max_{k}": g[f"inexact_{k}"].max(), f"exact_error_{k}": g[f"exact_error_{k}"].max()})
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------------------------------- driving
def what_differs(d) -> pd.DataFrame:
    """Every run against C, in seven ways, each by itself. The rules are those of Phase V-A after its review."""
    return A5.what_differs(d.assign(variant=np.where(d.backend == "C", "original", d.backend)))


def same_driving(D) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(numbers per comparison and backend, every recorded run that differs in more than its commands)."""
    laps, p1, rec = D["driving_laps"], D["driving_phase1"], D["driving_recorded"]
    laps = laps.assign(comparison="twelve laps", case=laps.policy.astype(str) + " " + laps.scenario)
    p1 = p1.assign(comparison="Phase I", case=p1.controller + " " + p1.track + " " + p1[["a_lat", "mu_scale", "start", "perturbed"]].astype(str).agg(" ".join, axis=1))
    rec = rec.assign(comparison="recorded hard cases", failure=rec.failure.fillna(""), saved_failure=rec.saved_failure.fillna(""))
    rows, others = [], []
    for name, d in (("twelve laps", laps), ("Phase I", p1), ("recorded hard cases", rec)):
        if "failure" not in d:
            d = d.assign(failure=d.outcome, time_s=np.where(d.backend == "C", 0.0, d.end_t_off))
        parts = []
        for _, x in d.groupby("by"):
            x = x.reset_index(drop=True)
            parts.append(x.join(what_differs(x).add_prefix("other_")))
        d = pd.concat(parts, ignore_index=True)
        f = [c for c in d if c.startswith("other_")]
        others.append(d[(name == "recorded hard cases") & d[[c for c in f if c != "other_steering"]].any(axis=1)])
        for by in ("none", "numpy", "all"):
            for b in (*LETTERS, V.CONTROL):
                x = d[(d.backend == b) & ((d.by == by) | (by == "all"))]
                rows.append(dict(comparison=name, by=by, backend=b, runs=len(x), other_end=int((x.other_outcome | x.other_verdict).sum()), **{c: int(x[c].sum()) for c in f}, solver_failures=int(x.solver_failures.sum()), safe=int(x.safe.sum()), steps=int(x.steps.sum()), accepted=int(x.accepted.sum()),
                                 accepted_percent=100 * x.accepted.sum() / max(x.steps.sum(), 1), solves=int(x.solves.sum()), iterations=int(x.iterations.sum()), iterations_max=int(x.iterations_max.max()) if len(x) else 0, unpolished=int(x.unpolished.sum()), bits_of_s=int(x.bits_of_s.sum()),
                                 over_1_mm=int((x.position_off > 1e-3).sum()), over_1_cm=int((x.position_off > 1e-2).sum()), **{f"{k}_{q}": g(x[k]) if len(x) else np.nan for k in ("steer_off", "accel_off", "position_off", "end_t_off") for q, g in (("median", np.median), ("p99", lambda y: np.percentile(y, 99)), ("max", np.max))}))
    return pd.DataFrame(rows), pd.concat(others, ignore_index=True)


def endings(D) -> pd.DataFrame:
    """The hard cases that S, F or H ends otherwise than C (afterwards.py), next to the same run with every QP solved exactly."""
    if "differences" not in D or not len(D["differences"]):
        return pd.DataFrame()
    return D["differences"].assign(failure=D["differences"].failure.fillna(""))


def drift(D) -> pd.DataFrame:
    """The recorded runs that end alike, but were more than 1 mm or 1e-4 rad from C, by what set them apart first (afterwards.py --far). Added after the driving was known."""
    d = D["deviations"]
    d = d[d.backend.isin(OTHERS) & ((d.position_off > 1e-3) | (d.steer_off > 1e-4))]
    stop = d.stop_t.notna() & ~(d.first_t < d.stop_t)
    solver = ~stop & d.first_t.notna() & ~(d.first_t > d.over_1_mm_t)
    d = d.assign(cause=np.select([stop, solver], ["stop", "solver"], "growth"))
    return d.groupby(["cause", "backend"]).agg(runs=("case", "size"), position_max=("position_off", "max"), steer_max=("steer_off", "max"), before_max=("stop_before", "max"), wheel_max=("stop_wheel", "max")).reset_index()


# --------------------------------------------------------------------------------------------------------------------------- timing
def twice(D) -> pd.DataFrame:
    """The timed laps of the first run, six of whose 30 processes shared the computer with other programs, next to the repetition that everything else uses."""
    old, new = D["laps_disturbed"], D["steps"]
    new = new[(new.part == "laps") & (new.step > 0)].groupby(["backend", "residual", "round", "scenario"]).act.median().rename("step_median_us").reset_index()
    wall = {"first": old, "again": D["laps"][D["laps"].part == "laps"]}
    out = []
    for r in RESIDUAL:
        lap = {k: w[w.residual == r].groupby(["backend", "scenario"]).wall_ms.median() for k, w in wall.items()}
        for b in LETTERS:
            row = dict(residual=r, backend=b)
            for k, s in (("first", old), ("again", new)):
                m = s[(s.residual == r) & (s.backend == b)].groupby("round").step_median_us.median()
                row |= {f"{k}_smallest": m.min(), f"{k}_median": m.median(), f"{k}_largest": m.max(), f"{k}_laps": float((lap[k]["C"] / lap[k][b]).mean())}
            out.append(row)
    return pd.DataFrame(out)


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
                    rows.append({**who, "what": what, "unit": "us", **stats(x[c].dropna()), "p99_own": p99(own), "max_own": own.max(), "over_10_ms": int((x[c] > 1e4).sum())})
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
            for new, old in pairs:
                q, by_round = m[old] / m[new], (x[old] / x[new]).groupby("round").mean()
                a, b = (d if which == "all" else d[kind(d.scenario) == which] for d in (laps_of(D, old, r), laps_of(D, new, r)))
                own = [d.groupby(["scenario", "step"]).act.median() for d in (a, b)]
                rows.append(dict(residual=r, laps=which, new=new, old=old, lap=q.mean(), lap_smallest=q.min(), lap_largest=q.max(), round_smallest=by_round.min(), round_largest=by_round.max(),
                                 **{f"step_{k}": stats(a.act)[k] / stats(b.act)[k] for k in ("median", "mean", "p95", "p99")}, step_p99_own=p99(own[0]) / p99(own[1]), step_max_own=own[0].max() / own[1].max()))
    return pd.DataFrame(rows)


def fallback(D) -> pd.DataFrame:
    """Steps that are solved without limits, and those that go to OSQP. Every step counts with its median over the processes, and is compared with the same step of C."""
    rows = []
    parts = [("twelve laps", r, D["steps"][(D["steps"].part == "laps") & (D["steps"].residual == r) & (D["steps"].step > 0)].rename(columns={"scenario": "run"})) for r in RESIDUAL]
    parts.append(("recorded hard cases", "as recorded", D["hard_steps"][D["hard_steps"].step > 0].rename(columns={"case": "run"})))
    for where, r, s in parts:
        own = s.groupby(["backend", "run", "step"]).agg(act=("act", "median"), solve=("solve", "median"), code=("code", "first"), iterations=("iterations", "first"))
        t = {b: own.loc[b] for b in LETTERS}
        for b in LETTERS:
            for what, at in (("all", t[b].index), ("accepted", t[b].index[t[b].code == 0]), ("rejected", t[b].index[t[b].code > 0])):
                x = t[b].loc[at]
                if len(x):
                    j = x.index.intersection(t["C"].index)
                    rows.append(dict(where=where, residual=r, backend=b, steps=what, **{k: v for k, v in stats(x.act).items() if k not in ("sd", "p999")}, iterations=x.iterations.mean(), iterations_max=int(x.iterations.max()), same_step_c_mean=t["C"].loc[j].act.mean(), shorter_than_c_us=t["C"].loc[j].act.mean() - x.loc[j].act.mean()))
    return pd.DataFrame(rows)


def hard_runs(D) -> pd.DataFrame:
    """The sample of the recorded hard cases: computing time of a whole run, and the slowest steps. ``as recorded``: all of them, then those with the residual and those of the MPC alone."""
    rows = []
    for r, b in [(r, b) for r in ("as recorded", "numpy", "none") for b in LETTERS]:
        h, s = (D[k] if r == "as recorded" else D[k][D[k].residual == r] for k in ("hard", "hard_steps"))
        w, x = h.groupby(["backend", "case"]).wall_ms.median().unstack(0), s[(s.step > 0) & (s.backend == b)]
        own = x.groupby(["case", "step"]).act.median()
        rows.append(dict(residual=r, backend=b, runs=len(w), gain_mean=(w["C"] / w[b]).mean(), gain_total=w["C"].sum() / w[b].sum(), slower=int((w[b] > w["C"]).sum()), **{k: v for k, v in stats(x.act).items() if k not in ("sd", "p999")}, p99_own=p99(own), max_own=own.max(), over_10_ms=int((own > 1e4).sum())))
    return pd.DataFrame(rows)


def breakdown(D) -> pd.DataFrame:
    """Where the time of a control interval goes, from the laps with marks."""
    rows = []
    for r in RESIDUAL:
        for b in LETTERS:
            s = D["stages"][(D["stages"].backend == b) & (D["stages"].residual == r) & (D["stages"].step > 0)]
            for name, cols in {"Control interval": INTERVAL, "Control step": STEP, "OSQP": ["mpc/update", "mpc/start", "mpc/solve"], **GROUPS}.items():
                x = s[cols].sum(axis=1)
                rows.append(dict(residual=r, backend=b, part=name, mean_us=x.mean(), median_us=x.median(), share_of_interval=x.mean() / s.interval_us.mean()))
    return pd.DataFrame(rows)


def stages(D) -> pd.DataFrame:
    """The same, for every mark by itself."""
    s = D["stages"][D["stages"].step > 0]
    t = s.groupby(["residual", "backend"])[INTERVAL].agg(["mean", "median"]).stack(0, future_stack=True)
    return t.rename_axis(["residual", "backend", "stage"]).reset_index()


def slow(D) -> pd.DataFrame:
    """The slowest 1% of the steps against a typical step. Laps without marks, every step with its median over the processes. ``shorter_us``: than with C."""
    rows = []
    for r in RESIDUAL:
        own = {b: laps_of(D, b, r).groupby(["scenario", "step"]).act.median() for b in LETTERS}
        worst = {b: x[x >= np.percentile(x, 99)].mean() for b, x in own.items()}
        for b, x in own.items():
            rows.append(dict(residual=r, backend=b, median_us=x.median(), mean_us=x.mean(), slowest_us=worst[b], median_shorter_us=own["C"].median() - x.median(), mean_shorter_us=own["C"].mean() - x.mean(), slowest_shorter_us=worst["C"] - worst[b], median_times=own["C"].median() / x.median(), slowest_times=worst["C"] / worst[b]))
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


# ------------------------------------------------------------------------------------------------------------------------ verdicts
def criteria(D, T) -> dict:
    """{criterion: {found, met}} for the accuracy, which S and F share, and {backend: ...} for the driving."""
    c, lim, d = C["criteria"], C["accuracy"]["limits"], D["accuracy_points"]
    s, closer = d[d.way == "S"], against_today(D)
    h = T["horizon"].set_index("way")
    out = dict(entry=dict(found=float(s[["entry", "delay"]].max().max()), of=len(s)), horizon=dict(found=float(h.loc["S", "largest_max"]), of=int((D["accuracy_horizon"].way == "S").sum())), not_worse=dict(found=closer["entry"]["worse"] + closer["delay"]["worse"], of=2 * closer["points"]), command=dict(found=float(T["problems"].steer_max.max()), of=int(T["problems"].problems.max())))
    for k, limit in (("entry", lim["entry"]), ("horizon", lim["horizon"]), ("not_worse", 0), ("command", c["command"])):
        out[k].update(limit=limit, met=bool(out[k]["found"] <= limit))
    same = T["same_driving"].set_index(["comparison", "by", "backend"])
    rec = D["driving_recorded"].pivot_table(index="case", columns="backend", values="solver_failures")
    for b in OTHERS:
        f = {}
        for key, name in (("laps", "twelve laps"), ("phase1", "Phase I")):
            v = same.loc[(name, "all", b)]
            n = int(v[["other_outcome", "other_verdict", "other_solver_failures", "other_steps", "other_lap_time"]].sum())
            f[key] = dict(found=n, of=int(v.runs), limit=c[key], met=n <= c[key])
        v = same.loc[("recorded hard cases", "all", b)]
        f["recorded_percent"] = dict(found=100 * float(v.other_end) / float(v.runs), changed=int(v.other_end), verdicts=int(v.other_verdict), of=int(v.runs), limit=c["recorded_percent"], met=bool(100 * v.other_end / v.runs <= c["recorded_percent"]))
        more = int((rec[b] > rec["C"]).sum())
        f["recorded_failures"] = dict(found=more, of=len(rec), limit=c["recorded_failures"], met=more <= c["recorded_failures"])
        if b == "F":
            q = same.xs("F", level="backend").xs("all", level="by")
            f["bits_of_s"] = dict(found=int((q.runs - q.bits_of_s).sum()), of=int(q.runs.sum()), limit=0, met=bool((q.runs == q.bits_of_s).all()))
        out[b] = f
    return out


SHARED = ("entry", "horizon", "not_worse", "command")


def unstable(T) -> list[tuple]:
    s = T["spread"]
    return list(s[~(s.spread_percent <= C["stable"]["spread_percent"])][["part", "backend", "residual"]].itertuples(index=False, name=None))


def recommend(T, J) -> dict:
    """The rules of configs/phase5c.yaml, "recommend", in their order. Times that are not stable are used for no verdict, not for a good one and not for a bad one."""
    g, shaky, out = T["gains"][T["gains"].laps == "all"].set_index(["residual", "new", "old"]), set(unstable(T)), {}
    measured = set(T["spread"][["part", "backend", "residual"]].itertuples(index=False, name=None))
    doubtful = lambda *backends: [" ".join(k) for b in backends for r in RESIDUAL for k in [("laps", b, r)] if k in shaky or k not in measured]  # noqa: E731
    adds = {r: float(g.loc[(r, "F", "S"), "lap"]) for r in RESIDUAL}
    for b in ("S", "F"):
        x = g.xs((b, "C"), level=("new", "old"))
        missed = [k for k in SHARED if not J["criteria"][k]["met"]] + [k for k, v in J["criteria"][b].items() if not v["met"]]
        bad = doubtful("C", "S", "F") if b == "F" else doubtful("C", b)  # what is said about F rests on S as well
        tail = {r: dict(p99=float(1 / v.step_p99), largest=float(1 / v.step_max_own)) for r, v in x.iterrows()}
        slower = [f"{k}, {r}" for r, v in tail.items() for k, q in v.items() if q > 1.05]
        laps = {r: float(v) for r, v in x.lap.items()}
        least = min(laps.values())
        says = "adopt" if not missed and least >= 1.10 and not slower else "optional" if not missed and least >= 1.05 else "research" if least >= 1.05 else "not worth it"
        if b == "F" and max(adds.values()) < 1.02:
            says = "not worth it"
        out[b] = dict(correct=not missed, missed=missed, laps=laps, longer=tail, tail_longer=slower, unstable=bad, by_the_rule="no verdict" if bad else says)
    out["F"]["adds_to_S"] = adds
    return out


def hypotheses(D, T, J) -> dict:
    """H1 to H11 as they stand in the plan. Fixed here, before the timed run, where the plan says "about" or "largely":
    H3  "today's error is that of the derivative in v": with that derivative alone made exact, the median error falls to less than a tenth.
    H10 "about what every step gets shorter by": between three quarters and five quarters of it, and by a smaller factor than the median step."""
    g = T["gains"].set_index(["residual", "laps", "new", "old"])
    lap = lambda new, old="C", r="numpy": float(g.loc[(r, "all", new, old), "lap"])  # noqa: E731
    q, out = T["breakdown"].set_index(["residual", "backend", "part"]).mean_us.sort_index(), {}
    v = {f"{r}: {n}": float(q[r, "S", p]) for r in RESIDUAL for p, n in PLAIN.items() if n != "observation"}
    out["H1"] = dict(us=v, holds=all(x < (10 if k.endswith("stages") else 15) for k, x in v.items()))
    out["H2"] = dict(laps=lap("S"), mpc_only=lap("S", r="none"), holds=1.8 <= lap("S") <= 2.48)
    a, e = against_today(D), D["derivatives"].set_index("exact_derivative")
    left = float(e.entry_median["v"] / e.entry_median["none"])
    out["H3"] = dict(**a, left_with_exact_v=left, left_of_the_largest=float(e.entry_max["v"] / e.entry_max["none"]), holds=bool(a["entry"]["under_1000"] == 0 and left < 0.1))
    d = D["accuracy_points"]
    d = d[(d["where"] == "recorded") & d.way.isin(["E eigenvalues", "E inverse", "S"])].groupby("way").entry.max()
    lost = {w: float(np.log10(d[w] / d["S"])) for w in ("E eigenvalues", "E inverse")}
    out["H4"] = dict(digits_lost=lost, holds=min(lost.values()) >= 6)
    p = T["go_on"].set_index("way")
    less = {w: float(p.saves_us[w] - p.saves_us["S"]) for w in APPROXIMATE}
    out["H5"] = dict(saves_more_than_s_us=less, holds=bool(max(less.values()) < 1 and not p.goes_on[list(APPROXIMATE)].any()))
    half = {w: float(p.saves_us[w] / p.saves_us["S"]) for w in ("N1", "N2")}
    out["H6"] = dict(share_of_what_s_saves=half, holds=max(half.values()) < 0.5)
    s = T["same_driving"].set_index(["comparison", "by", "backend"])
    apart, more = {}, {}
    for name in ("twelve laps", "Phase I", "recorded hard cases"):
        x, y = s.loc[(name, "all", "S")], s.loc[(name, "all", "C")]
        apart[name], more[name] = float(x.accepted_percent - y.accepted_percent), float(100 * (x.iterations / y.iterations - 1))
    out["H7"] = dict(accepted_points=apart, iterations_percent=more, holds=max(map(abs, apart.values())) <= 0.1 and max(map(abs, more.values())) <= 2)
    n = {b: J["criteria"][b]["recorded_percent"] for b in ("S", "H")}
    out["H8"] = dict(S=n["S"]["changed"], H=n["H"]["changed"], of=n["S"]["of"], holds=bool(n["S"]["found"] <= 0.1 and n["S"]["changed"] <= max(2 * n["H"]["changed"], 3)))
    out["H9"] = dict(laps=lap("F", "S"), mpc_only=lap("F", "S", "none"), holds=lap("F", "S") >= 1.05)
    w = T["slow"].set_index(["residual", "backend"])
    x = {r: dict(share=float(w.loc[(r, "S")].slowest_shorter_us / w.loc[(r, "S")].mean_shorter_us), slowest_times=float(w.loc[(r, "S")].slowest_times), median_times=float(w.loc[(r, "S")].median_times)) for r in RESIDUAL}
    out["H10"] = dict(**x, holds=all(0.75 <= k["share"] <= 1.25 and k["slowest_times"] < k["median_times"] for k in x.values()))
    largest = {b: str(q["numpy", b][list(GROUPS)].idxmax()) for b in ("S", "F")}
    out["H11"] = dict(largest=largest, share={b: float(q["numpy", b, "Residual: observation"] / q["numpy", b, "Control interval"]) for b in ("S", "F")}, holds=all(k == "Residual: observation" for k in largest.values()))
    return out


def consistent(D) -> dict:
    """Is everything about the same runs? The timed runs against the notes, and C here against C (Phase V-B) in every recorded hard case."""
    n = D["notes_runs"].set_index(["backend", "residual", "run"]).digest
    t = pd.concat([D["laps"][D["laps"].part.isin(["laps", "stages", "paced"])].rename(columns={"scenario": "run"}), D["hard"].rename(columns={"case": "run"})])
    other = int((n.loc[list(zip(t.backend, t.residual, t.run))].to_numpy() != t.digest.to_numpy()).sum())
    saved = [pd.read_csv(V.ROOT / f"results/phase5b/raw/driving_recorded_{p}.csv.xz", low_memory=False) for p in ("numpy", "sb3")]
    old = pd.concat([saved[0], saved[1][saved[1].by == "none"]])
    old, new = (x[x.backend == "C"].set_index("case") for x in (old, D["driving_recorded"]))
    keep = ["safe", "outcome", "solver_failures", "lap_time", "max_ey", "time_s", "steps", "accepted", "solves", "iterations", "iterations_max", "unpolished"]
    old = old.loc[new.index]
    same = ((old[keep] == new[keep]) | (old[keep].isna() & new[keep].isna())).all(axis=1) & (old.failure.fillna("") == new.failure.fillna(""))
    return dict(timed_runs=len(t), not_as_noted=other, c_against_phase5b=dict(runs=len(new), other=int((~same).sum())))


# ------------------------------------------------------------------------------------------------------------ tables of the report
def report(D, T, J) -> dict:
    """Every table of docs/phase5c.md with measured numbers in it. tests/test_phase5c.py looks for them there."""
    out, f2, e = {}, lambda x: f"{x:.2f}×", lambda x: "0" if x == 0 else "∞" if np.isinf(x) else f"{x:.1e}"  # noqa: E731
    L, G = T["latency"].set_index(["residual", "backend", "laps", "what"]), T["gains"].set_index(["residual", "laps", "new", "old"])
    S, us = T["same_driving"].set_index(["comparison", "by", "backend"]), lambda x: "–" if pd.isna(x) else f"{x:.2f}" if x < 10 else f"{x:.0f}"  # noqa: E731

    rows = []
    for r in RESIDUAL:
        for b in LETTERS:
            x, w = L.loc[(r, b, "all", "control step")], L.loc[(r, b, "all", "lap")]
            rows.append([RESIDUAL[r], NAMES[b], f"**{num(x['median'])}**", num(x.p95), num(x.p99), num(x.max_own), f"{w['median'] / 1e3:.3f} s", "" if b == "C" else f"**{f2(G.loc[(r, 'all', b, 'C')].lap)}**"])
    out["short"] = md(["", "", "Step, median, µs", "p95", "p99", "largest that comes back", "A lap of about a minute", "Laps against C"], rows)

    p, A = T["prototypes"].set_index(["part", "way"]), T["accuracy"].set_index(["way", "where"])
    rows = []
    for w, name in WAYS.items():
        t = [p["median"].get((k, w), np.nan) for k in ("20 stages", "delay")]
        a = [A.loc[(w, k)] if (w, k) in A.index else None for k in ("recorded", "wide")]
        b = [A.entry_max.get((w, f"built: {k}"), np.nan) for k in ("S singular", "equal eigenvalues", "clamp")]
        rows.append([name, *map(us, t), us(T["go_on"].set_index("way").saves_us[w]) if w != "today" else "", *(("–", "–") if a[0] is None else (e(a[0].entry_median), e(a[0].entry_max))), "–" if a[1] is None else e(a[1].entry_max), *("–" if pd.isna(x) else e(x) for x in b)])
    out["ways"] = md(["Way", "20 stages, µs", "Delay, µs", "Saves, µs", "Error, recorded points: median", "largest", "wide", "S singular", "equal eigenvalues", "at the clamp"], rows)

    rows = [[WAYS.get(w, w).replace("**", ""), *(e(x[k]) for k in ("stage_1_median", "stage_1_max", "stage_20_median", "stage_20_max", "largest_max"))] for w, x in T["horizon"].set_index("way").loc[["today", "N1", "S", "T_4", "T_8", "nonlinear model"]].iterrows()]
    out["horizon"] = md(["State in the horizon", "after stage 1, median", "largest", "after stage 20, median", "largest", "largest anywhere"], rows)
    x, f = D["block"].set_index("set"), lambda v: f"{v:.2f}" if v < 100 else f"{v:,.0f}"  # noqa: E731
    out["block"] = md(["Recorded linearisation points", "twelve laps, with and without the residual", "one in 20 hard cases"], [[n, *(g(x.loc[k, c]) for k in ("laps", "hard cases"))] for n, c, g in (
        ("Control steps, with 20 stages each", "control_steps", lambda v: f"{v:,.0f}"), ("Lowest speed, m/s", "slowest", f), ("1-norm of the 8 × 8 matrix, median", "norm_8x8_median", f), ("1-norm of the block TS, median", "norm_median", f), ("largest", "norm_max", f), ("Spectral radius of TS, median", "radius_median", f), ("largest", "radius_max", f),
        ("Stages that need a halving", "halved_percent", lambda v: f"{v:.2f}%"), ("Stages where S has two complex eigenvalues", "complex_percent", lambda v: f"{v:.0f}%"), ("Control steps whose horizon passes equal eigenvalues", "through_equal_percent", lambda v: f"{v:.0f}%"), ("Stages where S has an unstable eigenvalue", "unstable_percent", lambda v: f"{v:.1f}%"),
        ("Control steps whose horizon passes a singular S", "through_singular_percent", lambda v: f"{v:.0f}%"))])
    x = D["derivatives"].set_index("exact_derivative")
    out["derivatives"] = md(["Made exact", "Error, median", "largest"], [[n, e(x.entry_median[k]), e(x.entry_max[k])] for k, n in (("none", "nothing (today)"), ("v", "only the derivative in v"), ("e_psi", "only the one in the heading"), ("r", "only the one in the yaw rate"), ("all", "all seven (N1)"))])

    x = T["problems"].set_index("set")
    order = ["laps without the residual", "laps with the residual", "hard cases", "all"]
    rows = [[n, *(fn(x.loc[k]) for k in order)] for n, fn in (("Control steps", lambda v: f"{v.problems:,.0f}"), ("Largest difference of an entry of Φ", lambda v: e(v.Phi_max)), ("of Γ", lambda v: e(v.Gam_max)), ("of w", lambda v: e(v.w_max)), ("of the state after the delay", lambda v: e(v.state_max)),
                                                             ("Exact steering command: p99 of the difference, rad", lambda v: e(v.steer_p99)), ("largest", lambda v: f"**{e(v.steer_max)}**"), ("Exact acceleration command: largest, m/s²", lambda v: e(v.accel_max)), ("Attempt accepted, C and S", lambda v: f"{v.accepted_C:,.0f} and {v.accepted_S:,.0f}"),
                                                             ("Another answer of the attempt", lambda v: f"{v.other_code:.0f}"), ("Iterations of OSQP, C and S", lambda v: f"{v.iterations_C:,.0f} and {v.iterations_S:,.0f}"), ("OSQP's steering command more than 1e-6 rad from the exact one, C and S", lambda v: f"{v.inexact_C:.0f} and {v.inexact_S:.0f}"))]
    out["problems"] = md(["The same control problems", *order], rows)

    rows = []
    for name in ("twelve laps", "Phase I", "recorded hard cases"):
        for b in OTHERS:
            x = S.loc[(name, "all", b)]
            rows.append([dict(zip(("twelve laps", "Phase I", "recorded hard cases"), ("Twelve laps, four controllers", "352 laps of Phase I", "Recorded hard cases")))[name], b, f"{x.runs:,.0f}", *(f"{x[f'other_{k}']:.0f}" for k in ("outcome", "verdict", "solver_failures", "steps", "end_time", "lap_time", "steering")), e(x.steer_off_median), e(x.steer_off_p99), e(x.steer_off_max), e(x.position_off_p99), e(x.position_off_max)])
    out["same"] = md(["Runs", "", "Compared with C", "Outcome or failure", "Verdict", "Solver failures", "Steps", "End time", "Lap time", "Steering by > 1e-4 rad", "Steering difference, median, rad", "p99", "largest", "Distance, p99, m", "largest"], rows)
    rows = [[name, b, f"{x.steps:,.0f}", f"{x.accepted_percent:.3f}%", f"{x.solves:,.0f}", f"{x.iterations:,.0f}", f"{x.iterations_max:,.0f}", f"{x.unpolished:,.0f}", f"{x.solver_failures:.0f}", f"{x.safe:,.0f}"] for name in ("twelve laps", "Phase I", "recorded hard cases") for b in (*LETTERS, "H") for x in [S.loc[(name, "all", b)]]]
    out["solver"] = md(["Runs", "", "Control steps", "Solved without limits", "Calls of OSQP", "Iterations", "Most in a call", "Polishing failed", "Solver failures", "Safe runs"], rows)

    rows = []
    for r in RESIDUAL:
        for b in LETTERS:
            x, y, w, t = (L.loc[(r, b, "all", k)] for k in ("control step", "control interval", "lap", "times real time"))
            rows.append([RESIDUAL[r], b, f"**{num(x['median'])}**", num(x["mean"]), num(x.p95), num(x.p99), num(x["max"]), num(x.p99_own), num(x.max_own), num(y["median"]), f"{w['median'] / 1e3:.3f} s", f"{t['median']:,.0f}×"])
    out["latency"] = md(["Rust plant, µs", "", "Step, median", "mean", "p95", "p99", "largest", "p99 that comes back", "largest that comes back", "Interval, median", "Lap, median", "Real time"], rows)
    rows = []
    for r in RESIDUAL:
        for new, old in pairs:
            g = G.loc[(r, "all", new, old)]
            rows.append([RESIDUAL[r], f"{new} against {old}", f"**{f2(g.lap)}**", f"{g.lap_smallest:.2f} to {g.lap_largest:.2f}", f"{g.round_smallest:.2f} to {g.round_largest:.2f}", f2(g.step_median), f2(g.step_p95), f2(g.step_p99), f2(g.step_p99_own), f2(g.step_max_own)])
    out["gains"] = md(["", "", "Laps", "single laps", "single rounds", "Step, median", "p95", "p99", "p99 that comes back", "largest that comes back"], rows)
    rows = [[RESIDUAL[r], n, *(f2(G.loc[(r, k, b, "C")].lap) for b in "SF"), *(num(L.loc[(r, b, k, "control step")].p99) for b in LETTERS)] for r in RESIDUAL for k, n in (("normal", "friction 1.0"), ("low", "friction 0.65"), ("pushes", "pushes, friction 0.8 and 1.0"))]
    out["kinds"] = md(["", "Laps", "Laps: S against C", "F against C", "Step, p99, µs: C", "S", "F"], rows)

    F, rows = T["fallback"].set_index(["where", "residual", "backend", "steps"]), []
    for where, r in (("twelve laps", "none"), ("twelve laps", "numpy"), ("recorded hard cases", "as recorded")):
        for what in ("accepted", "rejected"):
            for b in LETTERS:
                if (where, r, b, what) in F.index:
                    x = F.loc[(where, r, b, what)]
                    rows.append([f"{where}, {RESIDUAL[r]}" if where == "twelve laps" else where, what, b, f"{x.n:,.0f}", num(x["median"]), num(x["mean"]), num(x.p99), num(x["max"]), num(x.iterations) if what == "rejected" else "–", num(x.shorter_than_c_us) if b != "C" else "–"])
    out["fallback"] = md(["Control step, µs", "Attempt", "", "Steps", "median", "mean", "p99", "largest", "Iterations", "Mean, shorter than C by"], rows)
    out["hard"] = md(["One in 20 recorded hard cases", "", "Runs", "Computing time, all runs", "mean of the runs", "Runs slower than C", "Step, median, µs", "p95", "p99 that comes back", "largest that comes back", "Steps over 10 ms"],
                     [[RESIDUAL.get(x.residual, "all, as recorded"), NAMES[x.backend], x.runs, "" if x.backend == "C" else f"**{f2(x.gain_total)}**", "" if x.backend == "C" else f2(x.gain_mean), x.slower, num(x["median"]), num(x.p95), num(x.p99_own), num(x.max_own), x.over_10_ms] for _, x in T["hard_runs"].iterrows()])

    q = T["breakdown"].set_index(["residual", "backend", "part"])
    rows = [[n if n not in ("Control interval", "Control step") else f"**{n}**", *(x for b in LETTERS for x in ((num(q.loc[("numpy", b, n)].mean_us), f"{100 * q.loc[('numpy', b, n)].share_of_interval:.1f}%") if q.loc[("numpy", b, n)].mean_us > 0 else ("–", "")))] for n in ("Control interval", "Control step", *GROUPS)]
    out["breakdown"] = md(["Mean, µs", *(x for b in LETTERS for x in (b, ""))], rows)
    out["slow"] = md(["", "", "Median step, µs", "Mean step, µs", "Slowest 1%, mean, µs", "Mean step shorter by, µs", "Slowest 1% shorter by, µs", "Median step", "Slowest 1%"],
                     [[RESIDUAL[x.residual], x.backend, num(x.median_us), num(x.mean_us), num(x.slowest_us), *(("", "", "", "") if x.backend == "C" else (num(x.mean_shorter_us), num(x.slowest_shorter_us), f2(x.median_times), f2(x.slowest_times)))] for x in T["slow"].itertuples()])
    p = T["paced"].set_index(["backend", "how"])
    out["paced"] = md(["One lap with pushes, NumPy, µs", *(f"{h}: {k}" for h in ("back to back", "in real time") for k in ("median", "p95", "p99"))], [[NAMES[b], *(num(p.loc[(b, h), k]) for h in ("back to back", "in real time") for k in ("median", "p95", "p99"))] for b in LETTERS])
    c = T["cold"].set_index(["part", "backend", "what"])["median"]
    out["cold"] = md(["Fresh process, median", "C", "F", "Nothing compiled yet: C", "F"], [[n, *(f"{c[x, b, k] / (1 if u != 's' else 1e3):.{d}f} {u}" for x in ("cold", "first_ever") for b in ("C", "F"))] for k, n, u, d in
                                                                                       (("ready_ms", "Loading, until the first control step", "s", 2), ("first_step_ms", "First control step", "ms", 1), ("second_step_ms", "Second control step", "ms", 2), ("footprint_mb", "Memory after a lap", "MB", 0))])
    out["spread"] = md(["Median step of the processes", "", "", "Processes", "smallest to largest, µs", "Spread"], [[x.part, NAMES[x.backend], RESIDUAL[x.residual], x.processes, f"{num(x.smallest_us)} to {num(x.largest_us)}", f"{x.spread_percent:.1f}%" + ("" if x.spread_percent <= C["stable"]["spread_percent"] else ", **not stable**")] for x in T["spread"].itertuples()])

    if len(T["endings"]):
        d = T["endings"].set_index(["case", "backend"])
        says = lambda x: f"{'safe' if x.safe else (x.failure or x.outcome).replace('_', ' ')}{'' if x.outcome == 'running' else f', {x.time_s:.2f} s'}"  # noqa: E731
        out["endings"] = md(["Hard case", "Friction", "Residual", *LETTERS, "H", "Every QP solved exactly, C's dynamics", "S's dynamics"], [[k, f"{d.loc[(k, 'C')].mu_scale:g}", {"none": "none", "numpy": "NumPy"}[d.loc[(k, "C")].by], *(says(d.loc[(k, b)]) for b in (*LETTERS, "H", "exact C", "exact S"))] for k in d.index.get_level_values(0).unique()])

    d, rows = T["drift"].set_index(["cause", "backend"]), []
    for c, n in (("stop", "the wheels reach the steering stop, and the simulated car sets them apart"), ("solver", "OSQP stops at another point"), ("growth", "nothing sudden was found: a small difference grows")):
        rows.append([n, *(f"{d.runs[c, b]:.0f}" if (c, b) in d.index else "0" for b in OTHERS), *(f"{1e3 * d.position_max[c, b]:.1f} mm" if (c, b) in d.index else "–" for b in ("S", "H"))])
    out["drift"] = md(["What set them apart first", *OTHERS, "Largest distance from C: S", "H"], rows)
    out["twice"] = md(["Median step of a process, µs", "", "First time: smallest", "median", "largest", "Again: smallest", "median", "largest", "Laps against C, first time", "again"],
                      [[RESIDUAL[x.residual], x.backend, *(f"{x[f'{k}_{c}']:.3g}" for k in ("first", "again") for c in ("smallest", "median", "largest")), *("" if x.backend == "C" else f2(x[c]) for c in ("first_laps", "again_laps"))] for _, x in T["twice"].iterrows()])

    K, rows = J["criteria"], []
    for k, n in (("entry", "Largest error of an entry of Φ, Γ, w or of the state after the delay, all points"), ("horizon", "Largest error of a state in 20 stages"), ("not_worse", "Recorded points where S is further from the reference than today"), ("command", "Largest difference of the exact steering commands, rad")):
        v = K[k]
        rows.append([n, e(v["limit"]) if v["limit"] else "0", f"{e(v['found']) if k != 'not_worse' else v['found']} ({v['of']:,})", "the same", "–"])
    for k, n in (("laps", "Twelve laps: other outcome, verdict, failures, steps or lap time"), ("phase1", "352 laps of Phase I: the same"), ("recorded_percent", "Recorded runs with another outcome or verdict"), ("recorded_failures", "Recorded runs with more solver failures"), ("bits_of_s", "Runs in which F does not give the bits of S")):
        rows.append([n, f"{K['F'][k]['limit']}{'%' if k == 'recorded_percent' else ''}", *("–" if k not in K[b] else (f"{K[b][k]['found']:.3f}% ({K[b][k]['changed']} of {K[b][k]['of']:,})" if k == "recorded_percent" else f"{K[b][k]['found']} of {K[b][k]['of']:,}") + ("" if K[b][k]["met"] else ", **not met**" if b != "H" else ", over the limit") for b in OTHERS)])
    out["criteria"] = md(["Criterion", "Limit", *OTHERS], rows)
    h, x = J["hypotheses"], lambda v: f"{v:.2f} times"  # noqa: E731
    found = dict(H1=", ".join(f"{k.replace('none', 'MPC only').replace('numpy', 'with the residual')} {v:.1f}" for k, v in h["H1"]["us"].items()) + " µs", H2=f"{x(h['H2']['laps'])}, MPC only {h['H2']['mpc_only']:.2f}",
                 H3=f"at least {h['H3']['entry']['times_min']:,.0f} times; with an exact derivative in v {100 * h['H3']['left_with_exact_v']:.0f}% of the median error are left, and {100 * h['H3']['left_of_the_largest']:.0f}% of the largest", H4=" and ".join(f"{v:.1f}" for v in h["H4"]["digits_lost"].values()) + " digits",
                 H5="none passes; at most " + f"{max(h['H5']['saves_more_than_s_us'].values()):.2f} µs more than S", H6=" and ".join(f"{100 * v:.0f}%" for v in h["H6"]["share_of_what_s_saves"].values()) + " of what S saves",
                 H7=f"at most {max(map(abs, h['H7']['accepted_points'].values())):.4f} points and {max(map(abs, h['H7']['iterations_percent'].values())):.3f}%", H8=f"S {h['H8']['S']}, H {h['H8']['H']} of {h['H8']['of']:,}", H9=f"{x(h['H9']['laps'])}, MPC only {h['H9']['mpc_only']:.2f}",
                 H10="; ".join(f"{RESIDUAL[r]}: {100 * h['H10'][r]['share']:.0f}% of what the mean step gets shorter by" for r in RESIDUAL), H11=" and ".join(f"{b}: {k}, {100 * h['H11']['share'][b]:.0f}% for the observation" for b, k in h["H11"]["largest"].items()))
    out["hypotheses"] = md(["", "Expected", "Measured", ""], [[k, C["hypotheses"][k]["claim"], found[k], "holds" if h[k]["holds"] else "**does not hold**"] for k in C["hypotheses"]])
    return out


def everything(D) -> tuple[dict, dict, dict]:
    """(tables, verdicts, tables of the report as Markdown)."""
    same, others = same_driving(D)
    T = dict(block=D["block"], prototypes=prototypes(D), go_on=go_on(D), accuracy=accuracy(D), horizon=horizon(D), problems=problems(D), same_driving=same, other_endings=others, endings=endings(D), drift=drift(D), twice=twice(D), latency=latency(D), gains=gains(D), fallback=fallback(D), hard_runs=hard_runs(D), spread=A5B.spread(D),
             breakdown=breakdown(D), stages=stages(D), slow=slow(D), paced=paced(D), cold=A5B.cold(D))
    J = dict(consistent=consistent(D), criteria=criteria(D, T))
    J.update(hypotheses=hypotheses(D, T, J), recommend=recommend(T, J), unstable=[" ".join(x) for x in unstable(T)])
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
            if len(t):
                t.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
        (out / "checks.json").write_text(json.dumps(J, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
