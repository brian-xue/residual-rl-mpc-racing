"""Tables of docs/phase5a.md, from the raw results of same.py, measure.py, noise.py and afterwards.py.

    PYTHONPATH=. uv run python results/phase5a/analysis.py                        # raw/ -> tables/
    PYTHONPATH=. uv run python results/phase5a/analysis.py --raw runs/phase5a     # a run of your own, printed only

The rules for the criteria and the hypotheses are those of configs/phase5a.yaml, those for the corrections after the review are in configs/phase5a_review.yaml. Everything here is measured, except the sizes of downloads, which are added up
from uv.lock. Statistics and names of the stages come from the analysis of the performance baseline.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
import yaml

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = yaml.safe_load((ROOT / "configs/phase5a.yaml").read_text())
REVIEW = yaml.safe_load((ROOT / "configs/phase5a_review.yaml").read_text())
_s = importlib.util.spec_from_file_location("baseline_analysis", ROOT / "results/performance/analysis.py")
B = importlib.util.module_from_spec(_s)
_s.loader.exec_module(B)
US, stats, md, num, kind = B.US, B.stats, B.md, B.num, B.kind

NAMES = {"before": "before", "original": "same parts, new code", "fast": "1: FastSlipMPC", "wall": "2: wall distances early", "numpy": "3: NumPy policy", "default": "1 + 2, what drives if nothing is chosen",
         "all": "1 + 2 + 3", "mpc_before": "SlipMPC without the residual, before", "mpc_fast": "FastSlipMPC without the residual"}
STEADY, STARTS = ["before", "original", "fast", "numpy", "all", "mpc_before", "mpc_fast"], ["before", "original", "fast", "wall", "numpy", "default", "all"]
PAIRS = [("original", "before"), ("fast", "original"), ("numpy", "original"), ("all", "fast"), ("all", "before"), ("mpc_fast", "mpc_before")]  # new, old
FEW = yaml.safe_load((ROOT / C["baseline"]["plan"]).read_text())["few"]
GROUPS = {  # what the report calls the stages of the baseline
    "Linearise and discretise 20 stages": ["mpc/dynamics"], "Build the QP": ["mpc/vectors", "mpc/matrix"], "OSQP: solve": ["mpc/solve"], "OSQP: update": ["mpc/update"], "Delay compensation": ["mpc/delay"],
    "Rest of the MPC": ["mpc/state", "mpc/warm", "mpc/preview", "mpc/result"], "Residual: observation": ["rl/view", "rl/observation"], "Residual: network": ["rl/predict"], "Residual: clip, scale, add": ["rl/residual"],
    "Rest of the control step": ["act/enter", "act/command"], "Plant, in Rust": ["plant"], "Simulation loop, log": B.REST}
LOADING = ["interpreter", "import numpy", "import scipy", "import pilot", "config", "track", "import torch", "import SB3", "controller", "wall distances", "simulation"]  # before the first control step
OFF = ["steer_off", "accel_off", "position_off", "v_off", "e_y_off", "end_t_off"]
PUBLISHED = dict(criteria=["spread_percent"], hypotheses=["H7"])  # what was not met and did not hold in the report before the review, commit cb654a6
ENDS = {"": "safe", "spin": "spin", "tracking": "over 0.5 m off the line", "wall_collision": "wall"}  # how a recorded run ended, by the rules of Phase II


def read(raw: pathlib.Path) -> dict:
    """All raw tables. Times of steps and stages in us."""
    D = {f.name.split(".")[0]: pd.read_csv(f) for f in sorted(raw.glob("*.csv*"))} | {f.stem: json.loads(f.read_text()) for f in sorted(raw.glob("*.json"))}
    s = D["steps"]
    s["interval"] = s.interval.where(s.interval >= 0)  # the last one of a lap has no end
    s[["act", "solve", "interval"]] *= US
    g = D["stages"]
    g[[*B.INTERVAL, "probe", *[c for c in g if c.startswith("osqp_") and c.endswith("_time")]]] *= US
    g["step_us"], g["interval_us"] = g[B.STEP].sum(axis=1), g[B.INTERVAL].sum(axis=1)
    for k in ("same_recorded", "same_laps", "noise_again", "differences_again"):  # the last two are from after the review. A run of your own may not have them
        if k in D:
            c = [c for c in ("failure", "saved_failure") if c in D[k]]
            D[k][c] = D[k][c].fillna("")
    return D


def steps_of(D, variant, part="laps") -> pd.DataFrame:
    """Without the first step of a lap: OSQP is set up there."""
    s = D["steps"]
    return s[(s.part == part) & (s.variant == variant) & (s.step > 0)]


# ----------------------------------------------------------------------------------------------------------------- steps and laps
def latency(D) -> pd.DataFrame:
    """Control step, control interval and lap of every variant. ``own``: of the medians over the processes, the program without the machine."""
    rows = []
    for part, variants in (("laps", STEADY), ("python", C["parts"]["python"]["variants"])):
        for v in variants:
            a, w = steps_of(D, v, part), D["laps"][(D["laps"].part == part) & (D["laps"].variant == v)]
            for which in ("all", *(("normal", "low", "pushes", "few") if part == "laps" else ())):
                pick = lambda d: d if which == "all" else d[d.scenario.isin(FEW)] if which == "few" else d[kind(d.scenario) == which]  # noqa: B023, E731
                x, y, who = pick(a), pick(w), dict(variant=v, kernel=w.kernel.iloc[0], laps=which)
                for what, c in (("control step", "act"), ("control interval", "interval")):
                    mine = x.groupby(["scenario", "step"])[c].median().dropna()
                    rows.append({**who, "what": what, "unit": "us", **stats(x[c].dropna()), "p99_own": np.percentile(mine, 99), "max_own": mine.max(), "over_10_ms": int((x[c] > 1e4).sum())})
                rows.append({**who, "what": "lap", "unit": "ms", **stats(y.wall_ms)})
                rows.append({**who, "what": "times real time", "unit": "", **stats(y.lap_time * 1e3 / y.wall_ms)})
    return pd.DataFrame(rows)


def spread(D) -> pd.DataFrame:
    """The median step of each process: how far are the processes of one variant apart?"""
    m = D["steps"][D["steps"].step > 0].groupby(["part", "variant", "round"]).act.median().groupby(["part", "variant"])
    return pd.DataFrame(dict(processes=m.size(), median_us=m.median(), smallest_us=m.min(), largest_us=m.max(), spread_percent=(m.max() / m.min() - 1) * 100)).reset_index()


def gains(D) -> pd.DataFrame:
    """How many times as fast: the old time divided by the new one. Laps: the mean over the laps, each with its median over the processes."""
    rows = []
    for part, pairs in (("laps", PAIRS), ("python", [("all", "before")])):
        w = D["laps"][D["laps"].part == part].pivot_table(index=["scenario", "round"], columns="variant", values="wall_ms")
        m = w.groupby("scenario").median()
        for new, old in pairs:
            r, by_round = m[old] / m[new], (w[old] / w[new]).groupby("round").mean()
            a, b = steps_of(D, old, part), steps_of(D, new, part)
            own = [np.percentile(x.groupby(["scenario", "step"]).act.median(), 99) for x in (a, b)]
            rows.append(dict(part=part, new=new, old=old, laps=len(r), lap=r.mean(), lap_smallest=r.min(), lap_largest=r.max(), round_smallest=by_round.min(), round_largest=by_round.max(),
                             **{f"step_{k}": stats(a.act)[k] / stats(b.act)[k] for k in ("median", "mean", "p95", "p99")}, step_p99_own=own[0] / own[1],
                             **{f"interval_{k}": stats(a.interval.dropna())[k] / stats(b.interval.dropna())[k] for k in ("median", "p99")}))
    return pd.DataFrame(rows)


def breakdown(D) -> pd.DataFrame:
    """Where the time of a control interval goes, from the laps with marks. ``tail_share``: of what the slowest 1% take longer than a typical step."""
    rows = []
    for v in C["parts"]["stages"]["variants"]:
        s = D["stages"][(D["stages"].variant == v) & (D["stages"].step > 0)]
        own = s.groupby(["scenario", "step"])[[*B.INTERVAL, "step_us", "interval_us", "osqp_iter"]].median()
        slow, typ = own[own.step_us >= np.percentile(own.step_us, 99)], B.typical(own)
        more = slow.step_us.mean() - typ.step_us.mean()
        for name, cols in {"Control interval": B.INTERVAL, "Control step": B.STEP, **GROUPS}.items():
            x = s[cols].sum(axis=1)
            in_step = all(c in B.STEP for c in cols)
            rows.append(dict(variant=v, part=name, mean_us=x.mean(), median_us=x.median(), share_of_interval=x.mean() / s.interval_us.mean(), typical_us=typ[cols].sum(axis=1).mean() if in_step else np.nan,
                             slowest_us=slow[cols].sum(axis=1).mean() if in_step else np.nan, tail_share=(slow[cols].sum(axis=1).mean() - typ[cols].sum(axis=1).mean()) / more if in_step else np.nan))
        rows += [dict(variant=v, part="iterations of OSQP", typical_us=typ.osqp_iter.mean(), slowest_us=slow.osqp_iter.mean())]
    return pd.DataFrame(rows)


def paced(D) -> pd.DataFrame:
    """One lap in real time, asleep between the steps, and the same lap back to back."""
    rows = []
    for v in C["parts"]["paced"]["variants"]:
        for how, part in (("back to back", "laps"), ("in real time", "paced")):
            s = steps_of(D, v, part)
            s, w = s[s.scenario == "Spielberg pushes"], D["laps"][(D["laps"].part == part) & (D["laps"].variant == v)]
            rows.append(dict(variant=v, how=how, processes=s["round"].nunique(), **stats(s.act), over_10_ms=int((s.act > 1e4).sum()), late_ms_max=w.late_ms_max.max()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------------ starts
def cold(raw) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(time and memory per step, sums per process). What the benchmark itself does at the start is left out."""
    d = raw[raw.step != "benchmark"]
    order = {n: i for i, n in enumerate([*LOADING, "first interval", "second interval", "rest of the lap"])}
    by = d.groupby(["part", "variant", "step"]).agg(processes=("ms", "size"), ms=("ms", "median"), ms_smallest=("ms", "min"), ms_largest=("ms", "max"), footprint_mb=("footprint_mb", "median"), rss_mb=("rss_mb", "median")).reset_index()
    by = by.sort_values(["part", "variant", "step"], key=lambda c: c.map(order) if c.name == "step" else c)
    p = d.pivot_table(index=["part", "variant", "run"], columns="step", values="ms").reindex(columns=list(order)).fillna(0.0)
    one = d.sort_values("order").groupby(["part", "variant", "run"])
    a, last = one.first(), one.last()
    s = pd.DataFrame(dict(imports=p[["interpreter", "import numpy", "import scipy", "import pilot", "import torch", "import SB3"]].sum(axis=1), track=p.track + p.config, walls=p["wall distances"], controller=p.controller, simulation=p.simulation,
                          ready=p[LOADING].sum(axis=1), first_step=a.act1_ms, second_step=a.act2_ms, third_step=a.act3_ms, median_step=a.act_median_ms, first_command=p[LOADING].sum(axis=1) + a.act1_ms,
                          first_interval_end=p[[*LOADING, "first interval"]].sum(axis=1), lap_end=p.sum(axis=1), footprint_mb=last.footprint_mb, rss_mb=last.rss_mb))
    long = s.reset_index().melt(["part", "variant", "run"], var_name="what").groupby(["part", "variant", "what"], sort=False).value.agg(["size", "median", "min", "max"]).reset_index()
    return by, long.rename(columns={"size": "processes", "min": "smallest", "max": "largest"})


# ---------------------------------------------------------------------------------------------------------------- the same driving
def same_laps(D) -> pd.DataFrame:
    d = D["same_laps"].copy()
    ref = d[d.variant == "original"].set_index(["policy", "scenario"])
    for k in ("outcome", "safe", "lap_time", "solver_failures"):
        d[f"other_{k}"] = [x[k] != ref.loc[(x.policy, x.scenario), k] for _, x in d.iterrows()]
    old = pd.read_csv(ROOT / "results/performance/raw/laps.csv")
    old = old.assign(policy=np.where(old.controller.str.endswith("rl"), "2", "none")).groupby(["policy", "scenario"]).digest.first()
    d["as_baseline"] = [old.get((str(x.policy), x.scenario)) == x.digest if str(x.policy) in ("2", "none") else np.nan for x in d.itertuples()]
    return d.groupby(["variant", d.policy.astype(str).eq("none").map({True: "without", False: "with"}).rename("residual")]).agg(
        laps=("same_bits", "size"), same_bits=("same_bits", "sum"), compared_with_baseline=("as_baseline", "count"), as_baseline=("as_baseline", "sum"), **{f"other_{k}": (f"other_{k}", "sum") for k in ("outcome", "safe", "lap_time", "solver_failures")},
        steps=("steps", "sum"), **{k: (k, "max") for k in OFF}).reset_index()


def what_differs(d: pd.DataFrame) -> pd.DataFrame:
    """Every recorded run against the one that Stable-Baselines3 and SlipMPC drove, the variant "original": a column for each thing in which they can differ, each
    asked by itself. Limits: configs/phase5a_review.yaml, "different". Two runs with the same number of control steps can end at different times, for example."""
    o, lim = d[d.variant == "original"].set_index("case").loc[d.case].set_axis(d.index), REVIEW["different"]
    text = lambda x: x.fillna("")  # noqa: E731, a run that did not fail
    apart = lambda a, b, limit: (a - b).abs().gt(limit) | (a.isna() != b.isna())  # noqa: E731, no lap time in either is no difference
    return pd.DataFrame(dict(
        outcome=(d.outcome != o.outcome) | (text(d.failure) != text(o.failure)), verdict=d.safe != o.safe, solver_failures=d.solver_failures != o.solver_failures, steps=d.steps != o.steps,
        end_time=apart(d.time_s, o.time_s, lim["end_time_s"]), lap_time=apart(d.lap_time, o.lap_time, lim["lap_time_s"]), steering=d.steer_off > lim["steering_rad"]))


def same_recorded(D) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(numbers per variant and set, every run that ends differently). "noise_again" is the control with noise after the review, from noise.py."""
    d = pd.concat([D["same_recorded"], *([D["noise_again"]] if "noise_again" in D else [])], ignore_index=True)
    if "noise_seed" in d:  # only noise_again has seeds. With the gaps of the other runs pandas makes them floats, and of those only six digits would be written
        d["noise_seed"] = d.noise_seed.astype("Int64")
    f, o = what_differs(d), d[d.variant == "original"].set_index("case")
    d = d.join(o[["failure", "safe", "outcome", "solver_failures", "max_ey", "time_s"]], on="case", rsuffix="_original").join(f.add_prefix("other_"))
    d["other_end"], d["different"], d["as_saved"] = f.outcome | f.verdict, f.any(axis=1), d.failure == d.saved_failure
    rows = []
    for v in [v for v in (*C["same_driving"]["recorded"]["variants"], "noise_again") if (d.variant == v).any()]:
        for which in ("failed", "close", "all"):
            x = d[(d.variant == v) & ((d.set == which) | (which == "all"))]
            rows.append(dict(variant=v, set=which, runs=len(x), as_saved=int(x.as_saved.sum()), same_bits=int(x.same_bits.sum()), other_end=int(x.other_end.sum()), **{f"other_{k}": int(x[f"other_{k}"].sum()) for k in f}, different=int(x.different.sum()),
                             **{f"{k}_{q}": f(x[k]) for k in ("steer_off", "position_off", "end_t_off") for q, f in (("median", np.median), ("p99", lambda y: np.percentile(y, 99)), ("max", np.max))}))
    return pd.DataFrame(rows), d[f.drop(columns="steering").any(axis=1)].sort_values(["case", "variant"])


def set_apart(x) -> str:
    """What made a rounding error larger at once in a run of afterwards.py: the first of its events, if it comes before the slip angles are 1e-5 rad apart."""
    t = {name: float(x[f"{k}_t"]) for k, name in (("stop", "steering stop"), ("osqp", "OSQP"), ("point", "point of the line")) if x[f"{k}_t"] <= x["apart_t"]}
    return f"{(first := min(t, key=t.get))}, {t[first]:.2f} s" if t else "–"


def actions(D) -> pd.DataFrame:
    """The largest difference between the two ways to evaluate a policy. 1 is the full residual."""
    a, l, i = D["same_actions"], D["same_laps"].dropna(subset=["observations"]), D["infer_agreement"]
    l = l.assign(policy=l.policy.astype(float).astype(int)).groupby("policy", as_index=False)[["observations", "action_off", "action_off_accel"]].agg(dict(observations="sum", action_off="max", action_off_accel="max"))
    return pd.concat([a.assign(where="recorded hard cases"), l.assign(where="twelve laps, NumPy asked while SB3 drives"), i[["policy", "observations", "action_off", "action_off_accel"]].assign(where="twelve laps, asked again afterwards")], ignore_index=True)


# ----------------------------------------------------------------------------------------------------------------------- verdicts
def checks(D, T) -> dict:
    c, laps, rec, L = C["criteria"], T["same_laps"].set_index(["variant", "residual"]), T["same_recorded"].set_index(["variant", "set"]), T["gains"].set_index(["part", "new", "old"])
    out, S = {}, T["starts"].set_index(["part", "variant", "what"])["median"]
    differ = lambda v: sum(int(x.laps - x.same_bits) for x in laps.loc[v].itertuples())  # noqa: E731
    p1 = D["same_phase1"].set_index("mpc")
    n = dict(laps=differ("fast"), recorded=int(rec.loc[("fast", "all"), "runs"] - rec.loc[("fast", "all"), "same_bits"]), phase1=0 if p1.largest_difference.max() == 0 and p1.other_outcomes.sum() == 0 else "a lap differs")
    out["mpc"] = dict(limit=c["mpc"], **n, met=not any(n.values()))
    n = dict(tables=int((~D["same_walls"].same_bits.astype(bool)).sum()), of=len(D["same_walls"]), laps=differ("wall") + differ("default"))
    out["wall"] = dict(limit=c["wall"], **n, met=n["tables"] == 0 and n["laps"] == 0)
    a = T["actions"][["action_off", "action_off_accel"]].max()
    out["policy_action"] = dict(limit=c["policy_action"], steering=a.action_off, acceleration=a.action_off_accel, observations=int(T["actions"].observations.sum()), met=bool(a.max() <= c["policy_action"]))
    n = {v: int(laps.loc[(v, "with"), ["other_outcome", "other_safe", "other_lap_time", "other_solver_failures"]].sum()) for v in ("numpy", "all")}
    out["policy_laps"] = dict(limit=c["policy_laps"], **n, met=not any(n.values()))
    x = rec.loc[("all", "all")]
    out["policy_recorded_percent"] = dict(limit=c["policy_recorded_percent"], runs=int(x.runs), other_end=int(x.other_end), percent=100 * x.other_end / x.runs, met=bool(100 * x.other_end / x.runs <= c["policy_recorded_percent"]))
    g = L.loc[("laps", "original", "before")]
    n = dict(median_step_percent=(1 / g.step_median - 1) * 100, laps_percent=(1 / g.lap - 1) * 100)
    out["interface_percent"] = dict(limit=c["interface_percent"], **n, met=all(v <= c["interface_percent"] for v in n.values()))
    n = {f"{p}, {v}": S[p, v, "first_step"] for p, v in (("cold", "wall"), ("cold", "default"), ("cold", "all"), ("light", "all"))}
    out["first_step_ms"] = dict(limit=c["first_step_ms"], **n, met=all(v < c["first_step_ms"] for v in n.values()))
    m = T["spread"].set_index(["part", "variant"]).spread_percent
    out["spread_percent"] = dict(limit=c["spread_percent"], largest=m.max(), where=" ".join(m.idxmax()), met=bool(m.max() <= c["spread_percent"]))
    return out


def hypotheses(D, T) -> dict:
    g, S = T["gains"].set_index(["part", "new", "old"]), T["starts"].set_index(["part", "variant", "what"])["median"]
    lap = lambda new, old: float(g.loc[("laps", new, old), "lap"])  # noqa: E731
    out = {"H1": dict(laps=lap("fast", "original")), "H2": dict(laps=lap("all", "fast")), "H3": dict(laps=lap("all", "before"))}
    out["H1"]["holds"], out["H2"]["holds"], out["H3"]["holds"] = 1.5 <= out["H1"]["laps"] <= 1.8, 1.03 <= out["H2"]["laps"] <= 1.10, out["H3"]["laps"] >= 1.7
    a, b = S["cold", "original"], S["cold", "wall"]
    x = (b.first_interval_end / a.first_interval_end - 1) * 100
    out["H4"] = dict(first_step_ms_before=a.first_step, first_step_ms=b.first_step, end_of_first_interval_percent=x, holds=bool(b.first_step < 5 and abs(x) < 3))
    b = S["cold", "numpy"]
    t, m = (1 - b.first_interval_end / a.first_interval_end) * 100, (1 - b.footprint_mb / a.footprint_mb) * 100
    out["H5"] = dict(time_percent=t, memory_percent=m, holds=bool(t >= 25 and m >= 30))
    e = D["sizes"]["environments"]
    out["H6"] = dict(percent=100 * e["light"]["bytes"] / e["full"]["bytes"], holds=e["light"]["bytes"] <= 0.6 * e["full"]["bytes"])
    r = D["same_recorded"].pivot(index="case", columns="variant", values=["failure", "safe", "outcome"]).dropna(subset=[("failure", "all")])
    n = int(np.logical_or.reduce([r[k]["fast"] != r[k]["all"] for k in ("failure", "safe", "outcome")]).sum())
    out["H7"] = dict(runs=len(r), other_end=n, holds=n == 0)
    q = float(g.loc[("laps", "all", "before"), "step_p99"])
    out["H8"] = dict(p99=q, holds=q >= 1.3)
    return out


def review(D, T, J) -> dict:
    """Checks and expectations of the corrections after the review."""
    c, d, again, e = REVIEW["criteria"], D["differences_again"], D["noise_again"], T["same_recorded"].set_index(["variant", "set"])
    saved = pd.concat([D["same_recorded"], again]).set_index(["case", "variant"])
    x, columns = d.set_index(["case", "variant"]), [k for k in D["same_recorded"] if k not in ("case", "variant")]
    a, b = x[columns], saved.loc[x.index, columns]
    other = int((~((a == b) | (a.isna() & b.isna())).all(axis=1)).sum())
    said, (n, o, p) = D["machine_noise"][-1]["checks"], (e.loc[(v, "all")] for v in ("noise_again", "noise", "all"))
    out = {"replay": dict(runs=len(x), differ=other), "groups": dict(runs=said["sample"], differ=len(said["groups_that_differ"])), "reference": dict(runs=said["runs"], differ=len(said["reference_that_differ"]))}
    for k, v in out.items():
        v.update(limit=c[k], met=v["differ"] <= c[k])
    out["E1"] = dict(runs=int(n.other_end), first=int(o.other_end), numpy=int(p.other_end), holds=bool(n.other_end <= 6))
    out["E2"] = dict(runs=int(n.other_steering), first=int(o.other_steering), numpy=int(p.other_steering), holds=bool(5 <= n.other_steering <= 30))
    out["E3"] = dict(rad=n.steer_off_p99, first=o.steer_off_p99, numpy=p.steer_off_p99, holds=bool(1e-5 <= n.steer_off_p99 <= 5e-5))
    now = dict(criteria=[k for k, v in J["criteria"].items() if not v["met"]], hypotheses=[k for k, v in J["hypotheses"].items() if not v["holds"]])
    out["E4"] = dict(now=now, holds=now == PUBLISHED)
    return out


# ------------------------------------------------------------------------------------------------------------ tables of the report
def report(T, J) -> dict:
    """Every table of docs/phase5a.md with measured numbers in it. tests/test_phase5a.py looks for them there."""
    out, L = {}, T["latency"].set_index(["variant", "kernel", "laps", "what"])
    G, first, second = T["gains"].set_index(["part", "new", "old"]), *(T.get(k, T["starts"]).set_index(["part", "variant", "what"])["median"] for k in ("starts", "starts_again"))
    S = second  # with compiled files (README.md). A run of your own has only one
    ms, f2 = lambda us: f"{us / 1e3:.2f}", lambda x: f"{x:.2f}×"  # noqa: E731
    mb, E, P = lambda b: f"{b / 1e6:,.0f} MB", T["sizes"]["environments"], T["sizes"]["policies"]  # noqa: E731
    kb = lambda d: f"{np.mean([v for k, v in d.items() if k.startswith('arm')]) / 1e3:.0f} kB"  # noqa: E731

    a, b = "before", "all"
    step, interval, lap, real = ({v: L.loc[(v, "rust", "all", w)] for v in (a, b)} for w in ("control step", "control interval", "lap", "times real time"))
    ratio = lambda x, y: f2(x / y)  # noqa: E731
    rows = [["Control step, median", *(f"{ms(step[v]['median'])} ms" for v in (a, b)), ratio(step[a]["median"], step[b]["median"])], ["95th percentile", *(f"{ms(step[v].p95)} ms" for v in (a, b)), ratio(step[a].p95, step[b].p95)],
            ["99th percentile", *(f"{ms(step[v].p99)} ms" for v in (a, b)), ratio(step[a].p99, step[b].p99)], ["largest", *(f"{ms(step[v]['max'])} ms" for v in (a, b)), ratio(step[a]["max"], step[b]["max"])],
            ["Whole control interval, median", *(f"{ms(interval[v]['median'])} ms" for v in (a, b)), ratio(interval[a]["median"], interval[b]["median"])],
            ["A lap of about a minute, median", *(f"{lap[v]['median'] / 1e3:.2f} s" for v in (a, b)), f2(G.loc[("laps", b, a)].lap)], ["Simulated time per computing time", *(f"{real[v]['median']:.0f}×" for v in (a, b)), ratio(real[b]["median"], real[a]["median"])],
            ["First control step of a process", *(f"{S['cold', v, 'first_step']:.1f} ms" for v in (a, b)), f"{S['cold', a, 'first_step'] / S['cold', b, 'first_step']:.0f}×"],
            ["Start of the program to its first command", *(f"{S['cold', v, 'first_command'] / 1e3:.2f} s" for v in (a, b)), ratio(S["cold", a, "first_command"], S["cold", b, "first_command"])],
            ["Memory after a lap", *(f"{S['cold', v, 'footprint_mb']:.0f} MB" for v in (a, b)), f"{100 * (S['cold', b, 'footprint_mb'] / S['cold', a, 'footprint_mb'] - 1):+.0f}%"],
            ["Policy file", kb(P["sb3"]), kb(P["numpy"]), f"{100 * (sum(v for k, v in P['numpy'].items() if k.startswith('arm')) / sum(P['sb3'].values()) - 1):+.0f}%"],
            ["Installation", mb(E["full"]["bytes"]), mb(E["light"]["bytes"]), f"{100 * (E['light']['bytes'] / E['full']['bytes'] - 1):+.0f}%"]]
    out["short"] = md(["", "Before", "All three changes", ""], rows)

    rows = []
    for v in STEADY:
        x, y, w, r = (L.loc[(v, "rust", "all", k)] for k in ("control step", "control interval", "lap", "times real time"))
        rows.append([NAMES[v], f"**{num(x['median'])}**", num(x["mean"]), num(x.p95), num(x.p99), num(x["max"]), num(x.p99_own), num(y["median"]), num(y.p99), f"{w['median'] / 1e3:.2f} s", f"{r['median']:.0f}×"])
    out["latency"] = md(["Rust plant, µs", "Step, median", "mean", "p95", "p99", "largest", "p99 that comes back", "Interval, median", "p99", "Lap, median", "Real time"], rows)

    rows = []
    for new, old in PAIRS:
        g = G.loc[("laps", new, old)]
        rows.append([NAMES[new], NAMES[old], f"**{f2(g.lap)}**", f"{g.lap_smallest:.2f} to {g.lap_largest:.2f}", f"{g.round_smallest:.2f} to {g.round_largest:.2f}", f2(g.step_median), f2(g.step_p95), f2(g.step_p99), f2(g.step_p99_own)])
    out["gains"] = md(["", "against", "Laps", "single laps", "single rounds", "Step, median", "p95", "p99", "p99 that comes back"], rows)

    rows = []
    for v in ("before", "fast", "all"):
        for k, name in (("normal", "friction 1.0"), ("low", "friction 0.65"), ("pushes", "pushes, friction 0.8 and 1.0")):
            x, w = L.loc[(v, "rust", k, "control step")], L.loc[(v, "rust", k, "lap")]
            rows.append([NAMES[v], name, *(num(x[q]) for q in ("median", "p95", "p99", "max")), f"{w['median'] / 1e3:.2f} s"])
    out["kinds"] = md(["Control step, µs", "Laps", "median", "p95", "p99", "largest", "Lap, median"], rows)

    rows = []
    for v in ("before", "all"):
        r, p = ([L.loc[(v, k, w, x)] for x in ("control step", "control interval", "lap")] for k, w in (("rust", "few"), ("python", "all")))
        rows.append([NAMES[v], *(num(x["median"]) for x in (*r[:2], *p[:2])), f"{r[2]['mean'] / 1e3:.2f} s", f"{p[2]['mean'] / 1e3:.2f} s"])
    g = G.loc[("python", "all", "before")]
    rows.append(["", "", "", "", "", "", f"**{f2(g.lap)}**"])
    out["python"] = md(["The four laps driven with both, µs", "Rust plant: step", "interval", "Python plant: step", "interval", "Mean lap, Rust", "Python"], rows)

    rows = []
    for v, where in [*((v, "cold") for v in STARTS), ("all", "light")]:
        x = S[where, v]
        rows.append([NAMES[v] + (", light installation" if where == "light" else ""), num(x.ready), num(x.walls), f"**{x.first_step:.1f}**", f"{x.second_step:.1f}", f"{x.median_step:.2f}", num(x.first_command), num(x.first_interval_end), num(x.lap_end), f"{x.footprint_mb:.0f}", f"{x.rss_mb:.0f}"])
    out["starts"] = md(["ms, median of 10 processes", "Ready to drive", "of it, wall distances", "First step", "second", "median step", "First command", "End of the first interval", "End of the lap", "Memory, MB", "resident, MB"], rows)

    if "starts_again" in T:
        rows = []
        for v, where in [*((v, "cold") for v in STARTS), ("all", "light")]:
            x, y = first[where, v], second[where, v]
            rows.append([NAMES[v] + (", light installation" if where == "light" else ""), num(x.first_command), num(y.first_command), f"{x.first_step:.1f}", f"{y.first_step:.1f}", f"{x.footprint_mb:.0f}", f"{y.footprint_mb:.0f}"])
        out["starts_twice"] = md(["", "First command, ms: timed run", "second run", "First step, ms: timed run", "second run", "Memory, MB: timed run", "second run"], rows)

    rows, by = [], T.get("cold_again", T["cold"]).set_index(["part", "variant", "step"]).ms
    who = [("cold", "before"), ("cold", "all"), ("light", "all"), ("first_ever", "before"), ("first_ever", "all")]
    for n in [*LOADING, "first interval", "second interval", "rest of the lap"]:
        rows.append([n[0].upper() + n[1:], *(num(by.get((p, v, n), np.nan)) for p, v in who)])
    out["cold"] = md(["ms, median", "before", "1 + 2 + 3", "1 + 2 + 3, light", "before, first start ever", "1 + 2 + 3, light, first start ever"], rows + [["**Start to first command**", *(f"**{S[p, v, 'first_command']:,.0f}**" for p, v in who)], ["**Start to end of the lap**", *(f"**{S[p, v, 'lap_end']:,.0f}**" for p, v in who)]])

    p = T["prepare"].groupby("track").median(numeric_only=True)
    out["prepare"] = md(["ms, median of 5", "Load the track", "Wall distances, new track", "again", "Reset of the controller"], [[t, num(x.track_ms), num(x.prepare_new_ms), f"{x.prepare_again_ms:.3f}", f"{x.reset_again_ms:.2f}"] for t, x in p.iterrows()])

    rows, i = [], T["infer"].groupby(["policy", "way"]).median(numeric_only=True)
    A = T["actions"][T["actions"]["where"] == "twelve laps, asked again afterwards"].set_index("policy")
    for s in (0, 1, 2):
        a, b, load = i.loc[(s, "sb3")], i.loc[(s, "numpy")], T["load"][f"policy {s}"]["load_ms"]
        rows.append([str(s), f"{a.median_us:.1f} / {a.p99_us:.1f}", f"{b.median_us:.1f} / {b.p99_us:.1f}", f"{a.median_us / b.median_us:.0f}×", f"{load['sb3']:.1f}", f"{load['numpy']:.2f}", f"{A.loc[s].observations:,.0f}", f"{max(A.loc[s].action_off, A.loc[s].action_off_accel):.1e}"])
    out["infer"] = md(["Policy", "SB3, µs: median / p99", "NumPy", "", "Load again, ms: SB3", "NumPy", "Observations", "Largest difference"], rows)

    rows, x = [], T["breakdown"].set_index(["variant", "part"])
    for n in ["Control interval", "Control step", *GROUPS]:
        rows.append([f"**{n}**" if n.startswith("Control") else n, *(f"{num(x.loc[(v, n)].mean_us)} ({100 * x.loc[(v, n)].share_of_interval:.{0 if x.loc[(v, n)].share_of_interval >= 0.0095 else 1}f}%)" for v in ("before", "fast", "all"))])
    out["breakdown"] = md(["Mean per control interval, µs (share)", *(NAMES[v] for v in ("before", "fast", "all"))], rows)

    rows = []
    for v in ("before", "fast", "all"):
        b = x.loc[v]
        osqp = b.tail_share["OSQP: solve"] + b.tail_share["OSQP: update"]
        rows.append([NAMES[v], num(b.typical_us["Control step"]), num(b.slowest_us["Control step"]), f"{100 * osqp:.0f}%", f"{b.typical_us['iterations of OSQP']:.0f}", f"{b.slowest_us['iterations of OSQP']:.0f}"])
    out["tail"] = md(["", "Typical step, µs", "Slowest 1%, µs", "OSQP's share of the difference", "Iterations, typical", "Iterations, slowest 1%"], rows)

    q = T["paced"].set_index(["variant", "how"])
    out["paced"] = md(["One lap, µs", "Back to back: median", "p99", "In real time: median", "p99", "largest"], [[NAMES[v], *(num(q.loc[(v, h)][k]) for h, k in (("back to back", "median"), ("back to back", "p99"), ("in real time", "median"), ("in real time", "p99"), ("in real time", "max")))] for v in ("before", "all")])

    e, dl = T["sizes"]["environments"], T["sizes"]["downloads"]
    out["sizes"] = md(["", "Full", "Light", "NumPy only"], [["Installed, Mac (measured)", *(mb(e[k]["bytes"]) for k in ("full", "light", "only NumPy"))], ["Packages", *(str(e[k]["packages"]) for k in ("full", "light", "only NumPy"))],
                     *([f"Download, {n} (added up from uv.lock)", mb(dl[f"{s}, full"]["bytes"]), mb(dl[f"{s}, light"]["bytes"]), "–"] for s, n in (("Darwin", "Mac"), ("Linux", "Linux x86-64")))])

    rows, l, r = [], T["same_laps"].set_index(["variant", "residual"]), T["same_recorded"].set_index(["variant", "set"])
    for v in ("fast", "wall", "default", "numpy", "all"):
        for w in ("without", "with"):
            if (v, w) in l.index:
                y = l.loc[(v, w)]
                rows.append([NAMES[v], f"12 laps {'with each policy' if w == 'with' else 'without the residual'}", f"{y.same_bits:.0f} of {y.laps:.0f}", f"{y.other_outcome + y.other_safe + y.other_lap_time + y.other_solver_failures:.0f}", *(f"{y[k]:.1e}" if y[k] else "0" for k in ("steer_off", "position_off"))])
    noises = {"noise": "1, with noise in SB3's action, first run", "noise_again": "1, with noise, each run its own"}
    for v in ("fast", "all", *(v for v in noises if (v, "all") in r.index)):
        for w, n in (("failed", "recorded runs that failed"), ("close", "recorded runs that came close")):
            y = r.loc[(v, w)]
            rows.append([{**NAMES, **noises}[v], n, f"{y.same_bits:,.0f} of {y.runs:,.0f}", f"{y.other_end:.0f}", *(f"{y[f'{k}_max']:.1e}" if y[f"{k}_max"] else "0" for k in ("steer_off", "position_off"))])
    out["same"] = md(["Against SlipMPC and SB3", "Compared", "Same to the last bit", "Other ending, verdict or lap time", "Largest steering difference, rad", "Largest distance, m"], rows)

    if "differences" in T:
        kinds = dict(outcome="Outcome, or kind of failure", verdict="Safety verdict", solver_failures="Solver failures", steps="Number of control steps", end_time="Time at the end", lap_time="Lap time", steering=f"A steering command, by more than {REVIEW['different']['steering_rad']:.0e} rad")
        who = {"fast": "FastSlipMPC", "all": "with NumPy", "noise": "with noise, first run", "noise_again": "with noise, each run its own"}
        rows = [[name, *(f"{r.loc[(v, 'all')][f'other_{k}']:.0f}" for v in who)] for k, name in kinds.items()] + [["**At least one of them**", *(f"**{r.loc[(v, 'all')].different:.0f}**" for v in who)]]
        out["different"] = md(["Recorded runs that differ from SB3 in", *(f"{n}, of {r.loc[(v, 'all')].runs:,.0f}" for v, n in who.items())], rows)

        rows, y = [], T["differences"].set_index(["case", "variant"])
        end = lambda x: f"{ENDS.get(x.failure, x.failure)}, {x.time_s:.2f} s"  # noqa: E731
        for case in sorted(y.index.unique("case"), key=lambda k: -y.loc[(k, "all"), "steer_off"]):
            o, a, n = (y.loc[(case, v)] for v in ("original", "all", "noise_again"))
            by = set_apart(a)
            rows.append([case, f"{o.track}{', reverse' if o.direction == 'reverse' else ''}", o.controller.partition(":")[2], end(o), end(a) if end(a) != end(o) else "the same", f"{a.steer_off:.1e}", f"{n.steer_off:.1e}", f"{a.position_off:.1e}", f"{max(o.beta_max, o.beta_end):.2f}", by])
        out["differences"] = md(["Recorded run", "Track", "Policy", "End with SB3", "with NumPy", "Largest steering difference, rad", "the same with noise of its own", "Largest distance, m", "Largest slip angle, rad", "Set apart by"], rows)

        w = J["review"]
        out["review"] = md(["", "Expected", "Measured", ""], [
            ["Runs looked at again that are not those of the comparisons", "0", f"{w['replay']['differ']} of {w['replay']['runs']}", "met" if w["replay"]["met"] else "**not met**"],
            ["Runs that come out differently when driven alone, in another order", "0", f"{w['groups']['differ']} of {w['groups']['runs']}", "met" if w["groups"]["met"] else "**not met**"],
            ["Runs without noise that are not those of the first run", "0", f"{w['reference']['differ']} of {w['reference']['runs']:,}", "met" if w["reference"]["met"] else "**not met**"],
            *([k, REVIEW["expected"][k], v, "holds" if w[k]["holds"] else "**does not hold**"] for k, v in dict(E1=f"{w['E1']['runs']}", E2=f"{w['E2']['runs']}", E3=f"{w['E3']['rad']:.1e} rad", E4="none changes" if w["E4"]["holds"] else "changed").items())])

    c, h, met = J["criteria"], J["hypotheses"], lambda v: "met" if v["met"] else "**not met**"  # noqa: E731
    n = {v: int(T["same_laps"][T["same_laps"].variant.isin(v)].laps.sum()) for v in (("fast",), ("wall", "default"))}
    p, i = c["policy_recorded_percent"], c["interface_percent"]
    again, w = J.get("starts_again"), T["spread"].assign(real=T["spread"].part == "paced").groupby("real").spread_percent.max()
    steps = lambda d: (lambda x: f"{min(x):.1f} to {max(x):.1f} ms")([v for k, v in d.items() if "," in k])  # noqa: E731
    out["criteria"] = md(["Criterion", "Limit", "Found", ""], [
        ["FastSlipMPC against SlipMPC: laps and runs that are not the same to the last bit", "0", f"{c['mpc']['laps']} of {n[('fast',)]} laps, {c['mpc']['recorded']} of {r.loc[('fast', 'all')].runs:,.0f} recorded runs, {c['mpc']['phase1']} of the 352 laps of Phase I", met(c["mpc"])],
        ["Wall distances early: distances and laps that are not the same to the last bit", "0", f"{c['wall']['tables']} of {c['wall']['of']} tracks and lines, {c['wall']['laps']} of {n[('wall', 'default')]} laps", met(c["wall"])],
        ["Largest difference between an action of NumPy and of SB3", f"{c['policy_action']['limit']:.0e}", f"{max(c['policy_action']['steering'], c['policy_action']['acceleration']):.1e} in {c['policy_action']['observations']:,.0f} comparisons", met(c["policy_action"])],
        ["NumPy: laps with another outcome, verdict, number of solver failures or lap time", "0 of 36", f"{c['policy_laps']['numpy']} with SlipMPC, {c['policy_laps']['all']} with FastSlipMPC", met(c["policy_laps"])],
        ["NumPy: recorded runs with another outcome or safety verdict", f"{p['limit']}%", f"{p['other_end']} of {p['runs']:,.0f} ({p['percent']:.2f}%)", met(p)],
        ["The new code with the old parts takes longer than the old code by", f"{i['limit']:.0f}%", f"{i['median_step_percent']:+.1f}% (median step), {i['laps_percent']:+.1f}% (laps)", met(i)],
        ["First control step of a process with the wall distances early", f"{c['first_step_ms']['limit']:.0f} ms", steps(c["first_step_ms"]) + (f"; second run {steps(again['first_step_ms'])}" if again else ""), met(c["first_step_ms"])],
        ["Median step, slowest against fastest process of a variant", f"{c['spread_percent']['limit']:.0f}%", f"{w[False]:.1f}% back to back, {w[True]:.0f}% in real time", met(c["spread_percent"]) if c["spread_percent"]["met"] or w[False] > c["spread_percent"]["limit"] else "met back to back, **not met** in real time"]])
    x = lambda v: f"{v:.2f} times"  # noqa: E731
    h4 = lambda h: f"{h['first_step_ms']:.1f} instead of {h['first_step_ms_before']:.1f} ms, end of the first interval {h['end_of_first_interval_percent']:+.2f}%"  # noqa: E731
    h5 = lambda h: f"time {-h['time_percent']:+.0f}%, memory {-h['memory_percent']:+.0f}%"  # noqa: E731
    found = dict(H1=x(h["H1"]["laps"]), H2=x(h["H2"]["laps"]), H3=x(h["H3"]["laps"]), H4=h4(h["H4"]) + (f". Second run: {h4(again['H4'])}" if again else ""),
                 H5=h5(h["H5"]) + (f". Second run: {h5(again['H5'])}" if again else ""), H6=f"{h['H6']['percent']:.0f}%", H7=f"{h['H7']['other_end']} of {h['H7']['runs']:,.0f}", H8=x(h["H8"]["p99"]))
    out["hypotheses"] = md(["", "Expected", "Measured", ""], [[k, C["hypotheses"][k]["claim"], found[k], "holds" if h[k]["holds"] else "**does not hold**"] for k in C["hypotheses"]])
    return out


def everything(D) -> tuple[dict, dict, dict]:
    """(tables, verdicts, tables of the report as Markdown)."""
    by, sums = cold(D["cold"])
    rec, others = same_recorded(D)
    T = dict(latency=latency(D), spread=spread(D), gains=gains(D), breakdown=breakdown(D), paced=paced(D), cold=by, starts=sums, same_laps=same_laps(D), same_recorded=rec, other_endings=others, actions=actions(D), prepare=D["prepare"], infer=D["infer"])
    J = dict(criteria=checks(D, T), hypotheses=hypotheses(D, T))
    if "cold_again" in D:
        T["cold_again"], T["starts_again"] = cold(D["cold_again"])
        t = {**T, "starts": T["starts_again"]}
        J["starts_again"] = {**{k: v for k, v in checks(D, t).items() if k == "first_step_ms"}, **{k: v for k, v in hypotheses(D, t).items() if k in ("H4", "H5")}}
    if "differences_again" in D and "noise_again" in D:  # of afterwards.py and noise.py, after the review. "differences" is the first version, kept as it was
        T["differences"], J["review"] = D["differences_again"], review(D, T, J)
    T.update(sizes=D["sizes"], load=D["load"])
    return T, J, report(T, J)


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
            if isinstance(t, pd.DataFrame) and name not in ("prepare", "infer", "differences"):
                t.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
        (out / "checks.json").write_text(json.dumps(J, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
