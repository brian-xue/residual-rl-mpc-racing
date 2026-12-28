"""Tables of docs/performance_baseline.md, from the raw results of bench.py.

    PYTHONPATH=. uv run python results/performance/analysis.py                            # raw/ -> tables/
    PYTHONPATH=. uv run python results/performance/analysis.py --raw runs/performance     # a run of your own, printed only

The rules for the criteria and the hypotheses are those of configs/performance.yaml. Two kinds of numbers, never mixed in one table without saying so:
measured ones, and PROJECTIONS: the measured steps with something taken out, to see what a change could bring at most.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd
import yaml

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = yaml.safe_load((ROOT / "configs/performance.yaml").read_text())
US = 125 / 3 / 1000  # [us] per tick of the clock
CONTROLLERS = list(C["controllers"])
MPC = ["mpc/state", "mpc/delay", "mpc/warm", "mpc/preview", "mpc/dynamics", "mpc/vectors", "mpc/matrix", "mpc/update", "mpc/solve", "mpc/result"]
RL = ["rl/view", "rl/observation", "rl/predict", "rl/residual"]
STEP = ["act/enter", *MPC, "act/command", *RL]  # the control step: what pilot.closedloop logs as act_ms
REST = ["loop", "plan/observe", "plan/record", "apply"]
INTERVAL = [*STEP, *REST, "plant"]  # one control interval of the simulation. "probe" belongs to the benchmark and is left out
SOLVER = ["osqp_solve_time", "osqp_polish_time", "osqp_update_time", "osqp_run_time"]
KEY = ["part", "controller", "kernel", "round", "scenario", "tier"]
kind = lambda s: s.str.split().str[-1]  # noqa: E731, normal, low or pushes

# the tree of the report: (level, name, stages). A name with ">" is inside the one before it and comes from the deep tier: (stage, marks inside)
TREE = [
    (0, "Control interval", INTERVAL),
    (1, "Control step", STEP),
    (2, "MPC", MPC),
    (3, "Delay compensation", ["mpc/delay"]),
    (3, "Reference preview, warm start, state", ["mpc/state", "mpc/warm", "mpc/preview"]),
    (3, "Linearise and discretise 20 stages", ["mpc/dynamics"]),
    (4, "> model evaluations for the differences", ("mpc/dynamics", ["disc/base", "disc/model"])),
    (4, "> copies for the differences", ("mpc/dynamics", ["disc/copy"])),
    (4, "> affine system", ("mpc/dynamics", ["disc/affine"])),
    (4, "> ZOH: augmented matrix, exponential", ("mpc/dynamics", ["disc/augment", "disc/expm", "disc/slice"])),
    (4, "> stage matrices, loop", ("mpc/dynamics", ["dyn/stage", "dyn/loop", "own"])),
    (3, "QP: bounds, cost, constraint matrix", ["mpc/vectors", "mpc/matrix"]),
    (3, "OSQP update", ["mpc/update"]),
    (4, "> read the entries of the matrix", ("mpc/update", ["own"])),
    (4, "> native: scale and factorise", ("mpc/update", ["osqp/update_mat", "osqp/update_vec"])),
    (4, "> Python wrapper", ("mpc/update", ["osqp/update"])),
    (3, "OSQP solve", ["mpc/solve"]),
    (4, "> native: iterations", ("solver", "osqp_solve_time")),
    (4, "> native: polishing", ("solver", "osqp_polish_time")),
    (4, "> Python wrapper", ("solver", None)),
    (3, "Read the solution", ["mpc/result"]),
    (2, "Residual", RL),
    (3, "Observation", ["rl/view", "rl/observation"]),
    (3, "Network (SB3 predict)", ["rl/predict"]),
    (3, "Clip, scale, add", ["rl/residual"]),
    (2, "Command", ["act/enter", "act/command"]),
    (1, "Plant, 5 physics steps", ["plant"]),
    (1, "Simulation loop, log", REST),
]


def read(raw: pathlib.Path) -> dict:
    """All raw tables. Times of steps and stages in us."""
    D = {f.name.split(".")[0]: pd.read_csv(f) for f in sorted(raw.glob("*.csv*"))}
    D |= {f.stem: json.loads(f.read_text()) for f in sorted(raw.glob("*.json"))}
    D["steps"][["act", "solve"]] *= US
    s = D["stages"]
    s[[*INTERVAL, "probe", *[c for c in s if c.startswith("osqp_") and c.endswith("_time")]]] *= US
    s["step_us"], s["interval_us"] = s[STEP].sum(axis=1), s[INTERVAL].sum(axis=1)
    s["mpc_us"], s["rl_us"] = s[MPC].sum(axis=1), s[RL].sum(axis=1)
    return D


def main_part(D, controller=None, first=False) -> pd.DataFrame:
    """Steps of the 12 laps with the Rust plant and marks (tier stages). Without the first step of a lap, in which OSQP is set up."""
    s = D["stages"]
    s = s[(s.part == "laps") & (first | (s.step > 0))]
    return s if controller is None else s[s.controller == controller]


def own(D, controller, first=False) -> pd.DataFrame:
    """The program without the machine: every step of the 12 laps once, each time as the median over the five processes."""
    s = main_part(D, controller, first)
    m = s.groupby(["scenario", "step"])[[c for c in s.select_dtypes("number") if c not in ("round", "step")]].median().reset_index()
    return m.assign(step_us=s.groupby(["scenario", "step"]).step_us.median().to_numpy())


def limits_of(D, controller) -> pd.DataFrame:
    """Which limits of its QP a step touches, and whether the solution without any limits keeps them (afterwards.py). Index: scenario, step."""
    f = D["limits"]
    return f[f.residual == controller.endswith("rl")].set_index(["scenario", "step"]).assign(free=lambda d: d.beyond_without_limits <= 1e-9)


def stats(x) -> dict:
    x = np.asarray(x, float)
    if not len(x):
        return dict(n=0, **dict.fromkeys(("mean", "sd", "median", "p95", "p99", "p999", "max"), np.nan))
    q = np.percentile(x, [50, 95, 99, 99.9])
    return dict(n=len(x), mean=x.mean(), sd=x.std(), median=q[0], p95=q[1], p99=q[2], p999=q[3], max=x.max())


def typical(s) -> pd.DataFrame:
    """The steps in the middle: between the 45th and the 55th percentile of step time."""
    a, b = np.percentile(s.step_us, [45, 55])
    return s[s.step_us.between(a, b)]


# --------------------------------------------------------------------------------------------------------------------- latency
def latency(D) -> pd.DataFrame:
    """Step (production's own timer, nothing added), interval (with marks) and lap, by controller, kernel and kind of lap."""
    rows, st, sg, laps = [], D["steps"], D["stages"], D["laps"]
    for c in CONTROLLERS:
        for part, kernel in (("laps", "rust"), ("python", "python")):
            a = st[(st.part == part) & (st.controller == c) & (st.tier == "off") & (st.step > 0)]
            b = sg[(sg.part == {"laps": "laps", "python": "python_stages"}[part]) & (sg.controller == c) & (sg.tier == "stages") & (sg.step > 0)]  # python_stages: afterwards.py
            w = laps[(laps.part == part) & (laps.controller == c) & (laps.tier == "off")]
            for laps_of in ("all", *(("normal", "low", "pushes") if part == "laps" else ()), "few"):
                pick = lambda d: d if laps_of == "all" else d[d.scenario.isin(C["few"])] if laps_of == "few" else d[kind(d.scenario) == laps_of]  # noqa: B023, E731
                who = dict(controller=c, kernel=kernel, laps=laps_of)
                mine = pick(a).groupby(["scenario", "step"]).act.median()  # over the processes
                rows.append({**who, "what": "control step", "unit": "us", **stats(pick(a).act), "p99_own": np.percentile(mine, 99) if len(mine) else np.nan, "max_own": mine.max(), "over_10_ms": int((pick(a).act > 1e4).sum()), "over_50_ms": int((pick(a).act > 5e4).sum())})
                rows.append({**who, "what": "control interval", "unit": "us", **stats(pick(b).interval_us)})
                rows.append({**who, "what": "lap", "unit": "ms", **stats(pick(w).wall_ms)})
    return pd.DataFrame(rows)


def laps_table(D) -> pd.DataFrame:
    """Wall time of whole laps, nothing added: median over the processes, smallest and largest."""
    w = D["laps"][(D["laps"].tier == "off") & D["laps"].part.isin(["laps", "python"])]
    g = w.groupby(["scenario", "controller", "kernel"])
    out = g.agg(wall_ms=("wall_ms", "median"), wall_ms_min=("wall_ms", "min"), wall_ms_max=("wall_ms", "max"), processes=("wall_ms", "size"), lap_time=("lap_time", "first"), intervals=("intervals", "first")).reset_index()
    return out.assign(times_real_time=out.lap_time * 1e3 / out.wall_ms, us_per_interval=out.wall_ms * 1e3 / out.intervals)


# ------------------------------------------------------------------------------------------------------------------- breakdown
def inside(D, tier) -> pd.DataFrame:
    """Mean time per interval inside the stages, from the tiers with more marks, the marks themselves taken off. "own": what is left of a stage around them."""
    laps, d, s = D["laps"], D["deep"], D["stages"]
    laps = laps[(laps.tier == tier) & laps.part.isin(["deep", "python"])]
    per_mark, out = laps.mark_ns.median() / 1e3, []
    for (c, k), g in laps.groupby(["controller", "kernel"]):
        n = g.intervals.sum()
        x = d[(d.tier == tier) & (d.controller == c) & (d.kernel == k)]
        x = x.assign(us=x.ns_mean * x.intervals / 1e3, m=x.marks * x.intervals).groupby(["stage", "inside"])[["us", "m"]].sum() / n
        own = s[(s.tier == tier) & (s.controller == c) & (s.kernel == k)][INTERVAL].mean()
        stages = sorted({a for a, _ in x.index})
        rows = [(a, b, v.us - v.m * per_mark, v.m, v.us) for (a, b), v in x.iterrows()] + [(a, "own", own[a] - per_mark, 1.0, own[a]) for a in stages]
        r = pd.DataFrame(rows, columns=["stage", "inside", "us", "marks", "us_with_marks"])
        r["share_of_stage"] = r.us / r.groupby("stage").us.transform("sum")
        out.append(r.assign(controller=c, kernel=k, tier=tier))
    return pd.concat(out, ignore_index=True)


def breakdown(D, deep) -> pd.DataFrame:
    """The tree of the report for every controller, all 12 laps, Rust plant. Lines with ">": the stage's mean, split as in the deep tier (or by OSQP's own clock)."""
    rows = []
    for c in CONTROLLERS:
        s = main_part(D, c)
        t, total = typical(s), s.interval_us.mean()
        for level, name, what in TREE:
            if isinstance(what, tuple) and what[0] == "solver":
                x = s[what[1]] if what[1] else s["mpc/solve"] - s.osqp_solve_time - s.osqp_polish_time
                y = t[what[1]] if what[1] else t["mpc/solve"] - t.osqp_solve_time - t.osqp_polish_time
            elif isinstance(what, tuple):
                share = deep[(deep.controller == c) & (deep.stage == what[0]) & deep.inside.isin(what[1])].share_of_stage.sum()
                x, y = s[what[0]] * share, t[what[0]] * share
            else:
                x, y = s[what].sum(axis=1), t[what].sum(axis=1)
            v = stats(x)
            if isinstance(what, tuple) and what[0] != "solver":
                v |= dict(median=np.nan, p95=np.nan, p99=np.nan, p999=np.nan, max=np.nan, sd=np.nan)  # only the mean is split
            rows.append(dict(controller=c, level=level, name=name, share_of_interval=v["mean"] / total, share_of_step=v["mean"] / s.step_us.mean() if level > 1 or name == "Control step" else np.nan, typical_step=y.mean(), **v))
    return pd.DataFrame(rows)


def plant(D) -> pd.DataFrame:
    """The Python plant from the inside, and the Rust plant next to it."""
    p = inside(D, "plant")
    return p[p.stage == "plant"].drop(columns=["stage", "share_of_stage"]).assign(share=lambda d: d.us / d.groupby("controller").us.transform("sum"))


# ------------------------------------------------------------------------------------------------------------ tail, iterations
GROUPS = {"OSQP solve": ["mpc/solve"], "OSQP update": ["mpc/update"], "Linearise, discretise": ["mpc/dynamics"], "QP matrix and vectors": ["mpc/vectors", "mpc/matrix"], "Delay compensation": ["mpc/delay"],
          "Preview, warm start, rest of the MPC": ["mpc/state", "mpc/warm", "mpc/preview", "mpc/result", "act/enter", "act/command"], "Residual": RL}


def tail(D) -> pd.DataFrame:
    """The slowest 1% of the steps against the typical step. "measured": of all measurements, as the rule for H3 says. "own": of the medians over the processes."""
    rows = []
    for of, get in (("measured", main_part), ("own", own)):
        for c in CONTROLLERS:
            s = get(D, c)
            slow, t = s[s.step_us > np.percentile(s.step_us, 99)], typical(s)
            more = slow.step_us.mean() - t.step_us.mean()
            for name, cols in {**GROUPS, "Control step": ["step_us"]}.items():
                a, b, m = (d[cols].sum(axis=1).mean() for d in (t, slow, s))
                rows.append(dict(of=of, controller=c, group=name, mean=m, mean_share=m / s.step_us.mean(), typical=a, typical_share=a / t.step_us.mean(), slowest=b, excess_share=(b - a) / more))
    return pd.DataFrame(rows)


def iterations(D) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step and solver time by number of iterations, and a straight line through OSQP's own times. Every step once, as the median over the processes."""
    rows, fits = [], []
    edges = [0, 25, 50, 75, 100, 200, 500, 1e9]
    for c in CONTROLLERS:
        s = own(D, c).join(limits_of(D, c)[["free", "slip", "steps", "changed", "pushed_before_s", "iterations"]], on=["scenario", "step"])
        assert (s.osqp_iter == s.iterations).all()  # the laps of afterwards.py are the same laps
        p99 = np.percentile(s.step_us, 99)
        for a, b in zip(edges, edges[1:]):
            g = s[(s.osqp_iter > a) & (s.osqp_iter <= b)]
            if len(g):
                rows.append(dict(controller=c, iterations=f"{int(b)}" if b <= 100 else f"{int(a) + 25} to {int(b)}" if b < 1e9 else f"more than {int(a)}", steps=len(g), share=len(g) / len(s), step_median=g.step_us.median(), step_max=g.step_us.max(), native_solve_median=g.osqp_solve_time.median(),
                                 rho_updates=g.osqp_rho_updates.mean(), share_in_slowest_1_percent=(g.step_us > p99).mean(), share_of_slowest_1_percent=(g.step_us > p99).sum() / (s.step_us > p99).sum(),
                                 no_limit_matters=g.free.mean(), slip_angle_at_limit=(g.slip > 0).mean(), steering_step_at_limit=(g.steps > 0).mean(), other_limits_than_before=(g.changed > 0).mean(), pushed_in_last_half_second=(g.pushed_before_s < 0.5 - 1e-9).mean()))
        X = np.c_[np.ones(len(s)), s.osqp_iter, s.osqp_rho_updates]
        k, *_ = np.linalg.lstsq(X, s.osqp_solve_time, rcond=None)
        left = s.osqp_solve_time - X @ k
        slow = s[s.step_us > p99]
        fits.append(dict(controller=c, us_fixed=k[0], us_per_iteration=k[1], us_per_new_step_size=k[2], r2=1 - left.var() / s.osqp_solve_time.var(), corr_step_iterations=np.corrcoef(s.step_us, s.osqp_iter)[0, 1], iterations_mean=s.osqp_iter.mean(), iterations_median=s.osqp_iter.median(),
                         iterations_p95=np.percentile(s.osqp_iter, 95), iterations_p99=np.percentile(s.osqp_iter, 99), iterations_max=s.osqp_iter.max(), iterations_median_slowest=slow.osqp_iter.median(), slowest_with_pushes=(kind(slow.scenario) == "pushes").mean(), p99=p99, polish_median=s.osqp_polish_time.median(),
                         not_solved=int((s.osqp_status_val != 1).sum()), not_polished=float((s.osqp_status_polish != 1).mean())))
    return pd.DataFrame(rows), pd.DataFrame(fits)


def limits(D) -> pd.DataFrame:
    """In how many steps no limit matters, and how far the driven command is from the exact solution of its QP. With the first steps of the laps."""
    d = D["limits"].assign(kind=lambda d: kind(d.scenario), free=lambda d: d.beyond_without_limits <= 1e-9)
    rows = []
    for (r, k), g in [((r, k), g) for r, a in d.groupby("residual") for k, g in [*a.groupby("kind", sort=False), ("all", a)]]:
        ok = g[g.polished == 1]
        rows.append(dict(residual=r, laps=k, steps=len(g), no_limit_matters=g.free.mean(), not_polished=int((g.polished != 1).sum()), steering_off_max=g.steering_off.max(), steering_off_max_polished=ok.steering_off.max(), acceleration_off_max=g.acceleration_off.max(), acceleration_off_max_polished=ok.acceleration_off.max(), exact_error_max=g.exact_error.max()))
    return pd.DataFrame(rows)


def repeats(D) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every step was measured in several processes. What comes back belongs to the program, what does not to the machine."""
    rows, top = [], []
    gc_ = D["collections"]
    gc_ = gc_[gc_.part == "laps"].groupby(["controller", "round", "scenario", "interval"]).ms.sum()
    for c in CONTROLLERS:
        s = main_part(D, c)
        m = s.groupby(["scenario", "step"]).step_us.transform("median")
        every = s.groupby(["scenario", "step"]).step_us.median()
        limit, cut = np.percentile(every, 99), np.percentile(s.step_us, 99.9)
        slow = s[s.step_us > cut].assign(own_median=m)
        back = slow.own_median > limit
        jitter = s.step_us - m
        rows.append(dict(controller=c, measurements=len(s), steps=len(every), slowest=len(slow), come_back=int(back.sum()), come_back_share=back.mean(), jitter_p50=jitter.abs().median(), jitter_p95=np.percentile(jitter, 95), jitter_p99=np.percentile(jitter, 99), jitter_max=jitter.max(),
                         p99_measured=np.percentile(s.step_us, 99), p99_of_medians=limit, max_measured=s.step_us.max(), max_of_medians=every.max(), efficiency_core=float((s.core < 6).mean())))
        k = slow.sort_values("step_us", ascending=False).head(12)
        top.append(k[["controller", "scenario", "round", "step", "step_us", "own_median", "osqp_iter", "core"]].assign(collection_ms=[gc_.get((c, r, n, i), 0.0) for r, n, i in zip(k["round"], k.scenario, k.step)]))
    return pd.DataFrame(rows), pd.concat(top)


# --------------------------------------------------------------------------------------------------------- checks of the method
def overhead(D) -> pd.DataFrame:
    """What the marks cost: laps with them against laps without, in pairs from the same process."""
    w = D["laps"][D["laps"].part.isin(["laps", "deep", "python"])]
    p = w.pivot_table(index=["part", "controller", "kernel", "round", "scenario"], columns="tier", values="wall_ms")
    st = D["steps"][D["steps"].step > 0]
    rows = []
    for (part, c), g in p.groupby(level=["part", "controller"]):
        tier = {"laps": "stages", "deep": "deep", "python": "plant"}[part]
        r = (g[tier] / g["off"] - 1) * 100
        a = st[(st.part == part) & (st.controller == c)].groupby("tier").act.median()
        rows.append(dict(tier=tier, controller=c, pairs=len(r), lap_percent=r.median(), lap_percent_p25=r.quantile(0.25), lap_percent_p75=r.quantile(0.75), median_step_percent=(a[tier] / a["off"] - 1) * 100))
    return pd.DataFrame(rows)


def reference(D) -> pd.DataFrame:
    """The laps without pushes against baselines/phase1/reference_laps.csv."""
    ref = pd.read_csv(ROOT / "baselines/phase1/reference_laps.csv")
    ref = ref[(ref.a_lat == C["a_lat"]) & (ref[["ey0", "epsi0", "dv0"]] == 0).all(axis=1)]
    ref = ref[ref.start_s == ref.groupby("track").start_s.transform("min")]  # the first of the standard starts
    w = D["laps"][(D["laps"].part == "laps") & (kind(D["laps"].scenario) != "pushes")].drop_duplicates(["controller", "scenario"])
    rows = []
    for _, x in w.iterrows():
        track, how = x.scenario.split()
        name = "slip-rl" if x.controller.endswith("rl") else "slip-mpc"
        r = ref[ref.controller.str.startswith(name) & (ref.track == track) & np.isclose(ref.mu_scale, C[how]["mu_scale"])]
        r = r[r.controller.isin([name, f"{name}:{C['policy']}"])]
        cols = ["lap_time", "max_ey", "rms_ey", "vmax", "beta_max", "dsteer_rms"]
        same = len(r) == 1 and r.outcome.iloc[0] == x.outcome and bool(r.safe.iloc[0]) == bool(x.safe) and all(float(f"{r[k].iloc[0]:.6g}") == x[k] for k in cols)
        rows.append(dict(controller=x.controller, scenario=x.scenario, found=len(r), same=same))
    return pd.DataFrame(rows)


def checks(D, over, ref) -> dict:
    """The criteria of configs/performance.yaml."""
    K, w, out = C["criteria"], D["laps"], {}
    same = w.assign(residual=w.controller.str.endswith("rl")).groupby(["scenario", "residual"]).digest.nunique()
    out["same_laps"] = dict(laps=len(w), different_laps=int(len(same)), all_the_same=bool((same == 1).all()), reference_laps=len(ref), equal_to_reference=int(ref.same.sum()), holds=bool((same == 1).all() and ref.same.all()))
    m = over.groupby("tier").lap_percent.agg(["median", "max"])
    out["overhead_percent"] = {t: dict(median=m["median"][t], largest_controller=m["max"][t], limit=x, holds=bool(m["max"][t] <= x)) for t, x in K["overhead_percent"].items()}
    s = main_part(D)
    a = D["steps"]
    a = a[(a.part == "laps") & (a.tier == "stages") & (a.step > 0)]
    left = a.act.sum() - s.step_us.sum() - s.probe.sum()
    out["unattributed_percent"] = dict(value=100 * left / a.act.sum(), limit=K["unattributed_percent"], holds=bool(abs(100 * left / a.act.sum()) <= K["unattributed_percent"]))
    o = D["steps"]
    o = o[(o.part == "laps") & (o.tier == "off") & (o.step > 0)].groupby(["controller", "round"]).act.median().groupby("controller").agg(["min", "max"])
    spread = (o["max"] / o["min"] - 1) * 100
    out["spread_percent"] = {**{c: float(spread[c]) for c in CONTROLLERS}, "limit": K["spread_percent"], "holds": bool((spread <= K["spread_percent"]).all())}
    g = D["infer_agreement"]
    g = g[(g.inputs == "driving")].groupby("way").max_difference.max()
    out["policy_action"] = {**{k: float(v) for k, v in g.items()}, "limit": K["policy_action"], "holds": bool((g <= K["policy_action"]).all())}
    q = w.background_cores
    out["machine"] = dict(background_cores_median=q.median(), background_cores_max=q.max(), laps_above_limit=int((q > C["quiet"]["flag_above_cores"]).sum()), laps=len(w), fixed_work_ms_median=w.fixed_work_ms.median(), fixed_work_ms_max=w.fixed_work_ms.max(),
                          steps_on_efficiency_cores=int((D["stages"].core < 6).sum()), steps=len(D["stages"]), cpu_over_wall=float((w[w.part != "paced"].cpu_ms.sum() / w[w.part != "paced"].wall_ms.sum())))
    return out


def hypotheses(D, tails, back, paced) -> dict:
    """The rules of configs/performance.yaml, as they were written before the run."""
    T = {c: typical(main_part(D, c)) for c in CONTROLLERS}
    share = lambda c, cols: float(T[c][cols].sum(axis=1).mean() / T[c].step_us.mean())  # noqa: E731
    out = {}
    for h, cs, col, limit in (("H1", ("slip", "slip_rl"), "mpc/dynamics", 0.4), ("H2", ("fast", "fast_rl"), "mpc/solve", 0.5)):
        v = {c: share(c, [col]) for c in cs}
        largest = all(max(STEP, key=lambda k: share(c, [k])) == col for c in cs)  # noqa: B023
        out[h] = dict(**v, largest_stage=largest, holds=bool(largest and min(v.values()) >= limit))
    e = tails[tails.group.isin(["OSQP solve", "OSQP update"])].groupby(["of", "controller"]).excess_share.sum()
    out["H3"] = dict(**{c: float(e["measured", c]) for c in CONTROLLERS}, holds=bool((e["measured"] >= 0.8).all()), afterwards_of_the_medians={c: float(e["own", c]) for c in CONTROLLERS})
    v = {c: share(c, RL) for c in ("slip_rl", "fast_rl")}
    out["H4"] = dict(**v, holds=bool(v["slip_rl"] < 0.1 and v["fast_rl"] < 0.2))
    s, r = D["stages"], {}
    for name, part, tier in (("rust", "laps", "stages"), ("python", "python", "plant")):
        g = s[(s.part == part) & (s.tier == tier)]
        if name == "python":  # the marks inside the plant leave only the rest in the column "plant"
            p = inside(D, "plant")
            total = p[p.stage == "plant"].groupby("controller").us.sum()
            r[name] = {c: float(total[c] / (g[g.controller == c][[x for x in INTERVAL if x != "plant"]].sum(axis=1).mean() + total[c])) for c in CONTROLLERS}
        else:
            r[name] = {c: float(g[g.controller == c].plant.mean() / g[g.controller == c].interval_us.mean()) for c in CONTROLLERS}
    out["H5"] = dict(**r, holds=bool(max(r["rust"].values()) < 0.02 and min(r["python"].values()) > 0.2))
    n = float(back.come_back.sum() / back.slowest.sum())
    out["H6"] = dict(**{r.controller: float(r.come_back_share) for r in back.itertuples()}, all=n, holds=bool(n < 0.5))
    out["H7"] = dict(**{r.controller: float(r.ratio) for r in paced.itertuples()}, holds=bool(paced.ratio.between(1, 2, inclusive="neither").all()))
    return {k: dict(claim=C["hypotheses"][k]["claim"], **v) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------- other settings, other parts
def paced_table(D) -> pd.DataFrame:
    s, w, rows = D["stages"], D["laps"], []
    for c in C["paced_controllers"]:
        a = s[(s.part == "paced") & (s.controller == c) & (s.step > 0)]
        b = main_part(D, c)
        b = b[b.scenario == "Spielberg pushes"]
        p = w[(w.part == "paced") & (w.controller == c)]
        rows.append(dict(controller=c, steps=len(a), median=a.step_us.median(), median_back_to_back=b.step_us.median(), ratio=a.step_us.median() / b.step_us.median(), p99=np.percentile(a.step_us, 99), p99_back_to_back=np.percentile(b.step_us, 99), max=a.step_us.max(), max_back_to_back=b.step_us.max(),
                         rl_ratio=a.rl_us.median() / b.rl_us.median(), solve_ratio=a["mpc/solve"].median() / b["mpc/solve"].median(), dynamics_ratio=a["mpc/dynamics"].median() / b["mpc/dynamics"].median(), late_ms_median=p.late_ms_median.median(), late_ms_max=p.late_ms_max.max()))
    return pd.DataFrame(rows)


def real_time(D) -> pd.DataFrame:
    """Added after the plan (afterwards.py): laps in real time with four ways to wait, without the first step."""
    d = D["realtime"]
    d = d[d.step > 0].assign(end_ms=lambda d: d.late_ms + d.step_us / 1e3)  # after the begin of its 50 ms
    g = d.groupby(["controller", "scenario", "wait"], sort=False)
    return pd.DataFrame({"steps": g.size(), "median": g.step_us.median(), "p99": g.step_us.quantile(0.99), "max": g.step_us.max(), "over_50_ms": g.step_us.agg(lambda x: int((x > 5e4).sum())), "efficiency_core": g.core.agg(lambda x: (x < 6).mean()), "fixed_work_us": g.fixed_work_us.median(), "late_ms_median": g.late_ms.median(), "latest_end_ms": g.end_ms.max(),
                         "late_ms_max": g.late_ms.max(), "iterations_max": g.iterations.max()}).reset_index()


def threads_table(D) -> pd.DataFrame:
    st = D["steps"][(D["steps"].tier == "off") & D["steps"].scenario.isin(C["few"]) & (D["steps"].step > 0)]
    rows = []
    for c in CONTROLLERS:
        a, b = (st[(st.part == p) & (st.controller == c)].act for p in ("threads", "laps"))
        rows.append(dict(controller=c, median_default_threads=a.median(), median_one_thread=b.median(), ratio=a.median() / b.median(), p99_default_threads=np.percentile(a, 99), p99_one_thread=np.percentile(b, 99)))
    return pd.DataFrame(rows)


def cold_table(D) -> pd.DataFrame:
    """Starts of fresh processes: time per step, median with range, and memory after it."""
    d = D["cold"].copy()
    order = {k: i for i, k in enumerate(["interpreter", "import numpy", "import scipy", "import pilot", "config", "track", "import torch", "import SB3", "load actor", "controller", "simulation", "first interval", "second interval", "rest of the lap"])}
    g = d.groupby(["caches", "controller", "actor", "step"])
    out = g.agg(processes=("ms", "size"), ms=("ms", "median"), ms_min=("ms", "min"), ms_max=("ms", "max"), footprint_mb=("footprint_mb", "median"), rss_mb=("rss_mb", "median")).reset_index()
    to_first = d[~d.step.isin(["first interval", "second interval", "rest of the lap"])].groupby(["caches", "controller", "actor", "run"]).ms.sum()
    a = d.drop_duplicates(["caches", "controller", "actor", "run"]).set_index(["caches", "controller", "actor", "run"])
    more = pd.DataFrame(dict(ready=to_first, first_command=to_first + a.act1_ms, first_step=a.act1_ms, second_step=a.act2_ms, median_step=a.act_median_ms))
    lap = d.groupby(["caches", "controller", "actor", "run"]).ms.sum()
    more["to_end_of_lap"] = lap
    extra = [dict(zip(["caches", "controller", "actor"], key), step=f"= {k}", processes=len(g2), ms=g2[k].median(), ms_min=g2[k].min(), ms_max=g2[k].max()) for key, g2 in more.groupby(level=[0, 1, 2]) for k in more]
    out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
    out["order"] = out.step.map(order).fillna(99)
    return out.sort_values(["caches", "controller", "actor", "order"], ascending=[False, True, False, True], kind="stable").drop(columns="order")


def per_lap(D) -> pd.DataFrame:
    """What every lap costs once, in a process that has driven before. Medians [ms], laps with marks."""
    w, rows = D["laps"][(D["laps"].part == "laps") & (D["laps"].tier == "stages")], []
    for c in CONTROLLERS:
        a, b = w[w.controller == c], main_part(D, c, first=True)
        b = b[b.step == 0]
        rows.append(dict(controller=c, laps=len(a), new_simulation_and_mpc=a.setup_ms.median(), osqp_setup=b["mpc/update"].median() / 1e3, osqp_setup_native=b.osqp_setup_time.median() / 1e3, first_step=b.step_us.median() / 1e3, first_step_max=b.step_us.max() / 1e3, summary_and_table=a.finish_ms.median()))
    return pd.DataFrame(rows)


def infer_table(D) -> pd.DataFrame:
    """The network: three policies, four ways, observations from driving. Median over policies and passes of each statistic."""
    d = D["infer"]
    t = d.groupby("way")[["mean", "sd", "median", "p95", "p99", "p999"]].median() / 1e3
    t["max"] = d.groupby("way")["max"].max() / 1e3
    t["runs"] = d.groupby("way").size()
    a = D["infer_agreement"]
    real, rand = (a[a.inputs == k].groupby("way") for k in ("driving", "random"))
    t["observations"], t["max_difference"], t["equal_percent"] = real.n.sum(), real.max_difference.max(), real.equal_percent.mean()
    t["max_steering_rad"], t["max_difference_random"], t["clipped_percent_random"] = real.max_steering_rad.max(), rand.max_difference.max(), rand.clipped_percent.mean()
    laps = a[a.inputs.str.startswith("lap")].copy()
    for k in ("same_outcome", "same_safe", "same_lap_time", "bitwise"):
        laps[k] = laps[k].astype(str) == "True"
    g = laps.groupby("way")
    t["laps"], t["laps_same_outcome"], t["laps_same_time"], t["laps_bitwise"], t["laps_max_e_y"] = g.size(), g.same_outcome.sum(), g.same_lap_time.sum(), g.bitwise.sum(), g.max_e_y.max()
    # in a lap: the marks around "predict", and the whole step with the other actor from the cold starts
    s = main_part(D)
    t.loc["sb3", "in_lap_median"] = s[s.controller.str.endswith("rl")]["rl/predict"].median()
    c = D["cold"]
    c = c[(c.controller == "slip_rl") & (c.caches == "filled")].drop_duplicates(["actor", "run"]).groupby("actor").act_median_ms.median() * 1e3
    t.loc["sb3", "median_step_slip_rl"], t.loc["numpy", "median_step_slip_rl"] = c["sb3"], c["numpy"]
    return t.sort_values("median").reset_index()


def blocks(D) -> pd.DataFrame:
    """Building blocks, one call at a time, and what they add up to in a step."""
    d = pd.concat([D["micro"], D["rust"]], ignore_index=True)
    d["what"] = d.what.str.replace("2.4% of it used", "2.7% of it used")  # a wrong number in the text of the frozen program: 1,831 of 68,000
    return d.assign(us=d.ns / 1e3, spread_percent=(d.ns_max / d.ns_min - 1) * 100, us_per_step=d.ns * d.calls_per_step / 1e3)


def native_table(D) -> pd.DataFrame:
    d = D["native"].fillna({"phase": ""})
    d["what"] = np.where(d.group == "osqp", "OSQP: " + d.phase.replace("", "rest"), d.group)
    t = d.groupby(["what", "controller"]).samples.sum().unstack(fill_value=0)
    t = t / t.sum() * 100
    return t[CONTROLLERS].sort_values("slip_rl", ascending=False).reset_index()


def history(D) -> pd.DataFrame:
    """The numbers of docs/performance_profile.md, the same program today, and the nearest number of the current stack."""
    old = ROOT / "results/analysis/profiling/out"
    then = {k: json.loads((old / f"{k}.json").read_text()) for k in ("laps", "mpc", "steps", "infer")}
    now = {k: D[f"history_{k}"] for k in then}
    lap = lambda d, w: next(r for r in d["laps"]["rows"] if r["workload"] == w)  # noqa: E731
    L = latency(D)
    one = lambda c, what, col, laps="all", kernel="rust": float(L[(L.controller == c) & (L.what == what) & (L.laps == laps) & (L.kernel == kernel)][col].iloc[0])  # noqa: E731
    s = main_part(D, "slip")
    SE, RLw, PLw = "S-E (SlipMPC, py)", "RL δa+wall (rust)", "RL δa+wall (py)"
    rows = []

    def row(what, unit, get, today=None, note=""):
        a, b = get(then), get(now)
        rows.append(dict(what=what, unit=unit, report=a, same_program_today=b, change_percent=(b / a - 1) * 100, current_stack=today, note=note))

    row("lap of S-E (SlipMPC, Python plant), per control step", "us", lambda d: lap(d, SE)["ms_per_ctrl_step"] * 1e3, one("slip", "lap", "mean", "few", "python") * 1e3 / D["laps"][(D["laps"].part == "python") & (D["laps"].controller == "slip") & (D["laps"].tier == "off")].intervals.mean(), "current: SlipMPC, Python plant, 8 m/s² plan")
    row("lap of RL δa+wall (kinematic MPC), Rust, per control step", "us", lambda d: lap(d, RLw)["ms_per_ctrl_step"] * 1e3, None, "this policy is not in the current stack")
    row("lap of RL δa+wall (kinematic MPC), Python, per control step", "us", lambda d: lap(d, PLw)["ms_per_ctrl_step"] * 1e3, None, "this policy is not in the current stack")
    for k in ("median", "p95", "p99", "max"):
        row(f"SlipMPC.solve, {k}", "us", lambda d, k=k: d["mpc"]["summary"]["slip"]["total"][k] * 1e3, dict(median=s.mpc_us.median(), p95=np.percentile(s.mpc_us, 95), p99=np.percentile(s.mpc_us, 99), max=s.mpc_us.max())[k], "current: 12 laps of this benchmark, delay compensation included")
    row("discretisation (_disc, 21 calls), median", "us", lambda d: d["mpc"]["summary"]["slip"]["disc"]["median"] * 1e3, (s["mpc/dynamics"] + s["mpc/delay"]).median(), "current: with the stage matrices")
    row("OSQP solve, median", "us", lambda d: d["mpc"]["summary"]["slip"]["osqp_solve"]["median"] * 1e3, s["mpc/solve"].median(), "depends on the laps")
    row("OSQP iterations, median", "", lambda d: d["mpc"]["summary"]["slip"]["iter"]["median"], s.osqp_iter.median(), "depends on the laps")
    row("correlation of solve time and iterations", "", lambda d: d["mpc"]["summary"]["slip"]["p99_tail"]["corr_total_iter"], float(np.corrcoef(s.mpc_us, s.osqp_iter)[0, 1]))
    p = main_part(D, "slip_rl")
    st = lambda d, w, k: d["steps"]["result"][w]["components_us"][k]["median"]  # noqa: E731
    pl = inside(D, "plant")
    row("Python plant, 5 physics steps, median", "us", lambda d: st(d, SE, "advance_interval"), float(pl[(pl.stage == "plant") & (pl.controller == "slip")].us.sum()), "current: mean")
    row("Rust plant, 5 physics steps, median", "us", lambda d: st(d, RLw, "advance_interval"), float(p.plant.median()))
    row("SB3 predict in a lap, median", "us", lambda d: st(d, RLw, "sb3_predict"), float(p["rl/predict"].median()), "current: 38 inputs")
    i = infer_table(D).set_index("way")["median"]
    for name, key, way in (("SB3 predict", "sb3_predict_us", "sb3"), ("torch, policy without predict", "torch_forward_no_grad_us", "torch_policy"), ("NumPy", "numpy_mlp_us", "numpy")):
        row(f"network alone: {name}, median", "us", lambda d, key=key: float(np.median([x[key]["median"] for x in d["infer"]["result"].values()])), float(i[way]), "current: Arm R, observations from driving; before: one random input")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- PROJECTIONS: what could a change bring?
def ceilings(D, deep) -> pd.DataFrame:
    """Amdahl: how much faster everything would be if a part took no time at all. Shares of the mean over all 12 laps, Rust plant."""
    rows, w = [], D["laps"]
    parts = {"linearise and discretise": ["mpc/dynamics"], "... with the delay compensation": ["mpc/dynamics", "mpc/delay"], "QP matrix and vectors": ["mpc/vectors", "mpc/matrix"], "OSQP update": ["mpc/update"], "OSQP solve": ["mpc/solve"], "delay compensation": ["mpc/delay"],
             "observation": ["rl/view", "rl/observation"], "network": ["rl/predict"], "residual, all of it": RL, "plant": ["plant"]}
    for c in CONTROLLERS:
        s = main_part(D, c, first=True)
        lap = w[(w.part == "laps") & (w.controller == c) & (w.tier == "stages")]
        whole = lap.wall_ms.sum() * 1e3 - s.probe.sum()
        native = s.osqp_solve_time + s.osqp_polish_time + s.osqp_update_time
        cases = {**{k: s[v].sum(axis=1) for k, v in parts.items()}, "all but native OSQP, plant and simulation": s.step_us - native, "native OSQP": native}
        for name, x in cases.items():
            if x.sum() == 0:
                continue
            f = [float(x.sum() / t) for t in (s.step_us.sum(), s.interval_us.sum(), whole)]
            rows.append(dict(controller=c, part=name, share_of_step=f[0] if name != "plant" else 0.0, share_of_interval=f[1], share_of_lap=f[2], step_ceiling=1 / (1 - f[0]) if name != "plant" else 1.0, interval_ceiling=1 / (1 - f[1]), lap_ceiling=1 / (1 - f[2])))
    return pd.DataFrame(rows)


CHANGES = [  # what could be done, which stages it touches, and how much of them would go away. THE SHARES ARE ASSUMPTIONS, the times are measured
    # name, (stage, marks inside it or None for all of it, share that goes away), ...
    ("One linear solve first, OSQP only if a limit matters", ("native", None, "one solve")),  # no iterations where no limit matters. Such a solve is taken to cost what polishing costs now, also where it was in vain
    ("OSQP started from the shifted plan", ("native", None, "replay")),
    ("NumPy for the network", ("rl/predict", None, "NumPy, as alone")),  # the ratio of the network alone. The difference in whole laps is in infer.csv
    ("PyTorch layers without SB3 around them", ("rl/predict", None, "PyTorch, as alone")),
    ("Observation written into one array", ("rl/observation", None, 0.6)),
    ("Analytic Jacobian, affine system on arrays", ("mpc/dynamics", ("disc/base", "disc/model", "disc/copy", "disc/affine"), 0.8), ("mpc/delay", ("disc/base", "disc/model", "disc/copy", "disc/affine"), 0.8)),
    ("ZOH by a short series instead of expm", ("mpc/dynamics", ("disc/expm",), 0.75), ("mpc/delay", ("disc/expm",), 0.5)),
    ("OSQP without polishing", ("polish", None, 1.0)),
    ("Everything but native OSQP in Rust or C++", ("all but native", None, 0.95)),
]


_small = ["NumPy for the network", "Observation written into one array", "Analytic Jacobian, affine system on arrays", "ZOH by a short series instead of expm"]
TOGETHER = {"Network, observation, Jacobian and ZOH together": _small, "... and the linear solve": [CHANGES[0][0], *_small], "Rust or C++, and the linear solve": [CHANGES[0][0], CHANGES[-1][0]]}


def projections(D, deep) -> pd.DataFrame:
    """PROJECTIONS, no measurements: every measured step with the assumed share of a part taken away, and with all of it taken away ("ceiling")."""
    rows, w, st = [], D["laps"], D["steps"]
    r = D["replay_again"].set_index(["settings", "scenario"]).native_us_mean
    shifted = 1 - r["start shifted by one stage"].mean() / r["as it is"].mean()
    alone = D["infer"].groupby("way")["median"].median()
    for c in ("slip_rl", "fast_rl"):
        s = main_part(D, c)
        lap = w[(w.part == "laps") & (w.controller == c) & (w.tier == "off")].wall_ms.mean() * 1e3
        steps = w[(w.part == "laps") & (w.controller == c) & (w.tier == "off")].intervals.mean()
        native = s.osqp_solve_time + s.osqp_polish_time
        share = lambda stage, marks: deep[(deep.controller == c) & (deep.stage == stage) & deep.inside.isin(marks)].share_of_stage.sum() if marks else 1.0  # noqa: B023, E731

        def add(name, gone, all_of_it):
            base = s.step_us
            for how, x in (("assumed", gone), ("ceiling", all_of_it)):
                y = base - x  # noqa: B023
                rows.append(dict(controller=c, change=name, how=how, removed_mean=x.mean(), step_mean=y.mean(), step_median=y.median(), step_p99=np.percentile(y, 99), step_max=y.max(), step_faster=base.mean() / y.mean(), median_faster=base.median() / y.median(), p99_faster=np.percentile(base, 99) / np.percentile(y, 99), lap_faster=lap / (lap - x.mean() * steps)))  # noqa: B023

        free = limits_of(D, c).free.reindex(pd.MultiIndex.from_frame(s[["scenario", "step"]])).to_numpy(bool)
        one_solve = pd.Series(np.where(free, s.osqp_solve_time, -s.osqp_polish_time.median()), s.index)
        gones, wholes = {}, {}
        for name, *parts in CHANGES:
            gone, whole = 0.0, 0.0
            for stage, marks, part in parts:
                x = native if stage == "native" else s.osqp_polish_time if stage == "polish" else s.step_us - native - s.osqp_update_time if stage == "all but native" else s[stage] * share(stage, marks)
                f = shifted if part == "replay" else 1 - alone[{"NumPy, as alone": "numpy", "PyTorch, as alone": "torch_direct"}[part]] / alone["sb3"] if part in ("NumPy, as alone", "PyTorch, as alone") else part
                gone, whole = gone + (one_solve if part == "one solve" else x * f), whole + x
            gones[name], wholes[name] = gone, whole
            add(name, gone, whole)
        for name, of in TOGETHER.items():
            add(name, sum(gones[k] for k in of), sum(wholes[k] for k in of))
    for r in rows:
        if r["change"] == "OSQP started from the shifted plan" and r["how"] == "assumed":  # only the mean comes from the replay. The longest solves do not get shorter
            r |= dict(step_median=np.nan, step_p99=np.nan, step_max=np.nan, median_faster=np.nan, p99_faster=np.nan)
    a = st[(st.part == "laps") & (st.tier == "off") & (st.step > 0)]
    for c, base in (("fast", "slip"), ("fast_rl", "slip_rl")):  # this one exists: measured, not projected
        x, y = a[a.controller == base].act, a[a.controller == c].act
        l0, l1 = (w[(w.part == "laps") & (w.controller == k) & (w.tier == "off")].wall_ms.sum() for k in (base, c))
        rows.append(dict(controller=base, change="FastSlipMPC, which exists", how="MEASURED", removed_mean=x.mean() - y.mean(), step_mean=y.mean(), step_median=y.median(), step_p99=np.percentile(y, 99), step_max=y.max(), step_faster=x.mean() / y.mean(), median_faster=x.median() / y.median(), p99_faster=np.percentile(x, 99) / np.percentile(y, 99), lap_faster=l0 / l1))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------ the tables of the report
NAMES = {"slip": "SlipMPC", "slip_rl": "SlipMPC + residual", "fast": "FastSlipMPC", "fast_rl": "FastSlipMPC + residual"}


def md(head, rows) -> str:
    return "\n".join(["| " + " | ".join(r) + " |" for r in (head, ["---"] * len(head), *[[str(x) for x in r] for r in rows])])


def num(x, digits=3) -> str:
    """Three digits that count, thousands with a comma."""
    if x is None or not np.isfinite(x):
        return "–"
    if x == 0:
        return "0"
    k = max(digits - 1 - int(np.floor(np.log10(abs(x)))), 0)
    x = round(x, k)
    return f"{x:,.{k}f}" if abs(x) < 1000 else f"{x:,.0f}"


def everything(D) -> tuple[dict, dict, dict]:
    """(tables, verdicts, tables of the report as Markdown)."""
    deep = inside(D, "deep")
    over, ref, tails, paced = overhead(D), reference(D), tail(D), paced_table(D)
    back, slowest = repeats(D)
    by_iterations, fits = iterations(D)
    T = dict(latency=latency(D), laps=laps_table(D), breakdown=breakdown(D, deep), deep=deep, plant=plant(D), tail=tails, iterations=by_iterations, iterations_fit=fits, repeats=back, slowest=slowest, overhead=over, reference=ref, paced=paced, threads=threads_table(D),
             cold=cold_table(D), per_lap=per_lap(D), infer=infer_table(D), blocks=blocks(D), native=native_table(D), replay=D["replay"], replay_again=D["replay_again"], limits=limits(D), real_time=real_time(D), history=history(D), ceilings=ceilings(D, deep), projections=projections(D, deep))
    T["python"] = pd.DataFrame([dict(controller=c, python_calls=v["python"], c_calls=v["c"]) for c, v in D["micro_info"]["calls_per_control_step"].items()])
    J = dict(checks=checks(D, over, ref), hypotheses=hypotheses(D, tails, back, paced))
    return T, J, report(T, J)


def report(T, J) -> dict:
    """Every table of docs/performance_baseline.md that has measured or projected numbers in it. tests/test_performance.py looks for them there."""
    out, pc = {}, lambda x, k=0: f"{100 * x:.{k}f}%"
    L = T["latency"].set_index(["controller", "kernel", "laps", "what"])

    B, own_tail = T["breakdown"].set_index(["controller", "name"]), T["tail"][T["tail"].of == "own"].set_index(["controller", "group"]).excess_share
    said = {"Linearise and discretise 20 stages": "linearising and discretising", "OSQP solve": "OSQP solve", "OSQP update": "OSQP update", "QP: bounds, cost, constraint matrix": "building the QP", "Delay compensation": "delay compensation"}
    pair, rows = ("slip_rl", "fast_rl"), []
    rows.append(["Control step, median and 99th percentile", *(f"{L.loc[(c, 'rust', 'all', 'control step')]['median'] / 1e3:.2f} ms, {L.loc[(c, 'rust', 'all', 'control step')].p99 / 1e3:.2f} ms" for c in pair)])
    rows.append(["A lap of about a minute", *(f"{L.loc[(c, 'rust', 'all', 'lap')]['median'] / 1e3:.2f} s" for c in pair)])
    rows.append(["The three largest parts, on average", *(", ".join(f"{pc(v)} {said[n]}" for n, v in B.loc[c][B.loc[c].level == 3].share_of_interval.nlargest(3).items()) for c in pair)])
    rows.append(["What makes the slowest 1% slower than a typical step", *(f"{pc(own_tail[c, 'OSQP solve'])} iterations of OSQP" for c in pair)])
    rows.append(["Residual: observation and network", *(pc(B.share_of_interval[c, "Residual"]) for c in pair)])
    rows.append(["Plant, in Rust", *(pc(B.share_of_interval[c, "Plant, 5 physics steps"], 1) for c in pair)])
    out["short"] = md(["", "SlipMPC + residual: drives today", "FastSlipMPC + residual: exists, off by default"], rows)

    rows = []
    for c in CONTROLLERS:
        a, b, w = (L.loc[(c, "rust", "all", k)] for k in ("control step", "control interval", "lap"))
        rows.append([NAMES[c], f"**{num(a['median'])}**", num(a["mean"]), num(a["sd"]), num(a.p95), num(a.p99), num(a.p999), num(a["max"]), num(a.max_own), num(b["median"]), f"{w['median'] / 1e3:.2f} s"])
    out["latency"] = md(["Rust plant, µs", "Step, median", "mean", "SD", "p95", "p99", "p99.9", "largest", "largest that comes back", "Whole interval, median", "Lap, median"], rows)

    rows = []
    for c in CONTROLLERS:
        for k, name in (("normal", "friction 1.0"), ("low", "friction 0.65"), ("pushes", "pushes, friction 0.8 and 1.0")):
            a = L.loc[(c, "rust", k, "control step")]
            rows.append([NAMES[c], name, *(num(a[x]) for x in ("median", "p95", "p99", "p999", "max", "max_own"))])
    out["kinds"] = md(["Control step, µs", "Laps", "median", "p95", "p99", "p99.9", "largest", "largest that comes back"], rows)

    rows = []
    for c in CONTROLLERS:
        (r, lr), (p, lp) = [[L.loc[(c, k, "few", w)] for w in ("control interval", "lap")] for k in ("rust", "python")]
        rows.append([NAMES[c], *(f"{num(x['median'])} / {num(x.p99)}" for x in (r, p)), f"{lr['mean'] / 1e3:.2f} s", f"{lp['mean'] / 1e3:.2f} s", pc(J["hypotheses"]["H5"]["rust"][c], 1), pc(J["hypotheses"]["H5"]["python"][c])])
    out["kernels"] = md(["The four laps driven with both", "Interval, Rust plant: median / p99, µs", "Python plant", "Mean lap, Rust", "Python", "Plant's share of the interval, Rust", "Python"], rows)

    rows, by = [], {c: T["breakdown"][T["breakdown"].controller == c].reset_index(drop=True) for c in CONTROLLERS}
    for i, (level, name, _) in enumerate(TREE):
        label = name.lstrip("> ")
        label = "&nbsp;" * 4 * level + (f"**{label}**" if level < 3 else f"*{label}*" if level == 4 else label)
        cells = [by[c].iloc[i] for c in CONTROLLERS]
        rows.append([label, *("–" if x["mean"] <= 0 else f"{num(x['mean'])} ({pc(x.share_of_interval, 0 if x.share_of_interval >= 0.0095 else 1)})" for x in cells)])
    out["tree"] = md(["Mean per control interval, µs (share)", *NAMES.values()], rows)

    p = T["python"].set_index("controller")
    outside = {c: B.loc[(c, "Control step"), "mean"] - sum(B.loc[(c, k), "mean"] for k in ("> native: iterations", "> native: polishing", "> native: scale and factorise")) for c in CONTROLLERS}
    out["python"] = md(["Per control step", *NAMES.values()], [["Calls of Python functions", *(f"{p.python_calls[c]:,.0f}" for c in CONTROLLERS)], ["Calls from Python into C", *(f"{p.c_calls[c]:,.0f}" for c in CONTROLLERS)], ["Time outside native OSQP, mean µs", *(num(outside[c]) for c in CONTROLLERS)]])

    d = T["blocks"].set_index(["group", "block"])
    out["memory"] = md(["One call", "µs", "In"], [[name, num(d.us["memory", k]), where] for k, name, where in (
        ("340 x 200 zeros, written once", "A dense array of 340 × 200 zeros (544 kB): allocate and clear", "SlipMPC"), ("constraint matrix, dense", "The same with the constraint matrix filled in", "SlipMPC"), ("read the entries for OSQP", "Read its 1,831 entries for OSQP", "SlipMPC"),
        ("np.r_ of 12 pieces", "`np.r_` of 12 pieces, as in the observation", "residual"), ("np.concatenate of 3 pieces", "`np.concatenate` of 3 pieces", "FastSlipMPC"))])
    rows = [[name, unit, num(d.us["plant, Python", key]), num(d.us["plant, Rust", key]), f"{d.us['plant, Python', key] / d.us['plant, Rust', key]:.0f}×"] for name, unit, key in (
        ("Tire forces (Pacejka)", "state", "tire forces"), ("State derivative, tire forces included", "state", "state derivative"), ("RK4 step, 4 derivatives", "physics step", "RK4 step"),
        ("Track limits and walls", "physics step", "track limits and walls"), ("Projection on the line", "physics step", "projection on the line"), ("Planned speed", "call", "planned speed"))]
    out["plant"] = md(["Plant, one call, µs", "per", "Python", "Rust", "Ratio"], rows)

    names = {"phys/rk4": "RK4 with the tire model", "phys/track": "Track limits and walls", "phys/collide": "Simulator: collisions, poses, time to collision", "phys/project": "Projection on the line, progress", "phys/servo": "Servo, speed command", "phys/lidar": "Simulator: lidar scan",
             "phys/buffer": "Simulator: command buffers", "phys/metric": "Push, acceleration metrics", "phys/verdict": "Verdict on the step", "phys/loop": "Loop", "own": "Call, rest"}
    q = T["plant"][T["plant"].controller == "slip_rl"].sort_values("us", ascending=False)
    out["plant_inside"] = md(["Python plant in a lap", "µs per interval", "Share"], [[names[r.inside], num(r.us), pc(r.share)] for r in q.itertuples()] + [["**All**", f"**{num(q.us.sum())}**", "100%"]])

    g = lambda k, n: d.us[k, n]  # noqa: E731
    out["dynamics"] = md(["Prediction model of the MPC, one call", "µs", "per control step"], [
        ["`SlipMPC.f`, one state", num(g("prediction", "f")), "168 calls in SlipMPC, 8 in FastSlipMPC (delay)"], ["`FastSlipMPC._f_all`, 160 states at once", num(g("prediction", "f, 160 states at once")), "1 in FastSlipMPC"],
        ["`expm`, one 8 × 8 matrix", num(g("discretisation", "expm, one 8 x 8")), "21 in SlipMPC, 1 in FastSlipMPC (delay)"], ["`expm`, 20 matrices in one call", num(g("discretisation", "expm, stack of 20")), "1 in FastSlipMPC"],
        ["`SlipMPC._disc`, one stage", num(g("discretisation", "scalar, 1 stage")), "21 in SlipMPC"], ["**20 stages, one after the other**", f"**{num(g('discretisation', 'scalar, 20 stages'))}**", "SlipMPC"],
        ["**20 stages at once**", f"**{num(g('discretisation', 'batched, 20 stages'))}**", "FastSlipMPC"], ["Delay compensation as it is", num(g("delay", "as it is (scalar)")), "1 in both"], ["Delay compensation through the batched code (only here)", num(g("delay", "batched, 1 stage")), "–"]])
    out["batch"] = md(["Stages", *(str(n) for n in (1, 2, 5, 10, 20, 40))], [["Batched, µs", *(num(g("discretisation", f"batched, {n} stage{'s' * (n > 1)}")) for n in (1, 2, 5, 10, 20, 40))],
                                                                            ["One after the other, µs", *(num(n * g("discretisation", "scalar, 1 stage")) for n in (1, 2, 5, 10, 20, 40))]])

    rows = []
    x, y = (T["iterations"][T["iterations"].controller == c].set_index("iterations") for c in ("slip_rl", "fast_rl"))
    for k in x.index.union(y.index, sort=False):
        a, b = x.loc[k], y.loc[k]
        rows.append([k, pc(b.share, 1 if 0.001 < b.share < 0.1 else 0 if b.share > 0.1 else 2), num(b.native_solve_median), num(a.step_median), num(b.step_median), pc(b.share_of_slowest_1_percent), pc(b.no_limit_matters, 1 if 0.9 < b.no_limit_matters < 0.9995 else 0), pc(b.slip_angle_at_limit), pc(b.pushed_in_last_half_second)])
    out["iterations"] = md(["Iterations", "Steps", "Native iterations, median µs", "Step, SlipMPC + residual", "Step, FastSlipMPC + residual", "Of the slowest 1%", "No limit matters", "Slip angle at its limit", "Pushed in the last 0.5 s"], rows)

    q = T["limits"].set_index(["laps", "residual"])
    out["limits"] = md(["Steps in which no limit matters", "SlipMPC", "SlipMPC + residual"], [[name, *(f"{pc(q.no_limit_matters[k, r], 1)} of {q.steps[k, r]:,}" for r in (False, True))] for k, name in (("normal", "friction 1.0"), ("low", "friction 0.65"), ("pushes", "pushes, friction 0.8 and 1.0"), ("all", "**all twelve laps**"))])

    rows, t = [], T["tail"][T["tail"].of == "own"].set_index(["controller", "group"])
    for k in [*GROUPS, "Control step"]:
        r = [k]
        for c in ("slip_rl", "fast_rl"):
            v = t.loc[(c, k)]
            r += [num(v.typical), num(v.slowest), pc(v.excess_share)]
        rows.append([f"**{q}**" for q in r] if k == "Control step" else r)
    out["tail"] = md(["µs", "SlipMPC + residual: typical step", "slowest 1%", "Share of the difference", "FastSlipMPC + residual: typical step", "slowest 1%", "Share of the difference"], rows)

    q = T["deep"][(T["deep"].stage == "rl/observation") & (T["deep"].controller == "fast_rl")].set_index("inside").us
    names = {"obs/preview": "Curvature and speed ahead (`np.interp`)", "obs/wall": "Distances to the walls", "obs/base": "Car, errors, last commands (`np.r_`)", "obs/accel": "Planned acceleration", "obs/extra": "Command of the MPC, join", "obs/clip": "Clip, float32", "own": "Call, rest"}
    out["observation"] = md(["Observation from the inside", "µs"], [[names[k], num(q[k])] for k in sorted(names, key=lambda k: -q[k])] + [["**All**", f"**{num(q.sum())}**"]])

    q = T["native"].set_index("what")[["slip_rl", "fast_rl"]]
    q = q.assign(largest=q.max(axis=1)).sort_values("largest", ascending=False)
    out["native"] = md(["Processor time by library (sampled every ms)", "SlipMPC + residual", "FastSlipMPC + residual"], [[k, *(f"{v[c]:.1f}%" if v[c] else "–" for c in ("slip_rl", "fast_rl"))] for k, v in q.iterrows() if v.largest >= 0.25])

    r = T["replay_again"].groupby("settings", sort=False)[["iter_mean", "native_us_mean", "native_us_median", "native_us_p99", "steer_diff_p99", "steer_diff_max", "not_solved"]].agg({"iter_mean": "mean", "native_us_mean": "mean", "native_us_median": "mean", "native_us_p99": "mean", "steer_diff_p99": "max", "steer_diff_max": "max", "not_solved": "sum"})
    base = r.loc["as it is"]
    names = {"as it is": "As it is", "check every 5 iterations": "Look every 5 iterations instead of 25", "start shifted by one stage": "Start from the last solution, shifted by one step", "shifted, check every 5": "Both", "without polishing": "Without polishing"}
    out["replay"] = md(["The same QPs with other settings", "Iterations, mean", "Native solve, mean µs", "Change", "p99, µs", "Steering command differs by, p99", "at most"], [[names[k], num(v.iter_mean), num(v.native_us_mean), "–" if k == "as it is" else f"{100 * (v.native_us_mean / base.native_us_mean - 1):+.0f}%", num(v.native_us_p99),
                                                                                                                                                                                   *("0" if x == 0 else f"{x:.0e} rad" for x in (v.steer_diff_p99, v.steer_diff_max))] for k, v in r.iterrows()])

    names = {"sb3": "SB3 `predict` (what drives)", "torch_policy": "SB3 policy without `predict`", "torch_direct": "PyTorch layers, `inference_mode`", "numpy": "NumPy, float32"}
    f = T["infer"].set_index("way")
    out["infer"] = md(["One observation, µs", "median", "mean", "SD", "p95", "p99", "largest", "Largest difference from SB3", "Laps the same, bit for bit"], [
        [names[k], f"**{num(f['median'][k])}**", num(f["mean"][k]), num(f.sd[k]), num(f.p95[k]), num(f.p99[k]), num(f["max"][k]), "0" if f.max_difference[k] == 0 else f"{f.max_difference[k]:.1e}", "–" if not np.isfinite(f.laps[k]) else f"{f.laps_bitwise[k]:.0f} of {f.laps[k]:.0f}"] for k in names])

    c0, rows = T["cold"].set_index(["caches", "controller", "actor", "step"]), []
    cols = [("filled", "slip", "sb3"), ("filled", "slip_rl", "sb3"), ("filled", "slip_rl", "numpy"), ("empty", "slip_rl", "sb3")]
    cell = lambda key, col="ms": num(c0[col].get(key, np.nan))  # noqa: E731
    for k, name in (("interpreter", "Start of Python"), ("import numpy", "`import numpy`"), ("import scipy", "`import scipy`"), ("import pilot", "`import pilot` (with Gym-Khana, numba)"), ("config", "Read the config"), ("track", "`Track`: map, line, geometry"), ("import torch", "`import torch`"),
                    ("import SB3", "`import stable_baselines3`"), ("load actor", "Load the NumPy weights"), ("controller", "Controller, policy file"), ("simulation", "Simulation: car, plan"), ("= ready", "**Until the first control step**"), ("= first_step", "First control step"), ("= second_step", "Second control step"),
                    ("rest of the lap", "Rest of the lap"), ("= to_end_of_lap", "**Whole process**")):
        rows.append([name, *(cell((*q, k)) for q in cols)])
    rows.append(["Memory at the end (footprint), MB", *(cell((*q, "rest of the lap"), "footprint_mb") for q in cols)])
    out["cold"] = md(["Median, ms", "SlipMPC", "+ residual, SB3", "+ residual, NumPy (only here)", "+ residual, SB3, empty caches"], rows)

    q = T["per_lap"].set_index("controller")
    out["per_lap"] = md(["Once per lap, median ms", *NAMES.values()], [[name, *(f"{q[k][c]:.2f}" for c in CONTROLLERS)] for k, name in (("new_simulation_and_mpc", "New simulation, start state, plan and MPC"), ("osqp_setup", "OSQP setup, in the first step"), ("osqp_setup_native", "*of this native*"), ("first_step", "First control step"), ("summary_and_table", "Summary and table after the lap"))])

    rows = []
    for r in T["history"].itertuples():
        show = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.2f}" if abs(x) < 2 else num(x)  # noqa: E731
        rows.append([r.what, show(r.report), show(r.same_program_today), f"{r.change_percent:+.0f}%", show(r.current_stack)])
    out["history"] = md(["µs, where no other unit", "Report of 20 November", "Same program today", "Change", "Nearest number of this baseline"], rows)

    k = T["ceilings"].set_index(["controller", "part"])
    rows = []
    for part in ("linearise and discretise", "QP matrix and vectors", "delay compensation", "OSQP update", "OSQP solve", "observation", "network", "plant", "all but native OSQP, plant and simulation", "native OSQP"):
        r = [part[0].upper() + part[1:]]
        for c in ("slip_rl", "fast_rl"):
            v = k.loc[(c, part)]
            r += [pc(v.share_of_lap, 0 if v.share_of_lap >= 0.0095 else 1), f"{v.lap_ceiling:.2f}×"]
        rows.append(r)
    out["ceilings"] = md(["If this took no time at all", "SlipMPC + residual: share of the lap", "Lap at most", "FastSlipMPC + residual: share of the lap", "Lap at most"], rows)

    p = T["projections"].set_index(["controller", "change", "how"])
    m, rows = p.loc[("slip_rl", "FastSlipMPC, which exists", "MEASURED")], []
    rows.append(["**FastSlipMPC, which exists: measured**", "SlipMPC + residual", num(m.removed_mean), f"**{m.step_faster:.2f}×**", f"{m.p99_faster:.2f}×", f"**{m.lap_faster:.2f}×**", "–"])
    for c in ("fast_rl", "slip_rl"):
        for name in [*(x[0] for x in CHANGES), *TOGETHER]:
            a, b = p.loc[(c, name, "assumed")], p.loc[(c, name, "ceiling")]
            rows.append([name, NAMES[c], num(a.removed_mean), f"{a.step_faster:.2f}×", f"{a.p99_faster:.2f}×" if np.isfinite(a.p99_faster) else "–", f"{a.lap_faster:.2f}×", f"{b.lap_faster:.2f}×"])
    out["projections"] = md(["Change", "On top of", "Saves, µs per step", "Mean step", "p99", "Lap", "Lap, if the part cost nothing"], rows)

    q, rows = T["real_time"].set_index(["controller", "scenario", "wait"]), []
    for (c, n, w), v in q.iterrows():
        rows.append([f"{NAMES[c]}, {n}", {"asleep": "asleep, as in the plan", "asleep, interactive": "asleep, declared *user interactive*"}.get(w, w), num(v["median"] / 1e3), num(v.p99 / 1e3), num(v["max"] / 1e3), pc(v.efficiency_core), num(v.fixed_work_us), f"{v.late_ms_median:.1f}", num(v.latest_end_ms)])
    out["real_time"] = md(["First 20 s of the lap, in real time", "Waiting for the next 50 ms", "Step, median ms", "p99", "longest", "Steps on efficiency cores", "Fixed piece of work, median µs", "Late, median ms", "Last end after the period began, ms"], rows)

    k = J["checks"]
    o = k["overhead_percent"]
    met = lambda v: "met" if v["holds"] else "**not met**"  # noqa: E731
    out["criteria"] = md(["Criterion", "Limit", "Found", ""], [
        ["The same lap in all processes, with and without marks, with both plants, SlipMPC and FastSlipMPC", "every bit of the log", f"{k['same_laps']['laps']} of {k['same_laps']['laps']} laps" if k["same_laps"]["all_the_same"] else "**different laps**", met(k["same_laps"])],
        ["The same lap as in the Phase I baseline", "all saved numbers", f"{k['same_laps']['equal_to_reference']} of {k['same_laps']['reference_laps']} laps without pushes", met(k["same_laps"])],
        ["Marks make a lap longer by", ", ".join(f"{v['limit']:.0f}% ({t})" for t, v in o.items()), ", ".join(f"{v['largest_controller']:.1f}%" for v in o.values()) + " (largest of the four controllers)", "met" if all(v["holds"] for v in o.values()) else "**not met**"],
        ["Time in a control step that belongs to no stage", f"{k['unattributed_percent']['limit']:.0f}%", f"{k['unattributed_percent']['value']:.3f}%", met(k["unattributed_percent"])],
        ["Median step, slowest against fastest of the five processes", f"{k['spread_percent']['limit']:.0f}%", f"{max(k['spread_percent'][c] for c in CONTROLLERS):.1f}% (largest of the four controllers)", met(k["spread_percent"])],
        ["Other ways to evaluate the network against SB3", f"{k['policy_action']['limit']:.0e} of the full residual", f"{max(k['policy_action'][w] for w in ('numpy', 'torch_direct', 'torch_policy')):.1e}", met(k["policy_action"])]])

    rows = []
    for r in T["overhead"].itertuples():
        rows.append([r.tier, NAMES[r.controller], r.pairs, f"{r.lap_percent:+.2f}%", f"{r.lap_percent_p25:+.2f} to {r.lap_percent_p75:+.2f}%", f"{r.median_step_percent:+.2f}%"])
    out["overhead"] = md(["Marks", "Controller", "Pairs of laps", "Lap longer by, median", "Middle half", "Median step"], rows)

    show = {"H1": ("slip", "slip_rl"), "H2": ("fast", "fast_rl"), "H3": CONTROLLERS, "H4": ("slip_rl", "fast_rl"), "H6": CONTROLLERS, "H7": C["paced_controllers"]}
    rows = []
    for h, v in J["hypotheses"].items():
        if h == "H5":
            found = f"Rust {pc(min(v['rust'].values()), 1)} to {pc(max(v['rust'].values()), 1)}, Python {pc(min(v['python'].values()))} to {pc(max(v['python'].values()))}"
        else:
            found = ", ".join(f"{NAMES[c]} {v[c]:.2f}×" if h == "H7" else f"{NAMES[c]} {pc(v[c])}" for c in show[h])
        rows.append([h, v["claim"], found, "holds" if v["holds"] else "**does not hold**"])
    out["hypotheses"] = md(["", "Expected", "Measured", ""], rows)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=pathlib.Path, default=HERE / "raw")
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()
    out = a.out or (HERE / "tables" if a.raw.resolve() == HERE / "raw" else None)
    T, J, text = everything(read(a.raw))
    if out:
        out.mkdir(parents=True, exist_ok=True)
        for k, t in T.items():
            t.to_csv(out / f"{k}.csv", index=False, float_format="%.6g")
        (out / "checks.json").write_text(json.dumps(J, indent=1, default=float) + "\n")
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 400, "display.float_format", "{:.4g}".format):
        for k, t in T.items():
            print(f"\n=== {k}\n{t.to_string(index=False)}")
    print(json.dumps(J, indent=1, default=float))
    for k, t in text.items():
        print(f"\n--- {k}\n{t}")


if __name__ == "__main__":
    main()
