"""Drives the experiments of docs/phase2_step2c0.md, on the development tracks. Settings: configs/phase2_step2c0.yaml, tools: pilot/recover.py.

    PYTHONPATH=. uv run python results/phase2/step2c0_run.py subset      # draws the cases, writes benchmarks/phase2_step2c0/ (once)
    PYTHONPATH=. uv run python results/phase2/step2c0_run.py audit       # every yaw push of step 2B-1 again, with the signals of the car
    PYTHONPATH=. uv run python results/phase2/step2c0_run.py walls       # DIAGNOSTIC: every push that hit a wall again, without walls
    PYTHONPATH=. uv run python results/phase2/step2c0_run.py limits      # DIAGNOSTIC: the drawn cases with one limit lifted at a time
    PYTHONPATH=. uv run python results/phase2/step2c0_run.py actions     # R0 to R3: fixed actions in place of the controller's
    PYTHONPATH=. uv run python results/phase2/step2c0_run.py search      # R4, PRIVILEGED: the best command sequence, for several starting times
    PYTHONPATH=. uv run python results/phase2/step2c0_run.py rule        # one rule for all cases: every setting on the drawn cases
    PYTHONPATH=. uv run python results/phase2/step2c0_run.py rule_delay  # the chosen settings, allowed to act later and later
    PYTHONPATH=. uv run python results/phase2/step2c0_run.py rule_all    # the chosen settings on every push, on tracks that did not choose them
    PYTHONPATH=. uv run python results/phase2/step2c0_run.py examples    # the runs shown in the report, every 10 ms
    PYTHONPATH=. uv run python results/phase2/step2c0_run.py map --pilot # recovery map, first a small one

Every part first drives the original run again and stops if it does not end exactly as saved in step 2B-1.
"""

import argparse
import datetime
import itertools
import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yaml

from pilot import disturb, families, telemetry
from pilot import recover as rc
from pilot.checkpoints import sha256
from pilot.closedloop import ROOT

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
CONFIG = ROOT / "configs/phase2_step2c0.yaml"
C = yaml.safe_load(CONFIG.read_text())
DIR, OUT, BIG = ROOT / "benchmarks/phase2_step2c0", HERE / "step2c0", ROOT / "runs/phase2_step2c0"  # BIG: not in git
CODE = ("pilot/recover.py", "configs/phase2_step2c0.yaml", "results/phase2/step2c0_run.py")
CTL = ("slip-mpc", "slip-rl:0", "slip-rl:1", "slip-rl:2")
SPEED = {p: float(p[1:].split("_")[0]) for p in C["plans"]}
IDS = ["track", "corner", "place", "controller", "speed", "mu_scale", "level", "side"]  # one yaw push on one line
SIGNALS = ("v", "dr", "slip", "alpha_f", "alpha_r", "use_f", "use_r", "delta_mpc", "delta_res", "delta_cmd", "delta", "steer_line", "accel_cmd", "moment", "moment_best", "a_x", "a_y", "slack_max", "course", "e_y", "clearance",
           "miss_tires", "miss_all")
HALVES = (("Austin", "Catalunya"), ("Silverstone", "Spielberg"))
_ON = None  # threshold of the rule, in every process


# ------------------------------------------------------------------------------------------------ many processes
def _setup(line, on):
    global _ON
    _ON = on
    families.register(line, C["tracks"])


def spread(fn, tasks: list, line: str, workers: int, label: str, on=None) -> list:
    """``fn(task)`` for every task, in processes that have the line of ``line``. Results in the order of the tasks."""
    got, t0, shown = {}, time.time(), 0
    with ProcessPoolExecutor(workers, initializer=_setup, initargs=(line, on)) as ex:
        fs = {ex.submit(fn, t): i for i, t in enumerate(tasks)}
        for f in as_completed(fs):
            if f.exception():
                ex.shutdown(wait=False, cancel_futures=True)
            got[fs[f]] = f.result()
            if len(got) * 10 // len(tasks) > shown:
                shown = len(got) * 10 // len(tasks)
                print(f"  {label}: {len(got)} of {len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)
    return [got[i] for i in range(len(tasks))]


def flat(x) -> pd.DataFrame:
    return pd.DataFrame([r for rows in x for r in rows])


def save(d: pd.DataFrame, name: str, folder=None):
    folder = folder or OUT
    folder.mkdir(parents=True, exist_ok=True)
    d.to_csv(folder / f"{name}.csv.gz", index=False, float_format="%.6g", compression=dict(method="gzip", mtime=0))
    print(f"{name}: {len(d)} rows", flush=True)


# ------------------------------------------------------------------------------------------------ the pushes of step 2B-1
def saved_pushes() -> pd.DataFrame:
    """Every push on the straights and approaches of the development tracks whose undisturbed run is safe."""
    import step2b1_analysis

    d = step2b1_analysis.load("dev")["pushes"]
    return d[d.place.isin(C["places"]) & (d.twin_failure == "") & (d.failure != disturb.BEFORE)]


def groups(line: str, d: pd.DataFrame) -> list[dict]:
    """The rows ``d`` of one line as tasks for ``pilot.recover.prepare``: one per place, plan, controller and friction, with the saved rows."""
    d, by = d[d.line == line], ["track", "corner", "place", "plan", "controller", "mu_scale"]
    have, out = dict(tuple(d.groupby(by, sort=False))), []
    for c in families.push_cases(line, C["tracks"], C["plans"], C["places"], controllers=list(CTL)):
        g = have.get(tuple(c[k] for k in by))
        if g is None:
            continue
        rows = {(r["kind"], r["level"], r["side"]): r for r in g.to_dict("records")}
        e = [e for e in c["events"] if (e["kind"], e["level"], e["side"]) in rows]
        out.append({**c, "events": e, "saved": [rows[x["kind"], x["level"], x["side"]] for x in e]})
    if sum(len(c["events"]) for c in out) != len(d):
        raise ValueError(f"{len(d)} saved pushes on {line}, but not all of them were found again")
    return out


def prepared(task: dict, again=True) -> list:
    return rc.prepare({k: v for k, v in task.items() if k in ("track", "corner", "place", "turn", "s", "plan", "controller", "mu_scale", "events")}, task["saved"], again)


def key_of(r) -> dict:
    line, plan = families.split(r.case["plan"])
    return dict(line=line, speed=SPEED[plan], **{k: r.case[k] for k in ("track", "corner", "place", "controller", "mu_scale")}, **{k: r.row[k] for k in ("kind", "level", "side")})


# ------------------------------------------------------------------------------------------------ the drawn cases
def draw(d: pd.DataFrame) -> pd.DataFrame:
    """The rule in the config: failed yaw pushes per family, speed and friction, and a safe neighbour of each."""
    c, rng = C["subset"], np.random.default_rng(C["subset"]["seed"])
    d = d[(d.line == C["line"]) & (d.kind == "yaw")].sort_values(IDS)
    d = d[~pd.MultiIndex.from_frame(d[IDS]).isin([tuple(x) for x in c["tried"]])].reset_index(drop=True)
    safe = set(d[d.safe][IDS].itertuples(index=False, name=None))
    speeds, mus, out = sorted(d.speed.unique()), sorted(d.mu_scale.unique()), []
    for fam, v, mu in itertools.product(("SlipMPC", "residual"), speeds, mus):
        q = d[(d.family == fam) & (d.speed == v) & (d.mu_scale == mu) & ~d.safe]
        q = q.iloc[rng.permutation(len(q))]
        q = q.iloc[np.argsort(q.groupby(["track", "corner"], sort=False).cumcount().to_numpy(), kind="stable")]  # a new corner first
        for r in q.head(c["per_stratum"]).itertuples():
            k, n = {i: getattr(r, i) for i in IDS}, len({x["pair"] for x in out}) + 1
            near = {"other direction": {**k, "side": -r.side}}
            if r.level == "strong":
                near["moderate instead of strong"] = {**k, "level": "moderate"}
            if mu < mus[-1]:
                near["next higher friction"] = {**k, "mu_scale": mus[mus.index(mu) + 1]}
            if v > speeds[0]:
                near["next lower speed"] = {**k, "speed": speeds[speeds.index(v) - 1]}
            out.append(dict(case=f"F{n:03d}", pair=n, role="failed", family=fam, stratum_speed=v, stratum_mu=mu, differs="", **k, failure=r.failure))
            for differs in c["neighbours"]:
                if differs in near and tuple(near[differs].values()) in safe:
                    out.append(dict(case=f"S{n:03d}", pair=n, role="safe", family=fam, stratum_speed=v, stratum_mu=mu, differs=differs, **near[differs], failure=""))
                    break
    return pd.DataFrame(out)


def subset(workers):
    if (DIR / "manifest.json").exists():
        sys.exit(f"error: {DIR} exists. The cases are fixed; a new version needs its own folder")
    d = saved_pushes()
    t = draw(d)
    d = d[(d.line == C["line"]) & (d.kind == "yaw")]
    DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(DIR / "cases.csv", index=False)
    size = d.assign(failed=~d.safe).groupby(["family", "speed", "mu_scale"]).failed.agg(pushes="size", failed="sum").reset_index()
    size.to_csv(DIR / "strata.csv", index=False)
    m = dict(name="phase2-step2c0", created=datetime.date.today().isoformat(), git=telemetry._git(), settings=C, cases={k: int(v) for k, v in t.role.value_counts().items()},
             sha256={**{f: sha256(DIR / f) for f in ("cases.csv", "strata.csv")}, **{f: sha256(ROOT / f) for f in dict.fromkeys([*CODE, *families.CODE, *disturb.FROZEN])},
                     "benchmarks/phase2_step2b1/manifest.json": sha256(families.DIR / "manifest.json")}, versions=telemetry.versions())
    (DIR / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    print(size.pivot_table(index=["family", "speed"], columns="mu_scale", values="failed"), t.groupby(["role", "failure"]).size(), t.differs.value_counts(), sep="\n")


def changed_code() -> list[str]:
    m = json.loads((DIR / "manifest.json").read_text())
    return [f for f, h in m["sha256"].items() if sha256(DIR / f if f in ("cases.csv", "strata.csv") else ROOT / f) != h]


def drawn(roles=("failed", "safe")) -> list[dict]:
    """The frozen cases as tasks, each with its one push and its saved row."""
    t, tasks = pd.read_csv(DIR / "cases.csv", keep_default_na=False), {}
    d = saved_pushes()
    for g in groups(C["line"], d[(d.line == C["line"]) & (d.kind == "yaw")]):
        for e, row in zip(g["events"], g["saved"]):
            tasks[tuple(row[k] for k in IDS)] = {**g, "events": [e], "saved": [row]}
    out = [{**tasks[tuple(getattr(r, k) for k in IDS)], "case": r.case, "role": r.role} for r in t.itertuples() if r.role in roles]
    if any(x["saved"][0]["failure"] != f for x, f in zip(out, t[t.role.isin(roles)].failure)):
        raise ValueError("the drawn cases do not end as they did when they were drawn")
    return out


# ------------------------------------------------------------------------------------------------ audit
def swings(dr: np.ndarray, side: int, big=1.0) -> int:
    """How often the rotation has turned round: 0 while the car still turns the way it was pushed. ``big`` [rad/s]: a smaller one does not count."""
    n, now = 0, 1
    for q in dr * side:
        if q * now < -big:
            n, now = n + 1, -now
    return n


def _audit(task):
    out, rows, r = [], [], None
    for r in prepared(task):
        ids, log, mu, side = key_of(r), r.first.run.log, r.case["mu_scale"], r.row["side"]
        g = rc.signals(log.iloc[r.k0 - 1:r.k0 + 14], r.tk, mu)
        g = g.assign(k=np.arange(len(g)) - 1)
        rows += [{**ids, "failure": r.row["failure"], "k": int(q["k"]), **{s: q[s] for s in SIGNALS}} for q in g.to_dict("records")]
        z, end = log.iloc[r.k0:], r.first.run.end
        dr = z.yaw_rate.to_numpy() - z.v.to_numpy() * np.array([float(r.tk.ref.kappa_at(s)) for s in z.s])
        if r.row["failure"]:
            dr = np.r_[dr, end["yaw_rate"] - end["v"] * float(r.tk.ref.kappa_at(end["s"]))]
        near = z.iloc[:14]  # the first 0.7 s
        after = g[g.k >= 2]
        out.append(dict(**ids, failure=r.row["failure"], **{k: r.row.get(k) for k in ("fail_t", "fail_m", "v0", "beta_max", "max_ey", "peak_dey", "wall_min")}, swings=swings(dr, side), max_dr=float(np.abs(dr).max()),
                        residual_max=float(near.delta_res.abs().max()), residual_full=float((near.delta_res.abs() >= 0.199).mean()), rate_limited=float((near.delta.diff().abs().iloc[1:] >= rc.SV_MAX * rc.TS * 0.95).mean()),
                        angle_limited=float((near.delta_cmd.abs() >= rc.S_MAX - 1e-6).mean()), lag=float((near.delta_cmd - near.delta).abs().mean()), slack=float(near.slack_max.max()),
                        use_f=float(after.use_f.max()), use_r=float(after.use_r.max())))
    t = rc.signals(r.twin.log.iloc[5:], r.tk, r.case["mu_scale"])
    calm = {k: v for k, v in key_of(r).items() if k not in ("kind", "level", "side")} | {s: float(t[s].abs().max()) for s in SIGNALS if s not in ("v", "clearance", "moment_best")}
    return out, rows, calm


def audit(workers, lines):
    d = saved_pushes()
    for line in lines or C["audit_lines"]:
        res = spread(_audit, groups(line, d[d.kind == "yaw"]), line, workers, f"audit {line}")
        save(flat(x[0] for x in res), f"audit_{line}")
        save(flat(x[1] for x in res), f"signals_{line}", BIG)
        save(pd.DataFrame([x[2] for x in res]), f"undisturbed_{line}")


# ------------------------------------------------------------------------------------------------ diagnostics that lift a limit
def _walls(task):
    out = []
    for r in prepared(task):
        o = rc.go(r, relax="walls")
        ended = o.run.metrics["outcome"]
        back = ended is None and o.run.end["t"] < r.k0 * rc.TS + r.window - 1e-6  # stopped early: back to normal
        out.append(dict(**key_of(r), hit_t=r.row["fail_t"], outcome=ended or ("back to normal" if back else "not back in 4 s"), failure=o.row["failure"], fail_t=o.row.get("fail_t"), spin_t=o.run.end["t"] - o.push.t if ended == "spin" else None,
                        max_ey=o.row["max_ey"], peak_dey=o.row.get("peak_dey"), beta_max=o.row["beta_max"]))
    return out


def walls(workers, lines):
    """Only the pushes that hit a wall: all others are the same without walls."""
    d = saved_pushes()
    for line in lines or C["wall_lines"]:
        save(flat(spread(_walls, groups(line, d[d.failure == "wall_collision"]), line, workers, f"walls {line}")), f"walls_{line}")


def result(o) -> dict:
    return dict(failure=o.row["failure"], saved=rc.saved(o.row), fail_t=o.row.get("fail_t"), max_ey=o.row["max_ey"], beta_max=o.row["beta_max"], time_lost=o.row.get("time_lost"))


def _limits(task):
    r, = prepared(task)
    out = [dict(case=task["case"], role=task["role"], limit=x, **result(rc.go(r, relax=x))) for x in rc.RELAX]
    if rc.go(r).row != r.first.row:
        raise RuntimeError("a lifted limit has stayed lifted")
    return out + [dict(case=task["case"], role=task["role"], limit="none", **result(r.first), whole_lap=rc.finishes(r) if r.row["safe"] else None)]  # for comparison


def limits(workers, lines):
    save(flat(spread(_limits, drawn(), C["line"], workers, "limits")), "limits")


# ------------------------------------------------------------------------------------------------ R0 to R3
def actions(sign: int) -> list[dict]:
    """Every fixed action. ``sign``: direction of the push, so of the first rotation that is measured."""
    out, z = [], C["placebo"]
    rng = np.random.default_rng(z["seed"])
    for i in range(z["n"]):
        out.append(dict(family="R0", action=f"placebo {i}", law=dict(kind="noise", first=1, n=z["intervals"], add=rng.uniform(-z["size"], z["size"], z["intervals"]).tolist())))
    z = C["pulse"]
    for s, n, m in itertools.product(z["steer"], z["against"], z["straight"]):
        law = dict(kind="pulse", steer=-sign * s, against=n, first=1, n=n + m)
        ids = dict(steer=s, against=n, straight=m)
        out.append(dict(family="R1", action=f"{s:g} rad, {n} + {m}", **ids, law=law))
        if s in C["both"]["steer"] and m in C["both"]["straight"]:
            out += [dict(family="R3", action=f"{s:g} rad, {n} + {m}, {a:g} m/s2", **ids, accel=a, law={**law, "accel": a}) for a in C["both"]["accel"]]
    for fam, k in (("R2", "brake"), ("throttle", "throttle")):
        out += [dict(family=fam, action=f"{a:g} m/s2, {n}", accel=a, intervals=n, law=dict(kind="hold", accel=a, first=1, n=n)) for a in C[k]["accel"] for n in C[k]["intervals"]]
    return out


def _actions(task):
    r, = prepared(task)
    out, tried = [], {}
    for a in actions(r.row["side"]):
        o, lap, fam = rc.go(r, a["law"]), None, a["family"]
        if rc.saved(o.row) and task["role"] == "failed" and tried.get(fam, 0) < 3:  # does it finish the lap, too? Until one does, at most three
            lap = rc.finishes(r, a["law"])
            tried[fam] = 99 if lap else tried.get(fam, 0) + 1
        out.append(dict(case=task["case"], role=task["role"], **{k: v for k, v in a.items() if k != "law"}, **result(o), whole_lap=lap))
    return out


def fixed_actions(workers, lines):
    save(flat(spread(_actions, drawn(), C["line"], workers, "actions")), "actions")


# ------------------------------------------------------------------------------------------------ R4
def _search(task):
    r, = prepared(task)
    z, out = C["search"], []
    b = {k: z[k] for k in ("samples", "elite", "rounds", "starts")}
    jobs = [dict(first=f, channels="both", whole=f == 1) for f in z["first"]] + [dict(first=f, channels="steer", whole=f == 1) for f in z["steer_only"]] + [dict(first=1, channels="steer", instant=True, whole=False)]
    jobs += [dict(first=z["blind"]["first"], channels="steer", assume=m, whole=False, lengths=z["lengths"][:1]) for m in z["blind"]["assume"]]
    for j in jobs:
        s = rc.search(r, budget=b, **{"lengths": z["lengths"], **j})
        text = lambda k: " ".join(f"{x:g}" for x in s[k]) if s.get(k) is not None else ""  # noqa: E731
        out.append(dict(case=task["case"], first=j["first"], channels=j["channels"], instant=j.get("instant", False), assume=j.get("assume"), **{k: s[k] for k in ("saved", "first_try", "whole_lap", "tried", "rollouts", "n", "cost")}, why=s.get("why", ""), steer=text("steer"), accel=text("accel")))
    return out


def run_search(workers, lines):
    save(flat(spread(_search, drawn(("failed",)), C["line"], workers, "search")), "search")


# ------------------------------------------------------------------------------------------------ one rule for all cases
def threshold() -> float:
    """[rad/s] The largest yaw rate deviation in 99% of the undisturbed runs on this line, with the margin: the first warning."""
    return float(C["warning"]["margin"] * pd.read_csv(OUT / f"undisturbed_{C['line']}.csv.gz").dr.quantile(C["warning"]["runs"]))


def rules() -> list[dict]:
    return [dict(**f, accel=a) for a in C["rule"]["accel"] for f in C["rule"]["forms"]]


def law_of_rule(i: int, first=1) -> dict:
    z = C["rule"]
    return dict(kind="countersteer", first=first, n=z["intervals"], on=_ON, off=tuple(z["calm"]), ahead=z["ahead"], **rules()[i])


def _rule(task):
    r, = prepared(task)
    return [dict(case=task["case"], role=task["role"], track=task["track"], rule=i, first=f, **result(rc.go(r, law_of_rule(i, f)))) for i, f in task["jobs"]]


def rule(workers, lines):
    tasks = [{**t, "jobs": [(i, 1) for i in range(len(rules()))]} for t in drawn()]
    save(flat(spread(_rule, tasks, C["line"], workers, "rule", threshold())), "rule")


def chosen() -> dict:
    """For each half of the tracks, and for steering without and with braking: the setting that is best on the OTHER half. Best: share of the
    failed pushes that it saves minus share of the safe neighbours that it loses; the first in the order of the config if equal."""
    d, out = pd.read_csv(OUT / "rule.csv.gz", keep_default_na=False), {}
    d["good"] = d.saved.where(d.role == "failed", d.failure == "").astype(float)
    for half in HALVES:
        s = d[~d.track.isin(half)].groupby(["rule", "role"]).good.mean().unstack()
        score = s["failed"] - (1 - s["safe"])
        for brake in (False, True):
            out[half, brake] = int(score.loc[[i for i, x in enumerate(rules()) if (x["accel"] is not None) == brake]].idxmax())
    return out


def picks(track: str, pick: dict) -> dict:
    half = next(h for h in HALVES if track in h)
    return {b: pick[half, b] for b in (False, True)}


def rule_delay(workers, lines):
    pick = chosen()
    tasks = [{**t, "jobs": [(i, f) for i in picks(t["track"], pick).values() for f in C["rule"]["delays"]]} for t in drawn()]
    save(flat(spread(_rule, tasks, C["line"], workers, "rule, later", threshold())), "rule_delay")


def _rule_all(task):
    out = []
    for r in prepared(task, again=False):  # the audit has driven the yaw pushes again
        for brake, i in task["rules"].items():
            o = rc.go(r, law_of_rule(i))
            lap = rc.finishes(r, law_of_rule(i)) if rc.saved(o.row) and r.row["failure"] else None
            out.append(dict(**key_of(r), braking=brake, rule=i, before=r.row["failure"], acted=len(o.used), **result(o), whole_lap=lap))
    return out


def rule_all(workers, lines):
    pick, d = chosen(), saved_pushes()
    (OUT / "chosen.json").write_text(json.dumps([dict(tracks=h, braking=b, rule=i, on=threshold(), **rules()[i]) for (h, b), i in pick.items()], indent=1) + "\n")
    d = d[(d.line == C["line"]) & ((d.kind == "yaw") | d.speed.isin(C["rule"]["side_pushes_at"]))]
    tasks = [{**g, "rules": picks(g["track"], pick)} for g in groups(C["line"], d)]
    save(flat(spread(_rule_all, tasks, C["line"], workers, "rule on every push", threshold())), "rule_all")


# ------------------------------------------------------------------------------------------------ the runs of the figures
def _example(task):
    r, = prepared(task)
    laws = {"as it was": None, "search, steering": task["law"], "rule": law_of_rule(task["rule"])}
    out = []
    for name, law in laws.items():
        o = rc.go(r, law, dense=True)
        d = pd.DataFrame(o.dense, columns=["t", "x", "y", "delta", "v", "yaw", "yaw_rate", "slip", "steer_cmd", "accel_cmd"])
        out += d.assign(case=task["case"], run=name, failure=o.row["failure"]).to_dict("records")
    d = r.twin.log
    d = d[(d.t >= r.k0 * rc.TS - 1e-9)].assign(t=lambda q: q.t - r.k0 * rc.TS, case=task["case"], run="undisturbed", failure="")
    return out + d[["t", "x", "y", "delta", "v", "yaw", "yaw_rate", "slip", "case", "run", "failure"]].to_dict("records")


def examples(workers, lines):
    t = pd.read_csv(DIR / "cases.csv", keep_default_na=False)
    q = pd.read_csv(OUT / "search.csv.gz", keep_default_na=False)
    q = q[(q["first"] == 1) & (q.channels == "steer") & ~q.instant & q["assume"].eq("") & q.saved].set_index("case")
    pick, tasks, pool = chosen(), [], {x["case"]: x for x in drawn(("failed",))}
    for z in C["examples"]:
        c = t[(t.role == "failed") & (t.family == z["family"]) & (t.speed == z["speed"]) & (t.failure == z["failure"]) & t.case.isin(q.index)].case.iloc[0]
        steer, accel = ([float(x) for x in q.loc[c, k].split()] for k in ("steer", "accel"))
        tasks.append({**pool[c], "law": dict(kind="sequence", first=1, n=len(steer), steer=steer, accel=accel), "rule": picks(pool[c]["track"], pick)[False]})
    save(flat(spread(_example, tasks, C["line"], min(workers, len(tasks)), "examples", threshold())), "examples")


# ------------------------------------------------------------------------------------------------ recovery map
def _map(task):
    """One place, speed, friction level and controller: every state of the grid, reached by a force and a moment during one interval."""
    r, = rc.prepare({k: v for k, v in task.items() if k not in ("grid", "search")})
    out, b = [], {k: C["search"][k] for k in ("samples", "elite", "rounds", "starts")}
    for beta, dr in task["grid"]:
        e = rc.push_to(r, beta, dr)
        r.case["events"], r.first = [e], None
        r.first = o = rc.go(r, keep=(1,))
        x = o.snaps.get(1)
        ids = dict(track=task["track"], corner=task["corner"], speed=SPEED[families.split(task["plan"])[1]], mu_scale=task["mu_scale"], beta=beta, dr=dr)
        got = dict(beta_got=x["x"][6] if x else None, dr_got=x["x"][5] - x["x"][3] * float(r.tk.ref.kappa_at(x["s"])) if x else None, ey_got=x["ey"] if x else None, force=e["force"], moment=e["moment"])
        out.append(dict(**ids, who=task["controller"], **got, **result(o)))
        if task["search"]:
            for channels in ("steer", "both"):
                s = dict(saved=True) if rc.saved(o.row) else rc.search(r, first=1, lengths=C["search"]["lengths"], channels=channels, budget=b, whole=False)  # the controller itself is the first try
                out.append(dict(**ids, who=f"search, {channels}", **got, failure="" if s["saved"] else "not found", saved=s["saved"]))
    return out


def recovery_map(workers, lines, pilot=False):
    z = C["map"]
    beta, dr = (np.round(np.linspace(*z[k]), 6)[::z["pilot"]["every"] if pilot else 1] for k in ("beta", "dr"))
    grid, tasks = [(float(a), float(b)) for a in beta for b in dr], []
    for c in families.push_cases(C["line"], C["tracks"], [p for p in C["plans"] if SPEED[p] in z["speeds"]], ["straight"], controllers=list(CTL[:2] if pilot else CTL)):
        if [c["track"], c["corner"]] in z["places"][:z["pilot"]["places"] if pilot else None] and c["mu_scale"] in z["mu_scale"]:
            for part in np.array_split(np.arange(len(grid)), 1 if pilot else 4):
                tasks.append({**c, "events": [e for e in c["events"] if e["kind"] == "yaw"][:1], "grid": [grid[i] for i in part], "search": c["controller"] == CTL[0]})
    save(flat(spread(_map, tasks, C["line"], workers, "map")), "map_pilot" if pilot else "map")


PARTS = dict(subset=lambda w, _: subset(w), audit=audit, walls=walls, limits=limits, actions=fixed_actions, search=run_search, rule=rule, rule_delay=rule_delay, rule_all=rule_all, examples=examples, map=recovery_map)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=PARTS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lines", nargs="+", choices=families.LINES, default=None, help="for audit and walls: not all of the lines in the config")
    ap.add_argument("--pilot", action="store_true", help="for map")
    a = ap.parse_args()
    t0 = time.time()
    if a.part != "subset" and (new := changed_code()):
        print("warning: changed since the cases were drawn:", ", ".join(new), flush=True)
    PARTS[a.part](a.workers, a.lines, **(dict(pilot=True) if a.pilot else {}))
    print(f"{a.part}: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
