"""When does the learned residual help, and when does it hurt? Phase IV-A (docs/phase4a.md, configs/phase4a.yaml).

    uv run python -m pilot.counterfactual sample                 # draws the cases from the saved runs, writes benchmarks/phase4a/ (once)
    uv run python -m pilot.counterfactual run --out results/phase4a [--parts dev val final]
    uv run python -m pilot.counterfactual show dev-pushes-10240   # one case with its branches, in words

``saved`` reads what Phase II has driven at 12 m/s on L2, ``pairs`` puts every run with a residual beside the run of SlipMPC alone in the same scenario.
``drive`` takes one of these runs, drives it again with ``pilot.session``, checks it against its saved row, and branches it: residual off, halved, or from
another seed. A branch is the same run to the last bit up to the chosen control step, so everything after it is the effect of the change.

This is an experiment on recorded runs. No controller decides here when to intervene, and nothing in Phases I to III is changed.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import dataclasses  # noqa: E402
import datetime  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from . import bench, disturb, families, fastmpc, recover, room, telemetry  # noqa: E402
from .checkpoints import find, manifest, sha256  # noqa: E402
from .closedloop import ROOT  # noqa: E402
from .residual_env import ResidualPolicy  # noqa: E402
from .session import Change, Push, Session, Setup, branch, cases  # noqa: E402
from .session.core import undisturbed  # noqa: E402
from .session.setup import controller_of, track_of  # noqa: E402

CONFIG, DIR, PAGE = ROOT / "configs/phase4a.yaml", ROOT / "benchmarks/phase4a", ROOT / "docs/phase4a.md"
FROZEN = ("configs/phase4a.yaml", "pilot/counterfactual.py", "results/phase4a/analysis.py", *(f"pilot/session/{f}.py" for f in ("branch", "core", "probe", "push", "setup", "verdict")), "pilot/fastmpc.py", *disturb.FROZEN)
MPC = "slip-mpc"
FILES = {"laps": "laps", "more": "laps_more_starts", "stints": "stints", "p2": "p2", "pushes": "pushes"}  # kind of run: saved table
SCENARIO = ["set", "kind", "track", "direction", "mu_scale", "scenario", "corner", "place", "push", "level", "side"]  # what two controllers have in common
CATEGORIES = {(True, True): "both succeed", (False, True): "RL rescues", (True, False): "RL causes failure", (False, False): "both fail"}  # (SlipMPC safe, residual safe)
TS = 0.05


def spec() -> dict:
    return yaml.safe_load(CONFIG.read_text())


# ------------------------------------------------------------------------------------------------ what Phase II has saved
def saved(where: str) -> pd.DataFrame:
    """Every run at 12 m/s on L2 of one set of tracks. ``case``: set, kind and row of the saved table."""
    c, out = spec(), []
    plan = families.plan_on(c["configuration"]["line"], c["configuration"]["plan"])
    for kind, name in FILES.items():
        f = ROOT / c["sets"][where] / f"{name}.csv.gz"
        if not f.exists():
            continue
        d = pd.read_csv(f, low_memory=False, float_precision="round_trip")
        d = d[d.plan == plan]
        if kind == "pushes":
            d = d.rename(columns={"kind": "push"}).assign(scenario=-1, direction=d.direction if "direction" in d else "forward")
        else:
            d = d.assign(corner="", place="", push="", level="", side=0, twin_failure="")
        out.append(d.assign(set=where, kind=kind, case=[f"{where}-{kind}-{i}" for i in d.index]))
    d = pd.concat(out, ignore_index=True)
    d["failure"], d["twin_failure"], d["safe"] = d.failure.fillna(""), d.twin_failure.fillna(""), d.safe.astype(bool)
    d["seed"] = [-1 if x == MPC else int(x.split(":")[1]) for x in d.controller]
    return d


def pairs(d: pd.DataFrame) -> pd.DataFrame:
    """One row per run with a residual, with ``category``: what SlipMPC alone and this policy made of the same scenario.

    ``usable``: the push hit two cars that would have been safe without it. Runs of a kind that SlipMPC has not driven are left out."""
    a, b = d[d.seed < 0], d[d.seed >= 0]
    keep = ["safe", "failure", "twin_failure", "case", "fail_progress"]
    m = b.merge(a[[*SCENARIO, *keep]], on=SCENARIO, suffixes=("", "_mpc"), validate="many_to_one")
    m["category"] = [CATEGORIES[x, y] for x, y in zip(m.safe_mpc, m.safe)]
    m["usable"] = (m.twin_failure == "") & (m.twin_failure_mpc == "")
    return m


# ------------------------------------------------------------------------------------------------ the sample
def _nearest(target, pool: pd.DataFrame, taken: set):
    """The safe run closest to a failed one: same policy, friction and disturbance, then the same track, place and direction of the push, then speed."""
    p = pool[~pool.case.isin(taken)]
    if p.empty:
        return None
    cost = 10.0 * (p.track != target.track) + (p.v0 - target.v0).abs()
    if target.kind == "pushes":
        cost += 3.0 * (p.place != target.place) + 2.0 * (p.side * p.turn != target.side * target.turn)
    else:
        o = bench.spec()["p2"]["offsets"]
        cost += sum(((p[k] - getattr(target, k)) / o[n]).abs() for k, n in (("ey0", "e_y"), ("epsi0", "heading"), ("dv0", "speed")))
    return p.loc[cost.idxmin()]


def draw() -> pd.DataFrame:
    """The cases: a random part with weights, so that it stands for all saved runs, and for every failure in it the most similar safe run.

    ``weight``: how many saved runs one case stands for, 0 if it is only there as a match. ``match_of``: the failure it was chosen for.
    ``anchor_m``: laps only, the distance from the start at which the failure happened that the case is about; empty for its own."""
    c = spec()["sample"]
    rng, out = np.random.default_rng(c["seed"]), []

    def take(g, n=None):
        pick = g if n is None or len(g) <= n else g.iloc[np.sort(rng.choice(len(g), n, replace=False))]
        out.append(pick.assign(weight=len(g) / len(pick), match_of="", anchor_m=np.nan))

    for where in spec()["sets"]:
        m = pairs(saved(where)).sort_values("case", key=lambda x: x.str.rsplit("-", n=1).str[1].astype(int), kind="stable")
        for (push, level, seed, cat), g in m[(m.kind == "pushes") & m.usable].groupby(["push", "level", "seed", "category"]):
            take(g, c["pushes"]["best" if seed == c["best_fixed"] else "other"])
        for (seed, cat), g in m[m.kind == "p2"].groupby(["seed", "category"]):
            take(g, c["p2"]["both_succeed"] if cat == "both succeed" else None)
        laps = m[m.kind.isin(["laps", "more"])]
        for (seed, cat), g in laps[laps.category != "both succeed"].groupby(["seed", "category"]):
            take(g, c["laps"]["rl_rescues"] if cat == "RL rescues" else None)
            if cat == "RL rescues":
                out[-1] = out[-1].assign(anchor_m=out[-1].fail_progress_mpc)
        done = pd.concat([x for x in out if (x.set == where).all()])
        taken, more = set(), []
        for t in done[~done.safe].itertuples():
            if t.kind in ("laps", "more"):  # the same lap with the lowest other seed that gets through
                key = [k for k in SCENARIO if k not in ("corner", "place", "push", "level", "side")]
                q = laps[np.logical_and.reduce([laps[k] == getattr(t, k) for k in key]) & laps.safe]
                best = None if q.empty else q.sort_values("seed").iloc[0]
            else:
                same = ["kind", "seed", "mu_scale", "push", "level"]
                best = _nearest(t, m[np.logical_and.reduce([m[k] == getattr(t, k) for k in same]) & m.safe & m.usable], taken)
            if best is not None:
                taken.add(best.case)
                more.append({**best.to_dict(), "match_of": t.case, "weight": 0.0, "anchor_m": t.fail_progress if t.kind in ("laps", "more") else np.nan})
        out.append(pd.DataFrame(more))
    d = pd.concat(out, ignore_index=True)
    # a safe run that was drawn and is also a match stays one case, with its weight; the same lap for two failures is two cases, with two places
    d["anchor_key"] = d.anchor_m.fillna(-1.0).round(3)
    first = d.sort_values("weight", ascending=False, kind="stable").groupby(["case", "anchor_key"], sort=False)
    d = first.agg({**{k: "first" for k in d if k not in ("case", "anchor_key", "match_of")}, "match_of": lambda x: " ".join(v for v in x if v)}).reset_index()
    cols = ["case", *SCENARIO, "seed", "category", "failure", "failure_mpc", "weight", "match_of", "anchor_m"]
    d = d[cols].sort_values(["set", "kind", "track", "direction", "mu_scale", "seed", "corner", "place", "case", "anchor_m"], ignore_index=True)
    return d.assign(id=[f"{c}@{a:.1f}" if a == a else c for c, a in zip(d.case, d.anchor_m)])[["id", *cols]]


def protocol() -> str:
    """The protocol on the page: everything between the headings "Protocol" and "Results"."""
    text = PAGE.read_text()
    a, b = text.index("\n## Protocol\n"), text.find("\n## Results\n")
    return text[a:b if b > 0 else None].strip()


def write_sample():
    if (DIR / "protocol.json").exists():
        sys.exit(f"error: {DIR} exists. The cases are drawn once")
    DIR.mkdir(parents=True, exist_ok=True)
    d = draw()
    d.to_csv(DIR / "cases.csv", index=False)
    sources = [f"{folder}/{n}.csv.gz" for folder in spec()["sets"].values() for n in FILES.values() if (ROOT / folder / f"{n}.csv.gz").exists()]
    m = dict(name="phase4a", created=datetime.datetime.now().isoformat(timespec="seconds"), git=telemetry._git(), settings=spec(), protocol_sha256=hashlib.sha256(protocol().encode()).hexdigest(),
             sha256={"benchmarks/phase4a/cases.csv": sha256(DIR / "cases.csv"), **{f: sha256(ROOT / f) for f in dict.fromkeys((*FROZEN, *sources))}}, checkpoints=[{k: e[k] for k in ("seed", "asset", "sha256")} for e in manifest()["checkpoints"]],
             versions=telemetry.versions())
    (DIR / "protocol.json").write_text(json.dumps(m, indent=1) + "\n")
    print(d.groupby(["set", "kind", "category"]).size().unstack(fill_value=0), f"\n{len(d)} cases")


def changed() -> list[str]:
    """What differs from the freeze: settings, code, cases, saved runs, or the protocol on the page."""
    m = json.loads((DIR / "protocol.json").read_text())
    return [f for f, h in m["sha256"].items() if not (ROOT / f).exists() or sha256(ROOT / f) != h] + ["the protocol"] * (hashlib.sha256(protocol().encode()).hexdigest() != m["protocol_sha256"])


def cases_table() -> pd.DataFrame:
    return pd.read_csv(DIR / "cases.csv", keep_default_na=False, na_values={"anchor_m": [""]}, float_precision="round_trip")


# ------------------------------------------------------------------------------------------------ one saved run as a Setup
@functools.lru_cache(maxsize=4)
def _saved(where: str) -> pd.DataFrame:
    return saved(where).set_index("case", drop=False)


def row_of(case: str) -> dict:
    return _saved(case.split("-")[0]).loc[case].to_dict()


def _plain(r: dict) -> Setup:
    c = spec()["configuration"]
    return Setup(track=r["track"], direction=r["direction"], line=c["line"], plan=c["plan"], mu_scale=float(r["mu_scale"]), controller=MPC if r["seed"] < 0 else "slip-rl", seed=None if r["seed"] < 0 else int(r["seed"]))


@functools.lru_cache(maxsize=16)
def _places(track: str) -> pd.DataFrame:
    """The places of the pushes on L2 with all digits: the saved tables have 9, too few to drive the same run."""
    d = disturb.places(track)
    return room.on_line(families.track_on("L2", track), d[d.plan == ""])


@functools.lru_cache(maxsize=32)
def _run_in(track: str, corner: str, place: str, mu: float, seed: int):
    """Where the run before a push starts, and how the undisturbed one goes: the steps of ``pilot.disturb.simulate``, as in ``pilot.session.cases``."""
    r = dict(track=track, direction="forward", mu_scale=mu, seed=seed)
    s, p, c = _plain(r), _places(track), disturb.spec()
    tk, at = track_of(s), float(p[(p.corner == corner) & (p.place == place)].s.iloc[0])
    back = recover.start_of(dict(s=at, mu_scale=mu), tk, controller_of(s, tk.cfg))
    start = (at - back) % tk.ref.length
    twin = undisturbed(dataclasses.replace(s, start_s=start), c["run_in_s"] + c["window_s"] + 1.0)
    t0 = float(twin.log.t.iloc[int(np.flatnonzero(twin.log.progress.to_numpy() >= back - disturb.NEAR)[0])])
    return start, back, round((t0 + c["window_s"]) / TS) * TS, round(t0 / TS)


def setup_of(r: dict) -> tuple[Setup, int]:
    """What Phase II drove for this row of ``saved``, and the control step at which the disturbance begins (0 for starts, -1 for laps)."""
    s, k = _plain(r), int(r["scenario"])
    if r["kind"] == "pushes":
        start, back, duration, k0 = _run_in(r["track"], r["corner"], r["place"], float(r["mu_scale"]), int(r["seed"]))
        e = recover.push_of({"kind": r["push"], "value": float(r["value"]), "side": int(r["side"])})
        return dataclasses.replace(s, start_s=start, duration=duration, pushes=(Push(e["force"], e["moment"], e["intervals"], at_m=back - disturb.NEAR),), until_normal=True), k0
    if r["set"] == "final":  # from the tables of step 5
        return cases.setup_of({**r, "line": s.line, "plan": s.plan}), 0 if r["kind"] == "p2" else -1
    if r["kind"] == "laps":
        return dataclasses.replace(s, start=k), -1
    if r["kind"] == "more":  # as in pilot.families._laps_from
        old, tk = bench.bench_track(r["track"], line_file=""), track_of(s)
        x = (k + 0.5) / families.spec()["more_starts"]["per_track"] * old.ref.length
        return dataclasses.replace(s, start_s=float(tk.ref.project(*old.ref.pose_at(x)[:2])[0])), -1
    if r["kind"] != "p2":
        raise ValueError(f"runs of the kind {r['kind']!r} are not driven again")
    d = bench.scenarios_of(r["track"])["p2_draws"]
    d = room.on_line(track_of(s), d[d.draw == k]).iloc[0]
    return dataclasses.replace(s, start_s=float(d.s), **{c: float(d[c]) for c in ("ey0", "epsi0", "dv0")}, duration=float(bench.spec()["p2"]["duration_s"])), 0


def off_by(r: dict, run: Session, k0: int) -> float:
    """How far a finished run is from its saved row: the largest relative difference of time, lateral error and sideslip; infinite for another verdict."""
    v, out = run.verdict, run.result()
    if v["failure"] != r["failure"]:
        return math.inf
    t0 = k0 * TS if r["kind"] == "pushes" else 0.0
    log = out.log[out.log.t >= t0 - 1e-9]
    now = dict(time_s=out.end["t"] - t0, beta_max=float(log.slip.abs().max()), max_ey=float(log.e_y.abs().max()) if r["kind"] == "pushes" else out.metrics["max_ey"])
    return max(cases.apart(float(r[k]), float(x)) for k, x in now.items())


# ------------------------------------------------------------------------------------------------ driving
def variants(seed: int, controls=True) -> dict[str, dict]:
    """{name: what ``Change`` changes}. The other seeds are called seed0, seed1, seed2."""
    c = spec()
    return {**c["variants"], **{f"seed{s}": dict(seed=s) for s in c["seeds"] if s != seed}, **(c["controls"] if controls else {})}


def _until(run: Session, k: int):
    """Drives on until ``k`` control steps are done, or the run is over."""
    run.advance(max(0, k - len(run.frames)))


def _row(name, instant, at, run: Session, same: bool, t0: float, until: float | None) -> dict:
    """How a run went. ``t_violation`` counts from ``t0``. ``safe``: no rule broken until ``until`` (laps) or until the end."""
    v = run.first_violation
    t = v["t"] if v else math.inf
    fine = lambda n: max((float(np.abs(f["fine"][n]).max()) for f in run.frames[at:] if until is None or f["t"] <= until), default=math.nan)  # noqa: E731
    return dict(variant=name, instant=instant, at=at, same_before=same, safe=not run.verdict["failure"] if until is None else t > until, failure=run.verdict["failure"], rule=v["rule"] if v else "", t_violation=t - t0 if v else math.nan, outcome=run.outcome,
                steps=len(run.frames), max_ey=fine("e_y"), beta_max=fine("slip"), whole=run.done)


def shadows(run: Session, seeds) -> dict[int, np.ndarray]:
    """What each policy would have added at every control step of this run, shown the same inputs, the residual that was really applied before included."""
    out = {}
    for s in seeds:
        policy = ResidualPolicy.from_rc(str(find(s)), run.cfg["residual"])()
        out[s] = np.array([float(np.clip(policy.model.predict(f["policy"].astype(np.float32), deterministic=True)[0][0], -1, 1)) * policy.r_max for f in run.frames])
    return out


def series(run: Session, first: int, last: int, seeds) -> pd.DataFrame:
    """What happened in the control steps ``first`` to ``last``: the car, the tires, every part of the steering command, the MPC's plan, the other policies."""
    fr, ref = run.frames, run.track.ref
    t = np.concatenate([f["fine"]["t"] for f in fr])
    past = {n: np.concatenate([f["fine"][n] for f in fr]) for n in ("yaw_rate", "e_y")}
    other, rows, wheelbase = shadows(run, seeds), [], run.car["lf"] + run.car["lr"]
    at = lambda n, x: float(np.interp(x, t, past[n])) if x <= t[-1] + 1e-9 else math.nan  # noqa: E731
    for k in range(max(first, 0), min(last, len(fr))):
        f, p, fine = fr[k], fr[k]["plan"], fr[k]["fine"]
        top = lambda n: float(np.abs(fine[n]).max())  # noqa: B023, E731
        kap = float(ref.kappa_at(f["s"]))
        q = dict(plan_ey=math.nan, plan_alpha_rear=math.nan, miss_yaw_rate=math.nan, miss_ey=math.nan)
        if p:
            q = dict(plan_ey=float(np.abs(p["e_y"]).max()), plan_alpha_rear=float(np.abs(p["alpha_rear"]).max()), miss_yaw_rate=at("yaw_rate", p["t"][0]) - float(p["yaw_rate"][0]), miss_ey=at("e_y", p["t"][4]) - float(p["e_y"][4]))
        rows.append(dict(k=k, t=f["t"], v=f["v"], v_plan=f["v_plan"], kappa=kap, e_y=f["e_y"], e_psi=f["e_psi"], beta=f["slip"], yaw_rate=f["yaw_rate"], excess=f["yaw_rate"] - f["v"] * kap, delta=f["delta"], delta_mpc=f["delta_mpc"], delta_res=f["delta_res"], delta_cmd=f["delta_cmd"],
                         steer_line=wheelbase * kap, a_mpc=f["a_mpc"], slack=f["slack_max"], alpha_front=top("alpha_front"), alpha_rear=top("alpha_rear"), slide_front=top("slide_front"), slide_rear=top("slide_rear"), use_front=top("tire_use_front"), use_rear=top("tire_use_rear"), **q,
                         outside=len(f["policy_outside"]), flags=" ".join(f["flags"]), **{f"res{s}": other[s][k] for s in seeds}))
    return pd.DataFrame(rows)


def drive(case: dict, every_check=True) -> tuple[list[dict], pd.DataFrame, list[Session]]:
    """One case: the run as it was, checked against its saved row, and its branches. Returns (one row per run, the course of two of them, the runs)."""
    c, r = spec(), row_of(case["case"])
    b, (setup, k0) = c["branch"], setup_of(r)
    base, lap, anchor = Session(setup), case["kind"] in ("laps", "more"), case["anchor_m"]
    if lap and anchor == anchor:  # about the place where another run of this lap failed
        while not base.done and base.sim.progress - base.sim.progress0 < anchor:
            base.step()
        t_event = base.t
        _until(base, len(base.frames) + round(b["past_s"] / TS))
        off = math.nan  # not driven to its end, so there is nothing to compare
    else:
        base.advance()
        off = off_by(r, base, k0) if every_check else math.nan
        t_event = base.first_violation["t"] if lap else k0 * TS
    if lap:
        until, whole = t_event + b["past_s"], anchor != anchor and case["mu_scale"] > c["stress_mu"]  # failed laps of the judged levels are driven to the finish
        at = {"lead": max(0, int(t_event / TS) - b["lead_steps"])}
    else:
        until, whole = None, True
        at = {"onset": k0, "after": k0 + b["after_steps"]} if case["kind"] == "pushes" else {"onset": 0}
    rows, runs, keep = [_row("original", "", 0, base, True, t_event, until)], [base], {}
    broken = base.first_violation["step"] if base.first_violation else math.inf
    if not case["weight"]:  # only there to be compared with a failure: the first moment is enough
        at = dict([next(iter(at.items()))])
    for instant, k in at.items():
        if k > min(len(base.frames), broken):  # too late to change anything
            continue
        for name, what in variants(int(case["seed"]), controls=case["weight"] > 0 and (case["kind"] != "pushes" or instant == "after")).items():
            new, same = branch(base, Change(at=k, **what))
            _until(new, 10**9 if whole else round(until / TS) + 1)
            rows.append(_row(name, instant, k, new, same["identical"], t_event, until))
            runs.append(new)
            keep[instant, name] = new
    k1 = next(iter(at.values()))
    log = [series(x, k1 - 4, k1 + 60, c["seeds"]).assign(variant=n) for n, x in (("original", base), ("off", keep.get((next(iter(at)), "off")))) if x is not None]
    head = dict(id=case["id"])
    for x in runs:
        x.close()
    return [{**head, "off_by": off if i == 0 else math.nan, **x} for i, x in enumerate(rows)], pd.concat(log).assign(**head), runs


def _many(batch):
    out = []
    for c in batch:
        rows, log, _ = drive(c)
        out.append((rows, log))
    return out


def drive_all(d: pd.DataFrame, workers=8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All cases in parallel, in small batches of neighbours, so that they share a track and a run-in. The order does not depend on timing."""
    lap = d.kind.isin(["laps", "more"])
    todo, size = d[~lap].to_dict("records"), 6
    batches, got, t0 = [[c] for c in d[lap].to_dict("records")] + [todo[i:i + size] for i in range(0, len(todo), size)], {}, time.time()  # laps take longest: first, and one by one
    with ProcessPoolExecutor(min(workers, len(batches)), initializer=fastmpc.enable) as ex:
        fs = {ex.submit(_many, b): i for i, b in enumerate(batches)}
        for n, f in enumerate(as_completed(fs), 1):
            if f.exception():
                ex.shutdown(wait=False, cancel_futures=True)
            got[fs[f]] = f.result()
            if n % max(1, len(batches) // 10) == 0:
                print(f"  {n} of {len(batches)} batches, {time.time() - t0:.0f} s", flush=True)
    res = [x for i in sorted(got) for x in got[i]]
    return pd.DataFrame([r for rows, _ in res for r in rows]), pd.concat([log for _, log in res], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(prog="python -m pilot.counterfactual", description="Phase IV-A: the same runs with another residual from a chosen moment on.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample", help="draw the cases and freeze protocol, settings and code (once)")
    r = sub.add_parser("run", help="drive the cases and their branches")
    r.add_argument("--parts", nargs="+", choices=tuple(spec()["sets"]), default=tuple(spec()["sets"]))
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=8)
    sub.add_parser("show", help="one case with its branches").add_argument("id")
    a = ap.parse_args()
    if a.cmd == "sample":
        return write_sample()
    d = cases_table()
    if a.cmd == "show":
        d = d[d.id == a.id]
        if d.empty:
            sys.exit(f"error: no case {a.id!r} in {DIR / 'cases.csv'}")
        rows, _, runs = drive(d.iloc[0].to_dict())
        for x, run in zip(rows, runs):
            print(f"{x['variant']:12} {x['instant']:6} step {x['at']:4}  {'safe' if x['safe'] else 'NOT SAFE':9} {run.verdict['text']}")
        return None
    if bad := changed():
        sys.exit("error: changed since the protocol was frozen: " + ", ".join(bad))
    out = pathlib.Path(a.out)
    if there := [p for p in a.parts if (out / f"{p}_runs.csv.gz").exists()]:
        sys.exit(f"error: already driven: {', '.join(there)}")
    out.mkdir(parents=True, exist_ok=True)
    for part in a.parts:
        git, t0, mine = telemetry._git(), time.time(), d[d.set == part]
        print(f"== {part}: {len(mine)} cases", flush=True)
        runs, log = drive_all(mine, a.workers)
        for n, x in (("runs", runs), ("series", log)):
            x.to_csv(out / f"{part}_{n}.csv.gz", index=False, float_format="%.6g", compression=dict(method="gzip", mtime=0))
        info = dict(part=part, git=git, protocol=sha256(DIR / "protocol.json"), cases=len(mine), runs=len(runs), seconds=round(time.time() - t0), workers=a.workers, solver="pilot.fastmpc", finished=datetime.datetime.now().isoformat(timespec="seconds"),
                    not_same_before_the_branch=int((~runs.same_before.astype(bool)).sum()), largest_difference_to_saved_row=float(runs.off_by.max()))
        (out / f"{part}_run.json").write_text(json.dumps(info, indent=1) + "\n")
        print(info, flush=True)


if __name__ == "__main__":
    main()
