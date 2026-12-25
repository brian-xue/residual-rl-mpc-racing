"""Disturbances of a car that is already driving: Phase II, step 1.5 (docs/phase2_step15.md, configs/phase2_step15.yaml).

    uv run python -m pilot.disturb calibrate      # size of the pushes, on tracks that the comparison does not use; writes
                                                  # benchmarks/phase2_step15/ (once; refuses to change it)
    uv run python -m pilot.disturb run pushes --out results/phase2/step15

A run starts ``run_in_s`` before the place of the disturbance, in a steady state. When the car gets there, it is pushed (``side``, ``yaw``)
or moved (``offset``: a P2 draw in motion). Nothing is reset: simulation, actuator queues, controller and policy carry on.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from . import bench, telemetry  # noqa: E402
from .checkpoints import find, sha256  # noqa: E402
from .closedloop import ROOT  # noqa: E402
from .control import make_controller  # noqa: E402
from .diagnostics import tire_use  # noqa: E402
from .runner import run  # noqa: E402
from .sim import NOMINAL_PARAMS  # noqa: E402

CONFIG = ROOT / "configs/phase2_step15.yaml"
DIR = ROOT / "benchmarks/phase2_step15"
CALIBRATION = ROOT / "runs/phase2_step15_calibration.csv.gz"  # every calibration run, not in git
FROZEN = ("configs/phase2_step15.yaml", "configs/phase2.yaml", "configs/phase1.yaml", "pilot/disturb.py", "pilot/bench.py", "pilot/closedloop.py", "pilot/control.py", "pilot/diagnostics.py",
          "pilot/mpc.py", "pilot/reference.py", "pilot/residual_env.py", "pilot/runner.py", "pilot/tires.py", "pilot/trim.py", "pilot_core/src/kernel.rs", "uv.lock")
NEAR = 0.05  # [m] a control instant this close before the place counts as being there
BEFORE = "before the place"  # ``failure`` of a run whose undisturbed twin fails before the car could be pushed
_C: dict = {}


def spec() -> dict:
    if "spec" not in _C:
        _C["spec"] = yaml.safe_load(CONFIG.read_text())
    return _C["spec"]


@dataclass
class Disturbance:
    """One event in a run, given to ``pilot.runner.run(disturb=...)``. It begins at the first control instant at or after ``at_m``
    metres from the start. Nothing is reset, and the controller is not told.

    Either a push that acts for ``intervals`` control intervals of 50 ms, or an ``offset`` that puts the car at once where a P2 start
    with the same offsets would begin (``ey0``, ``epsi0``, ``dv0``), but with its own yaw rate, sideslip, steering and history."""

    at_m: float
    force: float = 0.0  # side force at the centre of gravity [N], > 0 to the left
    moment: float = 0.0  # yaw moment [N m], > 0 counter-clockwise
    intervals: int = 2
    offset: dict | None = None
    t: float | None = None  # when and where it began; None = never reached
    s: float | None = None
    m: float | None = None
    before: dict | None = None  # the car just before it: what a P2 start does not have

    def __call__(self, sim):
        if self.t is None:
            m = sim.progress - sim.progress0
            if m < self.at_m:
                return None
            self.t, self.s, self.m, self.left = float(sim.t), float(sim.s), float(m), 0 if self.offset else self.intervals
            self.before = dict(e_y=float(sim.e_y), dv=float(sim.v - sim.vp), course=float(sim.e_psi + sim.st[6]), delta=float(sim.st[2]), yaw_rate=float(sim.st[5]), beta=float(sim.st[6]),
                               steer_cmd=float(sim.delta_cmd), steer_residual=float(sim.command.info["delta_res"]) if sim.command else 0.0)
            if self.offset:
                sim.displace(**self.offset)
        if self.left == 0:
            return None
        self.left -= 1
        return self.force / NOMINAL_PARAMS["m"], self.moment / NOMINAL_PARAMS["I"]


class _BackToNormal:
    """Ends a run once the car has been within the recovery band of its undisturbed run, at equal progress, for ``hold_s``."""

    def __init__(self, twin: pd.DataFrame, d: Disturbance):
        c = bench.spec()["recovery"]
        # hold_s needs 21 samples; one more, because the instant at which a run is stopped is not in its log
        self.d, self.band, self.need, self.n = d, c["band"], int(round(c["hold_s"] / 0.05)) + 2, 0
        self.p, self.ey, self.v = (twin[k].to_numpy() for k in ("progress", "e_y", "v"))

    def __call__(self, sim) -> bool:
        if self.d.t is None:
            return False
        m = sim.progress - sim.progress0
        ok = abs(sim.e_y - np.interp(m, self.p, self.ey)) <= self.band["e_y"] and abs(sim.v - np.interp(m, self.p, self.v)) <= self.band["speed"]
        self.n = self.n + 1 if ok else 0
        return self.n >= self.need


# ------------------------------------------------------------------------------------------------ places
def places(name: str) -> pd.DataFrame:
    """Where the car is disturbed: one row per corner, place and, for events, plan. Made from the line and the plans only."""
    tk, c = bench.bench_track(name), spec()["places"]
    ref, L = tk.ref, tk.ref.length
    g = bench.scenarios_of(name)["gates"]
    ends = [(float(a.s), float(b.s), a.sector) for a, b in zip(g.itertuples(), g.iloc[1:].itertuples()) if a.sector[0] == "C"]
    rows = []
    for k, (a, b, corner) in enumerate(ends):
        before = (a - ends[k - 1][1]) % L
        if before < c["min_straight_m"]:
            continue
        i = (int(ref.idx(a)) + np.arange(int(round(((b - a) % L) / ref.ds)) + 1)) % ref.n
        apex = i[int(np.abs(ref.kappa[i]).argmax())]
        turn = int(np.sign(ref.kappa[apex]))  # 1: the corner turns left
        at = dict(straight=a - before / 2, approach=a - c["approach_m"], entry=a, apex=float(ref.s[apex]), exit=b)
        rows += [dict(corner=corner, place=p, plan="", s=at[p] % L, turn=turn, straight_m=before) for p in c["fixed"]]
        j = (int(ref.idx(a)) - np.arange(int(before / ref.ds))[::-1]) % ref.n  # the straight, in driving direction
        for plan in spec()["plans"]:
            v = bench.speeds(bench.all_plans(tk)[plan])[0][j]
            rows.append(dict(corner=corner, place="braking", plan=plan, s=float(ref.s[j[np.flatnonzero(v >= v.max() - 0.05)[-1]]]), turn=turn, straight_m=before))
    d = pd.DataFrame(rows)
    i = ref.idx(d.s.to_numpy())
    return d.assign(track=name, x=ref.x[i], y=ref.y[i])[["track", "corner", "place", "plan", "s", "x", "y", "turn", "straight_m"]]


# ------------------------------------------------------------------------------------------------ runs
def _start(track, s: float, seconds: float) -> float:
    """Distance [m] before ``s`` from which the car needs ``seconds`` on its plan."""
    v, ds, n = bench.speeds(track)[0], track.ref.ds, track.ref.n
    i, t, k = int(track.ref.idx(s)), 0.0, 0
    while t < seconds:
        k += 1
        t += ds / v[(i - k) % n]
    return k * ds


def ids_of(case: dict) -> dict:
    return {k: v for k, v in case.items() if k != "events"}


def simulate(case: dict) -> list[dict]:
    """One place, plan, controller and friction level: the undisturbed run, then every entry of ``case["events"]``.

    An event is dict(kind, level, value, side) for a push, dict(kind="offset", draw, ey0, epsi0, dv0) for a P2 draw in motion.
    ``case["whole_lap"]``: drive on to the end of a lap instead of stopping when the car is back to normal."""
    c, mu, s = spec(), case["mu_scale"], case["s"]
    tk = bench.planned_track(case["track"], case["plan"])
    a_lat, L = bench.requested(tk), tk.ref.length
    if case["controller"] not in _C:
        name, _, seed = case["controller"].partition(":")
        _C[case["controller"]] = make_controller(name, tk.cfg, find(int(seed)) if seed else None)
    ctl = _C[case["controller"]]
    moved, whole = case["events"][0]["kind"] == "offset", case.get("whole_lap", False)
    window = c["p2_in_motion"]["window_s"] if moved else 0.98 * float(np.sum(tk.ref.ds / bench.speeds(tk)[0])) - c["run_in_s"] if whole else c["window_s"]

    # Start so that a control instant falls on the place: the same point on the map for every plan and controller
    back, v, seen = _start(tk, s, c["run_in_s"]), bench.speeds(tk)[0], []
    gain = float(v[int(tk.ref.idx(s % L))] / v[int(tk.ref.idx((s - back) % L))])  # moving the start by d moves the car at an instant by about gain * d
    for _ in range(6):
        r = run(tk, ctl, a_lat, mu, (s - back) % L, duration=c["run_in_s"] + 1.0, stop=lambda sim: sim.progress - sim.progress0 >= back)
        p = np.r_[r.log.progress, r.end["progress"]]
        miss = float(back - p[int(np.abs(p - back).argmin())])
        if seen and abs(back - seen[-1][1]) > 1e-6:
            gain = float(np.clip((seen[-1][2] - miss) / (seen[-1][1] - back), 0.2, 5.0))
        seen.append((abs(miss), back, miss))
        if abs(miss) <= NEAR / 2:
            break
        back -= miss / gain
    back = min(seen)[1]
    start = (s - back) % L
    twin = run(tk, ctl, a_lat, mu, start, duration=c["run_in_s"] + window + 1.0)
    m = {**twin.metrics, "outcome": twin.metrics["outcome"] or "running"}
    why = bench.failure(m)
    fail_t = _when(why, twin) if why else np.inf
    here = np.flatnonzero(twin.log.progress.to_numpy() >= back - NEAR)  # control instants at or after the place: the first is where a disturbance begins
    if not len(here) and not why:
        raise RuntimeError(f"the undisturbed car does not reach the place: {ids_of(case)}")
    t0 = float(twin.log.t.iloc[here[0]]) if len(here) else np.inf
    v0 = float(np.interp(back, twin.log.progress, twin.log.v))
    base = dict(**ids_of(case), start_s=start, v0=v0, twin_failure=why if fail_t <= t0 + window else "", twin_fail_after=fail_t - t0 if why and len(here) else None)
    if fail_t <= t0:  # the undisturbed car has failed before it could be pushed
        return [dict(**base, **e, failure=BEFORE, safe=False) for e in case["events"]]
    rows = []
    for e in case["events"]:
        d = Disturbance(back - NEAR, intervals=c["push"]["intervals"], **(dict(offset={k: e[k] for k in ("ey0", "epsi0", "dv0")}) if moved else {dict(side="force", yaw="moment")[e["kind"]]: e["value"] * e["side"]}))
        usable = base["twin_failure"] == ""
        r = run(tk, ctl, a_lat, mu, start, duration=round((t0 + window) / 0.05) * 0.05, disturb=d, stop=_BackToNormal(twin.log, d) if usable and not (moved or whole) else None)
        rows.append({**base, **e, "place_error": d.m - back, **{f"before_{k}": v for k, v in d.before.items()}, **measure(r, twin.log if usable else None, d, tk, mu)})
    return rows


def _when(why: str, r) -> float:
    """Time at which a run failed."""
    return float(np.interp(bench.failure_place(why, r)[1], r.log.progress, r.log.t)) if why in ("off_track", "tracking", "solver") else r.end["t"]


def measure(r, twin, d: Disturbance, tk, mu) -> dict:
    """What the disturbance did. Deviations are against the undisturbed run at equal progress; times and distances count from the start
    of the disturbance. ``twin`` is None if the undisturbed run fails too."""
    m = {**r.metrics, "outcome": r.metrics["outcome"] or "running"}
    why = bench.failure(m)
    log = r.log[r.log.t >= d.t - 1e-9]
    if log.empty:  # being moved ended the run at once
        return dict(failure=why, safe=why == "", time_s=float(r.end["t"] - d.t), fail_t=0.0, fail_m=0.0, fail_s=d.s)
    lim, step = tk.cfg["limits"], tk.cfg["longitudinal"]["slip_mpc"]["da_max"]
    first = log[log.t <= d.t + 1.0]
    turn = r.log.delta_mpc.diff().abs().loc[first.index] >= lim["sv_max"] * tk.cfg["mpc"]["Ts"] - 1e-4
    use = tire_use(first, tk.cfg, mu)
    out = dict(failure=why, safe=why == "", time_s=float(r.end["t"] - d.t), max_ey=float(log.e_y.abs().max()), beta_max=float(log.slip.abs().max()),
               wall_min=min(tk.geo.wall_clearance(x, y, z) for x, y, z in zip(log.x, log.y, log.yaw)) if why != "wall_collision" else 0.0,
               use_front=float(use[:, 0].max()), use_rear=float(use[:, 1].max()),
               steer_limited=float((turn | (first.delta_cmd.abs() >= lim["s_max"] - 1e-6)).mean()), accel_limited=float((r.log.accel_cmd.diff().abs().loc[first.index] >= step - 1e-3).mean()))
    if why:
        s_f, p_f = bench.failure_place(why, r)
        g = bench.scenarios_of(tk.cfg["track"])["gates"]
        out.update(fail_s=s_f, fail_m=p_f - d.m, fail_t=_when(why, r) - d.t, fail_sector=bench.sector_at(g, s_f, float(g.s.iloc[0]), tk.ref.length))
    if twin is None:
        return out
    at = lambda k: np.interp(log.progress, twin.progress, twin[k])  # noqa: E731
    dey, dv = np.abs(log.e_y - at("e_y")), np.abs(log.v - at("v"))
    c = bench.spec()["recovery"]
    ok = ((dey <= c["band"]["e_y"]) & (dv <= c["band"]["speed"])).to_numpy()
    n = int(round(c["hold_s"] / 0.05)) + 1
    held = np.flatnonzero(np.convolve(ok.astype(int), np.ones(n, int), "valid") == n) if len(ok) >= n and not why else []
    out.update(peak_dey=float(dey.max()), peak_dbeta=float(np.abs(log.slip - at("slip")).max()), peak_dr=float(np.abs(log.yaw_rate - at("yaw_rate")).max()), recovered=bool(len(held)))
    if len(held):
        i = held[0]
        out.update(recovery_s=float(log.t.iloc[i] - d.t), recovery_m=float(log.progress.iloc[i] - d.m), time_lost=float(log.t.iloc[-1] - at("t")[-1]))
    return out


def _many(cases):
    return [r for c in cases for r in simulate(c)]


def drive(cases: list[dict], workers=8, setup=None) -> pd.DataFrame:
    """All cases in parallel, in batches of one track. The order of the rows does not depend on timing. ``setup``: as in ``bench.drive``."""
    size, batches = 12, []
    for t in sorted({c["track"] for c in cases}):
        mine = [(i, c) for i, c in enumerate(cases) if c["track"] == t]
        batches += [mine[k:k + size] for k in range(0, len(mine), size)]
    got, t0, shown = {}, time.time(), 0
    total = sum(len(c["events"]) for c in cases)
    with ProcessPoolExecutor(min(workers, len(batches)), initializer=setup) as ex:
        fs = {ex.submit(_many, [c for _, c in b]): b for b in batches}
        for f in as_completed(fs):
            if f.exception():
                ex.shutdown(wait=False, cancel_futures=True)  # stop here instead of driving the rest first
            got[fs[f][0][0]] = f.result()
            n = sum(map(len, got.values()))
            if n * 10 // total > shown:
                shown = n * 10 // total
                print(f"  {n} of {total} disturbed runs, {time.time() - t0:.0f} s", flush=True)
    print(f"{total} disturbed runs and {len(cases)} undisturbed ones, {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame([r for k in sorted(got) for r in got[k]])
    d["failure"], d["twin_failure"] = d.failure.fillna(""), d.twin_failure.fillna("")
    return d


def push_cases(tracks, plans, sizes: dict, controllers=None, mus=None, corners=None, keep=None) -> list[dict]:
    """``sizes``: {kind: {level: value}}. ``mus``: {level: friction levels}, or one list for all. ``corners``: only the first that many
    per track. ``keep``: only these places."""
    b, out = bench.spec(), []
    mus = mus or b["mu_scale"]["main"]
    every = mus if isinstance(mus, list) else sorted({m for v in mus.values() for m in v})
    events = {mu: [dict(kind=k, level=n, value=v, side=side) for k, lv in sizes.items() for n, v in lv.items() if isinstance(mus, list) or mu in mus[n] for side in (1, -1)] for mu in every}
    for t in tracks:
        d = places(t)
        d = d if corners is None else d[d.corner.isin(d.corner.unique()[:corners])]
        for p in d.itertuples():
            for plan in plans:
                if p.plan not in ("", plan) or (keep and p.place not in keep):
                    continue
                out += [dict(track=t, corner=p.corner, place=p.place, turn=p.turn, s=p.s, plan=plan, controller=a, mu_scale=mu, events=events[mu])
                        for mu in every for a in (controllers or b["controllers"])]
    return out


def p2_cases(tracks, plans, controllers=None) -> list[dict]:
    """Every P2 draw, raw and replacement, for a car that is already driving."""
    out = []
    for t in tracks:
        for d in bench.scenarios_of(t)["p2_draws"].itertuples():
            e = dict(kind="offset", draw=d.draw, raw=d.raw, screened=d.screened, ey0=d.ey0, epsi0=d.epsi0, dv0=d.dv0)
            out += [dict(track=t, corner="", place="", turn=0, s=d.s, plan=p, controller=a, mu_scale=float(d.mu_scale), events=[e]) for p in plans for a in (controllers or bench.spec()["controllers"])]
    return out


# ------------------------------------------------------------------------------------------------ calibration and freeze
def calibrate(workers=8) -> pd.DataFrame:
    """Drives every step of both pushes on the calibration tracks (configs/phase2_step15.yaml, push)."""
    c = spec()["push"]
    steps = {k: {f"{v:g}": v for v in vs} for k, vs in c["steps"].items()}
    return drive(push_cases(spec()["tracks"]["calibration"], [bench.reference_plan()], steps, corners=c["calibration_corners"], keep=spec()["places"]["fixed"]), workers)


def sizes_of(d: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """The size of each push from the calibration runs. Pooled over controllers on purpose."""
    c = spec()["push"]
    d = d[d.twin_failure == ""].copy()
    d["peak"] = d.peak_dey.where(d.safe, np.inf)
    t = d.groupby(["kind", "value"]).peak.median().reset_index(name="median_peak_m")
    t["runs"] = d.groupby(["kind", "value"]).size().to_numpy()
    sizes = {}
    for k in c["steps"]:
        q = t[t.kind == k]
        x, y = np.r_[0.0, q.value], np.r_[0.0, q.median_peak_m]
        if y[-1] < max(c["levels_m"].values()) or not (np.diff(y[np.isfinite(y)]) > 0).all():
            raise ValueError(f"the steps for {k} do not cover the levels:\n{q.to_string(index=False)}")
        ok = np.isfinite(y)  # past the last finite median more than half of the runs fail: np.interp then gives the last step before it
        sizes[k] = {n: float(f"{np.interp(z, y[ok], x[ok]):.2g}") for n, z in c["levels_m"].items()}
    return sizes, t


def freeze(sizes: dict, table: pd.DataFrame, out=DIR):
    """Places, push sizes and the state of the code, before the comparison is driven."""
    import datetime

    if (out / "manifest.json").exists():
        sys.exit(f"error: {out} exists. The scenarios are fixed; a new version needs its own folder")
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([places(t) for t in spec()["tracks"]["main"]]).to_csv(out / "places.csv", index=False, float_format="%.6f")
    table.to_csv(out / "calibration.csv", index=False, float_format="%.6g")
    m = dict(name="phase2-step15", created=datetime.date.today().isoformat(), git=telemetry._git(), settings=spec(), sizes=sizes,
             sha256={**{f: sha256(out / f) for f in ("places.csv", "calibration.csv")}, **{f: sha256(ROOT / f) for f in FROZEN}, "benchmarks/phase2_v2/p2_draws.csv": sha256(bench.DIR / "p2_draws.csv")},
             versions=telemetry.versions())
    (out / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")


def frozen() -> dict:
    """The manifest. Refuses changed settings or places; changed code is written into run.json."""
    m = json.loads((DIR / "manifest.json").read_text())
    if m["settings"] != spec():
        raise ValueError(f"{CONFIG.name} has changed since the scenarios were frozen")
    new = pd.concat([places(t) for t in spec()["tracks"]["main"]]).reset_index(drop=True)
    old = pd.read_csv(DIR / "places.csv").fillna({"plan": ""})
    if len(new) != len(old) or not np.allclose(new[["s", "x", "y"]], old[["s", "x", "y"]], atol=1e-5):
        raise ValueError("the places are not the frozen ones")
    return m


def changed_code() -> list[str]:
    m = json.loads((DIR / "manifest.json").read_text())
    return [f for f in FROZEN if sha256(ROOT / f) != m["sha256"][f]]


def whole_laps(cases: list[dict], n: int) -> list[dict]:
    """``n`` moderate or strong pushes spread evenly over the cases, to be driven to the end of the lap."""
    flat = [(c, e) for c in cases for e in c["events"] if e["level"] != "mild"]
    pick = np.linspace(0, len(flat) - 1, n).round().astype(int)
    return [{**flat[i][0], "whole_lap": True, "events": [flat[i][1]]} for i in pick]


def main():
    ap = argparse.ArgumentParser(prog="python -m pilot.disturb", description="Phase II, step 1.5: disturbances of a car that is already driving.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibrate", help="size of the pushes, then write benchmarks/phase2_step15/ (once)").add_argument("--workers", type=int, default=8)
    r = sub.add_parser("run", help="drive one part of the comparison")
    r.add_argument("part", choices=("pushes", "p2", "whole_laps"))
    r.add_argument("--tracks", nargs="+", help="default: the main tracks")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "calibrate":
        if (DIR / "manifest.json").exists():
            sys.exit(f"error: {DIR} exists. The scenarios are fixed; a new version needs its own folder")
        d = calibrate(a.workers)
        CALIBRATION.parent.mkdir(exist_ok=True)
        d.to_csv(CALIBRATION, index=False)
        sizes, table = sizes_of(d)
        print(table.round(4).to_string(index=False), "\nsizes:", sizes)
        return freeze(sizes, table)
    m, tracks, changed = frozen(), a.tracks or spec()["tracks"]["main"], changed_code()
    cases = p2_cases(tracks, spec()["plans"]) if a.part == "p2" else push_cases(tracks, spec()["plans"], m["sizes"], mus=spec()["push"]["mu_scale"])
    cases = whole_laps(cases, spec()["whole_laps"]) if a.part == "whole_laps" else cases
    d, out = drive(cases, a.workers), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / f"{a.part}.csv.gz", index=False, float_format="%.7g", compression=dict(method="gzip", mtime=0))
    (out / f"{a.part}.json").write_text(json.dumps(dict(git=telemetry._git(), changed_since_freeze=changed, sizes=m["sizes"], tracks=tracks, cases=len(cases), runs=len(d)), indent=1) + "\n")


if __name__ == "__main__":
    main()
