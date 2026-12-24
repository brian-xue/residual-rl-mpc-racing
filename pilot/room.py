"""More room to the walls where the car is fast: the line test of Phase II, step 2B-0 (docs/phase2_step2b0.md, configs/phase2_step2b0.yaml).

    uv run python -m pilot.room lines                                        # writes benchmarks/phase2_step2b0/ (once; refuses to change it)
    uv run python -m pilot.room check                                        # measures the room of the saved lines again
    uv run python -m pilot.room run laps p2 stints --out results/phase2/step2b0
    uv run python -m pilot.room run starts pushes screen --out results/phase2/step2b0

A new line is the Phase I line moved sideways. ``register`` puts it in place of the Phase I line in one process, for ``pilot.bench`` and
``pilot.disturb``: same walls, same plans, same places on the map, same disturbances. Only the line differs, and plans driven on it carry
the suffix of the config. No controller, planner or simulator code knows about any of this.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import osqp  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import shapely  # noqa: E402
import yaml  # noqa: E402
from scipy.ndimage import maximum_filter1d  # noqa: E402

from . import bench, disturb, telemetry  # noqa: E402
from .checkpoints import find, sha256  # noqa: E402
from .closedloop import ROOT, Track  # noqa: E402
from .control import make_controller  # noqa: E402
from .reference import Reference  # noqa: E402
from .runner import run  # noqa: E402
from .sim import NOMINAL_PARAMS  # noqa: E402
from .trim import trim_state  # noqa: E402

CONFIG = ROOT / "configs/phase2_step2b0.yaml"
DIR = ROOT / "benchmarks/phase2_step2b0"
CAP = 1.5  # [m] room is not measured beyond this
PARTS = ("laps", "p2", "stints", "starts", "pushes", "screen")
_C: dict = {}


def spec() -> dict:
    if "spec" not in _C:
        _C["spec"] = yaml.safe_load(CONFIG.read_text())
    return _C["spec"]


def on_new_line(plan: str) -> str:
    return f"{plan}_{spec()['suffix']}"


# ------------------------------------------------------------------------------------------------ geometry
def room(track: Track, step=0.01) -> tuple[np.ndarray, np.ndarray]:
    """(left, right) for every point of the line: how far the car, standing on the line and aligned with it, can be moved to that side
    without touching a wall [m], in whole steps, at most ``CAP``. -step where it touches one already."""
    ref, g = track.ref, track.geo
    c, s = np.cos(ref.psi)[:, None], np.sin(ref.psi)[:, None]
    dx, dy = np.array([1, 1, -1, -1]) * g.length / 2, np.array([1, -1, -1, 1]) * g.width / 2
    body, left, out = np.stack([ref.x[:, None] + c * dx - s * dy, ref.y[:, None] + s * dx + c * dy], -1), np.c_[-s, c], []
    for side in (1, -1):
        free, open_ = np.full(ref.n, CAP), np.ones(ref.n, bool)
        for k in np.arange(0.0, CAP + 1e-9, step):
            i = np.flatnonzero(open_)
            hit = np.unique(g.wall_tree.query(shapely.polygons(body[i] + side * k * left[i, None]), predicate="intersects")[0])
            free[i[hit]], open_[i[hit]] = k - step, False
        out.append(free)
    return out[0], out[1]


def fast_part(track: Track) -> np.ndarray:
    """For every point of the line: is the fast plan above the top speed of Phase I here, or was it within the last ``ahead_m``?"""
    c = spec()["line"]
    on = bench.speeds(bench.with_plan(track, bench.plans()[c["fast_plan"]]))[0] > bench.plans()[bench.reference_plan()]["v_cap"] + 1e-3
    n = int(round(c["ahead_m"] / track.ref.ds))
    return np.convolve(np.r_[on[-n:], on], np.ones(n + 1), "valid") > 0


def with_line(track: Track, xy, name="line") -> Track:
    """The same track with another line."""
    with tempfile.TemporaryDirectory() as tmp:
        f = pathlib.Path(tmp) / f"{name}.csv"
        np.savetxt(f, xy, delimiter=",", fmt="%.6f")
        return Track({**track.cfg, "reference": {**track.cfg["reference"], "line_file": str(f)}})


def move(track: Track) -> tuple[np.ndarray, np.ndarray]:
    """The new line for ``track``, which has the Phase I line: (x, y) and the sideways shift, > 0 to the left.

    The shift m(s) minimizes the integral of (m'' + kappa^2 m)^2 + pull * m^2, where the bracket is the change of curvature to first order.
    Its limits come from the walls and the track edge. Which part is fast depends on the line, so this is repeated until it stops growing."""
    c, ref = spec()["line"], track.ref
    xy = track.geo.center_xy
    center = Reference(xy[:, 0], xy[:, 1], ds=0.05, smooth_sigma_m=0.15, kappa_sigma_m=0.3)
    n0 = np.array([center.project(x, y)[1] for x, y in zip(ref.x, ref.y)])  # offset of the Phase I line from the centerline
    edge = np.maximum(track.half_width - NOMINAL_PARAMS["width"] / 2 - c["edge_m"], np.abs(n0))
    left, right = room(track)
    need = c["room_m"] + c["spare_m"]
    j = np.arange(0, ref.n - 1, 2)
    N, h = len(j), ref.length / len(j)
    eye, nxt = sp.eye(N, format="csc"), sp.csc_matrix((np.ones(N), (np.arange(N), (np.arange(N) + 1) % N)), (N, N))
    a = (nxt - 2 * eye + nxt.T) / h**2 + sp.diags(ref.kappa[j] ** 2)
    hess = sp.triu(2 * (a.T @ a + c["pull"] * eye)).tocsc()
    fast = fast_part(track)
    for _ in range(8):
        # fast: at least ``need`` on both sides. Elsewhere: towards a wall only as long as ``need`` remains
        hi = np.minimum(np.where(fast, left - need, np.maximum(left - need, 0.0)), edge - n0)[j]
        lo = np.maximum(np.where(fast, need - right, np.minimum(need - right, 0.0)), -edge - n0)[j]
        if (lo > hi).any():
            raise ValueError(f"{track.cfg['track']}: no room for the line at {int((lo > hi).sum())} points")
        s = osqp.OSQP()
        s.setup(hess, np.zeros(N), eye, lo, hi, verbose=False, eps_abs=1e-6, eps_rel=1e-6, max_iter=200000)
        r = s.solve()
        if r.info.status_val != 1:
            raise ValueError(f"{track.cfg['track']}: line QP failed: {r.info.status}")
        m = np.clip(r.x, lo, hi)
        line = np.c_[ref.x[j] - m * np.sin(ref.psi[j]), ref.y[j] + m * np.cos(ref.psi[j])]
        new = with_line(track, line)
        now = fast_part(new)[[new.ref.project(x, y)[2] for x, y in zip(ref.x, ref.y)]]
        if not (now & ~fast).any():
            return line, m
        fast |= now
    raise ValueError(f"{track.cfg['track']}: the fast part keeps growing")


def on_line(track: Track, d: pd.DataFrame, most=0.8) -> pd.DataFrame:
    """The same places on another line: ``s`` of the point of the line next to each map position (x, y)."""
    p = [track.ref.project(x, y)[:2] for x, y in zip(d.x, d.y)]
    if len(p) and max(abs(e) for _, e in p) > most:
        raise ValueError(f"{track.cfg['track']}: a place is more than {most} m from the line")
    return d.assign(s=[s for s, _ in p])


def describe(track: Track) -> dict:
    """What a line looks like before anything drives it. Room: on the fast part and elsewhere, closer side."""
    near, fast = np.minimum(*room(track)), fast_part(track)
    v = {p: bench.speeds(bench.with_plan(track, bench.plans()[p]))[0] for p in spec()["plans"]}
    i = np.arange(0, track.ref.n)
    L = NOMINAL_PARAMS["lf"] + NOMINAL_PARAMS["lr"]
    pose = [track.geo.check(track.ref.x[k], track.ref.y[k], track.ref.psi[k], np.arctan(L * track.ref.kappa[k])) for k in i]
    return dict(length_m=track.ref.length, **{f"plan_time_{p}": float(np.sum(track.ref.ds / x)) for p, x in v.items()}, fast_share=float(fast.mean()), room_fast_min=float(near[fast].min()),
                near_fast_share=float((near[fast] < spec()["line"]["room_m"] - 1e-9).mean()), room_elsewhere_min=float(near[~fast].min()), near_elsewhere_share=float((near[~fast] < spec()["line"]["room_m"] - 1e-9).mean()),
                kappa_max=float(np.abs(track.ref.kappa).max()), off_track=sum(p[0] for p in pose), tires_off=sum(not p[2].all() for p in pose), wall_contacts=sum(p[1] for p in pose))


def beyond_start_rules(track: Track, d: pd.DataFrame, plan: str) -> list[str]:
    """The rule of the benchmark that each disturbed start would break on this line ('' for none). Such a start is driven all the same."""
    c, tk, out = bench.spec()["p2"], bench.with_plan(track, bench.plans()[plan]), []
    ref, (v, a) = track.ref, bench.speeds(tk)
    for r in d.itertuples():
        i = int(ref.idx(r.s))
        x, y, p = ref.x[i] - r.ey0 * np.sin(ref.psi[i]), ref.y[i] + r.ey0 * np.cos(ref.psi[i]), ref.psi[i] + r.epsi0
        if track.geo.check(x, y, p, 0.0)[0]:
            out.append("off track")
        elif track.geo.wall_clearance(x, y, p) < c["min_wall_clearance_m"]:
            out.append("near a wall")
        elif (v[i] + r.dv0) ** 2 * abs(ref.kappa[i]) > c["max_grip_use"] * r.mu_scale * NOMINAL_PARAMS["mu"] * 9.81:
            out.append("grip")
        else:
            try:
                trim_state(max(float(v[i]) + r.dv0, 0.5), float(a[i]), float(ref.kappa_at(r.s)), r.mu_scale)
                out.append("")
            except ValueError:
                out.append("no steady state")
    return out


# ------------------------------------------------------------------------------------------------ the saved lines
def _make(name: str):
    old = bench.bench_track(name)
    line, m = move(old)
    new = with_line(old, line)
    d = on_line(new, bench.scenarios_of(name)["p2_draws"])
    why = beyond_start_rules(new, d, spec()["line"]["fast_plan"])
    info = dict(track=name, new=describe(new), phase1=describe(old), shift_max_m=float(np.abs(m).max()), shift_mean_m=float(np.abs(m).mean()), moved_share=float((np.abs(m) > 0.01).mean()),
                starts_beyond_the_rules={int(k): w for k, w in zip(d.draw, why) if w})
    return line, info


def write_lines(out=DIR):
    import datetime

    if (out / "manifest.json").exists():
        sys.exit(f"error: {out} exists. The lines are fixed; a new version needs its own folder")
    with ProcessPoolExecutor(len(spec()["tracks"])) as ex:
        res = dict(zip(spec()["tracks"], ex.map(_make, spec()["tracks"])))
    out.mkdir(parents=True, exist_ok=True)
    for t, (line, _) in res.items():
        np.savetxt(out / f"{t}.csv", line, delimiter=",", fmt="%.6f", header=f"x, y [m]: {t}, the Phase I line moved away from the walls by pilot.room, configs/{CONFIG.name}")
    code = dict.fromkeys(["pilot/room.py", *bench.FROZEN, *disturb.FROZEN])
    m = dict(name="phase2-step2b0", created=datetime.date.today().isoformat(), git=telemetry._git(), settings=spec(), geometry=[i for _, i in res.values()],
             sha256={**{f"{t}.csv": sha256(out / f"{t}.csv") for t in res}, f"configs/{CONFIG.name}": sha256(CONFIG), **{f: sha256(ROOT / f) for f in code},
                     "benchmarks/phase2_v2/manifest.json": sha256(bench.DIR / "manifest.json"), "benchmarks/phase2_step15/manifest.json": sha256(disturb.DIR / "manifest.json")}, versions=telemetry.versions())
    (out / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    return m


def frozen() -> dict:
    """The manifest. Refuses changed settings or lines."""
    m = json.loads((DIR / "manifest.json").read_text())
    if m["settings"] != spec():
        raise ValueError(f"{CONFIG.name} has changed since the lines were written")
    for t in spec()["tracks"]:
        if sha256(DIR / f"{t}.csv") != m["sha256"][f"{t}.csv"]:
            raise ValueError(f"{DIR / t}.csv does not match the manifest")
    return m


def changed_code() -> list[str]:
    m = json.loads((DIR / "manifest.json").read_text())["sha256"]
    return [f for f, h in m.items() if f not in {f"{t}.csv" for t in spec()["tracks"]} and sha256(ROOT / f) != h]


def new_track(name: str) -> Track:
    return bench.bench_track(name, line_file=str(DIR / f"{name}.csv"))


def register():
    """In this process the tracks of the test have their new line for ``pilot.bench`` and ``pilot.disturb``. Starts, gates and draws keep
    their place on the map, friction and offsets. A disturbed start that asks for more than the grip begins in the nearest steady state."""
    frozen()
    sc = bench.load_scenarios()
    for t in spec()["tracks"]:
        bench._C[(t, "forward", None)] = new_track(t)
    for k in ("starts", "gates", "p2_draws"):
        sc[k] = pd.concat([on_line(new_track(t), sc[k][sc[k].track == t]) for t in spec()["tracks"]])
    bench._C["scenarios"] = sc
    bench.add_plans({on_new_line(p): bench.plans()[p] for p in spec()["plans"]}, start=dict(beyond_grip="nearest"))


# ------------------------------------------------------------------------------------------------ runs
def drive(kinds, controllers=None, tracks=None, workers=8) -> dict:
    """``laps``, ``p2`` and ``stints`` of the benchmark on the new lines."""
    ctl = bench.available(controllers or bench.spec()["controllers"])
    return bench.drive(bench.make_jobs(kinds, [on_new_line(p) for p in spec()["plans"]], ctl, tracks or spec()["tracks"]), workers, setup=register)


def _laps_from(job) -> list[dict]:
    """Undisturbed laps from evenly spaced places of the Phase I line, as in results/phase2/step1_more_starts.py."""
    plan, controller, name = job
    c, old, tk = spec()["more_starts"], bench.bench_track(name, line_file=""), bench.planned_track(name, plan)
    n, _, seed = controller.partition(":")
    ctl, gates, rows = make_controller(n, tk.cfg, find(int(seed)) if seed else None), bench.scenarios_of(name)["gates"], []
    for k in range(c["per_track"]):
        x, y, _ = old.ref.pose_at((k + 0.5) / c["per_track"] * old.ref.length)
        s = float(tk.ref.project(x, y)[0])
        job = dict(kind="laps", plan=plan, controller=controller, track=name, direction="forward", mu_scale=c["mu_scale"], scenario=k, start_s=s)
        rows.append(bench._row(job, run(tk, ctl, bench.requested(tk), c["mu_scale"], s), tk, gates))
    return rows


def more_starts(workers=8) -> pd.DataFrame:
    jobs = [(on_new_line(p), c, t) for t in spec()["tracks"] for p in spec()["plans"] for c in bench.available(bench.spec()["controllers"])]
    with ProcessPoolExecutor(workers, initializer=register) as ex:
        return pd.DataFrame([r for rows in ex.map(_laps_from, jobs) for r in rows])


def pushes(workers=8, corners=None, controllers=None) -> pd.DataFrame:
    """The pushes of step 1.5 at the same places on the map."""
    sizes = {k: {n: v for n, v in lv.items() if n in spec()["pushes"]} for k, lv in disturb.frozen()["sizes"].items()}
    at = pd.concat([on_line(new_track(t), disturb.places(t)) for t in spec()["tracks"]])
    at = at[at.plan == ""].set_index(["track", "corner", "place"]).s
    cases = disturb.push_cases(spec()["tracks"], spec()["plans"], sizes, controllers=controllers, corners=corners, keep=disturb.spec()["places"]["fixed"])
    cases = [{**c, "plan": on_new_line(c["plan"]), "s": float(at[c["track"], c["corner"], c["place"]])} for c in cases]
    return disturb.drive(cases, workers, setup=register)


def _screen(job) -> list[dict]:
    """The fixed-action screen of the benchmark for the raw draws of one track on one line, for the plans of the test only. No controller."""
    name, new = job
    tk = new_track(name) if new else bench.bench_track(name)
    d = bench.load_scenarios()["p2_draws"]
    d = d[(d.track == name) & d.raw]
    d, c, rows = on_line(tk, d) if new else d, bench.spec()["p2"]["screen"], []
    for p in spec()["plans"]:
        t = bench.with_plan(tk, bench.plans()[p])
        t.cfg = {**t.cfg, "start": dict(beyond_grip="nearest")}
        for r in d.itertuples():
            hit = all(run(t, bench._Constant(st, a), bench.requested(t), r.mu_scale, r.s, ey0=r.ey0, epsi0=r.epsi0, dv0=r.dv0, duration=c["duration_s"]).metrics["outcome"] == "wall_collision" for a in c["accel"] for st in c["steer"])
            rows.append(dict(track=name, plan=on_new_line(p) if new else p, draw=r.draw, mu_scale=r.mu_scale, failed_screen=hit))
    return rows


def screen(workers=8) -> pd.DataFrame:
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame([r for rows in ex.map(_screen, [(t, new) for new in (False, True) for t in spec()["tracks"]]) for r in rows])


# ------------------------------------------------------------------------------------------------ command line
def check(tracks=None) -> bool:
    """Measures the saved lines again, with single poses instead of the arrays that made them."""
    m, ok, rows = frozen(), True, []
    for g in m["geometry"]:
        if tracks and g["track"] not in tracks:
            continue
        tk, old = new_track(g["track"]), bench.bench_track(g["track"])
        ref, fast, need = tk.ref, fast_part(tk), spec()["line"]["room_m"]
        free = lambda i, d: tk.geo.wall_clearance(ref.x[i] - d * np.sin(ref.psi[i]), ref.y[i] + d * np.cos(ref.psi[i]), ref.psi[i]) > 0.0  # noqa: B023, E731
        bad = [i for i in np.flatnonzero(fast) if not (free(i, need) and free(i, -need))]
        # the Phase I line, within 0.5 m of the same place: a wall can begin a few centimetres earlier for one of the two lines
        o_near, n_near = -maximum_filter1d(-np.minimum(*room(old)), 2 * int(round(0.5 / old.ref.ds)) + 1, mode="wrap"), np.minimum(*room(tk))
        k = np.array([old.ref.project(x, y)[2] for x, y in zip(ref.x, ref.y)])
        less = (n_near < need - 1e-9) & (n_near < o_near[k] - 0.02)  # 2 cm: walls are made of 5 cm squares and both lines are smoothed
        rows.append(dict(track=g["track"], fast_points=int(fast.sum()), without_room=len(bad), less_room_than_phase1=int(less.sum()), off_track=g["new"]["off_track"], wall_contacts=g["new"]["wall_contacts"]))
        ok &= not bad and not less.any() and not g["new"]["off_track"] and not g["new"]["wall_contacts"]
    print(pd.DataFrame(rows).to_string(index=False))
    return ok


def main():
    ap = argparse.ArgumentParser(prog="python -m pilot.room", description="Phase II, step 2B-0: the Phase I line with more room to the walls where the car is fast.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lines", help="make the lines and write benchmarks/phase2_step2b0/ (once)")
    sub.add_parser("check", help="measure the room of the saved lines again")
    r = sub.add_parser("run", help="drive parts of the test on the new lines")
    r.add_argument("parts", nargs="+", choices=PARTS)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "lines":
        for g in write_lines()["geometry"]:
            print(json.dumps(g, indent=1))
        return None
    if a.cmd == "check":
        sys.exit(not check())
    out, changed, m = pathlib.Path(a.out), changed_code(), frozen()
    names = {p: {"starts": "laps_more_starts"}.get(p, p) for p in a.parts}
    if there := [n for n in names.values() if (out / f"{n}.csv.gz").exists()]:
        sys.exit(f"error: already in {out}: {', '.join(there)}")
    if changed:
        print("warning: changed since the lines were frozen: " + ", ".join(changed))
    git, t0, res = telemetry._git(), time.time(), {}
    if kinds := [p for p in a.parts if p in bench.KINDS]:
        res.update(drive(kinds, workers=a.workers))
    for p, f in (("starts", more_starts), ("pushes", pushes), ("screen", screen)):
        if p in a.parts:
            res[names[p]] = f(a.workers)
    out.mkdir(parents=True, exist_ok=True)
    bench.save(res, out)
    info = dict(git=git, changed_since_freeze=changed, lines=sha256(DIR / "manifest.json"), parts=a.parts, rows={k: len(d) for k, d in res.items()}, seconds=round(time.time() - t0))
    log = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else []
    (out / "run.json").write_text(json.dumps([*log, info], indent=1) + "\n")
    print(f"{info['rows']} in {info['seconds']} s, saved in {out}; made for {m['name']}")


if __name__ == "__main__":
    main()
