"""Three families of lines at four top speeds: Phase II, step 2B-1 (docs/phase2_step2b1.md, configs/phase2_step2b1.yaml).

    uv run python -m pilot.families lines                    # writes benchmarks/phase2_step2b1/ (once; refuses to change it)
    uv run python -m pilot.families check                    # measures the room of the saved lines again
    uv run python -m pilot.families run dev --out results/phase2/step2b1      # and: run val

L0 is the Phase I line and L1 the line of step 2B-0 (``pilot.room``, frozen). L2 asks for the same 35 cm of room wherever there is a wall.
``register`` puts one family in place of the Phase I line in one process, for ``pilot.bench`` and ``pilot.disturb``: same walls, same plans,
same places on the map, same disturbances. The runs use ``pilot.fastmpc``, which gives the same laps as the frozen solver code.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import functools  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import osqp  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import yaml  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

from . import bench, disturb, fastmpc, room, telemetry  # noqa: E402
from .checkpoints import find, sha256  # noqa: E402
from .closedloop import ROOT, Track  # noqa: E402
from .control import make_controller  # noqa: E402
from .reference import Reference  # noqa: E402
from .runner import run  # noqa: E402
from .sim import NOMINAL_PARAMS  # noqa: E402

CONFIG = ROOT / "configs/phase2_step2b1.yaml"
DIR = ROOT / "benchmarks/phase2_step2b1"
L1_DIRS = {"dev": ROOT / "benchmarks/phase2_step2b0", "val": ROOT / "benchmarks/phase2_step2b0_val"}
LINES = ("L0", "L1", "L2")
CODE = ("pilot/families.py", "pilot/fastmpc.py", "pilot/room.py")
_C: dict = {}


def spec() -> dict:
    if "spec" not in _C:
        _C["spec"] = yaml.safe_load(CONFIG.read_text())
    return _C["spec"]


def set_of(track: str) -> str:
    return next(k for k, v in spec()["tracks"].items() if track in v)


def plan_on(line: str, plan: str) -> str:
    return f"{plan}_{spec()['lines'][line]}" if spec()["lines"][line] else plan


def split(name: str) -> tuple[str, str]:
    """(line, plan) of a plan name with or without a suffix."""
    for line, suffix in spec()["lines"].items():
        if suffix and name.endswith(f"_{suffix}"):
            return line, name[:-len(suffix) - 1]
    return "L0", name


# ------------------------------------------------------------------------------------------------ the new line
def move(track: Track, left=None, right=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L2 for ``track``, which has the Phase I line: (x, y), the sideways shift m > 0 to the left, and the points where the room does not exist.

    As ``pilot.room.move``: m(s) minimizes the integral of (m'' + kappa^2 m)^2 + pull * m^2, where the bracket is the change of curvature to first
    order. The limits hold for the whole lap: at least ``room_m`` (+ ``spare_m``) to a wall on both sides, and the track edge. Where they leave no
    room, the line goes to the middle of what there is, and the point is reported. ``left``, ``right``: the room of the Phase I line, for tests."""
    c, ref = spec()["line"], track.ref
    xy = track.geo.center_xy
    center = Reference(xy[:, 0], xy[:, 1], ds=0.05, smooth_sigma_m=0.15, kappa_sigma_m=0.3)
    n0 = np.array([center.project(x, y)[1] for x, y in zip(ref.x, ref.y)])
    edge = np.maximum(track.half_width - NOMINAL_PARAMS["width"] / 2 - c["edge_m"], np.abs(n0))
    if left is None:
        left, right = room.room(track)
    need, j = c["room_m"] + c["spare_m"], np.arange(0, ref.n - 1, 2)
    N, h = len(j), ref.length / len(j)
    eye, nxt = sp.eye(N, format="csc"), sp.csc_matrix((np.ones(N), (np.arange(N), (np.arange(N) + 1) % N)), (N, N))
    a = (nxt - 2 * eye + nxt.T) / h**2 + sp.diags(ref.kappa[j] ** 2)
    hi, lo = np.minimum(left - need, edge - n0)[j], np.maximum(need - right, -edge - n0)[j]
    short = lo > hi
    mid = np.clip((left - right)[j] / 2, (-edge - n0)[j], (edge - n0)[j])
    lo, hi = np.where(short, mid, lo), np.where(short, mid, hi)
    s = osqp.OSQP()
    s.setup(sp.triu(2 * (a.T @ a + c["pull"] * eye)).tocsc(), np.zeros(N), eye, lo, hi, verbose=False, eps_abs=1e-6, eps_rel=1e-6, max_iter=200000)
    r = s.solve()
    if r.info.status_val != 1:
        raise ValueError(f"{track.cfg['track']}: line QP failed: {r.info.status}")
    m = np.clip(r.x, lo, hi)
    return np.c_[ref.x[j] - m * np.sin(ref.psi[j]), ref.y[j] + m * np.cos(ref.psi[j])], m, j[short]


def track_on(line: str, name: str) -> Track:
    """The track with the line of this family."""
    if line == "L0":
        return bench.bench_track(name, line_file="")
    return bench.bench_track(name, line_file=str((L1_DIRS[set_of(name)] if line == "L1" else DIR) / f"{name}.csv"))


# ------------------------------------------------------------------------------------------------ geometry, before anything is driven
def corners(name: str) -> pd.DataFrame:
    """The corners of the benchmark, as map positions of their two ends."""
    g, ref = bench.load_scenarios()["gates"], bench.bench_track(name, line_file="").ref
    g = g[g.track == name]
    rows = [dict(corner=a.sector, entry_s=float(a.s), exit_s=float(b.s)) for a, b in zip(g.itertuples(), g.iloc[1:].itertuples()) if a.sector[0] == "C"]
    d = pd.DataFrame(rows)
    for k in ("entry", "exit"):
        i = ref.idx(d[f"{k}_s"].to_numpy())
        d[f"{k}_x"], d[f"{k}_y"] = ref.x[i], ref.y[i]
    return d


def corner_plan(track: Track, name: str) -> pd.DataFrame:
    """Per corner and plan: speed at the entry, lowest speed, and how far before the entry braking starts (NaN if the plan does not brake
    for it). Braking starts at the last point with the highest speed since the corner before, as for the pushes of step 1.5."""
    ref, c, rows = track.ref, corners(name), []
    at = lambda x, y: int(ref.idx(ref.project(x, y)[0]))  # noqa: E731
    ends = [(at(r.entry_x, r.entry_y), at(r.exit_x, r.exit_y)) for r in c.itertuples()]
    v = {p: bench.speeds(bench.with_plan(track, bench.plans()[p]))[0] for p in spec()["plans"]}
    for k, (a, b) in enumerate(ends):
        inside = (a + np.arange((b - a) % ref.n + 1)) % ref.n
        for p, x in v.items():
            low = int(inside[x[inside].argmin()])
            start = ends[k - 1][1] if len(ends) > 1 else (b + 1) % ref.n
            way = (start + np.arange((low - start) % ref.n + 1)) % ref.n
            top = int(way[np.flatnonzero(x[way] >= x[way].max() - 0.05)[-1]])
            rows.append(dict(corner=c.corner[k], plan=p, v_entry=float(x[a]), v_min=float(x[low]), kappa_max=float(np.abs(ref.kappa[inside]).max()),
                             brake_m=((a - top + ref.n // 2) % ref.n - ref.n // 2) * ref.ds if x[top] - x[low] > 0.5 else np.nan))
    return pd.DataFrame(rows)


def geometry(track: Track, base: Track) -> dict:
    """One line in numbers. ``base``: the track with the Phase I line. Room: to the closer side."""
    ref, L = track.ref, NOMINAL_PARAMS["lf"] + NOMINAL_PARAMS["lr"]
    near, k, dk = np.minimum(*room.room(track)), np.abs(ref.kappa), np.gradient(ref.kappa, ref.ds)
    shift = np.array([base.ref.project(x, y)[1] for x, y in zip(ref.x, ref.y)])
    pose = [track.geo.check(ref.x[i], ref.y[i], ref.psi[i], np.arctan(L * ref.kappa[i])) for i in range(ref.n)]
    need = spec()["line"]["room_m"] - 1e-9
    q = lambda x, p: float(np.percentile(x, p))  # noqa: E731
    return dict(length_m=float(ref.length), kappa_p50=q(k, 50), kappa_p90=q(k, 90), kappa_p99=q(k, 99), kappa_max=float(k.max()), turning_rad=float(k.sum() * ref.ds), dkappa_rms=float(np.sqrt(np.mean(dk**2))),
                dkappa_p99=q(np.abs(dk), 99), dkappa_max=float(np.abs(dk).max()), bends=len(find_peaks(np.r_[k, k[:ref.n // 10]], prominence=0.02)[0]),
                room_min=float(near.min()), room_p5=q(near, 5), room_p25=q(near, 25), room_p50=q(near, 50), short_share=float((near < need).mean()), wall_share=float((near < room.CAP - 1e-9).mean()),
                shift_mean=float(np.abs(shift).mean()), shift_max=float(np.abs(shift).max()),
                **{f"time_{p.split('_')[0]}": float(np.sum(ref.ds / bench.speeds(bench.with_plan(track, bench.plans()[p]))[0])) for p in spec()["plans"]},
                off_track=sum(p[0] for p in pose), tires_off=sum(not p[2].all() for p in pose), wall_contacts=sum(p[1] for p in pose))


# ------------------------------------------------------------------------------------------------ the saved lines
def _make(name: str):
    old = bench.bench_track(name, line_file="")
    line, m, short = move(old)
    return line, dict(track=name, shift_max_m=float(np.abs(m).max()), shift_mean_m=float(np.abs(m).mean()), no_room_at_s=[round(float(old.ref.s[i]), 2) for i in short])


def write_lines(out=DIR) -> dict:
    import datetime

    if (out / "manifest.json").exists():
        sys.exit(f"error: {out} exists. The lines are fixed; a new version needs its own folder")
    names = [t for ts in spec()["tracks"].values() for t in ts]
    with ProcessPoolExecutor(8) as ex:
        res = dict(zip(names, ex.map(_make, names)))
    out.mkdir(parents=True, exist_ok=True)
    for t, (line, _) in res.items():
        np.savetxt(out / f"{t}.csv", line, delimiter=",", fmt="%.6f", header=f"x, y [m]: {t}, the Phase I line with 35 cm of room wherever there is a wall, pilot.families, configs/{CONFIG.name}")
    code = dict.fromkeys([*CODE, *bench.FROZEN, *disturb.FROZEN])
    m = dict(name="phase2-step2b1", created=datetime.date.today().isoformat(), git=telemetry._git(), settings=spec(), lines=[i for _, i in res.values()],
             sha256={**{f"{t}.csv": sha256(out / f"{t}.csv") for t in res}, f"configs/{CONFIG.name}": sha256(CONFIG), **{f: sha256(ROOT / f) for f in code},
                     **{str((d / "manifest.json").relative_to(ROOT)): sha256(d / "manifest.json") for d in (bench.DIR, disturb.DIR, *L1_DIRS.values())}}, versions=telemetry.versions())
    (out / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    return m


def frozen() -> dict:
    """The manifest. Refuses changed settings or lines, those of L1 included."""
    m = json.loads((DIR / "manifest.json").read_text())
    if m["settings"] != spec():
        raise ValueError(f"{CONFIG.name} has changed since the lines were written")
    for k, ts in spec()["tracks"].items():
        old = json.loads((L1_DIRS[k] / "manifest.json").read_text())["sha256"]
        for t in ts:
            for folder, h in ((DIR, m["sha256"]), (L1_DIRS[k], old)):
                if sha256(folder / f"{t}.csv") != h[f"{t}.csv"]:
                    raise ValueError(f"{folder / t}.csv does not match its manifest")
    return m


def changed_code() -> list[str]:
    m = json.loads((DIR / "manifest.json").read_text())["sha256"]
    return [f for f, h in m.items() if "/" in f and sha256(ROOT / f) != h]


def check(workers=5) -> bool:
    """Measures the saved lines again, with single poses instead of the arrays that made them."""
    frozen()
    names = [t for ts in spec()["tracks"].values() for t in ts]
    with ProcessPoolExecutor(workers) as ex:
        d = pd.DataFrame(list(ex.map(_check, names)))
    print(d.to_string(index=False))
    return not d.drop(columns=["track", "points"]).to_numpy().any()


def _check(name: str) -> dict:
    tk, need = track_on("L2", name), spec()["line"]["room_m"]
    ref = tk.ref
    free = lambda i, d: tk.geo.wall_clearance(ref.x[i] - d * np.sin(ref.psi[i]), ref.y[i] + d * np.cos(ref.psi[i]), ref.psi[i]) > 0.0  # noqa: E731
    pose = [tk.geo.check(ref.x[i], ref.y[i], ref.psi[i], 0.0) for i in range(ref.n)]
    return dict(track=name, points=ref.n, without_room=sum(not (free(i, need) and free(i, -need)) for i in range(ref.n)), off_track=sum(p[0] for p in pose), wall_contacts=sum(p[1] for p in pose))


# ------------------------------------------------------------------------------------------------ runs
def register(line: str, tracks):
    """In this process ``tracks`` have the line of this family for ``pilot.bench`` and ``pilot.disturb``, as in ``pilot.room.register``: starts,
    gates and draws keep their place on the map, friction and offsets. L0 changes nothing. One family per process."""
    fastmpc.enable()
    if line == "L0":
        return
    frozen()
    sc, new = bench.load_scenarios(), {t: track_on(line, t) for t in tracks}
    for t in tracks:
        bench._C[(t, "forward", None)] = new[t]
    for k in ("starts", "gates", "p2_draws"):
        sc[k] = pd.concat([room.on_line(new[t], sc[k][sc[k].track == t]) for t in tracks])
    bench._C["scenarios"] = sc
    bench.add_plans({plan_on(line, p): bench.plans()[p] for p in spec()["plans"]}, start=dict(beyond_grip="nearest"))


def _laps_from(job) -> list[dict]:
    """Undisturbed laps from evenly spaced places of the Phase I line, as in results/phase2/step1_more_starts.py."""
    plan, controller, name = job
    c, old, tk = spec()["more_starts"], bench.bench_track(name, line_file=""), bench.planned_track(name, plan)
    n, _, seed = controller.partition(":")
    ctl, gates, rows = make_controller(n, tk.cfg, find(int(seed)) if seed else None), bench.scenarios_of(name)["gates"], []
    for k in range(c["per_track"]):
        s = (k + 0.5) / c["per_track"] * old.ref.length
        if split(plan)[0] != "L0":
            s = float(tk.ref.project(*old.ref.pose_at(s)[:2])[0])
        job = dict(kind="laps", plan=plan, controller=controller, track=name, direction="forward", mu_scale=c["mu_scale"], scenario=k, start_s=s)
        rows.append(bench._row(job, run(tk, ctl, bench.requested(tk), c["mu_scale"], s), tk, gates))
    return rows


def push_cases(line: str, tracks, plans, keep, controllers=None, corners=None) -> list[dict]:
    """The moderate and strong pushes of step 1.5 at the same places on the map. Call it where no line is registered."""
    sizes = {k: {n: v for n, v in lv.items() if n in spec()["pushes"]} for k, lv in disturb.frozen()["sizes"].items()}
    cases = disturb.push_cases(tracks, plans, sizes, controllers=controllers, corners=corners, keep=keep)
    if line == "L0":
        return cases
    at = pd.concat([room.on_line(track_on(line, t), disturb.places(t)) for t in tracks])
    at = at[at.plan == ""].set_index(["track", "corner", "place"]).s
    return [{**c, "plan": plan_on(line, c["plan"]), "s": float(at[c["track"], c["corner"], c["place"]])} for c in cases]


def drive(line: str, where: str, want: dict, workers=8) -> dict:
    """``want``: {plan: parts} on one line. Returns {file name: table}."""
    tracks, ctl, out = spec()["tracks"][where], bench.available(bench.spec()["controllers"]), {}
    setup = functools.partial(register, line, tracks)
    on = lambda part: [plan_on(line, p) for p, parts in want.items() if part in parts]  # noqa: E731
    jobs = [j for k in ("laps", "p2", "stints") if on(k) for j in bench.make_jobs([k], on(k), ctl, tracks, stress=True)]
    if on("stress"):
        jobs += [j for j in bench.make_jobs(["laps"], on("stress"), ctl, tracks, stress=True) if j["mu_scale"] in bench.spec()["mu_scale"]["stress"]]
    if jobs:
        out.update(bench.drive(jobs, workers, setup=setup))
    if on("starts"):
        with ProcessPoolExecutor(workers, initializer=setup) as ex:
            out["laps_more_starts"] = pd.DataFrame([r for rows in ex.map(_laps_from, [(p, c, t) for t in tracks for p in on("starts") for c in ctl]) for r in rows])
    if plans := [p for p, parts in want.items() if "pushes" in parts]:
        out["pushes"] = disturb.drive(push_cases(line, tracks, plans, spec()["push_places"][where]), workers, setup=setup)
    return out


def save(tables: dict, out: pathlib.Path):
    out.mkdir(parents=True, exist_ok=True)
    for k, d in tables.items():
        d.to_csv(out / f"{k}.csv.gz", index=False, float_format="%.9g", compression=dict(method="gzip", mtime=0))


def main():
    ap = argparse.ArgumentParser(prog="python -m pilot.families", description="Phase II, step 2B-1: three families of lines at four top speeds.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lines", help="make the lines L2 and write benchmarks/phase2_step2b1/ (once)")
    sub.add_parser("check", help="measure the room of the saved lines again")
    r = sub.add_parser("run", help="drive what the config lists for one set of tracks")
    r.add_argument("where", choices=("dev", "val"))
    r.add_argument("--lines", nargs="+", choices=LINES, default=LINES)
    r.add_argument("--out", required=True, help="one folder per set and line is made in it")
    r.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "lines":
        return print(json.dumps(write_lines()["lines"], indent=1))
    if a.cmd == "check":
        sys.exit(not check())
    m, changed = frozen(), changed_code()
    folders = {x: pathlib.Path(a.out) / f"{a.where}_{x}" for x in a.lines}
    if there := [str(f) for f in folders.values() if (f / "run.json").exists()]:
        sys.exit(f"error: already driven: {', '.join(there)}")
    if changed:
        print("warning: changed since the lines were frozen: " + ", ".join(changed))
    for line, out in folders.items():
        git, t0, want = telemetry._git(), time.time(), spec()["runs"][a.where][line]
        print(f"== {line}, {a.where}: {want}", flush=True)
        res = drive(line, a.where, want, a.workers)
        save(res, out)
        info = dict(git=git, changed_since_freeze=changed, lines=sha256(DIR / "manifest.json"), line=line, runs=want, rows={k: len(d) for k, d in res.items()}, seconds=round(time.time() - t0), solver="pilot.fastmpc")
        (out / "run.json").write_text(json.dumps(info, indent=1) + "\n")
        print(f"{info['rows']} in {info['seconds']} s, saved in {out}; made for {m['name']}", flush=True)


if __name__ == "__main__":
    main()
