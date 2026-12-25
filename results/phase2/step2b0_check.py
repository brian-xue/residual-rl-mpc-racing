"""A second look at the line test (docs/phase2_step2b0.md) that shares as little code with it as possible.

    PYTHONPATH=. uv run python results/phase2/step2b0_check.py              # half a minute, 288 runs of 3 s
    PYTHONPATH=. uv run python results/phase2/step2b0_check.py --old-line   # some minutes, 3,464 runs of 3 s
    PYTHONPATH=. uv run python results/phase2/step2b0_check.py --val        # the validation tracks (docs/phase2_step2b0_val.md)

Drives disturbed starts at 10 m/s again, on both lines: all that the new line saves, all that still fail on it, and the 12 safe runs that leave it
furthest. Not from pilot.room or pilot.geometry: the place of each start and its offsets, taken from the points of the line, and the distance
between the outline of the car and the wall squares, every 10 ms. The walls themselves are looked up in the map images.

``--old-line`` is the opposite test: all disturbed starts through the whole program of the line test, but with the Phase I line. If the program
itself made the starts easier, this would show it. The failures of step 1 have to come back."""

import argparse
import multiprocessing as mp
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml
from gymkhana.envs.track.track_utils import find_track_dir
from PIL import Image

from pilot import bench, room
from pilot.checkpoints import find
from pilot.control import make_controller
from pilot.runner import run

HERE = pathlib.Path(__file__).resolve().parent
VAL = "--val" in sys.argv
if VAL:  # here and not in main(): the worker processes need it too
    sys.path[:0] = [str(HERE)]
    import step2b0_validation  # noqa: F401  (points pilot.room to the validation tracks)
OLD_RUNS, NEW_RUNS = ("step1_val", "step2b0_val") if VAL else ("step1_dev", "step2b0")
REF, TEN = room.spec()["plans"][:2]
KEY = ["track", "controller", "scenario", "mu_scale"]


def gap(x, y, yaw, length, width, squares, half) -> float:
    """Distance from a rectangle to the nearest of many axis-parallel squares, 0 if they touch (separating axes), at most 2 m."""
    c, s = np.cos(yaw), np.sin(yaw)
    d = squares - [x, y]
    d = d[np.hypot(*d.T) < 2.0]
    if not len(d):
        return 2.0
    corners = d[:, None] + half * np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]])  # of the squares, seen from the car
    lon, lat = corners @ [c, s], corners @ [-s, c]
    car = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [length / 2, width / 2] @ np.array([[c, s], [-s, c]])
    to_car = np.hypot(np.maximum(np.abs(lon) - length / 2, 0), np.maximum(np.abs(lat) - width / 2, 0)).min(1)
    e = np.maximum(np.abs(car[None] - d[:, None]) - half, 0)
    apart = (np.abs(d) > np.abs(car).max(0) + half).any(1) | (lon.min(1) > length / 2) | (lon.max(1) < -length / 2) | (lat.min(1) > width / 2) | (lat.max(1) < -width / 2)
    return float(np.where(apart, np.minimum(to_car, np.hypot(e[..., 0], e[..., 1]).min(1)), 0.0).min())


def nearest(points, x, y):
    """(nearest point of a closed polyline, its direction there)"""
    seg = np.diff(np.vstack([points, points[:1]]), axis=0)
    u = np.clip((([x, y] - points) * seg).sum(1) / (seg**2).sum(1), 0, 1)
    q = points + u[:, None] * seg
    k = int(np.hypot(*(q - [x, y]).T).argmin())
    return q[k], np.arctan2(seg[k, 1], seg[k, 0])


def again(job) -> dict:
    new = job["line"] == "new"
    base = room.new_track(job["track"]) if new else bench.bench_track(job["track"])
    tk = bench.with_plan(base, bench.plans()[TEN])
    points = np.loadtxt(room.DIR / f"{job['track']}.csv", delimiter=",") if new else np.c_[tk.ref.x, tk.ref.y]
    name, _, seed = job["controller"].partition(":")
    ctrl = make_controller(name, base.cfg, find(int(seed)) if seed else None)
    s = tk.ref.project(*nearest(points, job["x"], job["y"])[0])[0]
    r = run(tk, ctrl, bench.requested(tk), job["mu_scale"], s, **{k: job[k] for k in ("ey0", "epsi0", "dv0")}, duration=bench.spec()["p2"]["duration_s"])
    log, end, m = r.log, r.end, r.metrics
    q, psi = nearest(points, log.x[0], log.y[0])
    side = np.cos(psi) * (log.y[0] - q[1]) - np.sin(psi) * (log.x[0] - q[0])
    t = np.r_[log.t, end["t"]]
    at = np.arange(0, t[-1] + 1e-9, 0.01)
    path = [np.interp(at, t, z) for z in (np.r_[log.x, end["x"]], np.r_[log.y, end["y"]], np.unwrap(np.r_[log.yaw, end["yaw"]]))]
    g = np.array([gap(*p, tk.geo.length, tk.geo.width, tk.geo.wall_xy_kept, tk.geo.res / 2) for p in zip(*path)])
    return {**{k: job[k] for k in (*KEY, "line", "saved", "want")}, "outcome": m["outcome"] or "running", "fails": bool(m["outcome"] not in ("completed", None) or m["off_track_steps"] or m["solver_failures"] or m["max_ey"] > 0.5),
            "side_error": side - job["ey0"], "speed_error": log.v[0] - log.v_plan[0] - job["dv0"], "gap_start": g[0], "gap_least": g.min(), "gap_end": g[-1]}


def walls(track) -> tuple:
    """(squares, the same for both lines, share of them that is wall in the map image)"""
    folder = pathlib.Path(find_track_dir(track))
    meta = yaml.safe_load(next(folder.glob("*map.yaml")).read_text())
    image = np.array(Image.open(folder / meta["image"]).convert("L"))[::-1]
    a, b = (t.geo.wall_xy_kept for t in (bench.bench_track(track), room.new_track(track)))
    j, i = np.floor((a - np.array(meta["origin"][:2])) / meta["resolution"]).astype(int).T
    return len(a), bool(np.array_equal(a, b)), float((image[i, j] <= 128).mean())


def phase1_line():
    """Worker setup: everything that the line test does, except for the line."""
    room.new_track = lambda name: bench.bench_track(name, line_file="")
    room.register()


def old_line(workers) -> bool:
    plans = [REF, TEN]
    names = {room.on_new_line(p): p for p in plans}
    got = bench.drive(bench.make_jobs(["p2"], list(names), bench.spec()["controllers"], room.spec()["tracks"]), workers, setup=phase1_line)["p2"]
    want = pd.read_csv(HERE / OLD_RUNS / "p2.csv.gz")
    m = want[want.plan.isin(plans)].merge(got.assign(plan=got.plan.map(names)), on=["plan", *KEY], suffixes=("", "_now"), validate="one_to_one")
    assert len(m) == len(got)
    n = m[m.raw].groupby(["plan", "controller"]).agg(starts=("safe", "size"), failed_in_step_1=("safe", lambda x: int((~x).sum())), failed_now=("safe_now", lambda x: int((~x).sum())))
    same = m.safe == m.safe_now
    print(n.to_string(), f"\nall {len(m)} starts of both sets: {int(same.sum())} end the same way", sep="\n")
    print(m[~same][["plan", *KEY, "failure", "failure_now", "max_ey", "max_ey_now"]].to_string(index=False))
    return bool(same.mean() > 0.995 and (n.failed_in_step_1 - n.failed_now).abs().max() <= 2)


def main(workers) -> bool:
    new_plan = room.on_new_line(TEN)
    old, new = pd.read_csv(HERE / OLD_RUNS / "p2.csv.gz"), pd.read_csv(HERE / NEW_RUNS / "p2.csv.gz")
    m = old[(old.plan == TEN) & old.raw].merge(new[(new.plan == new_plan) & new.raw], on=KEY, suffixes=("_old", "_new"), validate="one_to_one")
    saved = ~m.safe_old & m.safe_new
    pick = m[saved | ~m.safe_new | m.index.isin(m[m.safe_old & m.safe_new].nlargest(12, "max_ey_new").index)].assign(saved=saved)
    d = bench.load_scenarios()["p2_draws"]
    pick = pick.merge(d[["track", "draw", "x", "y", "ey0", "epsi0", "dv0"]].rename(columns=dict(draw="scenario")), on=["track", "scenario"], validate="many_to_one", suffixes=("_run", ""))
    jobs = [dict(**{k: r[k] for k in (*KEY, "x", "y", "ey0", "epsi0", "dv0", "saved")}, line=line, want=not r[f"safe_{line}"]) for r in pick.to_dict("records") for line in ("old", "new")]
    tracks = room.spec()["tracks"]
    with ProcessPoolExecutor(min(workers, 6), mp_context=mp.get_context("spawn")) as ex:
        w, z = dict(zip(tracks, ex.map(walls, tracks))), pd.DataFrame(ex.map(again, jobs, chunksize=6))
    for t, (n, same, share) in w.items():
        print(f"{t}: {n} wall squares, {'the same' if same else 'NOT the same'} for both lines, {100 * share:.0f}% of them wall in the map image")
    other, hit = z[z.fails != z.want], z.outcome == "wall_collision"
    print(f"{len(z)} runs, {len(z) - len(other)} end as in the benchmark; start beside the line within {1000 * z.side_error.abs().max():.0f} mm, speed within {z.speed_error.abs().max():.2f} m/s of the draw")
    print(f"{hit.sum()} wall collisions, largest gap at the end {1000 * z.gap_end[hit].max():.0f} mm; {(~hit).sum()} other runs, smallest gap on the way {1000 * z.gap_least[~hit].min():.1f} mm")
    s = z[z.saved].groupby("line")[["gap_start", "gap_least"]].median() * 100
    print(f"the {int(saved.sum())} saved starts, median gap to a wall: {s.gap_start['old']:.0f} cm at the start on the Phase I line, {s.gap_start['new']:.0f} cm on the new line, where the smallest on the way is {s.gap_least['new']:.0f} cm")
    for r in other.itertuples():
        print(f"different: {r.track} {r.scenario}, {r.controller}, {r.line} line, now {r.outcome}, smallest gap {1000 * r.gap_least:.1f} mm")
    return all(x[1] and x[2] == 1 for x in w.values()) and len(other) <= 3 and z.gap_end[hit].max() < 0.01 and z.gap_least[~hit].min() > 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", action="store_true")
    ap.add_argument("--old-line", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    sys.exit(not (old_line(a.workers) if a.old_line else main(a.workers)))
