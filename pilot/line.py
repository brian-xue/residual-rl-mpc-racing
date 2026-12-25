"""A racing line for tracks that come without one: minimum curvature inside the track, checked with the car's footprint.

    uv run python -m pilot.line --check                       # compare with the supplied lines of the four known tracks
    uv run python -m pilot.line --track Austin --out LINE.csv # columns x, y; use it with reference.line_file

The line is an offset n(s) from the centerline that minimizes the integral of curvature^2 + lam * slope^2 (a convex QP,
solved a few times with the tangent of the last solution). Each ``LAMBDAS`` value gives one candidate; the one with the
shortest planned lap under the config's own limits wins, among those that pass the footprint check. Nothing is driven.
It does not minimize lap time directly: see step 2B of docs/phase2_plan.md.
"""

from __future__ import annotations

import argparse
import pathlib
import tempfile

import numpy as np
import osqp
import scipy.sparse as sp
from scipy.ndimage import minimum_filter1d

from .closedloop import Track
from .reference import Reference
from .runner import load_config
from .sim import NOMINAL_PARAMS

LAMBDAS = (0.0, 0.003, 0.01, 0.03, 0.1)
MARGIN = 0.1  # body to track edge and to walls, on the straight-ahead footprint [m]
KNOWN = ("Austin", "Catalunya", "Silverstone", "Spielberg")
MAX_SLOWER = 0.015  # accepted planned time against the supplied line


def min_curvature(track: Track, lam: float, margin=MARGIN, iterations=6):
    """(x, y) of the closed line; the centre of the car stays ``margin`` + half its width inside track edge and walls."""
    xy = track.geo.center_xy
    c = Reference(xy[:, 0], xy[:, 1], ds=0.25, smooth_sigma_m=0.6, kappa_sigma_m=0.6)
    N, h = c.n, c.ds
    nx, ny, pts = -np.sin(c.psi), np.cos(c.psi), np.c_[c.x, c.y]
    room = NOMINAL_PARAMS["width"] / 2 + margin
    walls = [track.geo.ray_wall_distance(pts, sgn * np.c_[nx, ny], cap=1.5) for sgn in (1, -1)]
    left, right = (minimum_filter1d(np.minimum(track.half_width, w) - room, 9, mode="wrap") for w in walls)
    lo, hi = -right, left
    if (lo > hi).any():
        raise ValueError("the track is too narrow for the car and the margin")
    eye = sp.eye(N, format="csc")
    nxt = sp.csc_matrix((np.ones(N), (np.arange(N), (np.arange(N) + 1) % N)), (N, N))
    d1, d2 = (nxt - nxt.T) / (2 * h), (nxt - 2 * eye + nxt.T) / h**2
    slope, slope0 = sp.vstack([d1 @ sp.diags(nx), d1 @ sp.diags(ny)]), np.r_[d1 @ c.x, d1 @ c.y]
    n = np.zeros(N)
    for k in range(iterations):
        dx, dy = d1 @ (c.x + nx * n), d1 @ (c.y + ny * n)
        q = (dx**2 + dy**2) ** 1.5
        a = sp.diags(dx / q) @ d2 @ sp.diags(ny) - sp.diags(dy / q) @ d2 @ sp.diags(nx)
        b = (dx * (d2 @ c.y) - dy * (d2 @ c.x)) / q
        hess = 2 * (a.T @ a + lam * slope.T @ slope) + 1e-8 * eye
        s = osqp.OSQP()
        s.setup(sp.triu(hess).tocsc(), 2 * (a.T @ b + lam * slope.T @ slope0), eye, lo, hi, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=20000)
        r = s.solve()
        if r.info.status_val not in (1, 2):
            raise ValueError(f"line QP failed: {r.info.status}")
        n = r.x if k == 0 else 0.3 * n + 0.7 * r.x
    n = np.clip(n, lo, hi)
    return c.x + nx * n, c.y + ny * n


def inspect(track: Track) -> dict:
    """Geometry of the line a Track drives; the wall and track checks use the car's footprint every 0.1 m."""
    ref, L = track.ref, NOMINAL_PARAMS["lf"] + NOMINAL_PARAMS["lr"]
    poses = [(ref.x[i], ref.y[i], ref.psi[i], np.arctan(L * ref.kappa[i])) for i in range(ref.n)]
    chk = [track.geo.check(*p) for p in poses]
    step = np.hypot(np.diff(np.r_[ref.x, ref.x[0]]), np.diff(np.r_[ref.y, ref.y[0]]))
    s_ = track.cfg["speed_plan"]
    return dict(length_m=ref.length, plan_time_s=float(np.sum(ref.ds / track.plan(s_["a_lat_cap"], None, s_["friction_ellipse"]))),
                closed=bool(step.max() < 1.5 * ref.ds), turns=float(np.sum(ref.kappa) * ref.ds / (2 * np.pi)), kappa_max=float(np.abs(ref.kappa).max()),
                kappa_step_max=float(np.abs(np.diff(np.r_[ref.kappa, ref.kappa[0]])).max()), off_track=sum(c[0] for c in chk), tires_off=sum(not c[2].all() for c in chk),
                wall_contacts=sum(c[1] for c in chk), clearance_m=min(track.geo.wall_clearance(*p[:3]) for p in poses[::2]))


def valid(g: dict) -> bool:
    return g["closed"] and abs(abs(g["turns"]) - 1) < 0.01 and g["off_track"] == 0 and g["wall_contacts"] == 0 and g["kappa_step_max"] < 0.1


def generate(name: str, out, cfg=None) -> dict:
    """Write the fastest valid candidate for a track to ``out``. Uses the centerline, the width and the walls only."""
    cfg = cfg or load_config(track=name)
    cfg = {**cfg, "track": name, "reference": {**cfg["reference"], "source": "centerline", "direction": "forward"}}
    base, best = Track(cfg), None
    with tempfile.TemporaryDirectory() as tmp:
        for lam in LAMBDAS:
            f = pathlib.Path(tmp) / f"{lam}.csv"
            np.savetxt(f, np.c_[min_curvature(base, lam)], delimiter=",", fmt="%.6f", header=f"x, y: pilot.line, {name}, lambda {lam}")
            g = dict(track=name, lam=lam, **inspect(Track({**cfg, "reference": {**cfg["reference"], "line_file": str(f)}})))
            if valid(g) and (best is None or g["plan_time_s"] < best[0]["plan_time_s"]):
                best = g, f.read_text()
    if best is None:
        raise ValueError(f"{name}: no valid line")
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text(best[1])
    return best[0]


def _compare(name):
    with tempfile.TemporaryDirectory() as tmp:
        g = generate(name, pathlib.Path(tmp) / "line.csv")
    old = inspect(Track(load_config(track=name)))
    return dict(g, supplied_plan_time_s=old["plan_time_s"], slower=g["plan_time_s"] / old["plan_time_s"] - 1, supplied_clearance_m=old["clearance_m"], supplied_kappa_max=old["kappa_max"])


def check(names=KNOWN):
    """Generate lines for tracks that have one, without using it. Returns (passed, table)."""
    from concurrent.futures import ProcessPoolExecutor

    import pandas as pd

    with ProcessPoolExecutor(min(4, len(names))) as ex:
        d = pd.DataFrame(ex.map(_compare, names))
    d["ok"] = d.slower <= MAX_SLOWER
    return bool(d.ok.all()), d


def main():
    ap = argparse.ArgumentParser(prog="python -m pilot.line", description="Generate a minimum-curvature racing line, or check the generator.")
    ap.add_argument("--check", action="store_true", help="compare generated with supplied lines on the four known tracks")
    ap.add_argument("--track")
    ap.add_argument("--out", help="CSV file to write (columns x, y)")
    a = ap.parse_args()
    if a.check:
        ok, d = check()
        print(d.round(4).T.to_string(header=False))
        raise SystemExit(0 if ok else 1)
    if not (a.track and a.out):
        ap.error("give --check, or --track and --out")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in generate(a.track, a.out).items()})


if __name__ == "__main__":
    main()
