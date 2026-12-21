"""Vehicle-model audit, part A: numerical stability and basic sanity of the candidate plants.

    uv run python results/analysis/plant_audit/stability.py

1. Fastest dynamics: eigenvalues of the numerical Jacobian at straight driving and at a steady corner, and the
   largest RK4 step they allow (|lambda| dt <= 2.78 on the real axis).
2. dt convergence: a 2 s step-steer from 5 m/s, integrated at 10, 5, 2, 1, 0.5 ms; error against 0.25 ms.
3. Static checks: straight-line coast (does the state stay put?), static axle loads.
Writes stability/*.csv and stability/report.txt.
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plants import PLANTS, Plant  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "stability"
OUT.mkdir(exist_ok=True)


def jac_eigs(pl, x, u):
    n = len(x)
    f0 = pl.f(x, u, pl.p)
    J = np.zeros((n, n))
    for i in range(n):
        h = 1e-6 * max(1.0, abs(x[i]))
        xp = x.copy()
        xp[i] += h
        J[:, i] = (pl.f(xp, u, pl.p) - f0) / h
    return np.linalg.eigvals(J)


def settle(pl, core, T=1.0, u=(0.0, 0.0)):
    x = pl.init(core)
    return pl.step(x, np.array(u, float), T)


def main():
    rows, conv, lines = [], [], []
    for name in PLANTS:
        pl = Plant(name, 1.0, dt=0.0005)
        # straight at 5 m/s, settled
        xs = settle(pl, [0, 0, 0, 5.0, 0, 0, 0], T=1.0)
        # steady corner: hold delta = 0.08 rad at 5 m/s for 3 s (approximately steady)
        xc = settle(pl, [0, 0, 0.08, 5.0, 0, 5.0 * np.tan(0.08) / 0.33, 0], T=3.0)
        for cond, x in (("straight_5", xs), ("corner_5_d0.08", xc)):
            ev = jac_eigs(pl, x, np.zeros(2))
            lam = np.abs(ev).max()
            re = ev.real.max()
            rows.append(dict(plant=name, cond=cond, max_abs_eig=lam, max_real_eig=re,
                             rk4_dt_max_ms=2.78 / lam * 1e3, core=np.round(pl.core(x), 4).tolist()))
        # coast check: change of the core state over 1 s at u = 0 (after the first settle)
        x1 = pl.step(xs, np.zeros(2), 1.0)
        dc = pl.core(x1) - pl.core(xs)
        lines.append(f"{name}: straight coast 1 s, change in [v, r, beta] = {np.round(dc[[3, 5, 6]], 5)}")
        # dt convergence on a step steer (sv for 0.1 s then hold), from settled straight
        def run(dt):
            q = Plant(name, 1.0, dt=dt)
            x = xs.copy()
            out = []
            t0 = time.perf_counter()
            for k in range(200):  # 10 ms blocks, 2 s
                u = np.array([2.0 if k < 10 else 0.0, 0.0])
                x = q.step(x, u, 0.01)
                if not np.all(np.isfinite(x)):
                    return None, time.perf_counter() - t0
                out.append(q.core(x))
            return np.array(out), time.perf_counter() - t0
        ref, _ = run(0.00025)
        for dt in (0.01, 0.005, 0.002, 0.001, 0.0005):
            tr, el = run(dt)
            if tr is None:
                conv.append(dict(plant=name, dt_ms=dt * 1e3, finite=False))
                continue
            e = np.abs(tr - ref)
            conv.append(dict(plant=name, dt_ms=dt * 1e3, finite=True, pos_err_m=float(np.hypot(e[:, 0], e[:, 1]).max()),
                             r_err=float(e[:, 5].max()), beta_err=float(e[:, 6].max()), v_err=float(e[:, 3].max()),
                             sec_per_sim_sec=el / 2.0))
    ev = pd.DataFrame(rows)
    cv = pd.DataFrame(conv)
    ev.to_csv(OUT / "eigs.csv", index=False)
    cv.to_csv(OUT / "dt_convergence.csv", index=False)
    with open(OUT / "report.txt", "w") as fh:
        fh.write(ev.drop(columns="core").to_string(index=False) + "\n\n")
        fh.write(cv.to_string(index=False) + "\n\n")
        fh.write("\n".join(lines) + "\n")
    print(open(OUT / "report.txt").read())


if __name__ == "__main__":
    main()
