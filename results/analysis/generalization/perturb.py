"""Perturbed-start robustness (docs/generalization_plan.md, Experiment 1): the same draws for every arm, 3 s each.

    .venv/bin/python results/analysis/generalization/perturb.py val            # validation tracks
    .venv/bin/python results/analysis/generalization/perturb.py test ARM ...   # after freeze.json
"""

import sys
import zlib

import numpy as np
from common import CAP, CFG, OUT, SEEDS, TEST, VAL, job, run, track

from pilot.sim import NOMINAL_PARAMS
from pilot.trim import trim_state

LEVELS = {"P1": (0.10, 0.05, 0.25), "P2": (0.20, 0.10, 0.50), "P3": (0.30, 0.15, 1.00)}
MUS, N, DUR = (0.6, 0.8, 1.0), 40, 3.0


def draws(t):
    """[(level, mu, s, ey0, epsi0, dv0)]; rejection uses geometry and grip only, no controller."""
    _, tk = track(t)
    ref, v = tk.ref, tk.plan(CAP, None, True)
    rng = np.random.default_rng(zlib.crc32(t.encode()))
    out = []
    for lev, (ey, ep, dv) in LEVELS.items():
        k = 0
        while k < N:
            mu, s = MUS[k % 3], round(float(rng.uniform(0, ref.length)), 3)
            a, b, c = (float(np.round(rng.uniform(-1, 1) * m, 5)) for m in (ey, ep, dv))
            i = int(ref.idx(s))
            x, y, p = ref.x[i] - a * np.sin(ref.psi[i]), ref.y[i] + a * np.cos(ref.psi[i]), ref.psi[i] + b
            v0 = v[i] + c
            if tk.geo.check(x, y, p, 0.0)[0] or tk.geo.wall_clearance(x, y, p) < 0.05 or v0 < 1.0 \
                    or v0**2 * abs(ref.kappa[i]) > 0.9 * mu * NOMINAL_PARAMS["mu"] * 9.81:
                continue
            out.append((lev, mu, s, a, b, c))
            k += 1
    return out


def feasible(t, d):
    """Does a steady cornering state exist for this draw (plant only)? Added when the test run met one without; none on validation."""
    _, tk = track(t)
    v = tk.plan(CAP, None, True)
    a = v * np.gradient(v, tk.ref.ds)
    ip = lambda y: float(np.interp(d[2], np.r_[tk.ref.s, tk.ref.length], np.r_[y, y[0]]))  # noqa: E731
    try:
        trim_state(ip(v) + d[5], ip(a), float(tk.ref.kappa_at(d[2])), d[1])
        return True
    except ValueError:
        return False


def jobs(tracks, arms):
    dr = {t: [d for d in draws(t) if feasible(t, d)] for t in tracks}
    print("draws without a steady state, dropped for every arm:", {t: [d for d in draws(t) if d not in dr[t]] for t in tracks if len(dr[t]) < 3 * N})
    return [job(a, t, 8.0, m, s, "trim", ey, ep, dv, DUR) for a in arms for t in tracks for _, m, s, ey, ep, dv in dr[t]]


def level(d):
    """Level of each row, from the draws (not from the size of the offsets)."""
    m = {(t, s, ey): lev for t in d.track.unique() for lev, _, s, ey, _, _ in draws(t)}
    return [m[k] for k in zip(d.track, d.start_s, d.ey0)]


if __name__ == "__main__":
    assert CFG["speed_plan"]["v_cap"] == 8.4
    arms = sys.argv[2:] or ["SE"] + [f"R/s{k}" for k in SEEDS]
    run(jobs(TEST if sys.argv[1] == "test" else VAL, arms), OUT / f"perturb_{sys.argv[1]}.csv")
