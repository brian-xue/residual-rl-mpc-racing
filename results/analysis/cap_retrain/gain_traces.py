"""Traces for the time-gain diagnosis (docs/accel_limiter_plan.md): S-E and frozen arm R at scale 0 and 1, a_lat 8,
protocol cells, capped plan. Traces are large and reproducible, so they go to the folder given, not to the repo.

    .venv/bin/python results/analysis/cap_retrain/gain_traces.py TRACE_DIR
"""

from __future__ import annotations

import pathlib
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

from accel_scale import Scaled, _sel, _T, CFG, D, cells
import copy

from pilot.closedloop import Scenario, Track, run_lap
from pilot.residual_env import ResidualPolicy

COLS = ["t", "progress", "s", "e_y", "v", "v_plan", "kappa", "a_mpc", "a_res", "slip", "delta_cmd"]


def trace(job):
    ctrl, k, t, a, mu, s0 = job
    if t not in _T:
        cfg = {**copy.deepcopy(CFG), "track": t}
        _T[t] = cfg, Track(cfg)
    cfg, tk = _T[t]
    pol = None if ctrl == "SE" else Scaled(ResidualPolicy.from_rc(str(_sel(D / ctrl)), cfg["residual"]), k)
    sm, tr = run_lap(tk, Scenario(a, mu, s0), 0.0, cfg, residual=pol)
    if "a_res" not in tr:
        tr["a_res"] = 0.0
    return job, {x: sm[x] for x in ("outcome", "lap_time", "max_ey", "off_track_steps", "solver_failures")}, tr[COLS].astype("float32")


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    cs = [c for c in cells("protocol") if c[1] == 8.0]
    jobs = [(c, k, *x) for c, k in [("SE", 0.0)] + [(f"R/s{s}", k) for s in range(3) for k in (0.0, 1.0)] for x in cs]
    jobs.sort(key=lambda j: j[2])
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(trace, jobs, chunksize=2))
    pickle.dump(res, open(out / "gain_traces.pkl", "wb"))
    print(len(res), "laps")
