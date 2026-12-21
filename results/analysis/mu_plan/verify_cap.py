"""speed_plan.a_lat_cap reproduces the tested `fixed0.8` laps, and a config without the key is unchanged.

    uv run python results/analysis/mu_plan/verify_cap.py     # ~1-2 min, 8 workers
"""

import copy
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mu_plan import CTRLS, KEY, OUT, ROOT, _setup, report_cells  # noqa: E402
from pilot.closedloop import Scenario, qualifies, run_lap  # noqa: E402

CAP = yaml.safe_load(open(ROOT / "configs/pilot_st_pacejka_slip_res_cap.yaml"))["speed_plan"]


def lap(job):
    variant, ctrl, t, a, mu, s0 = job
    cfg, pol, tk = _setup(ctrl, t)
    if variant == "fixed0.8":
        cfg = {**copy.deepcopy(cfg), "speed_plan": CAP}
    sm = run_lap(tk, Scenario(a, mu, s0), cfg["residual"].get("base_K", 0.0), cfg, **({"log": False, "residual": pol} if pol else {"log": False}))[0]
    return dict(variant=variant, ctrl=ctrl, track=t, a_lat=a, mu_scale=mu, start_s=s0, status_new=qualifies(sm, cfg["qualifying"])[1],
                t_new=sm["lap_time"], ey_new=sm["max_ey"], ratio_new=sm["lap_time_ratio"])


if __name__ == "__main__":
    cells = [(t, float(a), float(m), float(s)) for t, a, m, s, _ in report_cells()]
    jobs = [("fixed0.8", c, *x) for c in CTRLS for x in cells if x[1] == 8 or (x[1] == 6 and x[3] == 0)]
    jobs += [("fixed0.8", c, *x) for c in CTRLS for x in cells if x[1] == 4 and x[3] == 0 and x[2] == 0.6]
    jobs += [("base", c, *x) for c in CTRLS for x in cells if x[1] == 8 and x[3] == 0]
    with ProcessPoolExecutor(8) as ex:
        n = pd.DataFrame(ex.map(lap, sorted(jobs, key=lambda j: (j[2], j[1])), chunksize=4))
    d = n.merge(pd.read_csv(OUT / "laps.csv"), on=["variant", "ctrl"] + KEY, validate="one_to_one")
    assert len(d) == len(jobs)
    near = lambda a, b: (a.isna() & b.isna()) | ((a - b).abs() <= 1e-4 * b.abs() + 1e-9)  # noqa: E731  laps.csv has 5 digits
    d["same"] = (d.status_new == d.status) & near(d.t_new, d.lap_time) & near(d.ey_new, d.max_ey) & near(d.ratio_new, d.ratio)
    print(d.groupby("variant").same.agg(["sum", "size"]))
    print(d[~d.same].to_string() if not d.same.all() else "all laps match")
