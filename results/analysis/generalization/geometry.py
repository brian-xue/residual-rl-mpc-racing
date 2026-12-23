"""Geometry of every candidate track (no lap is driven): does it load, and is the reference line itself legal?

    .venv/bin/python results/analysis/generalization/geometry.py
"""

import copy
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pilot.closedloop import Track  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/pilot_st_pacejka_slip_res_cap.yaml"))
SEEN = ["Austin", "Catalunya", "Silverstone", "Spielberg"]
NEW = ["BrandsHatch", "Budapest", "Hockenheim", "Melbourne", "MexicoCity", "Monza", "MoscowRaceway", "Nuerburgring",
       "Oschersleben", "Sakhir", "SaoPaulo", "Sepang", "Sochi", "Spa", "YasMarina", "Zandvoort"]


def one(t):
    cfg = {**copy.deepcopy(CFG), "track": t}
    try:
        tk = Track(cfg)
    except Exception as e:  # reported, and the track is then ineligible
        return dict(track=t, error=repr(e)[:150])
    r, i = tk.ref, tk.info
    v = tk.plan(CFG["speed_plan"]["a_lat_cap"], 8.4, True)
    left, right = tk.wall_side_clearance()[1:]
    return dict(track=t, seen=t in SEEN, length_m=r.length, kappa_max=i["kappa_abs_max"], frac_corner=float((v**2 * np.abs(r.kappa) > 0.9 * CFG["speed_plan"]["a_lat_cap"]).mean()),
                frac_top_speed=float((v > 8.35).mean()), half_width=tk.half_width, ref_wall_contacts=i["perfect_tracking_wall_contacts"],
                ref_off_track=i["perfect_tracking_off_track"], ref_min_clearance_m=i["perfect_tracking_min_wall_clearance_m"],
                frac_near_wall=float((np.minimum(left, right) < 0.3).mean()), plan_time_s=float(np.sum(r.ds / v)))


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex:
        d = pd.DataFrame(ex.map(one, SEEN + NEW))
    d.to_csv(pathlib.Path(__file__).with_name("geometry.csv"), index=False, float_format="%.4f")
    print(d.to_string(float_format=lambda x: f"{x:.3f}"))
