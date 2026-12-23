"""Follow-up chosen AFTER the results of accel_limiter.py (docs/accel_limiter_plan.md, "Follow-up"); exploratory.

v84+steer: top speed 8.4 m/s and the steering residual alone, all 176 cells. S-E with only the acceleration ("acc") or only
the braking ("dec") limit raised to the cap level, a_lat 8 cells at mu/mu0 0.6 (where every failure is).

    .venv/bin/python results/analysis/cap_retrain/accel_limiter_followup.py run | report
"""

from __future__ import annotations

import copy
import sys
from concurrent.futures import ProcessPoolExecutor

import accel_limiter as L
import numpy as np
import pandas as pd

from pilot.closedloop import Track

RAW = L.OUT / "accel_limiter_followup_raw.csv"


def jobs():
    cs = L.cells("protocol") + [c for c in L.cells("heldout") if c[1] == 8.0]
    low = [c for c in cs if c[1] == 8.0 and c[2] == 0.6]
    return [(f"R/s{s}", "v84+steer", *c) for s in range(3) for c in cs] + [("SE", m, *c) for m in ("acc", "dec") for c in low]


def drive(job):
    ctrl, mode, t, *c = job
    if ctrl == "SE":  # drive as "ax", with only one of the two limits raised
        cfg = {**copy.deepcopy(L.CFG), "track": t}
        cfg["speed_plan"]["a_" + mode] = L.CAP
        L._T[t, L.CAP] = cfg, Track(cfg)
        return {**L.drive((ctrl, "ax", t, *c)), "mode": mode}
    return L.drive(job)


def report():
    a, b = L.load(), pd.read_csv(RAW)
    assert len(b) == len(jobs())
    b["safe"] = (b.outcome == "completed") & (b.off_track_steps == 0) & (b.solver_failures == 0) & (b.max_ey <= 0.5)
    b["grid"] = np.where(b.start_s.isin(L.STARTS), "heldout", "protocol")
    out = []
    low = pd.concat([a[(a.ctrl == "SE") & (a.a_lat == 8) & (a.mu_scale == 0.6)], b[b.ctrl == "SE"]])
    f = low[~low.safe]
    out.append("## S-E variants, a_lat 8, mu 0.6: laps and unsafe laps by track\n" + low.assign(u=~low.safe).pivot_table(
        index="mode", columns="track", values="u", aggfunc=["size", "sum"]).to_string())
    out.append("## where they fail [m along the line]\n" + f.groupby(["mode", "track"]).fail_s.apply(
        lambda x: [None if np.isnan(z) else int(round(z)) for z in sorted(x)]).to_string())
    v = b[b.ctrl != "SE"]
    e = L.qual(v)
    rows = []
    se = a[(a.ctrl == "SE") & (a["mode"] == "base")].set_index(L.KEY)
    for c, x in v.groupby("ctrl"):
        k1 = a[(a.ctrl == c) & (a["mode"] == "k=1")].set_index(L.KEY)
        y = x.set_index(L.KEY)
        i = y[y.safe].index.intersection(se[se.safe].index).intersection(k1[k1.safe].index)
        i = i[i.get_level_values("a_lat") == 8]
        z = x[x.a_lat == 8]
        q = e[(e.ctrl == c) & (e.grid == "protocol")]
        rows.append(dict(ctrl=c, unsafe=int((~x.safe).sum()), qual_144=int(q.qual.sum()), qual_a8=int(q[q.a_req == 8].qual.sum()),
                         lat_share=z.lat_viol.sum() / z.n.sum(), lat_peak=z.lat_peak.mean(), cells=len(i),
                         gain8=100 * (1 - y.lap_time[i] / se.lap_time[i]).mean(), k1_gain8=100 * (1 - k1.lap_time[i] / se.lap_time[i]).mean(),
                         gain8_mu06=100 * (1 - y.lap_time[i] / se.lap_time[i])[i.get_level_values("mu_scale") == 0.6].mean(), max_ey=x.max_ey.max()))
    out.append("## v84+steer\n" + pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if (~v.safe).any():
        out.append(v[~v.safe][L.ID + ["outcome", "fail_s"]].to_string(index=False))
    txt = "\n\n".join(out) + "\n"
    (L.OUT / "accel_limiter_followup.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        js = sorted(jobs(), key=lambda j: j[2])
        with ProcessPoolExecutor(8) as ex:
            pd.DataFrame(ex.map(drive, js, chunksize=2)).to_csv(RAW, index=False)
    report()
