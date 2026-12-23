"""Confirmation of v84+steer on fresh starts (docs/accel_limiter_plan.md, "Confirmation"; pass rule fixed first).

    .venv/bin/python results/analysis/cap_retrain/accel_limiter_confirm.py run | report
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import accel_limiter as L
import numpy as np
import pandas as pd

from pilot import protocol as P

RAW = L.OUT / "accel_limiter_confirm_raw.csv"
STARTS = (40.0, 75.0, 110.0, 150.0, 175.0, 240.0, 275.0, 315.0)
NAME = {"base+steer": "k=0", "open": "k=1", "v84+steer": "v84+steer", "base": "base", "v84": "v84"}  # accel_limiter's modes


def jobs():
    cs = [(t, 8.0, mu, s) for t in P.TRACKS for mu, ss in ((0.6, STARTS), (0.65, STARTS), (0.75, STARTS[:4]), (0.95, STARTS[:4])) for s in ss]
    cs += [(t, 4.0, 0.6, s) for t in P.TRACKS for s in STARTS[:4]]
    arms = [(f"R/s{k}", m) for k in range(3) for m in ("base+steer", "open", "v84+steer")] + [("SE", "base"), ("SE", "v84")]
    return sorted([(*a, *c) for a in arms for c in cs], key=lambda j: j[2])


def run():
    js, buf = jobs(), []
    with ProcessPoolExecutor(8) as ex:
        for f in as_completed([ex.submit(L.drive, j) for j in js]):
            buf.append(f.result())
    pd.DataFrame(buf).to_csv(RAW, index=False)


def report():
    d, out = pd.read_csv(RAW), []
    assert len(d) == len(jobs()) and not d.duplicated(L.ID).any()
    used = pd.concat([pd.read_csv(f) for f in (L.RAW, L.SCALE_RAW)]).start_s.unique()
    assert not set(STARTS) & set(used)
    d["mode"] = d["mode"].map(NAME)
    d["safe"] = (d.outcome == "completed") & (d.off_track_steps == 0) & (d.solver_failures == 0) & (d.max_ey <= 0.5)
    d["ratio8"] = d.lap_time / d.T8
    d["qual8"] = d.safe & (d.ratio8 <= 1.05) & (d.a_lat == 8)
    by = ["ctrl", "mode"]
    x8 = d[d.a_lat == 8]
    g = x8.groupby(by)
    n = g[["n", "lat_viol", "over8"]].sum()
    t = pd.DataFrame(dict(laps=d.groupby(by).size(), unsafe=d.groupby(by).safe.agg(lambda x: int((~x).sum())), qual_a8=g.qual8.sum(), of=g.size(),
                          lat_share=n.lat_viol / n.n, lat_peak=g.lat_peak.mean(), over8=n.over8 / n.n, max_ey=d.groupby(by).max_ey.max()))
    out.append("## arms\n" + t.to_string(float_format=lambda x: f"{x:.4f}"))
    u = d[~d.safe]
    out.append("## unsafe laps\n" + (u.groupby(by + ["track", "a_lat", "mu_scale", "outcome"]).agg(laps=("safe", "size"), max_ey=("max_ey", "max"),
               s_min=("fail_s", "min"), s_max=("fail_s", "max")).to_string(float_format=lambda x: f"{x:.2f}") if len(u) else "none"))
    se = d[(d.ctrl == "SE") & (d["mode"] == "base")].set_index(L.KEY)
    rows = []
    for k in range(3):
        T = {m: x.set_index(L.KEY) for m, x in d[d.ctrl == f"R/s{k}"].groupby("mode")}
        i = se[se.safe].index
        for x in T.values():
            i = i.intersection(x[x.safe].index)
        i = i[i.get_level_values("a_lat") == 8]
        r = dict(seed=k, cells=len(i))
        for m, x in T.items():
            z = 100 * (1 - x.lap_time[i] / se.lap_time[i])
            r[m] = z.mean()
            if m == "v84+steer":
                r["v84+steer mu .6"] = z[i.get_level_values("mu_scale") == 0.6].mean()
        r["share"] = r["v84+steer"] / r["k=1"]
        rows.append(r)
    G = pd.DataFrame(rows).set_index("seed")
    out.append("## paired gain over S-E [%], a_lat 8\n" + G.to_string(float_format=lambda x: f"{x:.3f}"))
    s0, v, z0 = t.loc[("SE", "base")], t.xs("v84+steer", level="mode"), t.xs("k=0", level="mode")
    ok = {"1_safe": bool((v.unsafe <= z0.unsafe).all()),
          "2_cap": bool(((v.lat_share <= s0.lat_share + 0.01) & (v.lat_peak <= s0.lat_peak + 0.05)).all()),
          "3_benefit": bool((G.share[0] + G.share[2]) / 2 >= 2 / 3 and (G["v84+steer"] > G["k=0"]).all())}
    out.append(f"## decision\n{ok}\nconfirmed: {all(ok.values())}")
    out.append(f"solver failures: {int(d.solver_failures.sum())}; failed (seed, track) pairs for v84+steer: "
               f"{int(np.sum(~d[(d.ctrl != 'SE') & (d['mode'] == 'v84+steer')].groupby(['ctrl', 'track']).safe.all()))} of 12")
    txt = "\n\n".join(out) + "\n"
    (L.OUT / "accel_limiter_confirm.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    report()
