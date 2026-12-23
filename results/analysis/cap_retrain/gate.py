"""Go/no-go numbers of docs/fixed_cap_retrain_plan.md from the finished laps: evaluate.py must have run first."""
import numpy as np
import pandas as pd
from evaluate import KEY, OUT, SEEDS, judged, qual

d = judged()
e = qual(d)
main = ["SE"] + [f"{a}/s{s}" for a in ("R", "ft", "scratch") for s in SEEDS]
f = d[d.ctrl.isin(main)]
p = f.pivot_table(index=KEY, columns="ctrl", values="safe", aggfunc="first")
c = f.set_index(KEY).loc[p[p.all(axis=1)].index].reset_index()
c["ratio"] = c.lap_time / np.where(c.a_lat == 4, c.T4, c.T8)
c["arm"], f = c.ctrl.str.split("/").str[0], f.assign(arm=f.ctrl.str.split("/").str[0], unsafe=~f.safe)
out = [f"unsafe distinct laps, two seeds summed:\n{f.groupby('arm').unsafe.sum().to_string()}",
       f"lap time / requested plan on common safe cells:\n{pd.concat([c.pivot_table(index='arm', columns='a_lat', values='ratio'), c.groupby('arm').ratio.mean().rename('all')], axis=1).round(4).to_string()}"]
u = f[f.unsafe & (f.arm != "SE")]
out.append(f"unsafe laps by policy and track (starts share corners, so these are the independent units):\n"
           f"{u.groupby(['ctrl', 'track']).size().to_string()}")
q = e[(e.grid == 'protocol') & e.ctrl.isin(main)].pivot_table(index="ctrl", columns=["a_req", "mu_scale"], values="qual", aggfunc="sum")
out.append(f"qualifying laps, protocol grid, by requested a_lat and mu (8 laps per cell, 16 at mu 1.0):\n{q.astype(int).to_string()}")
n = d[d.ctrl.str.contains("noacc")]
out.append(f"steering residual only (a_res = 0): lap time / plan at a_lat 8, unsafe laps\n"
           f"{n.assign(r=n.lap_time / n.T8, u=~n.safe).groupby('ctrl').agg(ratio=('r', 'mean'), unsafe=('u', 'sum')).round(4).to_string()}")
(OUT / "gate.txt").write_text("\n\n".join(out) + "\n")
print("\n\n".join(out))
