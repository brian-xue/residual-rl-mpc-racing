"""The decision rule of docs/accel_scale_plan.md applied to each seed alone (added after the run: seed 1 has no gain at
scale 1, so its "share kept" is undefined and should not enter the medians)."""
import pandas as pd
from accel_scale import OUT, SCALES, load
from evaluate import KEY

d = load()
se = d[d.ctrl == "SE"].set_index(KEY)
s8 = d[(d.ctrl == "SE") & (d.a_lat == 8)]
lim_share, lim_peak = s8.lat_viol.sum() / s8.n.sum() + 0.01, s8.lat_peak.mean() + 0.05
rows = []
for s in range(3):
    r = d[d.ctrl == f"R/s{s}"]
    ok = r.pivot_table(index=KEY, columns="scale", values="safe", aggfunc="first").all(axis=1)
    idx = [i for i in ok[ok].index if se.safe[i] and i[1] == 8]
    gain = {k: (1 - r[r.scale == k].set_index(KEY).lap_time.loc[idx] / se.lap_time.loc[idx]).mean() for k in SCALES}
    for k in SCALES:
        x = r[(r.scale == k) & (r.a_lat == 8)]
        sh, pk = x.lat_viol.sum() / x.n.sum(), x.lat_peak.mean()
        kept = gain[k] / gain[1.0] if gain[1.0] > 0 else float("nan")
        rows.append(dict(seed=s, scale=k, unsafe=int((~r[r.scale == k].safe).sum()), lat_share=sh, lat_peak=pk, gain_pct=100 * gain[k],
                         kept=kept, cap_ok=sh <= lim_share and pk <= lim_peak, kept_ok=kept >= 2 / 3))
t = pd.DataFrame(rows)
txt = f"limits: lateral share {lim_share:.4f}, mean peak {lim_peak:.4f}\n" + t.to_string(index=False, float_format=lambda x: f"{x:.4f}")
txt += "\n\nmedian of seeds 0 and 2 (the two with a gain)\n" + t[t.seed != 1].groupby("scale")[["lat_share", "lat_peak", "kept"]].median().to_string(float_format=lambda x: f"{x:.4f}")
(OUT / "accel_scale_per_seed.txt").write_text(txt + "\n")
print(txt)
