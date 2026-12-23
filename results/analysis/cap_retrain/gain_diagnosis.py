"""Where frozen arm R gains time over S-E on the capped plan (docs/accel_limiter_plan.md).

    .venv/bin/python results/analysis/cap_retrain/gain_diagnosis.py TRACE_DIR     # after gain_traces.py

Each lap is resampled on the reference grid (first 98 % of the lap after the start). The capped plan splits the line into
corner (v_plan^2|k| >= 0.9 cap), top (v_plan at v_cap), exit (plan accelerates) and entry (plan brakes).
Within every connected non-corner stretch, the saving is split with E = v^2/2, dE/ds = a: "carried" replaces only the
speed at the stretch's start, "acceleration" only the profile of a over it; mean of both orders, so the parts add up.
"""

from __future__ import annotations

import pathlib
import pickle
import sys

import numpy as np
import pandas as pd
from accel_scale import CAP, CFG

from pilot.closedloop import Track

VCAP, AX = CFG["speed_plan"]["v_cap"], CFG["speed_plan"]["a_acc"]
MU0G = 1.0489 * 9.81


def main(folder):
    res = pickle.load(open(pathlib.Path(folder) / "gain_traces.pkl", "rb"))
    laps = {(j[0], j[1], *j[2:]): (sm, tr) for j, sm, tr in res}
    tks = {t: Track({**CFG, "track": t}) for t in {j[2] for j, *_ in res}}
    reg, spl, use = [], [], []
    for key, (sm, tr) in laps.items():
        ctrl, k, t, a, mu, s0 = key
        tk = tks[t]
        ref, ds = tk.ref, tk.ref.ds
        base_sm, base = laps[("SE", 0.0, t, a, mu, s0)]
        ok = lambda q: q["outcome"] == "completed" and q["off_track_steps"] == 0 and q["max_ey"] <= 0.5  # noqa: E731
        if not (ok(sm) and ok(base_sm)):
            continue
        g = np.arange(0.0, 0.98 * ref.length, ds)
        i = (np.round((s0 + g) / ds).astype(int)) % ref.n
        vp, kap = tk.plan(CAP, None, True)[i], np.abs(ref.kappa)[i]
        ap = vp * np.gradient(vp, ds)
        r = np.select([vp**2 * kap >= 0.9 * CAP, vp >= VCAP - 0.01, ap >= 0], ["corner", "top", "exit"], "entry")
        v, vb = np.interp(g, tr.progress, tr.v), np.interp(g, base.progress, base.v)
        ar = np.interp(g, tr.progress, tr.a_res)
        dt = ds / vb - ds / v
        name = "SE" if ctrl == "SE" else f"{ctrl} k={k:g}"
        ax = np.gradient(v**2 / 2, ds)
        ax = np.convolve(ax, np.ones(5) / 5, "same")
        lat = v**2 * kap
        for z in ("corner", "entry", "top", "exit"):
            m = r == z
            reg.append(dict(ctrl=name, region=z, share=m.mean(), saved=dt[m].sum(), t_se=(ds / vb[m]).sum(), t_plan=(ds / vp[m]).sum(),
                            v=v[m].mean(), vplan=vp[m].mean(), a_res=ar[m].mean()))
        use.append(dict(ctrl=name, mu=mu, over_vcap=(v > VCAP + 0.1).mean(), vmax=v.max(),
                        saved_over_vcap=dt[v > VCAP].sum(), saved=dt.sum(),
                        gg95=np.quantile(np.hypot(ax, lat), 0.95) / MU0G, over_ax=(np.abs(ax) > AX).mean(),
                        ellipse_over=((ax / AX) ** 2 + (lat / CAP) ** 2 > 1.05**2).mean(), circle_over=(np.hypot(ax, lat) > 1.05 * CAP).mean()))
        if ctrl == "SE":
            continue
        nc = r != "corner"
        e = np.flatnonzero(np.diff(np.r_[0, nc.astype(int), 0]))
        for lo, hi in zip(e[::2], e[1::2]):
            if hi - lo < 5:
                continue
            E, Eb = v[lo:hi] ** 2 / 2, vb[lo:hi] ** 2 / 2
            T = lambda x: (ds / np.sqrt(2 * np.maximum(x, 0.125))).sum()  # noqa: E731
            h1, h2 = E[0] + (Eb - Eb[0]), Eb[0] + (E - E[0])  # RL's entry speed on S-E's a(s), and the reverse
            carried = 0.5 * ((T(Eb) - T(h1)) + (T(h2) - T(E)))
            spl.append(dict(ctrl=name, lap=key, carried=carried, accel=T(Eb) - T(E) - carried))
    R = pd.DataFrame(reg)
    n = R[R.region == "corner"].groupby("ctrl").size()
    order = ["SE"] + [c for c in n.index if c != "SE"]
    f = lambda x: f"{x:.3f}"  # noqa: E731
    out = [f"laps paired with S-E (both safe): {n.to_dict()}"]
    m = R.groupby(["ctrl", "region"]).mean().unstack("region")
    for c, t in (("saved", "time saved against S-E [s per lap]"), ("t_se", "S-E time in the region [s]"),
                 ("t_plan", "capped plan's time in the region [s]"), ("share", "share of the line"), ("v", "mean speed [m/s]"),
                 ("vplan", "mean capped-plan speed [m/s]"), ("a_res", "mean acceleration residual [m/s^2]")):
        x = m[c].loc[order]
        if c == "saved":
            x = x.assign(total=x.sum(axis=1))
        out.append(f"## {t}\n{x.to_string(float_format=f)}")
    U = pd.DataFrame(use).groupby("ctrl").mean(numeric_only=True).drop(columns="mu").loc[order]
    out.append("## limits used (over_vcap: share of line above 8.1 m/s; gg95: 95th pct of total acceleration / mu0 g; ellipse_over: outside "
               f"the plan's own ellipse; circle_over: total acceleration above the cap)\n{U.to_string(float_format=f)}")
    Q = pd.DataFrame(spl).groupby(["ctrl", "lap"])[["carried", "accel"]].sum().groupby("ctrl").mean()
    out.append(f"## non-corner saving split [s per lap]\n{Q.to_string(float_format=f)}")
    txt = "\n\n".join(out) + "\n"
    (pathlib.Path(__file__).parent / "gain_diagnosis.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
