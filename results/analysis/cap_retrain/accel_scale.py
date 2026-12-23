"""Acceleration-residual scale sweep on frozen arm R with the fixed cap (docs/accel_scale_plan.md; criteria fixed first).

    .venv/bin/python results/analysis/cap_retrain/accel_scale.py run      # 2,816 laps, 8 workers, resumable
    .venv/bin/python results/analysis/cap_retrain/accel_scale.py report
"""

from __future__ import annotations

import copy
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from evaluate import CFG, CRASH, D, KEY, OUT, STARTS, _sel, cells, judged, qual

from pilot.closedloop import Scenario, Track, run_lap
from pilot.residual_env import ResidualPolicy

RAW = OUT / "accel_scale_raw.csv"
CAP = CFG["speed_plan"]["a_lat_cap"]
SCALES = (0.0, 0.25, 0.5, 0.75, 1.0)
ID = ["ctrl", "scale"] + KEY


def jobs():
    cs = cells("protocol") + [c for c in cells("heldout") if c[1] == 8.0]
    return [("SE", 0.0, *c) for c in cs] + [(f"R/s{s}", k, *c) for s in range(3) for k in SCALES for c in cs]


class Scaled:
    def __init__(self, pol, k):
        self.pol, self.k = pol, k

    def __call__(self):
        return _ScaledLap(self.pol(), self.k)


class _ScaledLap:
    def __init__(self, g, k):
        self.g, self.k = g, k

    def reset(self):
        self.g.reset()

    def __call__(self, sim):
        d, a = self.g(sim)
        self.g.prev_a = self.k * a  # the next observation shows the applied residual
        return d, self.k * a


_T: dict = {}


def drive(job):
    ctrl, k, t, a, mu, s0 = job
    if t not in _T:
        cfg = {**copy.deepcopy(CFG), "track": t}
        _T[t] = cfg, Track(cfg)
    cfg, tk = _T[t]
    pol = None if ctrl == "SE" else Scaled(ResidualPolicy.from_rc(str(_sel(D / ctrl)), cfg["residual"]), k)
    sm, tr = run_lap(tk, Scenario(a, mu, s0), 0.0, cfg, residual=pol)
    v, vp, kap = tr.v.to_numpy(), tr.v_plan.to_numpy(), np.abs(tr.kappa.to_numpy())
    req = tk.plan(a, None, True)
    gap = np.interp(np.mod(tr.s, tk.ref.length), np.r_[tk.ref.s, tk.ref.length], np.r_[req, req[0]]) - vp
    B, lat, lim = gap > 0.1, v**2 * kap / CAP, vp**2 * kap >= 0.9 * CAP
    ar = tr.a_res.to_numpy() if "a_res" in tr else np.zeros(len(tr))
    dr = tr.delta_res.to_numpy() if "delta_res" in tr else np.zeros(len(tr))
    return {**dict(zip(ID, job)), **{x: sm[x] for x in ("outcome", "lap_time", "off_track_steps", "solver_failures", "max_ey", "fail_s")},
            **{f"T{int(x)}": float(np.sum(tk.ref.ds / tk.plan(x, None, True))) for x in (4.0, 6.0, 8.0)},
            "n": len(tr), "n_lim": int(lim.sum()), "gapB": gap[B].sum(), "dvB": (v - vp)[B].sum(),
            "lat_viol": int((lat > 1.05).sum()), "lat_peak": lat.max(), "above": int((v > vp + 0.1).sum()),
            "ares": ar.sum(), "dres_abs": np.abs(dr).sum(), "ddcmd2": (np.diff(tr.delta_cmd) ** 2).sum()}


def run():
    todo = jobs()
    if RAW.exists():
        done = set(map(tuple, pd.read_csv(RAW)[ID].to_numpy().tolist()))
        todo = [j for j in todo if j not in done]
    todo.sort(key=lambda j: j[2])
    print(len(todo), "laps to run", flush=True)
    buf = []
    with ProcessPoolExecutor(8) as ex:
        for i, f in enumerate(as_completed([ex.submit(drive, j) for j in todo]), 1):
            buf.append(f.result())
            if len(buf) == 64 or i == len(todo):
                pd.DataFrame(buf).to_csv(RAW, mode="a", header=not RAW.exists(), index=False)
                buf = []
                print(i, flush=True)


def load():
    d = pd.read_csv(RAW)
    assert len(d) == len(jobs()) and not d.duplicated(ID).any(), "laps missing: run first"
    d["grid"] = np.where(d.start_s.isin(STARTS), "heldout", "protocol")
    d["safe"] = (d.outcome == "completed") & (d.off_track_steps == 0) & (d.solver_failures == 0) & (d.max_ey <= 0.5)
    d["crash"] = d.outcome.isin(CRASH)
    return d


def report():
    d, out = load(), []

    def show(title, tab):
        out.append(f"## {title}\n{tab if isinstance(tab, str) else tab.to_string(float_format=lambda x: f'{x:.4f}')}\n")

    # harness: against the pilot's laps (S-E; seeds 0 and 2 at scale 1; scale 0 at a_lat 8) and the earlier fixed-0.8 laps
    old = judged()
    old["scale"] = np.where(old.ctrl.str.endswith("noacc") | (old.ctrl == "SE"), 0.0, 1.0)
    old["ctrl"] = old.ctrl.str.replace("-noacc", "")
    m = d.merge(old, on=ID, suffixes=("", "_o"))
    same = (m.outcome == m.outcome_o) & np.isclose(m.max_ey, m.max_ey_o) & ((m.lap_time - m.lap_time_o).abs().fillna(0) < 1e-9)
    show("harness: laps identical to the pilot's", f"{int(same.sum())} of {len(m)}")
    e = qual(d)
    mp = pd.read_csv(OUT.parent / "mu_plan/laps.csv")
    h = e[(e.ctrl == "R/s1") & (e.scale == 1) & (e.grid == "protocol")].merge(
        mp[(mp.variant == "fixed0.8") & (mp.ctrl == "R/s1")].rename(columns={"status": "old"}),
        left_on=["track", "a_req", "mu_scale", "start_s"], right_on=KEY)
    show("harness: R/s1 at scale 1, status equal to the earlier fixed-0.8 laps", f"{int((h.status == h.old).sum())} of {len(h)}")

    by = ["ctrl", "scale"]
    show("unsafe laps (of 176), crashes, qualifying (of 144)", pd.concat(
        [d.groupby(by).safe.agg(lambda x: int((~x).sum())).rename("unsafe"), d.groupby(by).crash.sum(),
         e[e.grid == "protocol"].groupby(by).qual.sum()], axis=1))
    show("unsafe laps by mu", d.assign(u=~d.safe).pivot_table(index=by, columns="mu_scale", values="u", aggfunc="sum"))
    u = d[~d.safe]
    show("unsafe laps by policy, track, outcome", u.groupby(by + ["track", "a_lat", "mu_scale", "outcome"]).agg(
        laps=("safe", "size"), max_ey=("max_ey", "max")))
    show("qualifying by requested a_lat", e[e.grid == "protocol"].pivot_table(index=by, columns="a_req", values="qual", aggfunc="sum"))
    show("qualifying at a_lat 8 by mu", e[(e.grid == "protocol") & (e.a_req == 8)].pivot_table(index=by, columns="mu_scale", values="qual", aggfunc="sum"))

    se = d[d.ctrl == "SE"].set_index(KEY)
    rows, bymu, viol = [], [], []
    for s in range(3):
        r = d[d.ctrl == f"R/s{s}"]
        ok = r.pivot_table(index=KEY, columns="scale", values="safe", aggfunc="first").all(axis=1)
        idx = ok[ok].index.intersection(se[se.safe].index)
        ref = se.loc[idx]
        one = r[r.scale == 1].set_index(KEY).loc[idx]
        for k in SCALES:
            x = r[r.scale == k].set_index(KEY).loc[idx]
            g = 100 * (1 - x.lap_time / ref.lap_time)
            a8 = idx.get_level_values("a_lat") == 8
            tl = 0.05 * (ref.n_lim - x.n_lim)
            rows.append(dict(seed=s, scale=k, cells8=int(a8.sum()), gain8_pct=g[a8].mean(), gain4_pct=g[~a8].mean(),
                             vs_k1_pct=100 * (x.lap_time / one.lap_time - 1)[a8].mean(),
                             saved_s=(ref.lap_time - x.lap_time)[a8].mean(), saved_in_capped_corners_s=tl[a8].mean()))
            bymu += [dict(seed=s, scale=k, mu=mu, gain=z.mean()) for mu, z in g[a8].groupby(level="mu_scale")]
    t = pd.DataFrame(rows)
    t["share_of_k1"] = t.gain8_pct / t.seed.map(t[t.scale == 1].set_index("seed").gain8_pct)
    show("paired lap-time gain over S-E [%], cells safe for S-E and that seed at every scale", t)
    show("the a_lat 8 gain by mu [%] (mean over seeds with cells)", pd.DataFrame(bymu).pivot_table(index="scale", columns="mu", values="gain"))

    x8 = d[d.a_lat == 8]  # all a_lat 8 laps, unsafe ones included: a violation matters most there
    for (c, k), g in x8.groupby(by):
        viol.append(dict(ctrl=c, scale=k, lat_share=g.lat_viol.sum() / g.n.sum(), lat_peak_mean=g.lat_peak.mean(), lat_peak_max=g.lat_peak.max(),
                         above_plan=g.above.sum() / g.n.sum(), give_back=g.dvB.sum() / g.gapB.sum(), ares_mean=g.ares.sum() / g.n.sum(),
                         dres_abs=g.dres_abs.sum() / g.n.sum(), rms_dcmd=np.sqrt(g.ddcmd2.sum() / g.n.sum())))
    w = pd.DataFrame(viol)
    show("cap violations, a_lat 8, all laps", w)
    vm = x8.groupby(by + ["mu_scale"])[["lat_viol", "n"]].sum()
    show("lateral violation share by mu", (vm.lat_viol / vm.n).unstack("mu_scale"))

    s0 = w[w.ctrl == "SE"].iloc[0]
    un = d[d.ctrl != "SE"].groupby("scale").safe.agg(lambda x: int((~x).sum()))
    rr = w[w.ctrl != "SE"].groupby("scale")[["lat_share", "lat_peak_mean"]].median()
    dec = pd.DataFrame(dict(unsafe=un, lat_share=rr.lat_share, lat_peak=rr.lat_peak_mean, share_kept=t.groupby("scale").share_of_k1.median()))
    dec["1_safe"] = dec.unsafe <= dec.unsafe[0.0]
    dec["2_cap"] = (dec.lat_share <= s0.lat_share + 0.01) & (dec.lat_peak <= s0.lat_peak_mean + 0.05)
    dec["3_benefit"] = dec.share_kept >= 2 / 3
    dec["acceptable"] = dec["1_safe"] & dec["2_cap"] & dec["3_benefit"]
    show(f"decision (S-E: lateral share {s0.lat_share:.4f}, peak {s0.lat_peak_mean:.4f})", dec)
    (OUT / "accel_scale_report.txt").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
