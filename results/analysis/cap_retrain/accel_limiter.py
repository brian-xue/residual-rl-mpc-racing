"""Acceleration limiters on frozen arm R, and planner variants of S-E (docs/accel_limiter_plan.md; criteria fixed first).

    .venv/bin/python results/analysis/cap_retrain/accel_limiter.py run      # 8 workers, resumable
    .venv/bin/python results/analysis/cap_retrain/accel_limiter.py report
"""

from __future__ import annotations

import copy
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from accel_scale import CAP, CFG, CRASH, D, KEY, OUT, STARTS, _sel, cells, qual
from accel_scale import RAW as SCALE_RAW

from pilot.closedloop import Scenario, Track, run_lap
from pilot.reference import speed_plan
from pilot.residual_env import ResidualPolicy

RAW = OUT / "accel_limiter_raw.csv"
ID = ["ctrl", "mode"] + KEY
LIMITERS, PLANS = ("local", "look", "look8"), ("ax", "v84", "both")
V84 = 8.4
T_REACT = 0.1  # s: |a| = 4 m/s^2 takes 2 MPC steps at da_max = 2 m/s^2 per step


def jobs():
    cs = cells("protocol") + [c for c in cells("heldout") if c[1] == 8.0]
    arms = [(f"R/s{s}", m) for s in range(3) for m in LIMITERS + ("both+steer",)] + [("SE", m) for m in PLANS]
    return [(*a, *c) for a in arms for c in cs]


def envelope(tk, a_lat, mode):
    """Speed envelope of a limiter on the reference grid."""
    if mode == "open":  # harness check: never cuts
        return np.full(tk.ref.n, 1e9)
    if mode == "local":
        return np.sqrt(a_lat / np.maximum(np.abs(tk.ref.kappa), 1e-6))
    # backward pass only: the forward pass is switched off by an unlimited a_acc
    return speed_plan(tk.ref, a_lat, 8.0 if mode == "look8" else 1e3, 1e9, CFG["speed_plan"]["a_dec"], friction_ellipse=True)


class Limited:
    def __init__(self, pol, mode, env=None):
        self.pol, self.mode, self.env = pol, mode, env

    def __call__(self):
        return _LimitedLap(self.pol(), self.mode, self.env)


class _LimitedLap:
    def __init__(self, g, mode, env):
        self.g, self.mode, self.env = g, mode, env
        self.raw = []

    def reset(self):
        self.g.reset()

    def __call__(self, sim):
        d, a = self.g(sim)
        self.raw.append(a)
        if self.mode.endswith("+steer"):
            a = 0.0
        elif a > 0:
            ref, v, Ts = sim.ref, sim.v, sim.Ts
            if self.mode == "local":
                lim = self.env[ref.idx(sim.s)]
            else:
                lim = self.env[ref.idx(sim.s + v * (Ts + np.linspace(0.0, T_REACT, 5)))].min()
            a = min(a, max(0.0, (lim - v) / Ts - sim.a_mpc))
        self.g.prev_a = a
        return d, a


_T: dict = {}


def track(t, plan, a_lat):
    """Track with the plan variant's limits; ax depends on the lateral level in force."""
    lev = min(a_lat, CAP)
    ax = lev if plan in ("ax", "both") else None
    if (t, ax) not in _T:
        cfg = {**copy.deepcopy(CFG), "track": t}
        if ax is not None:
            cfg["speed_plan"].update(a_acc=ax, a_dec=ax)
        _T[t, ax] = cfg, Track(cfg)
    return _T[t, ax]


def drive(job):
    ctrl, mode, t, a, mu, s0 = job
    plan = mode.split("+")[0] if mode.split("+")[0] in PLANS else "base"
    cfg, tk = track(t, plan, a)
    base = track(t, "base", a)[1]
    lap = None
    if ctrl != "SE":
        env = None if mode.endswith("+steer") else envelope(tk, min(a, CAP), mode)
        lap = Limited(ResidualPolicy.from_rc(str(_sel(D / ctrl)), cfg["residual"]), mode, env)()
    sm, tr = run_lap(tk, Scenario(a, mu, s0, V84 if plan in ("v84", "both") else None), 0.0, cfg,
                     residual=None if lap is None else (lambda: lap))
    v, vp, kap = tr.v.to_numpy(), tr.v_plan.to_numpy(), np.abs(tr.kappa.to_numpy())
    lat = v**2 * kap / CAP
    ax = np.gradient(v, cfg["mpc"]["Ts"])
    ar = tr.a_res.to_numpy() if "a_res" in tr else np.zeros(len(tr))
    raw = np.array(lap.raw) if lap is not None else np.zeros(len(tr))
    return {**dict(zip(ID, job)), **{x: sm[x] for x in ("outcome", "lap_time", "off_track_steps", "solver_failures", "max_ey", "fail_s")},
            **{f"T{int(x)}": float(np.sum(base.ref.ds / base.plan(x, None, True))) for x in (4.0, 6.0, 8.0)},
            "n": len(tr), "lat_viol": int((lat > 1.05).sum()), "lat_peak": lat.max(), "over8": int((v > 8.1).sum()), "vmax": v.max(),
            "circle": int((np.hypot(ax, v**2 * kap) > 1.05 * CAP).sum()), "ares": ar.sum(),
            "raw_pos": np.maximum(raw, 0).sum(), "cut": np.maximum(raw - ar, 0).sum(), "n_cut": int((raw - ar > 1e-9).sum())}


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
    o = pd.read_csv(SCALE_RAW)
    o = o[(o.ctrl == "SE") | o.scale.isin([0.0, 1.0])]
    o["mode"] = np.where(o.ctrl == "SE", "base", np.where(o.scale == 1, "k=1", "k=0"))
    d = pd.concat([o[[c for c in o if c in d.columns]], d], ignore_index=True)
    d["grid"] = np.where(d.start_s.isin(STARTS), "heldout", "protocol")
    d["safe"] = (d.outcome == "completed") & (d.off_track_steps == 0) & (d.solver_failures == 0) & (d.max_ey <= 0.5)
    d["crash"] = d.outcome.isin(CRASH)
    return d


def report():
    d, out = load(), []
    f4 = lambda x: f"{x:.4f}"  # noqa: E731

    def show(title, tab):
        out.append(f"## {title}\n{tab if isinstance(tab, str) else tab.to_string(float_format=f4)}\n")

    by = ["ctrl", "mode"]
    a4 = d[(d.ctrl == "SE") & (d.a_lat == 4)].pivot_table(index=KEY, columns="mode", values="lap_time")
    show("harness: 'ax' equals S-E at a_lat 4 (same limits)", f"{int((a4.ax == a4.base).sum())} of {len(a4)}")
    e = qual(d)
    p = e[e.grid == "protocol"]
    show("unsafe (of 176), crashes, qualifying (of 144; and at requested a_lat 8, of 48)", pd.concat(
        [d.groupby(by).safe.agg(lambda x: int((~x).sum())).rename("unsafe"), d.groupby(by).crash.sum(),
         p.groupby(by).qual.sum(), p[p.a_req == 8].groupby(by).qual.sum().rename("qual_a8")], axis=1))
    u = d[~d.safe]
    show("unsafe laps", u.groupby(by + ["track", "a_lat", "mu_scale", "outcome"]).agg(laps=("safe", "size"), max_ey=("max_ey", "max")))
    show("qualifying at a_lat 8 by mu", p[p.a_req == 8].pivot_table(index=by, columns="mu_scale", values="qual", aggfunc="sum"))

    x8 = d[d.a_lat == 8]
    g = x8.groupby(by)
    s = g[["n", "lat_viol", "over8", "circle", "ares", "raw_pos", "cut", "n_cut"]].sum(min_count=1)
    w = pd.DataFrame(dict(lat_share=s.lat_viol / s.n, lat_peak=g.lat_peak.mean(), lat_peak_max=g.lat_peak.max(), over8=s.over8 / s.n,
                          vmax=g.vmax.mean(), circle=s.circle / s.n, ares_mean=s.ares / s.n, cut_steps=s.n_cut / s.n, cut_of_push=s["cut"] / s.raw_pos))
    show("limits, a_lat 8, all laps", w)
    vm = x8.groupby(by + ["mu_scale"])[["lat_viol", "n"]].sum()
    show("lateral violation share by mu", (vm.lat_viol / vm.n).unstack("mu_scale"))

    rows, mus = [], []
    se = d[d.ctrl == "SE"].pivot_table(index=KEY, columns="mode", values="safe", aggfunc="first").all(axis=1)
    for k in range(3):
        r = d[d.ctrl == f"R/s{k}"]
        ok = r.pivot_table(index=KEY, columns="mode", values="safe", aggfunc="first").all(axis=1)
        idx = ok[ok].index.intersection(se[se].index)
        a8 = idx[idx.get_level_values("a_lat") == 8]
        a4i = idx[idx.get_level_values("a_lat") == 4]
        T = {m: x.set_index(KEY).lap_time for m, x in [("SE " + m, x) for m, x in d[d.ctrl == "SE"].groupby("mode")] + list(r.groupby("mode"))}
        for m, x in T.items():
            if m == "SE base":
                continue
            gg = 100 * (1 - x.loc[a8] / T["SE base"].loc[a8])
            rows.append(dict(seed=k, arm=m, cells=len(a8), gain8=gg.mean(), gain4=100 * (1 - x.loc[a4i] / T["SE base"].loc[a4i]).mean(),
                             beats_k1=float((x.loc[a8] < T["k=1"].loc[a8]).mean())))
            mus += [dict(seed=k, arm=m, mu=mu, gain=z.mean()) for mu, z in gg.groupby(level="mu_scale")]
    t = pd.DataFrame(rows)
    t["share_of_k1"] = t.gain8 / t.seed.map(t[t.arm == "k=1"].set_index("seed").gain8)
    show("paired gain over S-E [%], cells safe in every arm of that seed and every S-E variant (beats_k1: share of a_lat 8 cells faster)", t.sort_values(["arm", "seed"]))
    show("a_lat 8 gain by mu [%]", pd.DataFrame(mus).pivot_table(index=["arm", "seed"], columns="mu", values="gain"))

    s0 = w.loc[("SE", "base")]
    uns = d.groupby(by).safe.agg(lambda x: int((~x).sum()))
    t = t.set_index(["arm", "seed"])
    dec = []
    for m in ("k=0", "k=1") + LIMITERS + ("both+steer",):
        z = w.xs(m, level="mode")
        cap_ok = (z.lat_share <= s0.lat_share + 0.01) & (z.lat_peak <= s0.lat_peak + 0.05)
        sh = t.loc[m].share_of_k1
        c = dict(arm=m, unsafe=int(uns.xs(m, level="mode").sum()), lat_share=z.lat_share.median(), lat_peak=z.lat_peak.median(),
                 cap_ok_seeds=int(cap_ok.sum()), share_s0=sh[0], share_s2=sh[2], gain_s1=t.loc[m, 1].gain8)
        c["1_safe"] = c["unsafe"] <= 0
        c["2_cap"] = c["lat_share"] <= s0.lat_share + 0.01 and c["lat_peak"] <= s0.lat_peak + 0.05
        c["3_benefit"] = (sh[0] + sh[2]) / 2 >= 2 / 3
        c["acceptable"] = c["1_safe"] and c["2_cap"] and c["3_benefit"]
        dec.append(c)
    show(f"decision, arm R (S-E: share {s0.lat_share:.4f}, peak {s0.lat_peak:.4f})", pd.DataFrame(dec).set_index("arm"))
    dec = []
    for m in PLANS:
        z = w.loc[("SE", m)]
        c = dict(plan=m, unsafe=int(uns[("SE", m)]), lat_share=z.lat_share, lat_peak=z.lat_peak,
                 gain_vs_s0=t.loc[("SE " + m, 0)].gain8, s0=t.loc[("k=1", 0)].gain8, gain_vs_s2=t.loc[("SE " + m, 2)].gain8, s2=t.loc[("k=1", 2)].gain8)
        c["1_safe"] = c["unsafe"] <= int(uns[("SE", "base")])
        c["2_cap"] = c["lat_share"] <= s0.lat_share + 0.01 and c["lat_peak"] <= s0.lat_peak + 0.05
        c["reproduces"] = c["1_safe"] and c["2_cap"] and c["gain_vs_s0"] >= c["s0"] and c["gain_vs_s2"] >= c["s2"]
        dec.append(c)
    show("decision, planner variants (paired gains on the cells of each seed)", pd.DataFrame(dec).set_index("plan"))
    (OUT / "accel_limiter_report.txt").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
