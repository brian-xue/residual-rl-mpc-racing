"""How accurate must a friction estimate be for the capped speed plan? (analysis only; nothing under pilot/ changes)

    uv run python results/analysis/mu_error/mu_error.py check    # online plan switching: Rust = Python loop, constant = static plan
    uv run python results/analysis/mu_error/mu_error.py run      # resumable
    uv run python results/analysis/mu_error/mu_error.py report

Arm R (3 checkpoints, unchanged) drives the plan built at a_lat_eff = min(8, c * m_hat * mu0 g), where m_hat is an INJECTED
estimate of m = mu/mu0, updated every control step (50 ms). No estimator is run. Cells are new: starts 50/150/250/350 m
(never used before), 4 tracks, m in {0.6, 0.65, 0.7, 0.8, 0.9, 1.0}, a_lat 8 (the level where the cap matters); all 4 starts at m <= 0.7,
2 at m >= 0.8 (no R crash there in mu_plan): 216 laps each, 144 of them at m <= 0.7.

Conditions:
  base, fixed c           no estimate (fixed c = cap c at m 0.6)
  true c                  m_hat = m
  shrink k                m_hat = 0.8 + k (m - 0.8): an uncertain estimator falls back to the average training mu
  noise s,tau             m_hat = m + AR(1) error, std s, correlation time tau [s]
  late_low T              m_hat = 0.6 for the first T s, then m
  late_high T             m_hat = 1.0 for the first T s, then m
  probe R2                estimator with that R^2 on mu ~ U(0.6, 1) (sd 0.115): shrink k = R2 plus error of sd
                          0.115 sqrt(R2 (1 - R2)), tau 5 s; starts at 0.6 and only updates (1 s time constant) while
                          |v r| > 4 m/s^2, as the Stage 0 probe is only good there. R2 0.83 = probe trained on several tracks,
                          0.5 = trained on Austin only. Idealised: the real probe's errors need not look like this.
  suffix @c               the cap level c, if not 0.8 (a safety margin)

FIXED BEFORE THE RUN. A condition "beats the fixed plan" if, against fixed 0.8 on the same 216 laps, it has at most 1 more
crash AND is at least 1 % faster on average at m >= 0.7 (laps safe under both).
"""

from __future__ import annotations

import argparse
import copy
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/analysis/mu_plan"))
from mu_plan import G0, _setup  # noqa: E402
from pilot.closedloop import LapSim, Scenario, qualifies  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
RAW = OUT / "laps_raw.csv"
A, TS, SD_MU = 8.0, 0.05, 0.115
TRACKS = ("Austin", "Catalunya", "Silverstone", "Spielberg")
MUS, STARTS, CTRLS = (0.6, 0.65, 0.7, 0.8, 0.9, 1.0), (50.0, 150.0, 250.0, 350.0), ("R/s0", "R/s1", "R/s2")
KEY = ["cond", "ctrl", "track", "mu", "start_s"]
CONDS = (["base", "fixed 0.8", "fixed 0.9", "true", "true @0.7", "true @0.9"]
         + [f"shrink {k}" for k in (0.75, 0.5, 0.25, 0.0)]
         + [f"noise {s},{tau}" for s in (0.05, 0.1, 0.15) for tau in (0.5, 5.0)]
         + ["late_low 5", "late_low 15", "late_high 2", "late_high 5", "late_high 15"]
         + ["probe 0.83", "probe 0.5", "shrink 0.5 @0.7", "noise 0.1,5.0 @0.7", "probe 0.5 @0.7"]
         + ["probe 0.83 @0.7", "probe 0.83 @0.75"])  # added AFTER seeing the results of the others: exploratory


class Estimate:
    def __init__(self, cond, m, seed):
        body, _, c = cond.partition(" @")
        self.c = float(c) if c else 0.8
        self.kind, _, arg = body.partition(" ")
        self.arg = [float(x) for x in arg.split(",")] if arg else []
        self.m, self.rng, self.e, self.hat = m, np.random.default_rng(seed), None, None
        self.varying = self.kind in ("noise", "late_low", "late_high", "probe")

    def _err(self, sd, tau):
        rho, z = math.exp(-TS / tau), self.rng.standard_normal()
        self.e = z if self.e is None else rho * self.e + math.sqrt(1 - rho**2) * z
        return sd * self.e

    def a_eff(self, t, excited):
        k, a, m = self.kind, self.arg, self.m
        if k == "base":
            self.hat = np.nan
            return A
        if k == "fixed":
            self.hat = 0.6
            return min(A, a[0] * 0.6 * G0)
        if k == "true":
            h = m
        elif k == "shrink":
            h = 0.8 + a[0] * (m - 0.8)
        elif k == "noise":
            h = m + self._err(*a)
        elif k in ("late_low", "late_high"):
            h = m if t >= a[0] - 1e-9 else (0.6 if k == "late_low" else 1.0)
        elif k == "probe":
            meas = 0.8 + a[0] * (m - 0.8) + self._err(SD_MU * math.sqrt(a[0] * (1 - a[0])), 5.0)
            h = 0.6 if self.hat is None else self.hat
            if excited:
                h += (1 - math.exp(-TS / 1.0)) * (meas - h)
        self.hat = float(np.clip(h, 0.4, 1.1))
        x = min(A, self.c * self.hat * G0)
        return max(3.0, math.floor(x / 0.05 + 1e-9) * 0.05) if k in ("noise", "probe") else x  # 0.05 grid: plans are cached


def set_plan(sim, a_eff):
    """Swap the speed plan of a running lap: the same lookups LapSim.__init__ builds."""
    ref, sp = sim.ref, sim.cfg["speed_plan"]
    key = ("mu_error", round(a_eff, 6))
    cache = sim.track.__dict__.setdefault("_mu_error_plans", {})
    if key not in cache:
        v = sim.track.plan(a_eff, None, sp.get("friction_ellipse", False))
        a = v * np.gradient(v, ref.ds)
        cache[key] = np.r_[v, v[0]], np.r_[a, a[0]]
    v_ext, a_ext = cache[key]
    s_ext, L = sim._plan_s, ref.length
    sim.vplan_at = lambda s: np.interp(np.mod(s, L), s_ext, v_ext)
    sim.aplan_at = lambda s: np.interp(np.mod(s, L), s_ext, a_ext)


def drive(job, kernel=None):
    cond, ctrl, track, m, s0 = job
    cfg, pol, tk = _setup(ctrl, track)
    if kernel:
        cfg = {**cfg, "kernel": kernel}
    seed = [TRACKS.index(track), int(round(m * 100)), int(s0)]  # the same error sequence for every condition and policy
    est = Estimate(cond, m, seed)
    a = est.a_eff(0.0, False)
    sim = LapSim(tk, Scenario(a, m, s0), cfg["residual"].get("base_K", 0.0), cfg, log=False, residual_logged=True)
    res = pol()
    res.reset()
    err, exc, first, amin, amax = [], 0, True, a, a
    while not sim.done:
        excited = abs(sim.v * sim.st[5]) > 4.0
        exc += excited
        if est.varying:
            if not first:
                a = est.a_eff(sim.t, excited)
            set_plan(sim, a)
            sim.vp = float(sim.vplan_at(sim.s))  # the Rust loop looks this up in the plan it was built with
            amin, amax = min(amin, a), max(amax, a)
        first = False
        err.append(est.hat - m)
        sim.plan()
        sim.apply(*res(sim))
        sim.advance_interval()
    sim.close()
    sm = sim.summary()
    T0 = float(np.sum(tk.ref.ds / tk.plan(A, None, cfg["speed_plan"].get("friction_ellipse", False))))
    sm["lap_time_ratio"] = sm["lap_time"] / T0 if sm["lap_time"] else None
    status = qualifies(sm, cfg["qualifying"])[1]
    return {**dict(zip(KEY, job)), "status": status, "ratio": sm["lap_time_ratio"], "lap_time": sm["lap_time"],
            "max_ey": sm["max_ey"], "fail_s": sm["fail_s"], "t_end": sim.t, "excited": exc / max(len(err), 1),
            "err_mean": float(np.mean(err)), "err_rms": float(np.sqrt(np.mean(np.square(err)))), "a_min": amin, "a_max": amax}


def jobs():
    return [(c, r, t, m, s) for c in CONDS for t in TRACKS for r in CTRLS for m in MUS for s in STARTS
            if m < 0.8 or s in (50.0, 250.0)]  # R never crashed at m >= 0.8 in the mu_plan grid: two starts suffice there


def check():
    same = []
    for cond in ("noise 0.1,0.5", "probe 0.5", "late_high 5"):
        for t in ("Austin", "Spielberg"):
            for m in (0.6, 0.9):
                a, b = (drive((cond, "R/s2", t, m, 50.0), k) for k in ("rust", "python"))
                same.append(a["status"] == b["status"] and a["t_end"] == b["t_end"] and a["max_ey"] == b["max_ey"])
    print("Rust = Python with online plan switching:", sum(same), "of", len(same))
    same = []
    for t in TRACKS:
        for m in (0.6, 1.0):
            a, b = drive(("late_low 0", "R/s2", t, m, 50.0)), drive(("true", "R/s2", t, m, 50.0))
            same.append(a["status"] == b["status"] and a["t_end"] == b["t_end"] and a["max_ey"] == b["max_ey"])
    print("switching to the same plan every step = static plan:", sum(same), "of", len(same))


def run():
    todo = jobs()
    if RAW.exists():
        done = set(map(tuple, pd.read_csv(RAW)[KEY].to_numpy().tolist()))
        todo = [j for j in todo if j not in done]
    print(len(todo), "laps to run", flush=True)
    todo.sort(key=lambda j: (j[2], j[1]))
    with ProcessPoolExecutor(8) as ex:
        for i in range(0, len(todo), 320):
            pd.DataFrame(ex.map(drive, todo[i:i + 320], chunksize=4)).to_csv(RAW, mode="a", header=not RAW.exists(), index=False)
            print(min(i + 320, len(todo)), flush=True)


def report():
    d = pd.read_csv(RAW)
    assert len(d) == len(jobs()) and not d.duplicated(KEY).any(), len(d)
    text = analyse(d, "summary_all_cells.csv", "ALL CELLS, as fixed before the run")
    # Found after the run: Austin 150 m is not a usable start. The car is put next to a wall, mid-corner, with zero yaw rate and
    # steering, and hits it within 0.3 s in nearly every condition, usually also at full grip (5 of 6 checks). Those 9 laps per condition say nothing about mu.
    bad = (d.track == "Austin") & (d.start_s == 150.0)
    text += "\n\n\n" + analyse(d[~bad], "summary.csv", "WITHOUT the Austin 150 m start (main table; exclusion decided after the run)")
    (OUT / "report.txt").write_text(text + "\n")
    print(text)


def analyse(d, fname, title):
    d = d.copy()
    d["crash"] = d.status.isin(["spin", "wall_collision"])
    d["safe"] = d.status.isin(["qualifying", "speed_tolerance"])
    d["qual"] = d.status == "qualifying"
    cell = KEY[1:]
    fx = d[d.cond == "fixed 0.8"].set_index(cell)
    rows = []
    for c in CONDS:
        g = d[d.cond == c].set_index(cell).reindex(fx.index)
        both = g.safe & fx.safe & (g.index.get_level_values("mu") >= 0.7)
        rel = (g.ratio / fx.ratio)[both]
        gain = 100 * (1 - rel.mean())
        bs = [100 * (1 - rel[rel.index.get_level_values("track") != t].mean()) for t in TRACKS]
        rows.append(dict(cond=c, crash=int(g.crash.sum()), **{f"cr_{m}": int(g.crash[g.index.get_level_values("mu") == m].sum()) for m in MUS},
                         **{f"cr_{r[2:]}": int(g.crash[g.index.get_level_values("ctrl") == r].sum()) for r in CTRLS},
                         safe=int(g.safe.sum()), qual=int(g.qual.sum()), gain_pct=gain, gain_min_drop_track=min(bs),
                         err_rms=g.err_rms.mean(), beats=bool(g.crash.sum() <= fx.crash.sum() + 1 and gain >= 1.0)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / fname, index=False, float_format="%.4g")
    f = lambda x: f"{x:.3f}"  # noqa: E731
    out = [f"# {title}\n\n## {len(fx)} laps per condition; gain = % faster than fixed 0.8 at m >= 0.7\n" + t.to_string(index=False, float_format=f)]
    s = d[d.safe & (d.cond != "base")]
    out.append("## lap time / original a_lat 8 plan, safe laps\n" + s.pivot_table(index="cond", columns="mu", values="ratio").reindex(CONDS[1:]).to_string(float_format=f))
    out.append("## fraction of steps with |v r| > 4\n" + d[d.cond.isin(["base", "true", "true @0.7", "fixed 0.8", "probe 0.5"])].pivot_table(index="cond", columns="mu", values="excited").to_string(float_format=f))
    out.append("## mean estimate error by mu\n" + d[d.cond.str.startswith(("probe", "shrink", "late"))].pivot_table(index="cond", columns="mu", values="err_mean").to_string(float_format=f))
    x = d[d.crash & (d.cond != "base")]
    out.append("## crashes by condition, type\n" + x.groupby(["cond", "status"]).size().unstack(fill_value=0).to_string())
    out.append("## crashes by policy and track (all conditions but base)\n" + x.groupby(["ctrl", "track"]).size().unstack(fill_value=0).to_string())
    c = x.assign(place=x.fail_s.round(-1)).groupby(["ctrl", "track", "place"]).size().sort_values(ascending=False).head(8)
    out.append("## where they crash (10 m bins, all conditions but base)\n" + c.to_string())
    return "\n\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "report"])
    {"check": check, "run": run, "report": report}[ap.parse_args().cmd]()
