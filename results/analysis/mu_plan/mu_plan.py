"""Whole-lap friction-dependent speed plan with the TRUE mu (analysis only; nothing under pilot/ or configs/ changes).

    uv run python results/analysis/mu_plan/mu_plan.py run      # resumable: finished laps are kept in laps_raw.csv
    uv run python results/analysis/mu_plan/mu_plan.py report

Question: is a mu-dependent speed plan worth building an estimator for? Upper bound = privileged mu, from the start line.
Controllers: S-E and arm R's three selected checkpoints, unchanged. Grid: the 144-lap reporting grid.
Only the a_lat the speed plan is built with changes (R's training range is a_lat 3-9, so reduced plans are in range):

  base       a_lat                                 (must reproduce the Stage 5 outcomes: harness check)
  scale      a_lat x mu/mu0                        PRIVILEGED; the rule named in docs/plant_reward_audit.md
  cap c      min(a_lat, c x mu g)                  PRIVILEGED; slows only plans asking for more than c of the grip
  fixed c    min(a_lat, c x 0.6 mu0 g)             NOT privileged: one cautious plan for the worst grip, any mu
  sqrt       speed reference x sqrt(mu/mu0)        PRIVILEGED; the takeover lever of the recoverability test (straights too)

Fixed before the run: PRIMARY rules are `scale` and `cap 0.8`; the comparator is `fixed 0.8`, which drives the same plan as
`cap 0.8` at mu/mu0 0.6 and needs no mu. Other c values are sensitivity (a relative error e in the mu estimate is the same as
c -> c (1 + e)). An estimate of mu is only worth having if `cap` is as safe as `fixed` and clearly faster at higher mu.
Metrics: crashes (spin / wall); safe laps (completed, on track, |e_y| <= 0.5 m, no solver failure; lap-time rule ignored);
qualifying laps, with the 5 % lap-time rule against the ORIGINAL a_lat plan; lap time in seconds.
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
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pilot.closedloop import LapSim, Scenario, Track, qualifies  # noqa: E402
from pilot.protocol import report_cells  # noqa: E402
from pilot.residual_env import ResidualPolicy  # noqa: E402
from pilot.sim import NOMINAL_PARAMS  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
RAW = OUT / "laps_raw.csv"
D = ROOT / "results_st_pacejka/slip_rl"
STAGE5 = ROOT / "results/analysis/slip_rl/stage5/laps.csv"
KEY = ["track", "a_lat", "mu_scale", "start_s"]
SIM = ["ctrl", "track", "a_eff", "vscale", "mu_scale", "start_s"]
G0 = NOMINAL_PARAMS["mu"] * 9.81
CTRLS = ("SE", "R/s0", "R/s1", "R/s2")
CRASH = ("spin", "wall_collision")
VARIANTS = ["base", "scale", "sqrt"] + [f"cap{c}" for c in (0.6, 0.7, 0.8, 0.9, 1.0)] + [f"fixed{c}" for c in (0.7, 0.8, 0.9)]


def plan_level(variant, a, mu):
    if variant == "scale":
        return a * mu, 1.0
    if variant == "sqrt":
        return a, math.sqrt(mu)
    if variant.startswith("cap"):
        return min(a, float(variant[3:]) * mu * G0), 1.0
    if variant.startswith("fixed"):
        return min(a, float(variant[5:]) * 0.6 * G0), 1.0
    return a, 1.0


def table():
    rows = []
    for ctrl in CTRLS:
        for v in VARIANTS:
            for t, a, mu, s0, _ in report_cells():
                ae, vs = plan_level(v, a, mu)
                rows.append(dict(ctrl=ctrl, variant=v, track=t, a_lat=float(a), mu_scale=float(mu), start_s=float(s0),
                                 a_eff=round(ae, 6), vscale=round(vs, 6)))
    return pd.DataFrame(rows)


_C: dict = {}


def _setup(ctrl, track):
    if (ctrl, track) not in _C:
        if ctrl == "SE":
            cfg, pol = yaml.safe_load(open(ROOT / "configs/pilot_st_pacejka_slip_res.yaml")), None
        else:
            rd = D / ctrl
            cfg = yaml.safe_load(open(rd / "train_config.yaml"))
            pol = ResidualPolicy.from_rc(str(rd / (rd / "protocol_selected.txt").read_text().strip()), cfg["residual"])
        cfg = copy.deepcopy(cfg)
        cfg["track"] = track
        if ("track", track) not in _C:
            _C["track", track] = Track(cfg)
        _C[ctrl, track] = cfg, pol, _C["track", track]
    return _C[ctrl, track]


def drive(job):
    ctrl, track, a_eff, vscale, mu, s0 = job
    cfg, pol, tk = _setup(ctrl, track)
    res = pol() if pol else None
    if res:
        res.reset()
    sim = LapSim(tk, Scenario(a_eff, mu, s0), cfg["residual"].get("base_K", 0.0), cfg, log=False, residual_logged=bool(pol))
    if vscale != 1.0:
        sim.smpc.set_speed_scale(vscale)
    while not sim.done:
        sim.plan()
        sim.apply(*(res(sim) if res else (0.0, 0.0)))
        sim.advance_interval()
    sim.close()
    sm = sim.summary()
    return {**dict(zip(SIM, job)), **{k: sm[k] for k in ("outcome", "lap_time", "plan_lap_time", "off_track_steps",
                                                        "solver_failures", "max_ey", "fail_s")}}


def run():
    todo = table()[SIM].drop_duplicates()
    if RAW.exists():
        done = set(map(tuple, pd.read_csv(RAW)[SIM].to_numpy().tolist()))
        todo = todo[[tuple(x) not in done for x in todo.to_numpy().tolist()]]
    jobs = sorted(map(tuple, todo.to_numpy().tolist()), key=lambda j: (j[1], j[0]))
    print(len(jobs), "laps to run", flush=True)
    with ProcessPoolExecutor(8) as ex:
        for i in range(0, len(jobs), 160):
            new = pd.DataFrame(ex.map(drive, jobs[i:i + 160], chunksize=4))
            new.to_csv(RAW, mode="a", header=not RAW.exists(), index=False)
            print(min(i + 160, len(jobs)), flush=True)


def judged():
    d = table().merge(pd.read_csv(RAW), on=SIM, how="left", validate="many_to_one")
    assert d.outcome.notna().all(), "laps missing: run first"
    cfg = yaml.safe_load(open(ROOT / "configs/pilot_st_pacejka_slip_res.yaml"))
    q = cfg["qualifying"]
    base = d[(d.variant == "base") & (d.ctrl == "SE")][KEY + ["plan_lap_time"]].rename(columns={"plan_lap_time": "T0"})
    d = d.merge(base, on=KEY)
    d["ratio"] = d.lap_time / d["T0"]
    st = [qualifies(dict(outcome=r.outcome, off_track_steps=r.off_track_steps, solver_failures=r.solver_failures,
                         max_ey=r.max_ey, lap_time_ratio=r.ratio), q)[1] for r in d.itertuples()]
    d["status"] = st
    d["crash"] = d.status.isin(CRASH)
    d["safe"] = d.status.isin(["qualifying", "speed_tolerance"])
    d["qual"] = d.status == "qualifying"
    return d


def report():
    d = judged()
    d.to_csv(OUT / "laps.csv", index=False, float_format="%.5g")
    s5 = pd.read_csv(STAGE5).rename(columns={"run": "ctrl", "status": "s5"})
    out = []

    def show(title, tab):
        out.append(f"## {title}\n{tab.to_string(float_format=lambda x: f'{x:.3f}') if hasattr(tab, 'to_string') else tab}\n")

    b = d[d.variant == "base"].merge(s5[["ctrl"] + KEY + ["s5"]], on=["ctrl"] + KEY)
    show("harness check: base laps with the Stage 5 status", f"{int((b.status == b.s5).sum())} of {len(b)}")
    order = VARIANTS
    fail = s5[s5.ctrl.str.startswith("R/") & s5.s5.isin(CRASH + ("lateral_error",))][KEY].drop_duplicates()
    hard = d.merge(fail.astype({k: float for k in KEY[1:]}), on=KEY)

    def tab(x, col):
        return x.pivot_table(index="variant", columns="ctrl", values=col, aggfunc="sum").loc[order].astype(int)
    for name, x in ((f"all {len(d) // len(CTRLS) // len(order)} cells", d), (f"the {len(fail)} cells where an R seed fails", hard)):
        for col in ("crash", "safe", "qual"):
            show(f"{col}, {name}", tab(x, col))
    for ctrl, x in (("SE", d[d.ctrl == "SE"]), ("R (3 seeds)", d[d.ctrl != "SE"])):
        for col in ("crash", "safe", "qual"):
            show(f"{col} by mu, {ctrl}", x.pivot_table(index="variant", columns="mu_scale", values=col, aggfunc="sum").loc[order].astype(int))
    # speed: lap time relative to the original plan, on cells safe for cap0.8, fixed0.8 AND scale (same controller)
    p = d.pivot_table(index=["ctrl"] + KEY, columns="variant", values="safe", aggfunc="first")
    ok = p[["cap0.8", "fixed0.8", "scale"]].all(axis=1)
    x = d.set_index(["ctrl"] + KEY).loc[ok[ok].index].reset_index()
    x = x[x.variant.isin(["cap0.8", "fixed0.8", "scale"])]
    x["cls"] = np.where(x.ctrl == "SE", "SE", "R")
    show("mean lap time / original plan lap time, laps safe under all three rules, a_lat 6 and 8",
         x[x.a_lat >= 6].pivot_table(index=["cls", "variant"], columns="mu_scale", values="ratio"))
    # fastest safe lap each rule offers per track x mu x start over the three speed levels (inf = none)
    g = d[d.safe].groupby(["ctrl", "variant", "track", "mu_scale", "start_s"]).lap_time.min().unstack("variant")
    full = pd.MultiIndex.from_frame(d[["ctrl", "track", "mu_scale", "start_s"]].drop_duplicates())
    g = g.reindex(full)
    g["cls"] = np.where(g.index.get_level_values("ctrl") == "SE", "SE", "R")
    r = g[order].div(g["base"], axis=0)
    r["cls"] = g.cls
    show("fastest safe lap over a_lat {4, 6, 8} / the same for base (mean; <1 is faster)",
         r.groupby(["cls", r.index.get_level_values("mu_scale")])[order].mean())
    # single dial: always drive the a_lat 8 entry, let the rule choose the speed
    x = d[d.a_lat == 8].assign(cls=lambda z: np.where(z.ctrl == "SE", "SE", "R"))
    show("a_lat 8 only: safe laps", x.pivot_table(index=["cls", "variant"], columns="mu_scale", values="safe", aggfunc="sum").astype(int))
    show("a_lat 8 only: mean lap time of safe laps [s]", x[x.safe].pivot_table(index=["cls", "variant"], columns="mu_scale", values="lap_time"))
    show("remaining crashes under cap0.8", d[(d.variant == "cap0.8") & d.crash][["ctrl"] + KEY + ["a_eff", "status", "fail_s"]])
    (OUT / "report.txt").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    {"run": run, "report": report}[ap.parse_args().cmd]()
