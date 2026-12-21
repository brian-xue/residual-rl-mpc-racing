"""Recoverability of arm R's failures (analysis only; no controller, reward or training change).

    uv run python results/analysis/recovery/recover.py run       # ~15 min, 8 workers
    uv run python results/analysis/recovery/recover.py report

Question: when a warning first fires before one of R's failures, can ANY controller still save the lap? If even
privileged oracles cannot, the failure is decided before the warning, and no reward or observation change to the
residual can fix it; the fix must come earlier (speed plan, limits).

Failures: every spin / wall / lateral-error lap of R's three selected checkpoints on the 144-lap reporting grid
(Stage 5 re-laps, results/analysis/slip_rl/stage5/laps.csv). Each lap is re-driven by R (deterministic, so it
retraces the Stage 5 lap) up to a switch time, then handed to a takeover controller for the rest of the lap.

Switch times (from the Stage 5 trace of that lap):
  alarm     first control instant in the last 3 s before the failure with |beta| > 0.234 rad or SlipMPC slack
            > 2.2e-6 (the 1 % false-alarm thresholds on hard-condition laps, docs/plant_reward_audit.md 2.3);
            laps without an alarm use failure - 1 s
  alarm-1s  one second earlier
Takeovers (all keep SlipMPC; "residual" = R's channels):
  R         R continues (must reproduce the failure: harness check)
  SE        residual set to zero
  mu_lim    PRIVILEGED: zero residual, SlipMPC slip limits x true mu/mu0
  mu_speed  PRIVILEGED: zero residual, SlipMPC speed reference x sqrt(mu/mu0) (corner speed ~ sqrt(mu))
  mu_both   PRIVILEGED: both
  brake_R   residual (0, -2 m/s^2) for 1 s (R's full braking authority), then R
  brake_max acceleration command -a_max for 1 s (beyond R's authority; the tires limit it), then zero residual
  hold(d,a) constant residual (d, a), d in {-0.2, -0.1, 0, 0.1, 0.2} rad, a in {-2, 0, 2} m/s^2, for 1 s, then R:
            a 15-point search over R's own action range; "recoverable within R's authority" if any of them survives
Outcome: survives the next 5 s / completes the lap (no spin, wall or lateral error).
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

OUT = pathlib.Path(__file__).resolve().parent
D = ROOT / "results_st_pacejka/slip_rl"
LAPS = ROOT / "results/analysis/slip_rl/stage5/laps.csv"
TRACES = D / "stage5/traces"
KEY = ["track", "a_lat", "mu_scale", "start_s"]
FAIL = ("spin", "wall_collision", "lateral_error")
BETA_THR, SLACK_THR, WIN = 0.234, 2.2e-6, 3.0
HOLD = [(d, a) for d in (-0.2, -0.1, 0.0, 0.1, 0.2) for a in (-2.0, 0.0, 2.0)]
TAKEOVERS = ["R", "SE", "mu_lim", "mu_speed", "mu_both", "brake_R", "brake_max"] + [f"hold{d:+.1f},{a:+.0f}" for d, a in HOLD]


def failures():
    laps = pd.read_csv(LAPS)
    f = laps[laps.run.str.startswith("R/") & laps.status.isin(FAIL)].copy()
    rows = []
    for run, g in f.groupby("run"):
        tr = pd.read_csv(TRACES / f"{run.replace('/', '_')}.csv.gz")
        for _, lap in g.iterrows():
            t = tr[(tr[KEY] == lap[KEY].values).all(axis=1)]
            t_end = float(t.t.max())
            w = t[(t.t >= t_end - WIN) & ((t.slip.abs() > BETA_THR) | (t.slack_max > SLACK_THR))]
            t_alarm = float(w.t.min()) if len(w) else t_end - 1.0
            rows.append(dict(run=run, **{k: lap[k] for k in KEY}, status=lap.status, t_end=t_end,
                             t_alarm=t_alarm, alarmed=bool(len(w))))
    return pd.DataFrame(rows)


def policy_for(run):
    from pilot.residual_env import ResidualPolicy
    rd = D / run
    cfg = yaml.safe_load(open(rd / "train_config.yaml"))
    ck = rd / (rd / "protocol_selected.txt").read_text().strip()
    return cfg, ResidualPolicy.from_rc(str(ck), cfg["residual"])


_TRACKS: dict = {}


def _track(cfg, name):
    from pilot.closedloop import Track
    if name not in _TRACKS:
        c = copy.deepcopy(cfg)
        c["track"] = name
        _TRACKS[name] = (c, Track(c))
    return _TRACKS[name]


def drive(job):
    from pilot.closedloop import LapSim, Scenario
    run, track, a_lat, mu, start_s, t_switch, switch_lab, take = job
    cfg0, pol = policy_for(run)
    cfg, tk = _track(cfg0, track)
    res = pol()
    res.reset()
    sim = LapSim(tk, Scenario(a_lat, mu, start_s), cfg["residual"].get("base_K", 0.0), cfg, log=False,
                 residual_logged=True)
    switched, t_sw = False, None
    while not sim.done:
        if not switched and sim.t >= t_switch - 1e-9:
            switched, t_sw = True, sim.t
            if take in ("mu_lim", "mu_both"):
                sim.smpc.set_limit_scale(mu, mu)
            if take in ("mu_speed", "mu_both"):
                sim.smpc.set_speed_scale(math.sqrt(mu))
        sim.plan()
        r = res(sim)  # always called, so R's internal state (previous actions) stays as in its own lap
        if switched and take != "R":
            dt = sim.t - t_sw
            if take in ("SE", "mu_lim", "mu_speed", "mu_both"):
                r = (0.0, 0.0)
            elif take == "brake_R":
                r = (0.0, -2.0) if dt < 1.0 else r
            elif take == "brake_max":
                r = (0.0, -50.0) if dt < 1.0 else (0.0, 0.0)  # clipped to -a_max in LapSim._physics
            elif take.startswith("hold"):
                d, a = (float(x) for x in take[4:].split(","))
                r = (d, a) if dt < 1.0 else r
        sim.apply(*r)
        sim.advance_interval()
    out = dict(run=run, track=track, a_lat=a_lat, mu_scale=mu, start_s=start_s, switch=switch_lab, takeover=take,
               t_switch=t_sw, outcome=sim.outcome, t_end=sim.t, progress_frac=sim.progress / sim.ref.length)
    sim.close()
    return out


def run_all():
    fl = failures()
    fl.to_csv(OUT / "failures.csv", index=False)
    jobs = []
    for _, f in fl.iterrows():
        for lab, ts in (("alarm", f.t_alarm), ("alarm-1s", max(f.t_alarm - 1.0, 0.0))):
            for take in TAKEOVERS:
                if lab == "alarm-1s" and take == "R":
                    continue
                jobs.append((f.run, f.track, float(f.a_lat), float(f.mu_scale), float(f.start_s), float(ts), lab, take))
    print(len(fl), "failure laps,", len(jobs), "runs", flush=True)
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(drive, jobs, chunksize=4))
    pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)


def report():
    fl = pd.read_csv(OUT / "failures.csv")
    r = pd.read_csv(OUT / "runs.csv")
    key = ["run"] + KEY
    r = r.merge(fl[key + ["status", "t_end", "t_alarm"]].rename(columns={"t_end": "t_fail"}), on=key)
    r["survive5"] = (r.outcome == "completed") | (r.t_end >= r.t_switch + 5.0)
    r["completed"] = r.outcome == "completed"
    lines = []
    w = lines.append
    chk = r[r.takeover == "R"]
    w(f"harness check (R continues): {int((chk.outcome == chk.status).sum())}/{len(chk)} reproduce the Stage 5 failure; "
      f"max |t_end - t_fail| = {np.abs(chk.t_end - chk.t_fail).max():.3f} s")
    w(f"failure laps: {len(fl)} ({fl.status.value_counts().to_dict()}); alarm fired in the last 3 s: "
      f"{int(fl.alarmed.sum())}; median lead {np.median(fl.t_end - fl.t_alarm):.2f} s")
    r["group"] = np.where(r.takeover.str.startswith("hold"), "hold (any of 15)", r.takeover)
    agg = r.groupby(["switch", "status", "run", "track", "a_lat", "mu_scale", "start_s", "group"]).agg(
        survive5=("survive5", "any"), completed=("completed", "any")).reset_index()
    order = ["R", "SE", "brake_R", "hold (any of 15)", "brake_max", "mu_lim", "mu_speed", "mu_both"]
    for metric in ("survive5", "completed"):
        tab = agg.pivot_table(index=["switch", "status"], columns="group", values=metric, aggfunc="sum")[order]
        tab["laps"] = agg.groupby(["switch", "status"]).apply(lambda g: g[KEY + ["run"]].drop_duplicates().shape[0])
        w(f"\nlaps saved ({metric}), by switch time and failure type:\n" + tab.to_string())
    within = agg[agg.group.isin(["SE", "brake_R", "hold (any of 15)"])].groupby(["switch", "run"] + KEY).survive5.any()
    anyo = agg[agg.group != "R"].groupby(["switch", "run"] + KEY).survive5.any()
    w("\nsurvive 5 s with ANY takeover within R's authority (SE / brake_R / hold): "
      + within.groupby("switch").agg(["sum", "size"]).to_string().replace("\n", "; "))
    w("survive 5 s with ANY takeover at all (incl. privileged and brake_max): "
      + anyo.groupby("switch").agg(["sum", "size"]).to_string().replace("\n", "; "))
    within_c = agg[agg.group.isin(["SE", "brake_R", "hold (any of 15)"])].groupby(["switch", "run"] + KEY).completed.any()
    anyo_c = agg[agg.group != "R"].groupby(["switch", "run"] + KEY).completed.any()
    w("complete the lap, within R's authority: " + within_c.groupby("switch").agg(["sum", "size"]).to_string().replace("\n", "; "))
    w("complete the lap, any takeover: " + anyo_c.groupby("switch").agg(["sum", "size"]).to_string().replace("\n", "; "))
    # which hold actions save laps
    h = r[r.takeover.str.startswith("hold") & (r.switch == "alarm")]
    w("\nhold actions at the alarm, laps surviving 5 s per action:\n"
      + h.groupby(["takeover", "status"]).survive5.sum().unstack(fill_value=0).to_string())
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    r.to_csv(OUT / "runs_merged.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    a = ap.parse_args()
    {"run": run_all, "report": report}[a.cmd]()
