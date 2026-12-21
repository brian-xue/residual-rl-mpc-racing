"""Reward audit (analysis only: no reward, controller or training change; nothing under pilot/ or configs/ is written).

    uv run python results/analysis/reward_audit/audit.py

Data: the Stage 5 re-laps of the 144-lap reporting grid (results_st_pacejka/slip_rl/stage5/traces, 20 Hz, all
outcomes checked against the protocol reports): arm R's three selected checkpoints, S-E and S-E at 0.97 x speed.
These are EVALUATION laps (deterministic policy, full laps from fixed starts), not training episodes.

1. Reward decomposition: arm R's training reward (pilot.residual_env, configs/pilot_st_pacejka_slip_res.yaml)
   re-evaluated per control step, per term, by mu. S-E / S-E 0.97 get the same reward with zero residual.
   off_track is not in the traces and is set to 0 (Stage 5: R has 2 off-track laps of 432).
2. Progress normalisation: discounted 600-step returns (gamma 0.99, crash -50 and termination, as in training)
   for R against S-E 0.97 on the same cells: does the reward prefer the slower controller where it is safer?
3. Early warning: for each candidate signal, AUC for "fails within the next H s" (H = 0.25 ... 2 s), and the
   lead time at a 1 % false-alarm threshold (99th percentile of the signal on qualifying laps), spins and walls apart.
   Signals: rear / front slip angle over the Pacejka peak slip angle and force utilisation (PRIVILEGED: true mu),
   |beta| (the current reward hinge), SlipMPC slack (non-privileged), |e_y|, wall gap, steering rate, v / v_plan.
4. Total steering smoothness: RMS steering rate of the realised steering angle, R vs S-E, and the residual's share.
Writes CSV tables and report.txt next to this script.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pilot.closedloop import Track  # noqa: E402
from pilot.sim import NOMINAL_PARAMS, set_plant, vehicle_params  # noqa: E402
from pilot.tires import axle_forces  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
TR = ROOT / "results_st_pacejka/slip_rl/stage5/traces"
LAPS = ROOT / "results/analysis/slip_rl/stage5/laps.csv"
CFG = yaml.safe_load(open(ROOT / "configs/pilot_st_pacejka_slip_res.yaml"))
W = CFG["residual"]["reward"]
TS, GAMMA, EP = 0.05, CFG["residual"]["ppo"]["gamma"], CFG["residual"]["episode_steps"]
RUNS = {"R_s0": "R/s0", "R_s1": "R/s1", "R_s2": "R/s2", "SE": "SE", "SE097": "SE097"}
KEY = ["track", "a_lat", "mu_scale", "start_s"]
FAIL = ("spin", "wall_collision", "lateral_error")


def load():
    laps = pd.read_csv(LAPS)
    out = []
    for f, run in RUNS.items():
        t = pd.read_csv(TR / f"{f}.csv.gz")
        t["run"] = run
        out.append(t)
    t = pd.concat(out, ignore_index=True)
    t = t.merge(laps[["run"] + KEY + ["status", "grid"]], on=["run"] + KEY, how="left")
    t["lap"] = t.groupby(["run"] + KEY, sort=False).ngroup()
    return t, laps


def posthoc(t):
    """Wall gap, slip angles vs Pacejka peak slip, force utilisation (true mu: privileged)."""
    tracks = {}
    for name in t.track.unique():
        c = dict(CFG)
        c["track"] = name
        tracks[name] = Track(c)
    t["ds"] = 0.0
    t["gap_min"] = np.nan
    half_w = NOMINAL_PARAMS["width"] / 2
    for name, tk in tracks.items():
        m = t.track == name
        Lr = tk.ref.length
        s_ext, left, right = tk.wall_side_clearance(1.5)
        s = np.mod(t.loc[m, "s"].to_numpy(), Lr)
        ey = t.loc[m, "e_y"].to_numpy()
        t.loc[m, "gap_min"] = np.minimum(np.interp(s, s_ext, left) - ey - half_w, np.interp(s, s_ext, right) + ey - half_w)
        t.loc[m, "L_track"] = Lr
    set_plant("st", {"model": "pacejka"})
    C = 1.3
    cols = {k: np.full(len(t), np.nan) for k in ("ar_rel", "af_rel", "util_r", "util_f")}
    for mu, g in t.groupby("mu_scale"):
        p = vehicle_params(mu)
        idx = g.index.to_numpy()
        a_cmd = (g.a_mpc.fillna(0) + g.a_res.fillna(0)).clip(-p["a_max"], p["a_max"]).to_numpy()
        X = g[["delta", "v", "yaw_rate", "slip"]].to_numpy()
        for j, ((dl, v, r, b), a) in enumerate(zip(X, a_cmd)):
            if v < 0.5:
                continue
            f = axle_forces(np.array([0, 0, dl, v, 0, r, b]), float(a), p, "pacejka")
            for ax, al, fy, fz, xi, cs in (("f", f["af"], f["fyf"], f["fzf"], f["xif"], p["C_Sf"]),
                                           ("r", f["ar"], f["fyr"], f["fzr"], f["xir"], p["C_Sr"])):
                D = xi * p["mu"] * fz
                if D <= 1e-9:
                    continue
                B = p["mu0"] * cs * fz / (C * D)
                a_pk = math.tan(math.pi / (2 * C)) / B
                cols[f"a{ax}_rel"][idx[j]] = abs(al) / a_pk
                cols[f"util_{ax}"][idx[j]] = abs(fy) / D
    for k, v in cols.items():
        t[k] = v
    return t


def per_step(t):
    t = t.sort_values(["lap", "t"]).copy()
    g = t.groupby("lap")
    t["ds"] = (g.s.diff().shift(-1) + t.L_track / 2) % t.L_track - t.L_track / 2
    vp_next = g.v_plan.shift(-1).fillna(t.v_plan)
    t["ratio"] = t.ds / np.maximum(vp_next * TS, 1e-3)
    res = t.delta_res.fillna(0.0)
    ares = t.a_res.fillna(0.0)
    t["r_progress"] = W["progress"] * t.ratio
    t["r_ey"] = -W["e_y"] * t.e_y**2
    t["r_res"] = -W["res"] * res**2
    t["r_dres"] = -W["dres"] * (res - res.groupby(t.lap).shift(1).fillna(0.0)) ** 2
    t["r_ares"] = -W.get("ares", 0) * ares**2 - W.get("dares", 0) * (ares - ares.groupby(t.lap).shift(1).fillna(0.0)) ** 2
    t["r_beta"] = -W.get("beta", 0) * np.maximum(t.slip.abs() - W.get("beta_soft_rad", 0), 0) ** 2
    last = g.t.transform("max") == t.t
    t["r_crash"] = np.where(last & t.status.isin(FAIL), -W["crash"], 0.0)
    t.loc[last, "r_progress"] = t.loc[last, "r_progress"].fillna(0.0)
    t["r_progress"] = t.r_progress.fillna(0.0)
    t["reward"] = t[["r_progress", "r_ey", "r_res", "r_dres", "r_ares", "r_beta", "r_crash"]].sum(axis=1)
    t["ddelta"] = g.delta.diff().abs() / TS
    t["ddelta_res"] = res.groupby(t.lap).diff().abs() / TS
    t["v_over_plan"] = t.v / t.v_plan.clip(lower=0.5)
    t["abs_beta"], t["abs_ey"] = t.slip.abs(), t.e_y.abs()
    t["neg_gap"] = -t.gap_min
    t["t_end"] = g.t.transform("max")
    t["t_to_end"] = t.t_end - t.t
    return t


def decomposition(t):
    terms = ["r_progress", "r_ey", "r_res", "r_dres", "r_ares", "r_beta", "r_crash"]
    d = t.assign(cls=np.where(t.run.str.startswith("R/"), "R", t.run))
    per = d.groupby(["cls", "mu_scale"])[terms + ["reward"]].mean()
    share = d.groupby("cls")[terms].apply(lambda x: x.abs().sum() / x.abs().sum().sum())
    return per, share


def returns(t):
    """Discounted 600-step returns from every 20th step, as training episodes would see them."""
    rows = []
    disc = GAMMA ** np.arange(EP)
    for lap, g in t.groupby("lap"):
        r = g.reward.to_numpy()
        n = len(r)
        failed = g.status.iloc[0] in FAIL
        for i in range(0, n, 20):
            if i + EP > n and not failed:
                break
            seg = r[i:i + EP]
            rows.append(dict(lap=lap, run=g.run.iloc[0], **{k: g[k].iloc[0] for k in KEY}, status=g.status.iloc[0],
                             ret=float(seg @ disc[:len(seg)]), crashed=bool(failed and i + EP >= n), length=len(seg)))
    return pd.DataFrame(rows)


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.r_[pos, neg]
    rk = pd.Series(allv).rank().to_numpy()
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


SIGNALS = {  # name: (column, privileged?)
    "rear slip / peak": ("ar_rel", True), "front slip / peak": ("af_rel", True),
    "rear force util": ("util_r", True), "front force util": ("util_f", True),
    "|beta| (reward hinge)": ("abs_beta", False), "MPC slack (max)": ("slack_max", False),
    "MPC slack (stage 0)": ("slack0", False), "|e_y|": ("abs_ey", False), "-wall gap": ("neg_gap", False),
    "steering rate": ("ddelta", False), "v / v_plan": ("v_over_plan", False),
}


def early_warning(t):
    d = t[t.run.str.startswith("R/")]
    ok = d[d.status == "qualifying"]
    rows, lead = [], []
    for ftype in ("spin", "wall_collision"):
        fl = d[d.status == ftype]
        for name, (col, priv) in SIGNALS.items():
            neg = ok[col].to_numpy(float)
            thr = np.nanquantile(neg, 0.99)
            for H in (0.25, 0.5, 1.0, 2.0):
                pos = fl.loc[fl.t_to_end <= H, col].to_numpy(float)
                rows.append(dict(failure=ftype, signal=name, privileged=priv, H=H, auc=auc(pos, neg), n_pos=len(pos)))
            lt = []
            for _, g in fl.groupby("lap"):
                w = g[g.t_to_end <= 5.0]
                over = w[w[col] > thr]
                lt.append(float(over.t_to_end.max()) if len(over) else 0.0)
            lead.append(dict(failure=ftype, signal=name, privileged=priv, thr_p99_ok=thr, laps=len(lt),
                             alarmed=int(np.sum(np.array(lt) > 0)), lead_median_s=float(np.median(lt)),
                             alarmed_by_0p5s=int(np.sum(np.array(lt) >= 0.5))))
    return pd.DataFrame(rows), pd.DataFrame(lead)


def early_warning_hard(t):
    """Same, but negatives only from the hard conditions failures happen in (mu <= 0.7, a_lat >= 6): qualifying laps
    there plus failing-lap steps more than 3 s before the failure. Separates 'imminent' from 'hard cell'."""
    d = t[t.run.str.startswith("R/") & (t.mu_scale <= 0.7) & (t.a_lat >= 6)]
    neg_d = d[(d.status == "qualifying") | (d.status.isin(FAIL) & (d.t_to_end > 3.0))]
    rows = []
    for ftype in ("spin", "wall_collision"):
        fl = d[d.status == ftype]
        for name, (col, priv) in SIGNALS.items():
            neg = neg_d[col].to_numpy(float)
            thr = np.nanquantile(neg, 0.99)
            lt = []
            for _, g in fl.groupby("lap"):
                over = g[(g.t_to_end <= 3.0) & (g[col] > thr)]
                lt.append(float(over.t_to_end.max()) if len(over) else 0.0)
            row = dict(failure=ftype, signal=name, privileged=priv, thr_p99=thr,
                       alarmed=f"{int(np.sum(np.array(lt) > 0))}/{len(lt)}", lead_median_s=float(np.median(lt)))
            for H in (0.25, 0.5, 1.0):
                row[f"auc_{H}"] = auc(fl.loc[fl.t_to_end <= H, col].to_numpy(float), neg)
            rows.append(row)
    return pd.DataFrame(rows), len(neg_d)


def smoothness(t):
    d = t.assign(cls=np.where(t.run.str.startswith("R/"), "R", t.run))
    per_lap = d.groupby(["cls", "lap", "mu_scale", "status"]).agg(
        rms_rate=("ddelta", lambda x: float(np.sqrt(np.nanmean(x**2)))),
        rms_res_rate=("ddelta_res", lambda x: float(np.sqrt(np.nanmean(x**2)))),
        sat=("ddelta", lambda x: float(np.mean(x > 3.2 * 0.95)))).reset_index()
    return per_lap


def main():
    t, laps = load()
    t = posthoc(t)
    t = per_step(t)
    pd.set_option("display.width", 220)
    per, share = decomposition(t)
    rt = returns(t)
    rt.to_csv(OUT / "returns.csv.gz", index=False)
    rt["cls"] = np.where(rt.run.str.startswith("R/"), "R", rt.run)
    ew, lead = early_warning(t)
    ew.to_csv(OUT / "early_warning_auc.csv", index=False)
    lead.to_csv(OUT / "early_warning_lead.csv", index=False)
    sm = smoothness(t)
    sm.to_csv(OUT / "smoothness.csv", index=False)
    t[["run", "lap"] + KEY + ["status", "t", "t_to_end", "v", "v_plan", "ratio", "e_y", "slip", "ar_rel", "af_rel",
                              "util_r", "util_f", "gap_min", "slack_max", "ddelta", "reward"]].to_csv(
        OUT / "steps.csv.gz", index=False)
    with open(OUT / "report.txt", "w") as fh:
        w = fh.write
        w("1. mean reward per step, by controller and mu (off_track not available, = 0):\n" + per.round(4).to_string() + "\n\n")
        w("   share of |reward| by term:\n" + share.round(4).to_string() + "\n\n")
        lo = rt[rt.mu_scale <= 0.7]
        w("2. discounted 600-step returns (gamma 0.99), mu <= 0.7, by controller:\n")
        w(lo.groupby("cls").agg(n=("ret", "size"), ret_mean=("ret", "mean"), crash_frac=("crashed", "mean")).round(3).to_string() + "\n")
        w("   all mu:\n" + rt.groupby(["cls", "mu_scale"]).agg(ret_mean=("ret", "mean"), crash_frac=("crashed", "mean")).round(3).to_string() + "\n")
        # cell-matched: cells where an R seed failed and SE097 qualified
        cell_status = laps.pivot_table(index=KEY, columns="run", values="status", aggfunc="first")
        rows = []
        for c, st in cell_status.iterrows():
            for s in ("R/s0", "R/s1", "R/s2"):
                if st[s] in FAIL and st["SE097"] == "qualifying":
                    a = rt[(rt.run == s) & (rt[KEY].apply(tuple, axis=1) == c)].ret.mean()
                    b = rt[(rt.run == "SE097") & (rt[KEY].apply(tuple, axis=1) == c)].ret.mean()
                    rows.append(dict(cell=c, seed=s, R_status=st[s], R_ret=a, SE097_ret=b))
        cm = pd.DataFrame(rows)
        cm.to_csv(OUT / "matched_cells.csv", index=False)
        if len(cm):
            w(f"   cells where an R seed fails and S-E 0.97 qualifies: {len(cm)}; SE097 return higher in "
              f"{int((cm.SE097_ret > cm.R_ret).sum())}; mean R {cm.R_ret.mean():.2f} vs SE097 {cm.SE097_ret.mean():.2f}\n")
        rows = []
        for c, st in cell_status.iterrows():
            for s in ("R/s0", "R/s1", "R/s2"):
                if st[s] == "qualifying" and st["SE097"] == "qualifying":
                    a = rt[(rt.run == s) & (rt[KEY].apply(tuple, axis=1) == c)].ret.mean()
                    b = rt[(rt.run == "SE097") & (rt[KEY].apply(tuple, axis=1) == c)].ret.mean()
                    rows.append(dict(R_ret=a, SE097_ret=b))
        both = pd.DataFrame(rows)
        w(f"   cells where both qualify: {len(both)}; mean R {both.R_ret.mean():.2f} vs SE097 {both.SE097_ret.mean():.2f}\n\n")
        w("3. early warning: AUC for 'fails within H s' vs qualifying-lap steps (R, 3 seeds):\n")
        w(ew.pivot_table(index=["failure", "signal", "privileged"], columns="H", values="auc").round(3).to_string() + "\n")
        w("   positives per H: " + ew.groupby(["failure", "H"]).n_pos.first().to_string().replace("\n", "; ") + "\n\n")
        w("   lead time at the 1 % false-alarm threshold (last 5 s before failure):\n" + lead.round(3).to_string(index=False) + "\n\n")
        eh, n_neg = early_warning_hard(t)
        eh.to_csv(OUT / "early_warning_hard.csv", index=False)
        w(f"   same, negatives only from hard conditions (mu <= 0.7, a_lat >= 6; {n_neg} steps), alarm window 3 s:\n"
          + eh.round(3).to_string(index=False) + "\n\n")
        lo_r = rt[(rt.mu_scale <= 0.7) & (rt.cls == "R")]
        w("   R, mu <= 0.7: mean return of windows that end in a crash vs not: "
          + lo_r.groupby("crashed").ret.mean().round(2).to_string().replace("\n", "; ") + "\n\n")
        g = sm.groupby(["cls", "status"]).agg(laps=("rms_rate", "size"), rms_rate=("rms_rate", "median"),
                                               rms_res_rate=("rms_res_rate", "median"), sat=("sat", "mean"))
        w("4. total steering smoothness, median per-lap RMS steering rate [rad/s]:\n" + g.round(3).to_string() + "\n")
        q = sm[sm.status == "qualifying"].groupby("cls").rms_rate.median()
        w("   qualifying laps only: " + q.round(3).to_string().replace("\n", "; ") + "\n")
        vr = t[t.kappa.abs() > 0.05].assign(cls=lambda x: np.where(x.run.str.startswith("R/"), "R", x.run)).groupby(
            ["cls", "mu_scale"]).v_over_plan.mean().unstack()
        w("\n5. v / v_plan in corners (|kappa| > 0.05), by mu:\n" + vr.round(3).to_string() + "\n")
        pre = t[(t.status.isin(FAIL)) & (t.t_to_end <= 2.0)].assign(cls=lambda x: np.where(x.run.str.startswith("R/"), "R", x.run))
        w("   last 2 s before failures, mean v / v_plan, rear slip / peak:\n" + pre.groupby(["cls", "status"]).agg(
            v_over_plan=("v_over_plan", "mean"), ar_rel=("ar_rel", "mean"), n=("lap", "nunique")).round(3).to_string() + "\n")
    print(open(OUT / "report.txt").read())


if __name__ == "__main__":
    main()
