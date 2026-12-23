"""Evaluation of docs/fixed_cap_retrain_plan.md (criteria fixed there before training).

    uv run python results/analysis/cap_retrain/evaluate.py select            # unchanged protocol rule, pilot runs
    uv run python results/analysis/cap_retrain/evaluate.py lap [--workers N] [--only CTRL ...] [--part _X]  # resumable
    uv run python results/analysis/cap_retrain/evaluate.py report

Every lap is driven with the capped plan. a_lat 6 and 8 share one capped plan, so a_lat 6 is not driven again: it is the
a_lat 8 lap judged against the a_lat 6 reference time. Aggregates are computed per lap in the worker (no traces kept).
"NAME-noacc" = the same policy with the acceleration residual forced to 0 (a_lat 8 only).
"""

from __future__ import annotations

import argparse
import copy
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pilot import protocol as P  # noqa: E402
from pilot.closedloop import Scenario, Track, qualifies, run_lap  # noqa: E402
from pilot.residual_env import ResidualPolicy  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
D = ROOT / "results_st_pacejka/slip_rl"
PILOT = ROOT / "results_st_pacejka/cap_retrain/pilot"
CFG = yaml.safe_load(open(ROOT / "configs/pilot_st_pacejka_slip_res_cap.yaml"))
SEEDS = (0, 2)
KEY = ["track", "a_lat", "mu_scale", "start_s"]
ID = ["ctrl"] + KEY
STARTS = [25.0, 125.0, 225.0, 325.0]
CRASH = ("spin", "wall_collision")


def _sel(d):
    return d / (d / "protocol_selected.txt").read_text().strip()


def ckpt(ctrl):
    """SE | R/s0 (frozen, selected) | R500k/s0 (frozen run's own 500k checkpoint) | ft/s0 | scratch/s0"""
    if ctrl == "SE":
        return None
    arm, s = ctrl.split("/")
    if arm == "R":
        return _sel(D / "R" / s)
    if arm == "R500k":
        return D / "R" / s / "ckpt_500000.zip"
    return _sel(PILOT / arm / s)


def cells(grid):
    if grid == "protocol":
        return [(t, float(a), float(m), float(s)) for t, a, m, s, _ in P.report_cells() if a != 6.0]
    return [(t, a, m, s) for t in P.TRACKS for a in (4.0, 8.0) for m in (0.6, 0.7, 0.8, 0.9, 1.0) for s in STARTS]


def jobs():
    out = []
    main = ["SE"] + [f"{a}/s{s}" for s in SEEDS for a in ("R", "ft", "scratch")]
    allc = [(g, c) for g in ("protocol", "heldout") for c in cells(g)]
    for c in main:
        out += [(c, *x) for _, x in allc]
        if c != "SE":
            out += [(c + "-noacc", *x) for _, x in allc if x[1] == 8.0]
    out += [(f"R500k/s{s}", *x) for s in SEEDS for g, x in allc if g == "protocol"]
    return out


class NoAcc:
    """The policy with its acceleration residual forced to 0 (it also observes 0 as its previous value)."""

    def __init__(self, pol):
        self.pol = pol

    def __call__(self):
        return _NoAccLap(self.pol())


class _NoAccLap:
    def __init__(self, g):
        self.g = g

    def reset(self):
        self.g.reset()

    def __call__(self, sim):
        d, _ = self.g(sim)
        self.g.prev_a = 0.0
        return d, 0.0


_T: dict = {}


def drive(job):
    ctrl, t, a, mu, s0 = job
    if t not in _T:
        cfg = {**copy.deepcopy(CFG), "track": t}
        _T[t] = cfg, Track(cfg)
    cfg, tk = _T[t]
    ck = ckpt(ctrl.replace("-noacc", ""))
    pol = ResidualPolicy.from_rc(str(ck), cfg["residual"]) if ck else None
    if ctrl.endswith("-noacc"):
        pol = NoAcc(pol)
    sm, tr = run_lap(tk, Scenario(a, mu, s0), 0.0, cfg, residual=pol)
    s_ext = np.r_[tk.ref.s, tk.ref.length]
    req = tk.plan(a, None, True)
    vreq = np.interp(np.mod(tr.s, tk.ref.length), s_ext, np.r_[req, req[0]])
    gap, dv = vreq - tr.v_plan.to_numpy(), tr.v.to_numpy() - tr.v_plan.to_numpy()
    B = gap > 0.1
    ar = tr.a_res.to_numpy() if "a_res" in tr else np.zeros(len(tr))
    dr = tr.delta_res.to_numpy() if "delta_res" in tr else np.zeros(len(tr))
    am, dc = tr.a_mpc.to_numpy(), np.diff(tr.delta_cmd.to_numpy())
    return {**dict(zip(ID, job)), "ckpt": ck.name if ck else "",
            **{k: sm[k] for k in ("outcome", "lap_time", "off_track_steps", "solver_failures", "max_ey", "fail_s")},
            **{f"T{int(x)}": float(np.sum(tk.ref.ds / tk.plan(x, None, True))) for x in (4.0, 6.0, 8.0)},
            "n": len(tr), "nB": int(B.sum()), "gapB": gap[B].sum(), "dvB": dv[B].sum(),
            "ares": ar.sum(), "ares_abs": np.abs(ar).sum(), "aresB": ar[B].sum(), "aresB_abs": np.abs(ar[B]).sum(),
            "ampcB": am[B].sum(), "opposeB": int((ar[B] * am[B] < 0).sum()), "sat": int((np.abs(ar) >= 1.9).sum()),
            "pushB": int(((ar > 0.2) & (dv > 0.1) & B).sum()),
            "dres": dr.sum(), "dres_abs": np.abs(dr).sum(), "ddcmd2": (dc**2).sum(), "ddres2": (np.diff(dr) ** 2).sum()}


def cmd_select(_):
    runs = [PILOT / a / f"s{s}" for a in ("ft", "scratch") for s in SEEDS]
    cs = [("Austin", a, m, s) for a in P.SELECT["a_lat"] for m in P.SELECT["mu_scale"] for s in P.SELECT["start_s"]]
    cks = [c for r in runs for c in P._ckpts(r)]
    d = P.lap(CFG, cks, cs)  # one pool for all runs; rows come in checkpoint order, len(cs) laps each
    d["run"] = np.repeat([str(c.parent) for c in cks], len(cs))
    for r in runs:
        x = d[d.run == str(r)].drop(columns="run")
        t, best = P.select(x)
        x.to_csv(r / "protocol_selection_laps.csv", index=False, float_format="%.5g")
        t.to_csv(r / "protocol_selection.csv", index=False, float_format="%.4f")
        (r / "protocol_selected.txt").write_text(best + "\n")
        print(r.relative_to(PILOT), "->", best, "\n", t.to_string(index=False), flush=True)


def raws():
    return sorted(OUT.glob("laps_raw*.csv"))


def cmd_lap(args):
    todo = [j for j in jobs() if not args.only or j[0].replace("-noacc", "") in args.only]
    raw = OUT / f"laps_raw{args.part}.csv"  # concurrent invocations must use different parts
    if raws():
        done = set(map(tuple, pd.concat([pd.read_csv(f) for f in raws()])[ID].to_numpy().tolist()))
        todo = [j for j in todo if j not in done]
    todo.sort(key=lambda j: (j[1], j[0]))
    print(len(todo), "laps to run", flush=True)
    buf = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(drive, j) for j in todo]), 1):
            buf.append(f.result())
            if len(buf) == 64 or i == len(todo):
                pd.DataFrame(buf).to_csv(raw, mode="a", header=not raw.exists(), index=False)
                buf = []
                print(i, flush=True)


def judged():
    d = pd.concat([pd.read_csv(f) for f in raws()], ignore_index=True)
    want = pd.DataFrame(jobs(), columns=ID)
    assert not d.duplicated(ID).any() and len(want.merge(d[ID])) == len(want) == len(d), "laps missing or duplicated"
    d["grid"] = np.where(d.start_s.isin(STARTS), "heldout", "protocol")
    d["safe"] = (d.outcome == "completed") & (d.off_track_steps == 0) & (d.solver_failures == 0) & (d.max_ey <= 0.5)
    d["crash"] = d.outcome.isin(CRASH)
    return d


def qual(d):
    """Expand to a_lat {4, 6, 8} and apply the unchanged qualifying rule."""
    e = pd.concat([d.assign(a_req=d.a_lat), d[d.a_lat == 8].assign(a_req=6.0)])
    T = np.select([e.a_req == 4, e.a_req == 6], [e.T4, e.T6], e.T8)
    e["ratio"] = e.lap_time / T
    e["status"] = [qualifies(dict(outcome=r.outcome, off_track_steps=r.off_track_steps, solver_failures=r.solver_failures,
                                  max_ey=r.max_ey, lap_time_ratio=r.ratio), CFG["qualifying"])[1] for r in e.itertuples()]
    e["qual"] = e.status == "qualifying"
    return e


def residual_stats(x):
    g = x.groupby("ctrl")[["n", "nB", "gapB", "dvB", "ares", "ares_abs", "aresB", "aresB_abs", "ampcB", "opposeB", "sat",
                           "pushB", "dres", "dres_abs", "ddcmd2", "ddres2"]].sum()
    n, nB = g.n, g.nB.clip(lower=1)
    return pd.DataFrame(dict(
        give_back=g.dvB / g.gapB, ares_mean=g.ares / n, ares_abs=g.ares_abs / n, ares_mean_B=g.aresB / nB,
        ares_abs_B=g.aresB_abs / nB, ampc_mean_B=g.ampcB / nB, opposes_mpc_B=g.opposeB / nB, sat=g.sat / n,
        push_above_plan_B=g.pushB / nB, dres_mean=g.dres / n, dres_abs=g.dres_abs / n,
        rms_dcmd=np.sqrt(g.ddcmd2 / n), rms_dres=np.sqrt(g.ddres2 / n)))


def cmd_report(_):
    d, out = judged(), []
    e = qual(d)

    def show(title, tab):
        out.append(f"## {title}\n{tab if isinstance(tab, str) else tab.to_string(float_format=lambda x: f'{x:.3f}')}\n")

    old = pd.read_csv(ROOT / "results/analysis/mu_plan/laps.csv")
    h = e[e.grid == "protocol"].merge(old[old.variant == "fixed0.8"].rename(columns={"status": "old"}),
                                      left_on=["ctrl", "track", "a_req", "mu_scale", "start_s"], right_on=ID)
    show("harness check: S-E and frozen R laps with the status of the tested fixed-0.8 laps",
         f"{int((h.status == h.old).sum())} of {len(h)}")
    show("solver failures in any lap", str(int(d.solver_failures.sum())))
    m = d[~d.ctrl.str.contains("noacc")]
    full = m[m.ctrl.str.split("/").str[0] != "R500k"]
    order = ["SE"] + [f"{a}/s{s}" for s in SEEDS for a in ("R", "ft", "scratch")]
    t = pd.DataFrame({f"{c}_{g}": x.groupby("ctrl")[v].agg(lambda z: int((~z).sum() if c == "unsafe" else z.sum()))
                      for g, x in m.groupby("grid") for c, v in (("unsafe", "safe"), ("crash", "crash"))})
    t["qual_of_144"] = e[(e.grid == "protocol") & ~e.ctrl.str.contains("noacc")].groupby("ctrl").qual.sum()
    show("safety (distinct laps: 96 protocol, 160 held-out) and qualifying laps", t.reindex(order + [f"R500k/s{s}" for s in SEEDS]))
    show("unsafe laps by mu, both grids", full.assign(u=~full.safe).pivot_table(index="ctrl", columns="mu_scale", values="u", aggfunc="sum").loc[order].astype(int))
    show("laps by mu", full[full.ctrl == "SE"].groupby("mu_scale").size().to_frame().T)
    show("unsafe held-out laps by start", full[full.grid == "heldout"].assign(u=lambda x: ~x.safe).pivot_table(
        index="ctrl", columns=["track", "start_s"], values="u", aggfunc="sum").loc[order].astype(int))
    p = full.pivot_table(index=KEY, columns="ctrl", values="safe", aggfunc="first")[order]
    ok = p[p.all(axis=1)].index
    c = full.set_index(KEY).loc[ok].reset_index()
    c["ratio"] = c.lap_time / np.where(c.a_lat == 4, c.T4, c.T8)
    for g in ("protocol", "heldout"):
        x = c[c.grid == g]
        show(f"lap time / requested plan, cells safe for every arm, {g} ({x[x.ctrl == 'SE'].shape[0]} cells)",
             x.pivot_table(index="ctrl", columns=["a_lat", "mu_scale"], values="ratio").loc[order])
    show("lap time / requested plan, a_lat 8, same cells, both grids", c[c.a_lat == 8].groupby("ctrl").ratio.agg(["mean", "size"]).loc[order])
    x8 = c[c.a_lat == 8]
    show("residual actions and smoothness, a_lat 8, cells safe for every arm", residual_stats(x8).loc[order])
    show("the same by mu: give-back", pd.DataFrame({mu: residual_stats(g).give_back for mu, g in x8.groupby("mu_scale")}).loc[order])
    show("the same by mu: mean a_res where the cap binds", pd.DataFrame({mu: residual_stats(g).ares_mean_B for mu, g in x8.groupby("mu_scale")}).loc[order])
    show("residual actions and smoothness, a_lat 4 (cap inactive)", residual_stats(c[c.a_lat == 4]).loc[order])
    # |a_res| of frozen R without the cap, from the Stage 5 traces (protocol cells, a_lat 8)
    rows = []
    for s in SEEDS:
        tr = pd.read_csv(D / f"stage5/traces/R_s{s}.csv.gz")
        tr = tr[tr.a_lat == 8]
        unc = tr.assign(ab=tr.a_res.abs()).groupby(KEY).agg(n=("ab", "size"), ab=("ab", "sum"), s=("a_res", "sum"))
        st = pd.read_csv(ROOT / "results/analysis/slip_rl/stage5/laps.csv")
        st = st[(st.run == f"R/s{s}") & st.status.isin(["qualifying", "speed_tolerance"])].set_index(KEY).index
        cc = x8[x8.grid == "protocol"].set_index(KEY)
        idx = unc.index.intersection(st).intersection(cc.index.unique())
        r = dict(seed=s, cells=len(idx), uncapped_frozen=unc.loc[idx].ab.sum() / unc.loc[idx].n.sum())
        for a in ("R", "ft", "scratch"):
            y = cc[cc.ctrl == f"{a}/s{s}"].loc[idx]
            r[a] = y.ares_abs.sum() / y.n.sum()
        rows.append(r)
    show("mean |a_res|, same cells: frozen R without the cap vs each arm with it", pd.DataFrame(rows))
    rows = []
    for k in order[1:]:
        a = d[(d.ctrl == k) & (d.a_lat == 8)].set_index(KEY)
        b = d[d.ctrl == k + "-noacc"].set_index(KEY).loc[a.index]
        both = a.safe & b.safe
        rows.append(dict(ctrl=k, laps=len(a), unsafe=int((~a.safe).sum()), unsafe_noacc=int((~b.safe).sum()),
                         lap_time_change_pct=100 * (b.lap_time[both] / a.lap_time[both] - 1).mean()))
    show("necessity: acceleration residual forced to 0 (a_lat 8, both grids)", pd.DataFrame(rows).set_index("ctrl"))
    bad = full[~full.safe & (full.ctrl != "SE")][ID + ["outcome", "max_ey", "fail_s"]]
    show("unsafe laps of the learned arms", bad.sort_values(ID))
    (OUT / "report.txt").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "lap", "report"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--part", default="", help="suffix of the raw file, e.g. _pilot")
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)
