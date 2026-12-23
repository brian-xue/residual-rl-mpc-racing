"""Experiment 1: standard ("trim") starts against the old ones (docs/generalization_plan.md). Seen and validation tracks only.

    .venv/bin/python results/analysis/generalization/starts.py [fresh]
"""

import sys

import numpy as np
import pandas as pd
from common import CFG, GEO, OUT, ROOT, SEEDS, SEEN, VAL, allowed, drive, job, run, safe, starts, track

from pilot.trim import trim_state

DUR, STEP, MUS = 2.0, 10.0, (0.6, 1.0)
TR = SEEN + VAL
lines = []


def say(x):
    print(x, flush=True)
    lines.append(str(x))


def flying():
    """S-E laps with full traces, from two starts; the pass used for a start at s is the one that began farther from it."""
    f = OUT / "starts_flying.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    from concurrent.futures import ProcessPoolExecutor
    js = [job("SE", t, 8.0, m, fr * GEO.length_m[t]) for t in TR for m in MUS for fr in (0.0, 0.5)]
    with ProcessPoolExecutor(8) as ex:
        out = list(ex.map(_flying, js))
    d = pd.concat(out)
    d.to_csv(f, index=False, float_format="%.5f")
    return d


def _flying(j):
    row, tr = drive(j, trace=True)
    return tr[["s", "e_y", "progress"]].assign(track=j["track"], mu_scale=j["mu_scale"], start_s=j["start_s"], outcome=row["outcome"], fail_s=row["fail_s"])


def main(fresh=False):
    # 1. consistency of the start state
    rows = []
    for t in TR:
        cfg, tk = track(t)
        v, k = tk.plan(CFG["speed_plan"]["a_lat_cap"], None, True), tk.ref.kappa
        a = v * np.gradient(v, tk.ref.ds)
        for s in np.arange(0, tk.ref.length, STEP):
            i = int(tk.ref.idx(s))
            for m in (0.55,) + MUS:
                rows.append(dict(track=t, s=s, mu=m, v=v[i], kappa=k[i], **trim_state(v[i], a[i], k[i], m)))
    z = pd.DataFrame(rows)
    say(f"1. {len(z)} trim states: max residual {z.resid.max():.1e}; max grip use front {z.use_f.max():.3f} rear {z.use_r.max():.3f}; by mu "
        + str(z.groupby("mu")[["use_f", "use_r"]].max().round(3).to_dict()))
    c1 = z[z.mu >= 0.6][["use_f", "use_r"]].max().max() <= 0.95 and z.resid.max() <= 1e-3

    # 2-3. short runs from everywhere
    arms = [("SE", i) for i in ("zero", "kin", "trim")] + [(f"R/s{k}", "trim") for k in SEEDS]
    pos = {t: np.arange(0, GEO.length_m[t] - 1, STEP) for t in TR}
    if fresh:  # Amendment 1: new positions, only where a nominal start is allowed
        arms = [x for x in arms if x[1] == "trim"]
        ok = {t: allowed(t) for t in TR}
        pos = {t: [s for s in np.arange(5, GEO.length_m[t] - 1, STEP) if ok[t][track(t)[1].ref.idx(s)]] for t in TR}
        say(f"allowed share of the lap {np.mean([o.mean() for o in ok.values()]):.2f}; fresh starts {sum(map(len, pos.values()))}")
        say("nominal starts " + str({t: np.round(starts(t), 1).tolist() for t in TR}))
    js = [job(a, t, 8.0, m, s, i, dur=DUR) for a, i in arms for t in TR for m in MUS for s in pos[t]]
    d = run(js, OUT / ("starts_fresh_raw.csv" if fresh else "starts_raw.csv"))
    d["safe"] = safe(d)
    fl = flying()
    exc = []
    for (t, m), g in d.groupby(["track", "mu_scale"]):
        L = GEO.length_m[t]
        p = {s0: x for s0, x in fl[(fl.track == t) & (fl.mu_scale == m)].groupby("start_s")}
        for i, r in g.iterrows():
            s0 = max(p, key=lambda q: (r.start_s - q) % L if (r.start_s - q) % L < L - 25 else -1)  # longest run-in that still covers the window
            x = p[s0]
            w = ((x.s - r.start_s) % L) <= 2.0 * 8.4
            ok_fl = bool(w.any()) and x.e_y[w].abs().max() <= 0.5 and (x.outcome.iloc[0] == "completed" or x.progress.max() > (r.start_s - s0) % L + 17)
            dist = r.mean_v * r.t_end
            w = ((x.s - r.start_s) % L) <= dist
            exc.append((i, ok_fl, r.max_ey - x.e_y[w].abs().max() if w.any() else np.nan))
    e = pd.DataFrame(exc, columns=["i", "flying_ok", "excess"]).set_index("i")
    d = d.join(e)
    d["start_caused"] = ~d.safe & d.flying_ok
    g = d.groupby(["arm", "init", "mu_scale"])
    say("2-3. short runs, 2 s\n" + pd.DataFrame(dict(runs=g.size(), failed=g.safe.agg(lambda x: int((~x).sum())), start_caused=g.start_caused.sum(),
        flying_fails=g.flying_ok.agg(lambda x: int((~x).sum())), excess_med=g.excess.median(), excess_p95=g.excess.quantile(0.95), excess_max=g.excess.max(),
        peak_ey=g.max_ey.max())).round(4).to_string())
    bad = d[~d.safe]
    say("failed runs\n" + (bad[["arm", "init", "track", "mu_scale", "start_s", "outcome", "t_end", "max_ey", "flying_ok"]].sort_values(["init", "arm", "track", "start_s"]).to_string(index=False) if len(bad) else "none"))
    tr = d[d.init == "trim"]
    x = tr[tr.arm == "SE"].excess
    # 4. defaults unchanged: earlier laps, default start, same planner
    o = pd.read_csv(ROOT / "results/analysis/cap_retrain/accel_limiter_confirm_raw.csv")
    o = o[((o["mode"] == "v84+steer") | ((o["mode"] == "v84") & (o.ctrl == "SE"))) & o.start_s.isin([40.0, 240.0]) & o.mu_scale.isin([0.6, 0.95]) & (o.a_lat == 8)]
    n = run([job(r.ctrl, r.track, r.a_lat, r.mu_scale, r.start_s, "zero") for r in o.itertuples()], OUT / "starts_legacy.csv")
    q = o.merge(n, left_on=["ctrl", "track", "mu_scale", "start_s"], right_on=["arm", "track", "mu_scale", "start_s"], suffixes=("_old", ""))
    same = (q.outcome == q.outcome_old) & (q.lap_time.fillna(-1) - q.lap_time_old.fillna(-1)).abs().lt(1e-9) & (q.max_ey - q.max_ey_old).abs().lt(1e-12)
    say(f"4. earlier laps reproduced with the default start: {int(same.sum())} of {len(q)}")
    say("decision " + str({"1_consistent": bool(c1), "2_no_start_caused": int(tr.start_caused.sum()) == 0, "3_transient": bool(x.quantile(0.95) <= 0.03 and x.max() <= 0.10),
                           "4_unchanged": bool(same.all()) and len(q) == len(o)}))
    (OUT / ("starts_fresh_report.txt" if fresh else "starts_report.txt")).write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main("fresh" in sys.argv)
