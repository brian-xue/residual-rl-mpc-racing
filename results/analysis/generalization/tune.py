"""Experiment 3: retune SlipMPC on seen, then validation tracks (rule fixed in docs/generalization_plan.md).

    .venv/bin/python results/analysis/generalization/tune.py A | B | C
"""

import json
import sys

import numpy as np
import pandas as pd
from common import CFG, MPC_KEYS, OUT, SEEN, VAL, cells, job, run, safe
from scipy.stats import qmc

KEYS = ("q_y", "q_psi", "r_du", "q_terminal", "q_v", "q_a", "r_da", "alpha_f_max", "alpha_r_max")
SPAN = {k: (0.6, 1.6) if k.startswith("alpha") else (0.2, 5.0) for k in KEYS}
SEL = OUT / "tune_selected.json"


def candidates():
    f = OUT / "candidates.csv"
    if not f.exists():
        pub = np.array([(CFG["mpc"] if k in MPC_KEYS else CFG["longitudinal"]["slip_mpc"])[k] for k in KEYS], float)
        lo, hi = np.log([SPAN[k][0] for k in KEYS]), np.log([SPAN[k][1] for k in KEYS])
        u = qmc.Sobol(len(KEYS), seed=20261223).random(64)[:63]
        t = pd.DataFrame(np.vstack([pub, pub * np.exp(lo + u * (hi - lo))]), columns=KEYS)
        t.insert(0, "name", ["pub"] + [f"c{i:02d}" for i in range(1, 64)])
        t.to_csv(f, index=False, float_format="%.5g")
    return pd.read_csv(f)


def arm(n):
    return "SE" if n == "pub" else f"SE:{n}"


def score(d, extra=None):
    """Ranking table; ``extra``: unsafe counts of an earlier stage to add."""
    d = d.assign(ok=safe(d), stress=d.mu_scale < 0.6, ratio=d.lap_time / d.t_plan, name=d.arm.str.replace("SE:", "").replace("SE", "pub"))
    g, x = d.groupby("name"), d[d.a_lat == 8].groupby("name")
    t = pd.DataFrame(dict(unsafe=d[~d.stress].groupby("name").ok.agg(lambda z: int((~z).sum())), stress=d[d.stress].groupby("name").ok.agg(lambda z: int((~z).sum())),
                          ratio=d[d.ok].groupby("name").ratio.mean(), rms_ey=d[d.ok].groupby("name").rms_ey.mean(), max_ey=g.max_ey.max(),
                          viol=x.lat_viol.sum() / x.n.sum(), peak=x.lat_peak.mean(), dsteer=g.dsteer_rms.mean()))
    if extra is not None:
        t["unsafe_prev"], t["stress_prev"] = extra.unsafe.reindex(t.index), extra.stress.reindex(t.index)
        t["unsafe"] += t.unsafe_prev
        t["stress"] += t.stress_prev
    p = t.loc["pub"]
    t["cap_ok"] = (t.viol <= p.viol + 0.01) & (t.peak <= p.peak + 0.05)
    t["r3"] = t.ratio.round(3)
    return t.sort_values(["cap_ok", "unsafe", "stress", "r3", "rms_ey"], ascending=[False, True, True, True, True])


def laps(stage, names):
    if stage == "A":
        return run([job(arm(n), *c) for n in names for c in cells(SEEN, [(8.0, 0.55), (8.0, 0.6), (8.0, 1.0)], 1)], OUT / "tune_A.csv")
    s = "seen" if stage == "B" else "val"
    return run([job(arm(n), *c) for n in names for c in cells(SEEN if stage == "B" else VAL)], OUT / f"laps_{s}.csv")


def main(stage):
    c = candidates()
    sel = json.loads(SEL.read_text()) if SEL.exists() else {}
    names = list(c.name) if stage == "A" else sel[{"B": "A", "C": "B"}[stage]]
    t = score(laps(stage, names), score(laps("B", sel["A"])) if stage == "C" else None)
    n = {"A": 12, "B": 4, "C": 1}[stage]
    top = [x for x in t.index if t.cap_ok[x] and (x != "pub" or stage == "C")][:n]
    sel[stage] = top if stage == "C" else top + ["pub"]
    SEL.write_text(json.dumps(sel, indent=1))
    txt = f"## stage {stage}: {len(t)} candidates, selected {sel[stage]}\n" + t.join(c.set_index("name")).round(4).to_string()
    (OUT / f"tune_{stage}.txt").write_text(txt + "\n")
    print("\n".join(txt.splitlines()[:16]))


if __name__ == "__main__":
    main(sys.argv[1])
