"""Vehicle-model audit, part B: steady-state handling of each plant against SlipMPC's nominal model.

    uv run python results/analysis/plant_audit/steady.py

Slow ramp steer at constant speed (delta 0 -> 0.30 rad over 12 s, acceleration command holds v): realised lateral
acceleration a_y = v (r + beta') against delta, peak a_y, understeer, sideslip and (MB) roll angle.
Also the load-transfer check: does lateral load transfer reduce axle grip in Gym-Khana's PAC2002? (Fy_i is
Fz_i * g(alpha) with this simplified tire, so the axle total would not depend on the left/right split.)
Writes steady/ramp.csv, steady/summary.csv, steady/report.txt.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gymkhana.envs.dynamic_models.tire_model import formula_lateral  # noqa: E402

from plants import PLANTS, Plant, mb_params  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "steady"
OUT.mkdir(exist_ok=True)
DT = {"st_pac": 0.01, "std": 0.001, "mb": 0.0005, "mb_sttire": 0.0005}


def ramp(name, mu, v0, T=12.0, d_end=0.30, kv=3.0):
    pl = Plant(name, mu, dt=DT[name])
    x = pl.init([0, 0, 0, v0, 0, 0, 0])
    x = pl.step(x, np.zeros(2), 0.5)
    rows, Ts = [], 0.01
    sv = d_end / T
    prev = pl.core(x)
    for k in range(int(T / Ts)):
        c = pl.core(x)
        a = kv * (v0 - c[3])
        x = pl.step(x, np.array([sv, a]), Ts)
        c1 = pl.core(x)
        ay = c1[3] * (c1[5] + (c1[6] - c[6]) / Ts)
        row = dict(plant=name, mu=mu, v0=v0, t=(k + 1) * Ts, delta=c1[2], v=c1[3], r=c1[5], beta=c1[6], ay=ay)
        if name.startswith("mb"):
            row["roll_deg"] = np.degrees(x[6])
        rows.append(row)
        if abs(c1[6]) > 1.0 or not np.all(np.isfinite(x)):
            break
        prev = c1
    return rows


def nominal_ay(delta, v):
    """SlipMPC's nominal (linear ST) steady lateral acceleration at delta, v (bicycle steady state)."""
    from plants import ST
    mu, m, lf, lr = ST["mu"], ST["m"], ST["lf"], ST["lr"]
    L = lf + lr
    caf, car = mu * ST["C_Sf"] * m * 9.81 * lr / L, mu * ST["C_Sr"] * m * 9.81 * lf / L
    K = m / L * (lr / caf - lf / car)  # understeer gradient [rad / (m/s^2)]
    return v**2 * delta / (L + K * v**2), K


def main():
    rows = []
    for name in PLANTS:
        for mu in (1.0, 0.6):
            for v0 in (3.0, 6.0):
                rows += ramp(name, mu, v0)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ramp.csv.gz", index=False)
    summ = []
    for (name, mu, v0), g in df.groupby(["plant", "mu", "v0"]):
        g = g[g.t > 0.3]
        ay_s = g.ay.rolling(25, center=True, min_periods=1).mean()
        i = ay_s.abs().idxmax()
        lin = g[g.delta < 0.02]
        # small-delta gain a_y / delta vs nominal
        gain = np.polyfit(lin.delta, lin.ay, 1)[0] if len(lin) > 5 else np.nan
        gain_nom = nominal_ay(1.0, v0)[0]
        summ.append(dict(plant=name, mu=mu, v=v0, ay_peak=float(ay_s[i]), delta_at_peak=float(g.delta[i]),
                         beta_at_peak=float(g.beta[i]), ay_gain_small=gain, ay_gain_nominal=gain_nom,
                         gain_ratio=gain / gain_nom, max_roll_deg=float(g.get("roll_deg", pd.Series([np.nan])).abs().max()),
                         spun=bool(g.beta.abs().max() > 1.0)))
    sm = pd.DataFrame(summ)
    sm.to_csv(OUT / "summary.csv", index=False)
    # load-transfer check on Gym-Khana's PAC2002: axle force with a left/right load split vs equal split
    p = mb_params(1.0, "std")
    fz = 3.74 * 9.81 / 4
    lt = []
    for alpha in (0.02, 0.05, 0.1, 0.2):
        for frac in (0.0, 0.25, 0.5):
            f_eq = 2 * formula_lateral(-alpha, 0.0, fz, p)[0]
            f_tr = formula_lateral(-alpha, 0.0, fz * (1 + frac), p)[0] + formula_lateral(-alpha, 0.0, fz * (1 - frac), p)[0]
            lt.append(dict(alpha=alpha, transfer_frac=frac, axle_force_ratio=f_tr / f_eq))
    lt = pd.DataFrame(lt)
    lt.to_csv(OUT / "load_transfer.csv", index=False)
    with open(OUT / "report.txt", "w") as fh:
        fh.write(f"nominal understeer gradient K = {nominal_ay(1.0, 1.0)[1]:.5f} rad/(m/s^2)\n\n")
        fh.write(sm.to_string(index=False) + "\n\n")
        fh.write("PAC2002 (Gym-Khana) axle force with left/right load transfer / equal loads:\n")
        fh.write(lt.pivot(index="alpha", columns="transfer_frac", values="axle_force_ratio").to_string() + "\n")
    print(open(OUT / "report.txt").read())


if __name__ == "__main__":
    main()
