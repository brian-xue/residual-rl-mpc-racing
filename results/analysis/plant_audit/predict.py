"""Vehicle-model audit, part C: SlipMPC's open-loop prediction error on each candidate plant.

    uv run python results/analysis/plant_audit/predict.py record    # S-E laps on ST-Pacejka, 10 ms inputs (~1 min)
    uv run python results/analysis/plant_audit/predict.py replay    # replay on every plant, sliding windows (~5 min)
    uv run python results/analysis/plant_audit/predict.py report

Inputs: the commands S-E actually sends on ST-Pacejka (servo steering velocity and acceleration, every 10 ms),
Austin, a_lat {5, 7}, mu/mu0 {1.0, 0.8, 0.6}, start 0. They are cut into 3 s segments; each segment is replayed
OPEN LOOP on each plant (at the same mu) from the ST lap's state at the segment start. MB starts with static
suspension, so windows start >= 0.5 s into a segment.

Error windows (every 0.1 s): from the plant's own state, SlipMPC's nominal model (mu0, linear stiffness, the
continuous model of SlipMPC.f, integrated exactly with RK4 rather than linearised; so these are LOWER bounds on
the error of the MPC's actual linearised prediction) is rolled forward with the plant's realised steering angle and
the commanded acceleration, for 0.4 s (8 MPC steps) and 1.0 s (the full horizon). Errors: position, heading,
yaw rate, sideslip, speed. Actuator effects are excluded on purpose (the model gets the realised steering).

Refit: per plant, the nominal model's two cornering stiffnesses (and nothing else) are re-identified by least
squares on that plant's mu = 1 data (axle forces from r' and beta', |alpha| < 0.05), as the slides' "fitted
bicycle model". What a refit removes is parametric mismatch; what is left is structural.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pilot.closedloop import LapSim, Scenario, Track  # noqa: E402
from pilot.mpc import SlipMPC  # noqa: E402

from plants import ST, Plant  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "predict"
OUT.mkdir(exist_ok=True)
CELLS = [(a, m) for a in (5.0, 7.0) for m in (1.0, 0.8, 0.6)]
PLANT_DT = {"st_lin": 0.01, "st_pac": 0.01, "std": 0.001, "mb": 0.0005, "mb_sttire": 0.0005}
SEG_S, WARM_S, STRIDE_S, HOR = 3.0, 0.5, 0.1, (0.4, 1.0)


# ---------------------------------------------------------------------------------- record
class _Rec:
    def __init__(self, sim, log):
        self._sim, self.log = sim, log

    def step(self, u):
        st = self._sim.agents[0].state.copy()
        self.log.append(np.r_[st[:7], u[0]])
        return self._sim.step(u)

    def __getattr__(self, k):
        return getattr(self._sim, k)


def record():
    cfg = yaml.safe_load(open(ROOT / "configs/pilot_st_pacejka_slip_res.yaml"))
    cfg["kernel"] = "python"
    track = Track(cfg)
    rows = []
    for a_lat, mu in CELLS:
        log = []
        ls = LapSim(track, Scenario(a_lat, mu, 0.0), 0.0, cfg, log=False)
        ls._sim = _Rec(ls._sim, log)
        while not ls.done:
            ls.plan()
            ls.apply()
            ls.advance_interval()
        arr = np.array(log)
        d = pd.DataFrame(arr, columns=["x", "y", "delta", "v", "yaw", "r", "beta", "sv", "a"])
        d["t"] = np.arange(len(d)) * cfg["dt"]
        d["a_lat"], d["mu"], d["outcome"] = a_lat, mu, ls.outcome
        rows.append(d)
        print(a_lat, mu, ls.outcome, f"{len(d) * cfg['dt']:.1f} s")
        ls.close()
    pd.concat(rows).to_csv(OUT / "inputs.csv.gz", index=False)


# ---------------------------------------------------------------------------------- nominal model
class Nominal:
    """SlipMPC.f in a global frame: c = [X, Y, psi, beta, r, v]; cornering stiffness per axle settable."""

    def __init__(self, csf=None, csr=None):
        self.p = dict(ST)
        self.mpc = SlipMPC(self.p, 0.05, 2, dict(q_y=1, q_psi=1, r_du=1, q_terminal=1),
                           dict(q_v=1, q_a=1, r_da=1, da_max=1, alpha_f_max=1, alpha_r_max=1, slack_l1=1, slack_l2=1),
                           0.4, 0.1)
        self.csf = ST["C_Sf"] if csf is None else csf
        self.csr = ST["C_Sr"] if csr is None else csr

    def f(self, c, delta, a):
        p = self.p
        X, Y, psi, beta, r, v = c
        v = max(v, 0.5)
        L = p["lf"] + p["lr"]
        fzf, fzr = p["m"] * (9.81 * p["lr"] - a * p["h"]) / L, p["m"] * (9.81 * p["lf"] + a * p["h"]) / L
        af, ar = delta - beta - p["lf"] * r / v, -beta + p["lr"] * r / v
        fyf, fyr = p["mu"] * self.csf * fzf * af, p["mu"] * self.csr * fzr * ar
        return np.array([v * np.cos(psi + beta), v * np.sin(psi + beta), r, (fyf + fyr) / (p["m"] * v) - r,
                         (p["lf"] * fyf - p["lr"] * fyr) / p["I"], a])

    def check_against_slipmpc(self, rng):
        """Same derivatives as SlipMPC.f (kappa = 0: e_y' and e_psi' are Y' and psi' along a path on the x-axis)."""
        err = 0.0
        for _ in range(200):
            beta, r, v, d, a, psi = rng.uniform(-0.3, 0.3), rng.uniform(-3, 3), rng.uniform(1, 8), rng.uniform(-0.4, 0.4), rng.uniform(-4, 4), rng.uniform(-0.5, 0.5)
            f1 = self.f(np.array([0, 0, psi, beta, r, v]), d, a)
            f2 = self.mpc.f(np.array([0.0, psi, beta, r, v]), (d, a), 0.0)
            err = max(err, np.abs(f1[[1, 2, 3, 4, 5]] - f2).max())
        return err

    def roll(self, c0, deltas, accs, h=0.01):
        c, out = c0.copy(), []
        for d, a in zip(deltas, accs):
            k1 = self.f(c, d, a)
            k2 = self.f(c + h / 2 * k1, d, a)
            k3 = self.f(c + h / 2 * k2, d, a)
            k4 = self.f(c + h * k3, d, a)
            c = c + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            out.append(c)
        return np.array(out)


def plant_of(name, mu):
    if name == "st_lin":
        from pilot.sim import set_plant, vehicle_params
        from pilot.tires import vehicle_dynamics_st_tire
        pl = Plant("st_pac", mu, PLANT_DT["st_lin"])
        set_plant("st", "linear")
        pl.p, pl.f, pl.name = vehicle_params(mu), vehicle_dynamics_st_tire, "st_lin"
        return pl
    return Plant(name, mu, PLANT_DT[name])


# ---------------------------------------------------------------------------------- replay
def replay():
    inp = pd.read_csv(OUT / "inputs.csv.gz")
    nom = Nominal()
    print("nominal model vs SlipMPC.f, max |derivative difference|:", nom.check_against_slipmpc(np.random.default_rng(0)))
    traj = []
    for name in PLANT_DT:
        for (a_lat, mu), g in inp.groupby(["a_lat", "mu"]):
            pl = plant_of(name, mu)
            n_seg = int(len(g) * 0.01 // SEG_S)
            for sidx in range(n_seg):
                i0, i1 = int(sidx * SEG_S / 0.01), int((sidx + 1) * SEG_S / 0.01)
                seg = g.iloc[i0:i1]
                c0 = seg.iloc[0][["x", "y", "delta", "v", "yaw", "r", "beta"]].to_numpy(float)
                if c0[3] < 1.0:
                    continue
                x = pl.init(c0)
                rows = []
                for k, (sv, a) in enumerate(seg[["sv", "a"]].to_numpy()):
                    c = pl.core(x)
                    rows.append(np.r_[c, sv, a])
                    x = pl.step(x, np.array([sv, a]), 0.01)
                    if not np.all(np.isfinite(x)) or abs(pl.core(x)[6]) > 1.0:
                        break
                d = pd.DataFrame(rows, columns=["x", "y", "delta", "v", "yaw", "r", "beta", "sv", "a"])
                d["k"] = np.arange(len(d))
                d["plant"], d["a_lat"], d["mu"], d["seg"] = name, a_lat, mu, sidx
                d["spun"] = len(d) < len(seg)
                traj.append(d)
        print(name, "replayed")
    pd.concat(traj).to_csv(OUT / "replay.csv.gz", index=False)


def fit_stiffness(tr):
    """Least-squares cornering stiffness per axle from mu = 1 replay data (|alpha| < 0.05)."""
    p = ST
    L = p["lf"] + p["lr"]
    csf, csr = {}, {}
    for name, g in tr[tr.mu == 1.0].groupby("plant"):
        xf, yf, xr, yr = [], [], [], []
        for _, s in g.groupby(["a_lat", "seg"]):
            s = s[s.k >= WARM_S / 0.01]
            if len(s) < 10:
                continue
            v = s.v.to_numpy()
            r, beta, delta, a = s.r.to_numpy(), s.beta.to_numpy(), s.delta.to_numpy(), s.a.to_numpy()
            rd, bd = np.gradient(r, 0.01), np.gradient(beta, 0.01)
            Fy_sum = p["m"] * v * (bd + r)
            M = p["I"] * rd
            fyf = (M + p["lr"] * Fy_sum) / L
            fyr = (p["lf"] * Fy_sum - M) / L
            fzf, fzr = p["m"] * (9.81 * p["lr"] - a * p["h"]) / L, p["m"] * (9.81 * p["lf"] + a * p["h"]) / L
            af, ar = delta - beta - p["lf"] * r / v, -beta + p["lr"] * r / v
            ok = (np.abs(af) < 0.05) & (np.abs(ar) < 0.05) & (v > 1.0)
            xf.append((p["mu"] * fzf * af)[ok]), yf.append(fyf[ok])
            xr.append((p["mu"] * fzr * ar)[ok]), yr.append(fyr[ok])
        xf, yf, xr, yr = (np.concatenate(z) for z in (xf, yf, xr, yr))
        csf[name] = float(xf @ yf / (xf @ xf))
        csr[name] = float(xr @ yr / (xr @ xr))
    return csf, csr


def windows(tr, nom_by_plant):
    out = []
    H = [int(h / 0.01) for h in HOR]
    for (name, a_lat, mu, seg), s in tr.groupby(["plant", "a_lat", "mu", "seg"]):
        arr = s[["x", "y", "yaw", "beta", "r", "v", "delta", "a"]].to_numpy()
        nom = nom_by_plant[name]
        for k0 in range(int(WARM_S / 0.01), len(arr) - H[-1], int(STRIDE_S / 0.01)):
            c0 = arr[k0, :6]
            pred = nom.roll(c0, arr[k0:k0 + H[-1], 6], arr[k0:k0 + H[-1], 7])
            v0, r0 = arr[k0, 5], arr[k0, 4]
            ay0 = v0 * (r0 + (arr[k0 + 1, 3] - arr[k0 - 1, 3]) / 0.02)
            row = dict(plant=name, a_lat=a_lat, mu=mu, seg=seg, k0=k0, v0=v0, ay0=ay0, a0=arr[k0, 7],
                       excite=abs(ay0) / (9.81 * ST["mu"] * mu))
            for h, n in zip(HOR, H):
                tru, pr = arr[k0 + n], pred[n - 1]
                dpos = tru[:2] - pr[:2]
                ln = np.array([-np.sin(tru[2]), np.cos(tru[2])])
                row.update({f"pos_{h}": float(np.hypot(*dpos)), f"lat_{h}": float(abs(dpos @ ln)),
                            f"yaw_{h}": float(abs((tru[2] - pr[2] + np.pi) % (2 * np.pi) - np.pi)),
                            f"r_{h}": float(abs(tru[4] - pr[4])), f"beta_{h}": float(abs(tru[3] - pr[3])),
                            f"v_{h}": float(abs(tru[5] - pr[5]))})
            out.append(row)
    return pd.DataFrame(out)


def report():
    tr = pd.read_csv(OUT / "replay.csv.gz")
    csf, csr = fit_stiffness(tr)
    fit = pd.DataFrame(dict(C_Sf_fit=csf, C_Sr_fit=csr))
    fit["C_Sf_nominal"], fit["C_Sr_nominal"] = ST["C_Sf"], ST["C_Sr"]
    noms = {n: Nominal() for n in PLANT_DT}
    w0 = windows(tr, noms)
    w0["model"] = "nominal"
    w1 = windows(tr, {n: Nominal(csf[n], csr[n]) for n in PLANT_DT})
    w1["model"] = "refit"
    w = pd.concat([w0, w1])
    w.to_csv(OUT / "windows.csv.gz", index=False)
    w["exc_bin"] = pd.cut(w.excite, [0, 0.3, 0.6, 0.85, 10], labels=["<0.3", "0.3-0.6", "0.6-0.85", ">0.85"])
    w["braking"] = w.a0 < -1.0
    q = lambda s: s.quantile(0.9)  # noqa: E731
    q.__name__ = "p90"
    by_mu = w.groupby(["model", "plant", "mu"]).agg(n=("pos_0.4", "size"), pos04_med=("pos_0.4", "median"),
                                                    pos04_p90=("pos_0.4", q), lat04_med=("lat_0.4", "median"),
                                                    yaw04_med=("yaw_0.4", "median"), r04_med=("r_0.4", "median"),
                                                    beta04_med=("beta_0.4", "median"), pos10_med=("pos_1.0", "median"),
                                                    pos10_p90=("pos_1.0", q))
    by_exc = w.groupby(["model", "plant", "exc_bin"], observed=True).agg(n=("pos_0.4", "size"),
                                                                       pos04_med=("pos_0.4", "median"),
                                                                       pos04_p90=("pos_0.4", q),
                                                                       r04_med=("r_0.4", "median"))
    by_brk = w.groupby(["model", "plant", "braking"]).agg(n=("pos_0.4", "size"), pos04_med=("pos_0.4", "median"),
                                                         pos04_p90=("pos_0.4", q))
    spins = tr.groupby(["plant", "mu"]).apply(lambda d: d.groupby(["a_lat", "seg"]).spun.first().sum(),
                                             include_groups=False).rename("spun_segments")
    nseg = tr.groupby(["plant", "mu"]).apply(lambda d: d.groupby(["a_lat", "seg"]).ngroups,
                                            include_groups=False).rename("segments")
    pd.set_option("display.width", 200)
    with open(OUT / "report.txt", "w") as fh:
        fh.write("refit cornering stiffness (mu = 1 data):\n" + fit.round(3).to_string() + "\n\n")
        fh.write("open-loop replay spins / segments:\n" + pd.concat([spins, nseg], axis=1).to_string() + "\n\n")
        fh.write("errors by plant and mu (0.4 s and 1.0 s horizon):\n" + by_mu.round(4).to_string() + "\n\n")
        fh.write("0.4 s errors by excitation |a_y| / (mu g):\n" + by_exc.round(4).to_string() + "\n\n")
        fh.write("0.4 s errors, braking (a < -1) vs not:\n" + by_brk.round(4).to_string() + "\n")
    print(open(OUT / "report.txt").read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["record", "replay", "report"])
    a = ap.parse_args()
    {"record": record, "replay": replay, "report": report}[a.cmd]()
