"""Shared runner of docs/generalization_plan.md: fixed planner (cap 4.939, top speed 8.4), steering-only residual, trim starts.

A job is a dict: arm, track, a_lat, mu_scale, start_s, init ("zero" | "kin" | "trim"), ey0, epsi0, dv0, dur (None = a whole lap).
Arms: "SE" (published SlipMPC), "SE:<name>" (weights from candidates.csv), "R/s0" (frozen residual on SE),
"R/s0:<name>" (the same residual on retuned weights), "P/<run>" (a retrained policy, Experiment 4).
"""

from __future__ import annotations

import copy
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # 8 processes, one thread each
    os.environ.setdefault(_k, "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pilot.closedloop import LapSim, Scenario, Track  # noqa: E402
from pilot.residual_env import ResidualPolicy  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/pilot_st_pacejka_slip_res_cap.yaml"))
CFG["speed_plan"]["v_cap"] = 8.4
CAP = CFG["speed_plan"]["a_lat_cap"]
D = ROOT / "results_st_pacejka/slip_rl"
SEEN = ("Austin", "Catalunya", "Silverstone", "Spielberg")
VAL = ("BrandsHatch", "Monza", "Oschersleben", "Sakhir", "Spa", "Zandvoort")
TEST = ("Budapest", "Hockenheim", "Melbourne", "MexicoCity", "MoscowRaceway", "Nuerburgring", "SaoPaulo", "Sepang", "Sochi", "YasMarina")
FREEZE = OUT / "freeze.json"
FRACS = (0.0, 1 / 3, 2 / 3)
MAIN = [(8.0, m) for m in (0.6, 0.65, 0.8, 1.0)] + [(4.0, 0.6)]
STRESS = [(8.0, 0.55)]
SEEDS = (0, 1, 2)
KEY = ["track", "a_lat", "mu_scale", "start_s"]
JOB = ["arm", "track", "a_lat", "mu_scale", "start_s", "init", "ey0", "epsi0", "dv0", "dur"]
MPC_KEYS = ("q_y", "q_psi", "r_du", "q_terminal")
GEO = pd.read_csv(OUT / "geometry.csv").set_index("track")
_T: dict = {}


def track(name):
    if name in TEST and not FREEZE.exists():
        raise RuntimeError(f"{name} is a test track: freeze every choice first")
    if name not in _T:
        cfg = {**copy.deepcopy(CFG), "track": name}
        _T[name] = cfg, Track(cfg)
    return _T[name]


def job(arm, track, a_lat, mu, s, init="trim", ey0=0.0, epsi0=0.0, dv0=0.0, dur=0.0):
    return dict(zip(JOB, (arm, track, float(a_lat), float(mu), round(float(s), 3), init, ey0, epsi0, dv0, dur)))


def allowed(t):
    """Amendment 1: reference points where a nominal start may be placed (straight and nearly constant speed for 5 m)."""
    tk = track(t)[1]
    v, ds = tk.plan(CAP, None, True), tk.ref.ds
    ok = (v**2 * np.abs(tk.ref.kappa) <= 0.25 * CAP) & (np.abs(v * np.gradient(v, ds)) <= 2.0)
    n = int(np.ceil(5.0 / ds))
    return np.array([ok[(i + np.arange(n + 1)) % len(ok)].all() for i in range(len(ok))])


_S: dict = {}


def starts(t):
    if t not in _S:
        tk, ok = track(t)[1], allowed(t)
        i0 = [int(tk.ref.idx(f * tk.ref.length)) for f in FRACS]
        _S[t] = [float(tk.ref.s[(i + int(np.argmax(np.roll(ok, -i)))) % tk.ref.n]) for i in i0]
    return _S[t]


def cells(tracks, conds=MAIN + STRESS, n_starts=3):
    return [(t, a, m, s) for t in tracks for a, m in conds for s in starts(t)[:n_starts]]


def weights(cfg, name):
    w = pd.read_csv(OUT / "candidates.csv").set_index("name").loc[name]
    cfg = copy.deepcopy(cfg)
    for k, v in w.items():
        (cfg["mpc"] if k in MPC_KEYS else cfg["longitudinal"]["slip_mpc"])[k] = float(v)
    return cfg


class Steer:
    """Steering residual only: a_res = 0, and the policy observes 0 as its previous acceleration residual."""

    def __init__(self, g):
        self.g = g

    def __call__(self, sim):
        out = self.g(sim)
        if not isinstance(out, tuple):
            return out
        self.g.prev_a = 0.0
        return out[0]


def policy(arm):
    if arm.startswith("SE"):
        return None
    if arm.startswith("P/"):
        d = ROOT / "results_st_pacejka/generalization" / arm[2:]
        rc = yaml.safe_load(open(d / "train_config.yaml"))["residual"]
    else:
        d, rc = D / arm.split(":")[0], CFG["residual"]
    g = ResidualPolicy.from_rc(str(d / (d / "protocol_selected.txt").read_text().strip()), rc)()
    g.reset()
    return Steer(g)


def drive(j, trace=False):
    cfg, tk = track(j["track"])
    if ":" in j["arm"]:
        cfg = weights(cfg, j["arm"].split(":")[1])
    pol = policy(j["arm"])
    sim = LapSim(tk, Scenario(j["a_lat"], j["mu_scale"], j["start_s"]), 0.0, cfg, residual_logged=True, ey0=j["ey0"], epsi0=j["epsi0"],
                 dv0=j["dv0"], steady_init=j["init"] == "kin", trim_init=j["init"] == "trim")
    n = int(round(j["dur"] / sim.Ts)) if j["dur"] else 10**9
    while not sim.done and sim.n_ctrl < n:
        sim.plan()
        sim.apply(pol(sim) if pol else 0.0)
        sim.advance_interval()
    sm = sim.summary()
    sim.close()
    tr = pd.DataFrame(sim.rows)
    v, kap = tr.v.to_numpy(), np.abs(tr.kappa.to_numpy())
    lat = v**2 * kap / CAP
    dc = np.diff(tr.delta_cmd.to_numpy())
    row = {**j, "outcome": sim.outcome or "running", "lap_time": sm["lap_time"], "off": sim.n_off, "fails": sim.n_fail, "max_ey": sm["max_ey"],
           "rms_ey": sm["rms_ey"], "end_ey": sim.e_y, "fail_s": sim.s if sim.outcome in ("wall_collision", "spin", "timeout") else np.nan,
           "t_end": sim.t, "t_plan": sim.plan_lap_time, "n": len(tr), "lat_viol": int((lat > 1.05).sum()), "lat_peak": lat.max(), "vmax": v.max(),
           "mean_v": v.mean(), "mean_dv": float((tr.v - tr.v_plan).mean()), "beta_max": float(tr.slip.abs().max()), "dsteer_rms": float(np.sqrt(np.mean(dc**2))) if len(dc) else np.nan,
           "res_abs": float(tr.delta_res.abs().mean()), "res_mean": float(tr.delta_res.mean()), "solve_p99": sm["solve_ms_p99"]}
    return (row, tr) if trace else row


def safe(d):
    ok = (d.off == 0) & (d.fails == 0) & (d.max_ey <= 0.5)
    return ok & np.where(d.dur > 0, d.outcome.isin(["running", "completed"]), d.outcome == "completed")


def _keys(d):
    return list(map(tuple, d[JOB].fillna(0.0).to_numpy().tolist()))


def _many(js):
    return [drive(j) for j in js]


def _chunks(todo, workers):
    """Same-track batches: a worker then builds few Tracks (map, walls, reference), which costs as much as a short run."""
    size = max(1, min(24, len(todo) // (3 * workers)))
    out = []
    for t in sorted({j["track"] for j in todo}):
        js = [j for j in todo if j["track"] == t]
        out += [js[i:i + size] for i in range(0, len(js), size)]
    return out


def run(jobs, csv, workers=8):
    """Resumable; returns the full table of these jobs."""
    done = set(_keys(pd.read_csv(csv))) if csv.exists() else set()
    todo = [j for j in jobs if tuple(j[k] for k in JOB) not in done]
    print(f"{csv.name}: {len(todo)} of {len(jobs)} to run", flush=True)
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            for f in as_completed([ex.submit(_many, c) for c in _chunks(todo, workers)]):
                pd.DataFrame(f.result()).to_csv(csv, mode="a", header=not csv.exists(), index=False)
    d = pd.read_csv(csv)
    want = {tuple(j[k] for k in JOB) for j in jobs}
    d = d[[k in want for k in _keys(d)]].reset_index(drop=True)
    assert len(d) == len(want), (len(d), len(want))
    return d
