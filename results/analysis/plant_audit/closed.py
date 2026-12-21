"""Vehicle-model audit, part D: can the existing S-E stack drive the candidate plants closed loop, unchanged?

    uv run python results/analysis/plant_audit/closed.py

Nothing in pilot/ is changed. A LapSim is built as usual (S-E: configs/pilot_st_pacejka_slip_res.yaml, Python
kernel) on its own env, then the env's simulator is swapped for a stand-in that integrates the chosen plant and shows
the controller the 7-element core state [x, y, delta, v, yaw, r, beta] (MB's own state vector has v_x at index 3
and the ROLL angle at index 6, so the stack cannot read it directly). The stand-in keeps Gym-Khana's 2-step
steering FIFO. Plant "st_pac" through the stand-in is the harness check: it must reproduce the normal lap.

Grid: Austin, a_lat {4, 5, 6, 7}, mu/mu0 {1.0, 0.8, 0.6}, start 0. Writes closed/laps.csv and closed/report.txt.
"""

from __future__ import annotations

import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

OUT = pathlib.Path(__file__).resolve().parent / "closed"
OUT.mkdir(exist_ok=True)
DT = {"st_pac": 0.01, "std": 0.001, "mb": 0.0005, "mb_sttire": 0.0005}
CFG = ROOT / "configs/pilot_st_pacejka_slip_res.yaml"


class _Agent:
    def __init__(self, sim):
        self._s = sim

    @property
    def state(self):
        return self._s.core


class FakeSim:
    def __init__(self, plant, core0, fifo=2):
        self.pl = plant
        self.x = plant.init(np.asarray(core0, float))
        self.core = plant.core(self.x)
        self.buf, self.fifo = [], fifo
        self.agents = [_Agent(self)]

    def step(self, u):
        sv, a = float(u[0][0]), float(u[0][1])
        if len(self.buf) < self.fifo:
            steer = 0.0
        else:
            steer = self.buf.pop()
        self.buf.insert(0, sv)
        self.x = self.pl.step(self.x, np.array([steer, a]), 0.01)
        c = self.pl.core(self.x)
        c[4] %= 2 * np.pi
        self.core = c


_W = {}


def _init():
    from pilot.closedloop import Track
    cfg = yaml.safe_load(open(CFG))
    cfg["kernel"] = "python"
    _W["cfg"], _W["track"] = cfg, Track(cfg)


def run(job):
    from pilot.closedloop import LapSim, Scenario, qualifies
    from pilot.sim import make_env

    from plants import Plant
    plant, a_lat, mu, native = job
    cfg, track = _W["cfg"], _W["track"]
    env = make_env(cfg["track"], mu, cfg["steer_mode"], cfg["dt"], max_steps=10**7)
    ls = LapSim(track, Scenario(a_lat, mu, 0.0), 0.0, cfg, log=True, env=env)
    if not native:
        fs = FakeSim(Plant(plant, mu, DT[plant]), ls.st)
        ls._sim = env.sim = fs
        ls.st = fs.core
    while not ls.done:
        ls.plan()
        ls.apply()
        ls.advance_interval()
    summ = ls.summary()
    tr = pd.DataFrame(ls.rows)
    q, status = qualifies(summ, cfg["qualifying"])
    d = np.diff(tr.delta_cmd.to_numpy()) / cfg["mpc"]["Ts"] if len(tr) > 2 else np.array([np.nan])
    return dict(plant=plant if not native else "st_pac(native)", a_lat=a_lat, mu=mu, outcome=summ["outcome"],
                status=status, qualifying=bool(q), lap_time_ratio=summ.get("lap_time_ratio", np.nan),
                max_abs_ey=summ["max_ey"], off_steps=summ["off_track_steps"],
                progress_frac=summ["progress_frac"],
                steer_jitter=float(np.sqrt(np.nanmean(d**2))), max_abs_beta=float(tr.slip.abs().max()))


def main():
    jobs = [("st_pac", a, m, True) for a in (4.0, 5.0, 6.0, 7.0) for m in (1.0, 0.8, 0.6)]
    jobs += [(p, a, m, False) for p in DT for a in (4.0, 5.0, 6.0, 7.0) for m in (1.0, 0.8, 0.6)]
    with ProcessPoolExecutor(8, initializer=_init) as ex:
        rows = list(ex.map(run, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "laps.csv", index=False)
    pd.set_option("display.width", 200)
    tab = df.pivot_table(index=["plant", "mu"], columns="a_lat", values="outcome", aggfunc="first")
    qual = df.groupby("plant").qualifying.sum()
    with open(OUT / "report.txt", "w") as fh:
        fh.write(df.round(3).to_string(index=False) + "\n\n" + tab.to_string() + "\n\nqualifying laps of 12:\n"
                 + qual.to_string() + "\n")
    print(open(OUT / "report.txt").read())


if __name__ == "__main__":
    main()
