"""Austin from s = 150 m starts mid-corner; run_lap places the car with zero steering and yaw rate and it hits the wall within
0.3 s under every controller. The same laps with LapSim's steady cornering start (added after the confirmation run).

    .venv/bin/python results/analysis/cap_retrain/accel_limiter_start150.py
"""

from concurrent.futures import ProcessPoolExecutor

import accel_limiter as L

from pilot.closedloop import LapSim, Scenario
from pilot.residual_env import ResidualPolicy


def lap(job):
    ctrl, mode, mu = job
    cfg, tk = L.track("Austin", "base", 8.0)
    pol = None
    if ctrl != "SE":
        pol = L.Limited(ResidualPolicy.from_rc(str(L._sel(L.D / ctrl)), cfg["residual"]), mode)()
        pol.reset()
    sim = LapSim(tk, Scenario(8.0, mu, 150.0, L.V84 if mode.startswith("v84") else None), 0.0, cfg, steady_init=True)
    while not sim.done:
        sim.plan()
        sim.apply(*(pol(sim) if pol else (0.0, 0.0)))
        sim.advance_interval()
    sim.close()
    return f"{ctrl:5} {mode:10} mu {mu:.2f} {sim.outcome:15} t {sim.t:6.2f} s_end {sim.s:6.1f} max|e_y| {sim.summary()['max_ey']:.3f} off {sim.n_off}"


if __name__ == "__main__":
    arms = [("SE", "base"), ("SE", "v84")] + [(f"R/s{k}", m) for k in range(3) for m in ("base+steer", "v84+steer")]
    with ProcessPoolExecutor(8) as ex:
        txt = "\n".join(ex.map(lap, [(*a, mu) for a in arms for mu in (0.6, 0.65, 0.75, 0.95)])) + "\n"
    (L.OUT / "accel_limiter_start150.txt").write_text(txt)
    print(txt)
