"""Drive one lap with any controller (``pilot.control``) and measure it.

    track = Track(load_config(track="Austin"))
    result = run(track, make_controller("slip-mpc", track.cfg), mu_scale=0.6, start_s=standard_starts(track)[0])
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml

from .closedloop import LapSim, Scenario, Track, qualifies
from .sim import agent

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/phase1.yaml"
START_FRACS = (0.0, 1 / 3, 2 / 3)
STATE = ("x", "y", "delta", "v", "yaw", "yaw_rate", "slip")


def load_config(path=CONFIG, track: str | None = None) -> dict:
    cfg = yaml.safe_load(pathlib.Path(path).read_text())
    return {**cfg, "track": track} if track else cfg


def standard_starts(track: Track) -> list[float]:
    """The three standard start positions [m]: 0, 1/3 and 2/3 of the lap, each moved forward to the next point where
    the car runs straight at nearly constant speed for 5 m (docs/generalization_plan.md, Amendment 1)."""
    ref, sp = track.ref, track.cfg["speed_plan"]
    cap = sp["a_lat_cap"]
    v = track.plan(cap, None, sp["friction_ellipse"])
    ok = (v**2 * np.abs(ref.kappa) <= 0.25 * cap) & (np.abs(v * np.gradient(v, ref.ds)) <= 2.0)
    n = int(np.ceil(5.0 / ref.ds))
    ok = np.array([ok[(i + np.arange(n + 1)) % len(ok)].all() for i in range(len(ok))])
    if not ok.any():
        raise ValueError(f"{track.cfg['track']}: no straight long enough for a standard start; give start_s")
    i0 = [int(ref.idx(f * ref.length)) for f in START_FRACS]
    return [round(float(ref.s[(i + int(np.argmax(np.roll(ok, -i)))) % ref.n]), 3) for i in i0]


@dataclass
class Result:
    controller: str
    scenario: dict  # everything about the lap besides the controller and the config, true friction included
    metrics: dict
    log: pd.DataFrame  # one row per control interval (50 ms)
    end: dict  # the car when the lap ended (up to 50 ms after the last log row)
    cfg: dict


def run(track: Track, controller, a_lat=8.0, mu_scale=1.0, start_s=0.0, ey0=0.0, epsi0=0.0, dv0=0.0, goal_m=None,
        duration=None, disturb=None, stop=None) -> Result:
    """One lap from a steady cornering state (``pilot.trim``). ``a_lat``: requested lateral level of the speed plan, on
    top of the config's cap. ``ey0`` [m], ``epsi0`` [rad], ``dv0`` [m/s]: disturbance of the start state.
    ``goal_m``: distance to drive instead of one lap [m]. ``duration``: stop after this time [s], with outcome None if
    nothing ended the run before.
    ``disturb``, ``stop`` (``pilot.disturb``): called with the simulation at every control instant, before the controller.
    ``disturb`` returns the external push of the coming interval or None, ``stop`` whether to end the run here."""
    cfg = track.cfg
    sim = LapSim(track, Scenario(float(a_lat), float(mu_scale), float(start_s)), 0.0, cfg, ey0=ey0, epsi0=epsi0, dv0=dv0,
                 trim_init=True, controller=controller, goal_m=goal_m)
    n_max = float("inf") if duration is None else round(duration / sim.Ts)
    try:
        while not sim.done and sim.n_ctrl < n_max:
            push = None if disturb is None else disturb(sim)
            if sim.done or (stop is not None and stop(sim)):  # disturb may put the car somewhere that ends the run
                break
            sim.plan()
            sim.apply()
            sim.advance_interval(push)
        sm, log = sim.summary(), pd.DataFrame(sim.rows)
        if goal_m is not None:
            log["progress"] -= sim.progress0
        end = dict(t=sim.t, s=float(sim.s), progress=float(sim.progress - sim.progress0), e_y=float(sim.e_y), outcome=sim.outcome,
                   **dict(zip(STATE, map(float, agent(sim.env).state[:7]))))
    finally:
        sim.close()
    return Result(controller.name, dict(track=cfg["track"], a_lat=float(a_lat), mu_scale=float(mu_scale), start_s=float(start_s),
                                        ey0=ey0, epsi0=epsi0, dv0=dv0), _metrics(sm, log, sim, cfg), log, end, cfg)


def _metrics(sm, log, sim, cfg) -> dict:
    ok, reason = qualifies(sm, cfg["qualifying"])
    act, dc = np.array(sim.act_times) * 1e3, np.diff(log.delta_cmd.to_numpy())
    safe = (sm["outcome"] == "completed" and sm["off_track_steps"] == 0 and sm["solver_failures"] == 0
            and sm["max_ey"] <= cfg["qualifying"]["max_abs_ey_m"])
    return dict(
        outcome=sm["outcome"], safe=bool(safe), qualifying=bool(ok), status=reason,
        lap_time=sm["lap_time"], lap_time_ratio=sm["lap_time_ratio"], plan_lap_time=sm["plan_lap_time"],
        fail_s=sm["fail_s"], progress_frac=float(sm["progress_frac"]),
        max_ey=float(sm["max_ey"]), rms_ey=float(sm["rms_ey"]), off_track_steps=sm["off_track_steps"],
        vmax=float(log.v.max()), beta_max=float(log.slip.abs().max()),
        dsteer_rms=float(np.sqrt(np.mean(dc**2))) if len(dc) else None,
        solver_failures=sm["solver_failures"], solve_ms_median=sm["solve_ms_median"], solve_ms_p99=sm["solve_ms_p99"],
        step_ms_median=float(np.median(act)), step_ms_p99=float(np.percentile(act, 99)), step_ms_max=float(act.max()),
    )
