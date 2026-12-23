"""Save a lap to disk and read it back: NAME.csv.gz (one row per 50 ms) + NAME.json (metadata).

Everything is computed after the lap from the log the simulation keeps anyway. ``COLUMNS`` documents every column; the
same table is written into the metadata, so a file explains itself. Columns are grouped by who may see them:

    measured    the controller's Observation           plan      reference line and speed plan at the car
    controller  what the controller computed           actuator  what the vehicle was given
    truth       simulator only: true friction, tire forces. Never available to a controller
"""

from __future__ import annotations

import gzip
import importlib.metadata
import json
import pathlib
import subprocess
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .sim import set_plant, vehicle_params
from .tires import accl_constraints, axle_forces

FORMAT, VERSION = "pilot-telemetry", 1
COLUMNS = {  # name: (group, unit, meaning)
    "t": ("measured", "s", "simulation time since the start of the lap"),
    "s": ("measured", "m", "position along the reference line, 0 to its length"),
    "progress": ("measured", "m", "distance covered along the line since the start"),
    "x": ("measured", "m", "centre of gravity, map frame"),
    "y": ("measured", "m", "centre of gravity, map frame"),
    "yaw": ("measured", "rad", "heading of the body, map frame"),
    "v": ("measured", "m/s", "speed of the centre of gravity"),
    "v_long": ("measured", "m/s", "velocity along the body axis, v cos(slip)"),
    "v_lat": ("measured", "m/s", "velocity to the left of the body axis, v sin(slip)"),
    "slip": ("measured", "rad", "sideslip angle at the centre of gravity"),
    "yaw_rate": ("measured", "rad/s", "yaw rate"),
    "delta": ("measured", "rad", "actual steering angle"),
    "e_y": ("measured", "m", "lateral error, positive left of the line"),
    "e_psi": ("measured", "rad", "yaw minus the heading of the line"),
    "x_ref": ("plan", "m", "nearest point of the reference line"),
    "y_ref": ("plan", "m", "nearest point of the reference line"),
    "kappa": ("plan", "1/m", "curvature of the line, positive to the left"),
    "v_plan": ("plan", "m/s", "planned speed"),
    "delta_mpc": ("controller", "rad", "steering chosen by the MPC"),
    "a_mpc": ("controller", "m/s^2", "acceleration chosen by the MPC"),
    "delta_res": ("controller", "rad", "learned steering residual"),
    "a_res": ("controller", "m/s^2", "learned acceleration residual (0 in Phase I)"),
    "accel_cmd": ("controller", "m/s^2", "acceleration command before limits"),
    "slack_max": ("controller", "rad", "largest violation of the MPC's soft slip limits over its horizon"),
    "solver_ok": ("controller", "", "the MPC's solver succeeded"),
    "solve_ms": ("controller", "ms", "solver time"),
    "act_ms": ("controller", "ms", "time of the whole controller step"),
    "delta_cmd": ("actuator", "rad", "steering target after the angle limit; the servo follows it with a rate limit and delay"),
    "accel_applied": ("actuator", "m/s^2", "acceleration after the vehicle's limits, before tire saturation"),
    "tires_in": ("truth", "", "tires on the legal track, 0 to 4"),
    "fy_front": ("truth", "N", "lateral force of the front axle"),
    "fy_rear": ("truth", "N", "lateral force of the rear axle"),
    "tire_use_front": ("truth", "", "front axle force / its friction limit, 0 to 1"),
    "tire_use_rear": ("truth", "", "rear axle force / its friction limit, 0 to 1"),
}


@dataclass
class Telemetry:
    data: pd.DataFrame
    meta: dict


def _git() -> dict:
    root = pathlib.Path(__file__).resolve().parents[1]
    try:
        r = [subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, check=True).stdout.strip()
             for a in (["rev-parse", "HEAD"], ["status", "--porcelain", "--untracked-files=no"])]
        return dict(commit=r[0], modified=bool(r[1]))
    except (OSError, subprocess.CalledProcessError):
        return dict(commit=None, modified=None)


def versions() -> dict:
    out = {}
    for p in ("gymkhana", "gymnasium", "numpy", "osqp", "scipy", "shapely", "stable-baselines3", "torch", "pilot-core"):
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def from_result(result, track, checkpoint: dict | None = None) -> Telemetry:
    """``result``: ``pilot.runner.Result``; ``checkpoint``: ``pilot.checkpoints.identify(path)`` for a learned controller."""
    d = result.log.rename(columns={"n_tires_in": "tires_in"}).copy()
    d["v_long"], d["v_lat"] = d.v * np.cos(d.slip), d.v * np.sin(d.slip)
    ref = np.array([track.ref.pose_at(s)[:2] for s in d.s])
    d["x_ref"], d["y_ref"] = ref[:, 0], ref[:, 1]
    set_plant(result.cfg["model"], result.cfg["tire"])
    p = vehicle_params(result.scenario["mu_scale"])
    rows = []
    for r in d.itertuples():
        req = float(np.clip(r.accel_cmd, -p["a_max"], p["a_max"]))
        a = accl_constraints(r.v, req, p["v_switch"], p["a_max"], p["v_min"], p["v_max"])
        f = axle_forces(np.array([r.x, r.y, r.delta, max(r.v, 0.5), r.yaw, r.yaw_rate, r.slip]), a, p, p["tire_model"])
        use = [np.hypot(fx, fy) / (p["mu"] * fz) if fz > 0 else 0.0 for fx, fy, fz in
               ((f["fxf"], f["fyf"], f["fzf"]), (f["fxr"], f["fyr"], f["fzr"]))]
        rows.append((a, f["fyf"], f["fyr"], *use))
    d[["accel_applied", "fy_front", "fy_rear", "tire_use_front", "tire_use_rear"]] = rows
    cols = [c for c in COLUMNS if c in d]
    extra = [c for c in d if c not in COLUMNS and c not in ("delta_ff",)]  # diagnostics of other controllers
    meta = dict(
        format=FORMAT, version=VERSION, controller=result.controller, checkpoint=checkpoint,
        interval_s=result.cfg["mpc"]["Ts"], scenario=result.scenario, metrics=result.metrics, end=result.end,
        vehicle=dict(length=p["length"], width=p["width"], wheelbase=p["lf"] + p["lr"]), config=result.cfg,
        columns={c: dict(zip(("group", "unit", "meaning"), COLUMNS.get(c, ("controller", "", "controller diagnostic")))) for c in cols + extra},
        privileged=dict(note="scenario.mu_scale and the truth columns are simulator-only", mu=p["mu"]),
        source=_git(), versions=versions(),
    )
    return Telemetry(d[cols + extra], meta)


def _paths(path):
    path = pathlib.Path(path)
    stem = path.name.removesuffix(".csv.gz").removesuffix(".json")
    return path.with_name(stem + ".csv.gz"), path.with_name(stem + ".json")


def save(tel: Telemetry, path) -> pathlib.Path:
    data, meta = _paths(path)
    data.parent.mkdir(parents=True, exist_ok=True)
    with open(data, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as f:  # same lap, same bytes
        f.write(tel.data.to_csv(index=False).encode())
    meta.write_text(json.dumps(tel.meta, indent=1, default=lambda o: o.item()) + "\n")
    return data


def load(path) -> Telemetry:
    data, meta = _paths(path)
    m = json.loads(meta.read_text())
    if m.get("format") != FORMAT or m.get("version") != VERSION:
        raise ValueError(f"{meta} is not a {FORMAT} version {VERSION} file")
    return Telemetry(pd.read_csv(data, float_precision="round_trip"), m)
