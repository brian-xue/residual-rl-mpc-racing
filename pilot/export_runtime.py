"""Build a versioned ST runtime with the full, locked research environment.

python -m pilot.export_runtime OUT --engine cython --native-dir PATH
python -m pilot.export_runtime OUT --engine jit

The Cython builder supplies two complete extension modules from this same
checkout. Numerical source is never transformed, sliced, or generated here.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

import numpy as np
from gymkhana.envs.dynamic_models import single_track as gym_st, utils
from gymkhana.envs.gymkhana_env import GKEnv
from gymkhana.envs.track.track import Track as Map
from gymkhana.envs.track.track_utils import find_track_dir

from . import checkpoints, constraints, single_track
from .runner import load_config
from .runtime import ROOT, SCHEMA, digest
from .session import setup

PIN = "220e956b42337531c3985464a332da0d8ff13b26"
MODULES = (
    "__init__",
    "checkpoints",
    "control",
    "fastmpc",
    "geometry",
    "inference",
    "mpc",
    "optin",
    "policy",
    "reference",
    "riccati",
    "runtime",
    "sim",
    "single_track",
    "tires",
    "track",
    "trim",
)
KERNELS = ("constraints", "riccati_core")


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()


def verify_sources():
    if md.version("gymkhana") != "1.2.0":
        raise ValueError("Export requires Gym-Khana 1.2.0")
    # These MIT-licensed functions have no independent evolution. Compare their
    # executable instructions, constants and references, ignoring paths and decorators.
    for actual, expected in (
        (constraints.accl_constraints, utils.accl_constraints.py_func),
        (constraints.steering_constraint, utils.steering_constraint.py_func),
        (constraints.upper_accel_limit, utils.upper_accel_limit.py_func),
        (single_track.vehicle_dynamics_st, gym_st.vehicle_dynamics_st),
    ):
        for key in ("co_code", "co_names", "co_consts", "co_varnames", "co_argcount"):
            if getattr(actual.__code__, key) != getattr(expected.__code__, key):
                raise ValueError(f"Gym-Khana mismatch in {actual.__name__}")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Export from a clean, committed research checkout")
    git("merge-base", "--is-ancestor", PIN, "HEAD")


def frozen_maps():
    known = {}
    for phase in ("phase2_v2", "phase2_step5"):
        data = json.loads((ROOT / "benchmarks" / phase / "manifest.json").read_bytes())
        known.update(data["maps"])
    for name in sorted(setup.tracks()):
        hashes = {key: sha for key, sha in known[name].items() if Path(key).suffix in (".png", ".yaml", ".csv")}
        folder = find_track_dir(name)
        found = {f.name: digest(f) for f in folder.iterdir() if f.suffix in (".png", ".yaml", ".csv")}
        if found != hashes:
            raise ValueError(f"Map files differ from research manifests for {name}")
        yield name, folder, hashes


def export(out: Path, engine: str, native_dir: Path | None):
    verify_sources()
    out.mkdir(parents=True)

    def copy(source: Path, target: str):
        dest = (out / target).resolve()
        if not dest.is_relative_to(out):
            raise ValueError(target)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)

    for name in MODULES:
        copy(ROOT / "pilot" / f"{name}.py", f"pilot/{name}.py")
    for name in KERNELS:
        if engine == "cython":
            if not native_dir:
                raise ValueError("--native-dir required for Cython")
            binary = name + sysconfig.get_config_var("EXT_SUFFIX")
            copy(native_dir / binary, f"pilot/{binary}")
        else:
            copy(ROOT / "pilot" / f"{name}.py", f"pilot/{name}.py")
    for name in (
        "LICENSE",
        "pilot/GYMKHANA-LICENSE",
        "benchmarks/phase2_v2/gates.csv",
        "baselines/phase1/checkpoints.json",
        "policies/manifest.json",
    ):
        copy(ROOT / name, name)
    for seed in range(3):
        policy = checkpoints.find(seed, backend="numpy")
        copy(policy, f"policies/{policy.name}")

    tracks, inputs = {}, {}
    for name, folder, hashes in frozen_maps():
        inputs[name] = hashes
        csv = f"{name}_centerline.csv"
        copy(folder / csv, f"maps/{name}/{csv}")
        raw = Map.from_track_name(name)
        c, r = raw.centerline, raw.raceline_regular
        np.savez_compressed(
            out / "maps" / name / "track.npz",
            shape=raw.occupancy_map.shape,
            occupied=np.packbits(raw.occupancy_map == 0),
            resolution=raw.spec.resolution,
            origin=raw.spec.origin,
            cx=c.xs,
            cy=c.ys,
            rx=r.xs,
            ry=r.ys,
            rs=r.ss,
        )
        lines = {line: setup.LINES[line] for line in setup.lines_of(name)}
        configs, starts = {}, {}
        for direction in setup.DIRECTIONS:
            configs[direction] = {}
            for line in lines:
                spec = setup.Setup(
                    track=name, direction=direction, line=line, plan="v8.4_a4_b4", mu_scale=1.0, controller="slip-mpc"
                )
                cfg = setup.config_of(spec)
                configs[direction][line] = cfg
                if path := cfg["reference"].get("line_file"):
                    copy(ROOT / path, path)
                if line == "L0":
                    starts[direction] = setup.starts_of(spec, setup.track_of(spec))[0]
        tracks[name] = dict(lines=lines, configs=configs, starts=starts)
        print(f"Exported {name}", flush=True)

    packages = ["numpy", "scipy", "osqp", "shapely"]
    if engine == "jit":
        packages.extend(["numba", "llvmlite"])
    data = dict(
        format="pilot-runtime",
        version=SCHEMA,
        pin=PIN,
        revision=git("rev-parse", "HEAD"),
        engine=engine,
        abi=sys.implementation.cache_tag,
        gymkhana=md.version("gymkhana"),
        versions={name: md.version(name) for name in packages},
        vehicle=GKEnv.f1tenth_vehicle_params(),
        config=load_config(),
        directions=setup.DIRECTIONS,
        tracks=tracks,
        inputs=inputs,
        files={str(p.relative_to(out)): digest(p) for p in out.rglob("*") if p.is_file()},
    )
    # Preserve insertion order inside the controller configuration.
    data["files"] = dict(sorted(data["files"].items()))
    (out / "runtime.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--engine", choices=("cython", "jit"), required=True)
    parser.add_argument("--native-dir", type=Path)
    args = parser.parse_args()
    export(args.out.resolve(), args.engine, args.native_dir)
