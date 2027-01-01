"""Read-only pilot runtime v1. Research checkouts have no runtime.json."""

from __future__ import annotations

import copy
import hashlib
import importlib.machinery
import importlib.metadata
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "runtime.json"
SCHEMA = 1


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Runtime:
    def __init__(self, root: Path):
        self.root = root
        manifest = root / "runtime.json"
        data = json.loads(manifest.read_bytes())
        if data["format"] != "pilot-runtime" or data["version"] != SCHEMA:
            raise ValueError("Incompatible pilot export")
        self.engine = data["engine"]
        if self.engine not in ("jit", "cython") or data["abi"] != sys.implementation.cache_tag:
            raise ValueError("Incompatible pilot engine or Python ABI")
        versions = data["versions"]
        required = {"numpy", "scipy", "osqp", "shapely"}
        if self.engine == "jit":
            required.update(("numba", "llvmlite"))
        if not required.issubset(versions):
            raise ValueError("Missing package versions in pilot export")
        for name, expected in versions.items():
            if importlib.metadata.version(name) != expected:
                raise ValueError(f"Expected {name} {expected}")
        self.software = dict(
            versions,
            racing=data["pin"],
            export=data["revision"],
            engine=self.engine,
            gymkhana=data["gymkhana"],
            runtime=digest(manifest),
        )
        self.vehicle, self.config = data["vehicle"], data["config"]
        self.tracks, self.directions = data["tracks"], tuple(data["directions"])
        if len(self.tracks) != 22 or self.directions != ("forward", "reverse"):
            raise ValueError("Incomplete track catalog")
        files = data["files"]
        for name, expected in files.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or digest(path) != expected:
                raise ValueError(f"Invalid runtime file {name}")
        for track, spec in self.tracks.items():
            if (not track.isalnum() or f"maps/{track}/track.npz" not in files
                    or f"maps/{track}/{track}_centerline.csv" not in files or "L0" not in spec["lines"]):
                raise ValueError(f"Invalid track {track}")
            for direction in self.directions:
                if set(spec["configs"][direction]) != set(spec["lines"]) or direction not in spec["starts"]:
                    raise ValueError(f"Incomplete layout {track} {direction}")
                for cfg in spec["configs"][direction].values():
                    line = cfg["reference"].get("line_file")
                    if cfg["track"] != track or (line and line not in files):
                        raise ValueError(f"Invalid layout {track} {direction}")

    @staticmethod
    def require_native(module):
        if not any(module.__file__.endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES):
            raise ImportError(f"Expected a compiled {module.__name__}")

    def config_of(self, name, direction, line):
        # Callers can tune their own copy without changing the next driver.
        return copy.deepcopy(self.tracks[name]["configs"][direction][line])

    def map_dir(self, name):
        if name not in self.tracks:
            raise ValueError(f"Unknown map {name}")
        return self.root / "maps" / name

    def load_track(self, name):
        """Only raw inputs. The shared Track class still computes walls, geometry, reference and plans."""
        import numpy as np

        with np.load(self.map_dir(name) / "track.npz", allow_pickle=False) as z:
            shape = tuple(z["shape"])
            occupied = np.unpackbits(z["occupied"], count=int(np.prod(shape))).reshape(shape)
            return SimpleNamespace(
                occupancy_map=1 - occupied,
                spec=SimpleNamespace(resolution=float(z["resolution"]), origin=z["origin"]),
                centerline=SimpleNamespace(xs=z["cx"], ys=z["cy"]),
                raceline_regular=SimpleNamespace(xs=z["rx"], ys=z["ry"], ss=z["rs"]),
            )


runtime = Runtime(ROOT) if MANIFEST.is_file() else None
