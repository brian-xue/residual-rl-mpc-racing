"""A trained policy without PyTorch: its weights in a NumPy file, evaluated in NumPy.

    policy = load("policies/arm-r-seed2.npz")
    action, _ = policy.predict(observation)     # what model.predict(observation, deterministic=True) of Stable-Baselines3 returns

``pilot.export_policy`` writes the files from Stable-Baselines3 archives. The actions differ from PyTorch's in the last digits of single precision, about
1e-7 where 1 is the full residual: the same formula, rounded in another order. Reading a file runs nothing that is in it, unlike reading an archive.

This module needs NumPy and nothing else (docs/inference.md).

    uv run python -m pilot.policy               # are the files in policies/ intact, and do they give the answers that Stable-Baselines3 gave?
"""

from __future__ import annotations

import hashlib
import io
import json
import pathlib
import sys
import zipfile
from types import SimpleNamespace

import numpy as np

from .checkpoints import EXPORTED, CheckpointError, find, manifest, sha256

FORMAT, VERSION = "pilot-policy", 1
TOLERANCE = 1e-5  # largest accepted difference between an action here and in Stable-Baselines3


class NumpyPolicy:
    """The deterministic actor: linear layers with tanh between them, in single precision. Keeps nothing from one call to the next."""

    def __init__(self, layers: list, meta: dict | None = None):
        """``layers``: [(weights, bias), ...], weights with one row per output."""
        *self.hidden, self.last = [(np.ascontiguousarray(w, np.float32), np.ascontiguousarray(b, np.float32)) for w, b in layers]
        self.meta = meta or {}
        self.observation_space = SimpleNamespace(shape=(layers[0][0].shape[1],))  # under the names that a model of Stable-Baselines3 has
        self.action_space = SimpleNamespace(shape=(layers[-1][0].shape[0],))

    def predict(self, obs, deterministic: bool = True):
        """(action, None) for one observation. All outputs of the network, each clipped to -1..1."""
        if not deterministic:
            raise ValueError("an exported policy has no exploration noise: deterministic=True only")
        x = np.asarray(obs, np.float32)
        if x.shape != self.observation_space.shape:
            raise ValueError(f"the policy takes one observation of shape {self.observation_space.shape}, not {x.shape}")
        for w, b in self.hidden:
            x = np.tanh(w @ x + b)
        w, b = self.last
        return np.minimum(np.maximum(w @ x + b, -1.0), 1.0), None


def _digest(meta: dict, arrays: dict) -> str:
    """SHA-256 of the description and of every number."""
    h = hashlib.sha256(json.dumps({k: v for k, v in meta.items() if k != "sha256"}, sort_keys=True).encode())
    for name, a in sorted(arrays.items()):
        h.update(f"{name} {a.dtype.str} {a.shape}".encode() + a.tobytes())
    return h.hexdigest()


def save(path, layers: list, about: dict) -> pathlib.Path:
    """``about``: what else is known (observation, action, interface, source). The same policy gives the same bytes."""
    path, arrays = pathlib.Path(path), {}
    for i, (w, b) in enumerate(layers):
        arrays[f"weights_{i}"], arrays[f"bias_{i}"] = np.ascontiguousarray(w, np.float32), np.ascontiguousarray(b, np.float32)
    meta = dict(format=FORMAT, version=VERSION, network=dict(sizes=[layers[0][0].shape[1], *(len(b) for _, b in layers)], activation="tanh", outputs="clipped to -1..1", dtype="float32"), **about)
    meta = json.loads(json.dumps(meta))
    meta["sha256"] = _digest(meta, arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez(f, meta=np.frombuffer(json.dumps(meta, indent=1).encode(), np.uint8), **arrays)
    return path


def is_exported(path) -> bool:
    """By the content, not the name: the archives of Stable-Baselines3 are zip files too. ``path``: a file, or an open one."""
    try:
        with zipfile.ZipFile(path) as z:
            return "meta.npy" in z.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


def load(path, data: bytes | None = None) -> NumpyPolicy:
    """Every reason not to use a file is a ``CheckpointError``: missing, damaged, changed, or in a format that this code does not know.
    ``data``: the content of the file, if it has been read already. This reads the file anew each time and keeps nothing."""
    path = pathlib.Path(path)
    if data is None and not path.is_file():
        raise CheckpointError(f"policy file {path} does not exist")
    try:
        with np.load(io.BytesIO(path.read_bytes() if data is None else data), allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files} if hasattr(f, "files") else {}
        meta = json.loads(arrays.pop("meta").tobytes()) if "meta" in arrays else None
    except Exception as e:  # whatever a damaged file leads to
        raise CheckpointError(f"cannot read {path} as an exported policy: {e}") from e
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not an exported policy. pilot.export_policy makes one from a Stable-Baselines3 archive")
    if meta.get("version") != VERSION:
        raise CheckpointError(f"{path} has version {meta.get('version')} of the format, this code reads version {VERSION}")
    if meta.get("sha256") != _digest(meta, arrays):
        raise CheckpointError(f"{path} is damaged or was changed: its content does not match its own SHA-256")
    net = meta["network"]
    sizes, n = net["sizes"], len(net["sizes"]) - 1
    want = {k: v for i in range(n) for k, v in ((f"weights_{i}", (sizes[i + 1], sizes[i])), (f"bias_{i}", (sizes[i + 1],)))}
    if net["activation"] != "tanh" or {k: a.shape for k, a in arrays.items()} != want or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in arrays.values()):
        raise CheckpointError(f"{path} does not hold the network that it describes: {net}")
    return NumpyPolicy([(arrays[f"weights_{i}"], arrays[f"bias_{i}"]) for i in range(n)], meta)


def check(directory=None) -> list[tuple[int, int, float]]:
    """(seed, observations, largest difference) of every released policy: its answers against those that Stable-Baselines3 gave to the same
    observations, recorded while driving."""
    m, folder = manifest("numpy"), pathlib.Path(directory or EXPORTED)
    file = folder / m["recorded"]["file"]
    if not file.is_file() or sha256(file) != m["recorded"]["sha256"]:
        raise CheckpointError(f"{file} is missing or was changed")
    out = []
    with np.load(file, allow_pickle=False) as rec:
        for e in m["checkpoints"]:
            policy, obs, want = load(find(e["seed"], directory, "numpy")), rec[f"observations_{e['seed']}"], rec[f"actions_{e['seed']}"]
            out.append((e["seed"], len(obs), float(max(np.abs(policy.predict(x)[0] - a).max() for x, a in zip(obs, want)))))
    return out


def main():
    try:
        res = check()
    except CheckpointError as err:
        sys.exit(f"error: {err}")
    for seed, n, off in res:
        print(f"seed {seed}: intact. {n} observations from driving, largest difference from Stable-Baselines3 {off:.1e} (accepted: {TOLERANCE:g})")
    sys.exit(any(not off <= TOLERANCE for *_, off in res))


if __name__ == "__main__":
    main()
