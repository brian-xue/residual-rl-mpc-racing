"""Find, verify and load the frozen Phase I policies listed in baselines/phase1/checkpoints.json.

A policy is looked up by seed in ``--checkpoint-dir`` if given, else in checkpoints/ and then in its original training
folder, and must match its SHA-256. An explicit ``--checkpoint`` path is used as it is. Nothing is ever substituted.
Checkpoints are Stable-Baselines3 archives, which contain pickled Python objects: load only files you trust.

    uv run python -m pilot.checkpoints                       # which policies are here, and are they intact?
    uv run python -m pilot.checkpoints --download URL        # fetch <URL>/<asset name> into checkpoints/ and verify
    uv run python -m pilot.checkpoints --export DIR          # copy the verified files under their asset names
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "baselines/phase1/checkpoints.json"
LOCAL = ROOT / "checkpoints"


class CheckpointError(RuntimeError):
    """The requested policy is missing, altered or does not fit the controller."""


def manifest() -> dict:
    return json.loads(MANIFEST.read_text())


def entry(seed: int) -> dict:
    for e in manifest()["checkpoints"]:
        if e["seed"] == seed:
            return e
    raise CheckpointError(f"no Phase I policy with seed {seed}; available seeds: {[e['seed'] for e in manifest()['checkpoints']]}")


def sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def find(seed: int | None = None, directory=None) -> pathlib.Path:
    """Verified local path of a Phase I policy (default: the recommended seed)."""
    e = entry(manifest()["default_seed"] if seed is None else seed)
    places = [pathlib.Path(directory) / e["asset"]] if directory else [LOCAL / e["asset"], ROOT / e["original_path"]]
    path = next((p for p in places if p.is_file()), None)
    if path is None:
        raise CheckpointError(f"policy seed {e['seed']} not found; looked for " + " and ".join(map(str, places))
                              + ". See 'Get the policy' in docs/reproducing.md. No other controller was used instead.")
    if sha256(path) != e["sha256"]:
        raise CheckpointError(f"{path} does not match the SHA-256 of policy seed {e['seed']} in {MANIFEST.name}")
    return path


def identify(path) -> dict:
    """What is known about a checkpoint file; for logs and telemetry (no absolute path)."""
    h = sha256(path)
    known = next((e for e in manifest()["checkpoints"] if e["sha256"] == h), None)
    return dict(file=pathlib.Path(path).name, sha256=h, phase1_seed=known["seed"] if known else None)


def check_compatible(path, rc: dict):
    """Load the policy and compare its input and output sizes with the config's ``residual`` block."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint {path} does not exist")
    if not zipfile.is_zipfile(path):
        raise CheckpointError(f"checkpoint {path} is not a Stable-Baselines3 .zip archive")
    from .residual_env import ObsExtras, ResidualPolicy, obs_dim, residual_opts

    try:
        model = ResidualPolicy.from_rc(str(path), rc)().model
    except Exception as e:
        raise CheckpointError(f"cannot load {path} as a PPO policy: {e}") from e
    ra = float(rc.get("accel_r_max", 0.0))
    want = (obs_dim(ra, rc.get("obs_wall_clearance", False)) + ObsExtras(residual_opts(rc)).dim,), (2 if ra > 0 else 1,)
    got = tuple(model.observation_space.shape), tuple(model.action_space.shape)
    if got != want:
        raise CheckpointError(f"{path} does not fit this controller: (inputs, outputs) = {got}, expected {want}")


def download(base_url: str, directory=LOCAL, seeds=None):
    """Fetch policies from ``<base_url>/<asset>``; a file is kept only if its SHA-256 matches."""
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for e in manifest()["checkpoints"]:
        if seeds and e["seed"] not in seeds:
            continue
        dst, tmp = directory / e["asset"], directory / (e["asset"] + ".part")
        if dst.is_file() and sha256(dst) == e["sha256"]:
            print(f"seed {e['seed']}: already here")
            continue
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}/{e['asset']}", timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            if sha256(tmp) != e["sha256"]:
                raise CheckpointError(f"{e['asset']}: downloaded file does not match its SHA-256; not kept")
            os.replace(tmp, dst)
        except OSError as err:
            raise CheckpointError(f"could not download {e['asset']} from {base_url}: {err}") from err
        finally:
            tmp.unlink(missing_ok=True)
        print(f"seed {e['seed']}: downloaded to {dst}")


def main():
    ap = argparse.ArgumentParser(description="Check, download or export the frozen Phase I policies.")
    ap.add_argument("--checkpoint-dir", help="folder to look in (default: checkpoints/, then the training folders)")
    ap.add_argument("--download", metavar="URL", help="base address of the release files, for example https://github.com/brian-xue/residual-rl-mpc-racing/releases/download/v1.0.0")
    ap.add_argument("--export", metavar="DIR", help="copy the verified files to DIR under their release names")
    ap.add_argument("--seed", type=int, nargs="+", help="only these seeds")
    a = ap.parse_args()
    if a.download:
        try:
            download(a.download, a.checkpoint_dir or LOCAL, a.seed)
        except CheckpointError as err:
            sys.exit(f"error: {err}")
    missing = 0
    for e in manifest()["checkpoints"]:
        if a.seed and e["seed"] not in a.seed:
            continue
        try:
            p = find(e["seed"], a.checkpoint_dir)
            print(f"seed {e['seed']}: ok       {p}")
            if a.export:
                pathlib.Path(a.export).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, pathlib.Path(a.export) / e["asset"])
        except CheckpointError as err:
            missing += 1
            print(f"seed {e['seed']}: MISSING  {err}")
    sys.exit(bool(missing))


if __name__ == "__main__":
    main()
