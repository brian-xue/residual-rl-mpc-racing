"""Find, verify and load the frozen Phase I policies listed in baselines/phase1/checkpoints.json.

A policy is looked up by seed in ``--checkpoint-dir`` if given, else in checkpoints/ and then in its original training
folder, and must match its SHA-256. An explicit ``--checkpoint`` path is used as it is. Nothing is ever substituted.
Checkpoints are Stable-Baselines3 archives, which contain pickled Python objects: load only files you trust.

The same policies are in policies/ as NumPy files (``pilot.policy``), listed in policies/manifest.json: ``find(seed, backend="numpy")``.

    uv run python -m pilot.checkpoints                       # which policies are here, and are they intact?
    uv run python -m pilot.checkpoints --download URL        # fetch <URL>/<asset name> into checkpoints/ and verify
    uv run python -m pilot.checkpoints --export DIR          # copy the verified files under their asset names
    uv run python -m pilot.checkpoints --backend numpy       # the same for the NumPy files
"""

from __future__ import annotations

import argparse
import hashlib
import io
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
EXPORTED = ROOT / "policies"


class CheckpointError(RuntimeError):
    """The requested policy is missing, altered or does not fit the controller."""


def manifest(backend: str = "sb3") -> dict:
    """The released policies, as archives of Stable-Baselines3 or as NumPy files."""
    return json.loads({"sb3": MANIFEST, "numpy": EXPORTED / "manifest.json"}[backend].read_text())


def entry(seed: int, backend: str = "sb3") -> dict:
    known = manifest(backend)["checkpoints"]
    for e in known:
        if e["seed"] == seed:
            return e
    raise CheckpointError(f"no Phase I policy with seed {seed}; available seeds: {[e['seed'] for e in known]}")


def sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def find(seed: int | None = None, directory=None, backend: str = "sb3") -> pathlib.Path:
    """Verified local path of a Phase I policy (default: the recommended seed), as the file that ``backend`` evaluates."""
    e = entry(manifest(backend)["default_seed"] if seed is None else seed, backend)
    places = [pathlib.Path(directory) / e["asset"]] if directory else [EXPORTED / e["asset"]] if backend == "numpy" else [LOCAL / e["asset"], ROOT / e["original_path"]]
    path = next((p for p in places if p.is_file()), None)
    if path is None:
        raise CheckpointError(f"policy seed {e['seed']} not found; looked for " + " and ".join(map(str, places))
                              + ". See 'Get the policy' in docs/reproducing.md" + (". The same policy is in policies/ as a NumPy file, which pilot.demo and pilot.compare take with --policy-backend numpy (docs/inference.md)" if backend == "sb3" else "")
                              + ". No other controller was used instead.")
    if sha256(path) != e["sha256"]:
        raise CheckpointError(f"{path} does not match the SHA-256 of policy seed {e['seed']} in {'policies/manifest.json' if backend == 'numpy' else MANIFEST.name}")
    return path


def identify(path) -> dict:
    """What is known about a checkpoint file; for logs and telemetry (no absolute path)."""
    h = sha256(path)
    known = next((e for b in ("sb3", "numpy") for e in manifest(b)["checkpoints"] if e["sha256"] == h), None)
    return dict(file=pathlib.Path(path).name, sha256=h, phase1_seed=known["seed"] if known else None, **({"exported_from": known["source_sha256"]} if known and "source_sha256" in known else {}))


def interface(rc: dict) -> dict:
    """What gives the numbers of a policy their meaning: how its input is built and how its output is scaled. From a config's ``residual`` block and from
    ``pilot.residual_env``. An exported policy carries it."""
    from .residual_env import PREVIEW_T, WALL_CAP, WALL_OBS_SCALE, WALL_PREVIEW_T, residual_opts

    return json.loads(json.dumps(dict(r_max=float(rc["r_max"]), accel_r_max=float(rc.get("accel_r_max", 0.0)), obs_wall_clearance=bool(rc.get("obs_wall_clearance", False)), **residual_opts(rc),
                                      preview_s=PREVIEW_T, wall_preview_s=WALL_PREVIEW_T, wall_scale_m=WALL_OBS_SCALE, wall_cap_m=WALL_CAP)))


def load_compatible(path, rc: dict, backend: str | None = None):
    """Load the policy and compare its input and output sizes with the config's ``residual`` block, and for an exported policy also their meaning.

    Returns the residual of ``pilot.residual_env.ResidualPolicy`` and who evaluates it: "numpy" for an exported policy, "sb3" for an archive of
    Stable-Baselines3. The file decides. If ``backend`` asks for the other one, that is an error, and so is everything else that does not fit.

    The file is read once, so what is returned is what was checked, also if another file takes its place at that moment."""
    from . import policy
    from .residual_env import ObsExtras, ResidualPolicy, obs_dim, residual_opts

    path = pathlib.Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint {path} does not exist")
    try:
        data = path.read_bytes()
    except OSError as e:
        raise CheckpointError(f"cannot read {path}: {e}") from e
    exported = policy.is_exported(io.BytesIO(data))
    if exported and backend == "sb3":
        raise CheckpointError(f"{path} is an exported policy, but the policy backend is sb3, which needs the Stable-Baselines3 archive it was made from")
    if not exported and backend == "numpy":
        policy.load(path, data)  # says why not
    if not exported and not zipfile.is_zipfile(io.BytesIO(data)):
        raise CheckpointError(f"checkpoint {path} is not a Stable-Baselines3 .zip archive, and not an exported policy")
    try:
        residual = ResidualPolicy.from_rc(str(path), rc)(data)
    except CheckpointError:
        raise
    except ImportError as e:
        raise CheckpointError(f"{path} needs PyTorch and Stable-Baselines3, and they are not installed here ({e}). Either install them with 'uv sync', or use the exported "
                              "policies: --policy-backend numpy (docs/inference.md)") from e
    except Exception as e:
        raise CheckpointError(f"cannot load {path} as a PPO policy: {e}") from e
    ra = float(rc.get("accel_r_max", 0.0))
    want = (obs_dim(ra, rc.get("obs_wall_clearance", False)) + ObsExtras(residual_opts(rc)).dim,), (2 if ra > 0 else 1,)
    model = residual.model
    got = tuple(model.observation_space.shape), tuple(model.action_space.shape)
    if got != want:
        raise CheckpointError(f"{path} does not fit this controller: (inputs, outputs) = {got}, expected {want}")
    if exported and (other := {k: (model.meta["interface"].get(k), v) for k, v in interface(rc).items() if model.meta["interface"].get(k) != v}):
        raise CheckpointError(f"{path} does not fit this config: " + ", ".join(f"{k} is {b}, the policy was trained with {a}" for k, (a, b) in other.items()))
    return residual, "numpy" if exported else "sb3"


def check_compatible(path, rc: dict, backend: str | None = None) -> str:
    """Who evaluates this policy. Every error of ``load_compatible``."""
    return load_compatible(path, rc, backend)[1]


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
    ap.add_argument("--backend", choices=("sb3", "numpy"), default="sb3", help="archives of Stable-Baselines3, or the NumPy files in policies/ (default: %(default)s)")
    a = ap.parse_args()
    if a.download and a.backend == "numpy":
        ap.error("the NumPy files are in the repository, in policies/")
    if a.download:
        try:
            download(a.download, a.checkpoint_dir or LOCAL, a.seed)
        except CheckpointError as err:
            sys.exit(f"error: {err}")
    missing = 0
    for e in manifest(a.backend)["checkpoints"]:
        if a.seed and e["seed"] not in a.seed:
            continue
        try:
            p = find(e["seed"], a.checkpoint_dir, a.backend)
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
