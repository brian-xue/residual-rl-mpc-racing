"""Exports trained policies from Stable-Baselines3 archives to the NumPy files of ``pilot.policy``.

    uv run python -m pilot.export_policy                        # the three released policies -> policies/, with manifest.json and recorded answers
    uv run python -m pilot.export_policy --checkpoint my.zip --out my.npz [--config my.yaml]      # one of your own, trained with the residual block of that config

This needs PyTorch and Stable-Baselines3. Driving with the files does not. Before a file is kept, the network must be one that ``pilot.policy`` evaluates
the same way, and its actions must agree with those of Stable-Baselines3 on random inputs. The same archive gives the same bytes every time.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from . import policy
from .checkpoints import EXPORTED, CheckpointError, check_compatible, find, interface, manifest, sha256
from .runner import CONFIG, load_config

RECORDED = dict(track="Spielberg", mu_scale=0.65, a_lat=8.0, every=4)  # a lap at low friction; of its control steps every fourth is kept


def actor(model) -> list:
    """[(weights, bias), ...] of the network that ``predict(deterministic=True)`` evaluates. An error if ``pilot.policy`` would do it differently."""
    import torch
    from stable_baselines3.common.policies import ActorCriticPolicy
    from stable_baselines3.common.torch_layers import FlattenExtractor

    p, hidden = model.policy, list(model.policy.mlp_extractor.policy_net) if hasattr(model.policy, "mlp_extractor") else []
    low, high = (getattr(model.action_space, k, np.nan) for k in ("low", "high"))
    for ok, what in ((type(p) is ActorCriticPolicy, "its policy is not an ActorCriticPolicy"), (type(getattr(p, "features_extractor", None)) is FlattenExtractor, "it extracts features from its input first"),
                     (len(model.observation_space.shape) == 1, "its input is not one vector"), (not getattr(p, "squash_output", True), "it squashes its output"),
                     (hidden and [type(x) for x in hidden] == [torch.nn.Linear, torch.nn.Tanh] * (len(hidden) // 2), "its hidden layers are not linear layers with tanh"),
                     (np.all(low == -1.0) and np.all(high == 1.0), "its outputs are not limited to -1..1")):
        if not ok:
            raise CheckpointError(f"this policy cannot be exported: {what}")
    layers = [(x.weight.detach().cpu().numpy(), x.bias.detach().cpu().numpy()) for x in (*hidden[::2], p.action_net)]
    if any(a.dtype != np.float32 for x in layers for a in x):
        raise CheckpointError("this policy cannot be exported: its weights are not in single precision")
    return layers


def difference(model, other, n=2000) -> float:
    """Largest difference between the actions of the two on random inputs: small ones, and some at the limits of an observation."""
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(size=(n // 2, model.observation_space.shape[0])), 5 * rng.uniform(-1.2, 1.2, size=(n // 2, model.observation_space.shape[0]))].clip(-5, 5).astype(np.float32)
    return max(float(np.abs(model.predict(x, deterministic=True)[0] - other.predict(x)[0]).max()) for x in X)


def export(archive, out, config=CONFIG) -> float:
    """Write ``out`` from ``archive``. Returns the largest difference found. Nothing is left behind if it is too large.
    A released policy is known by its SHA-256 and gets its released name, wherever the archive lies."""
    from .diagnostics import INPUTS
    from .residual_env import load_model

    rc = load_config(config)["residual"]
    if check_compatible(archive, rc) != "sb3":
        raise CheckpointError(f"{archive} is an exported policy already")
    model, out = load_model(str(archive)), pathlib.Path(out)
    layers, n, h = actor(model), model.observation_space.shape[0], sha256(archive)
    known = next((e for e in manifest()["checkpoints"] if e["sha256"] == h), None)
    file = known["asset"] if known else pathlib.Path(archive).name
    about = dict(name=pathlib.Path(file).stem,
                 observation=dict(size=n, limits=[-5.0, 5.0], built_by="pilot.residual_env.build_obs", **({"inputs": INPUTS} if n == len(INPUTS) else {})),
                 action=dict(outputs=["steering residual / r_max", "acceleration residual / accel_r_max"][: len(layers[-1][1])], used_by_slip_rl=["steering residual / r_max"]),
                 interface=interface(rc), source=dict(file=file, sha256=h, format="Stable-Baselines3 PPO", training_steps=int(model.num_timesteps), **({"seed": known["seed"]} if known else {})))
    part = out.with_name(out.name + ".part")
    try:
        off = difference(model, policy.load(policy.save(part, layers, about)))
        if not off <= policy.TOLERANCE:
            raise CheckpointError(f"{out.name}: actions differ by {off:.1e} from Stable-Baselines3, {policy.TOLERANCE:g} is accepted; not kept")
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)
    return off


class Listener:
    """Stands in for a model: passes everything through and keeps what went in and out."""

    def __init__(self, model):
        self.model, self.seen, self.said = model, [], []

    def predict(self, obs, **k):
        out = self.model.predict(obs, **k)
        self.seen.append(np.array(obs))
        self.said.append(np.array(out[0]))
        return out


def record(seed: int) -> dict:
    """Observations of a lap with this policy, and what Stable-Baselines3 answered."""
    from .closedloop import Track
    from .control import make_controller
    from .runner import run

    track = Track(load_config(track=RECORDED["track"]))
    c = make_controller("slip-rl", track.cfg, find(seed))
    c.policy.model = heard = Listener(c.policy.model)
    run(track, c, RECORDED["a_lat"], RECORDED["mu_scale"], 0.0)
    pick = slice(None, None, RECORDED["every"])
    return {f"observations_{seed}": np.array(heard.seen[pick], np.float32), f"actions_{seed}": np.array(heard.said[pick], np.float32)}


def release(folder=EXPORTED):
    """The released policies, their manifest and the recorded answers."""
    folder, phase1, rows, recorded = pathlib.Path(folder), manifest(), [], {}
    for e in phase1["checkpoints"]:
        out = folder / (pathlib.Path(e["asset"]).stem + ".npz")
        off = export(find(e["seed"]), out)
        recorded |= record(e["seed"])
        rows.append(dict(seed=e["seed"], asset=out.name, size_bytes=out.stat().st_size, sha256=sha256(out), source_asset=e["asset"], source_sha256=e["sha256"]))
        print(f"seed {e['seed']}: {out} ({out.stat().st_size / 1000:.0f} kB), largest difference on random inputs {off:.1e}")
    with open(folder / "recorded.npz", "wb") as f:
        np.savez_compressed(f, **recorded)
    m = dict(name=f"{phase1['name']}. The same policies as baselines/phase1/checkpoints.json, exported for pilot.policy by pilot.export_policy", format=policy.FORMAT, version=policy.VERSION, default_seed=phase1["default_seed"],
             controller=phase1["controller"], controller_config=phase1["controller_config"], checkpoints=rows,
             recorded=dict(file="recorded.npz", sha256=sha256(folder / "recorded.npz"), what="observations of a lap with each policy, and the actions of Stable-Baselines3", **RECORDED))
    (folder / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(prog="python -m pilot.export_policy", description="Export policies from Stable-Baselines3 to NumPy files.")
    ap.add_argument("--checkpoint", help="one Stable-Baselines3 archive (default: the three released policies)")
    ap.add_argument("--config", default=str(CONFIG), help="its residual block says what the policy was trained with (default: configs/phase1.yaml)")
    ap.add_argument("--out", help="the file to write, or for the released policies the folder (default: policies/)")
    a = ap.parse_args()
    if a.checkpoint and not a.out:
        ap.error("--checkpoint needs --out FILE")
    try:
        if a.checkpoint:
            print(f"{a.out}: largest difference on random inputs {export(a.checkpoint, a.out, a.config):.1e}")
        else:
            release(a.out or EXPORTED)
    except CheckpointError as err:
        sys.exit(f"error: {err}")


if __name__ == "__main__":
    main()
