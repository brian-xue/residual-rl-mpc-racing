"""The controllers that Phase V-B compares (configs/phase5b.yaml, "backends"). Used by replay.py, driving.py and timing.py, whose names differ
from those of Phase V-A so that both can be imported by one program."""

import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = yaml.safe_load((ROOT / "configs/phase5b.yaml").read_text())
BACKENDS = C["backends"]  # {"A": "fast", ...}
RELEASED = 2  # the policy of the recommended controller
CLASSES = {"A": "FastSlipMPC", "B": "ShiftedSlipMPC", "C": "EqualitySlipMPC", "D": "EqualityShiftedSlipMPC"}


def load(name: str, path: str):
    """A program of an earlier phase, with its neighbours, under a name of its own."""
    import importlib.util

    if name not in sys.modules:
        s = importlib.util.spec_from_file_location(name, ROOT / path)
        sys.modules[name] = m = importlib.util.module_from_spec(s)
        keep = sys.path[:]
        sys.path[:0] = [str((ROOT / path).parent), str(ROOT / "results/performance")]
        try:
            s.loader.exec_module(m)
        finally:
            sys.path[:] = keep
    return sys.modules[name]


def make(letter: str, cfg: dict, seed=None, policy: str | None = None):
    """The controller. ``seed``: which released policy, None for the MPC alone. ``policy``: who evaluates it, "sb3" or "numpy"."""
    from pilot.checkpoints import find
    from pilot.control import make_controller

    if seed is None:
        return make_controller("slip-mpc", cfg, mpc_backend=BACKENDS[letter])
    return make_controller("slip-rl", cfg, find(seed, backend=policy), mpc_backend=BACKENDS[letter], policy_backend=policy)


def check(letter: str, controller, policy: str | None = None):
    """After a lap: did it drive with what it should?"""
    mpc = getattr(controller, "base", controller).mpc
    assert type(mpc).__name__ == CLASSES[letter], type(mpc)
    if hasattr(controller, "policy"):
        assert type(controller.policy.model).__name__ == {"sb3": "PPO", "numpy": "NumpyPolicy"}[policy], type(controller.policy.model)
