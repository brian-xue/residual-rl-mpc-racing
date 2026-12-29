"""What Phase V-C compares (configs/phase5c.yaml, "backends" and "control"). Used by all programs next to this file."""

import functools
import importlib.util
import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = yaml.safe_load((ROOT / "configs/phase5c.yaml").read_text())
BACKENDS = C["backends"]  # {"C": "equality", ...}
CONTROL = "H"  # C with another finite-difference step: no backend, made here
RELEASED = 2  # the policy of the recommended controller
CLASSES = {"C": "EqualitySlipMPC", "S": "StructuredSlipMPC", "F": "FusedSlipMPC", "H": "OtherStep"}


def load(name: str, path: str):
    """A program of this or an earlier phase under a name of its own, with its neighbours. The programs of different phases have files of the same name, so what one of
    them imports by such a name is taken out again afterwards."""
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    sys.modules[name] = m = importlib.util.module_from_spec(s)
    ours = {p.stem for p in HERE.glob("*.py")}
    keep, mine = sys.path[:], {n: sys.modules.pop(n) for n in ours if n in sys.modules}
    sys.path[:0] = [str((ROOT / path).parent), str(ROOT / "results/performance")]
    try:
        s.loader.exec_module(m)
    finally:
        sys.path[:] = keep
        for n in ours:
            sys.modules.pop(n, None)
        sys.modules.update(mine)
    return m


@functools.lru_cache(maxsize=1)
def other_step():
    """Today's ``equality`` with the finite-difference step of the control. The source of the three functions with a step is compiled again with the other number."""
    import inspect
    import textwrap

    from pilot import fastmpc, mpc, optin

    def changed(cls, name):
        source = textwrap.dedent(inspect.getsource(getattr(cls, name)))
        assert source.count("1e-6") == 1, (cls, name)
        space = {}
        exec(compile(source.replace("1e-6", repr(C["control"]["H"]["step"])), f"<{name} with another step>", "exec"), sys.modules[cls.__module__].__dict__, space)
        return space[name]

    return type(CLASSES["H"], (optin.EqualitySlipMPC,), {"_disc_all": changed(fastmpc.FastSlipMPC, "_disc_all"), "_disc": changed(mpc.SlipMPC, "_disc")})


def make(letter: str, cfg: dict, seed=None, policy: str | None = None):
    """The controller. ``seed``: which released policy, None for the MPC alone. ``policy``: who evaluates it, "sb3" or "numpy"."""
    from pilot.checkpoints import find
    from pilot.control import make_controller

    name = BACKENDS["C" if letter == CONTROL else letter]
    c = make_controller("slip-mpc", cfg, mpc_backend=name) if seed is None else make_controller("slip-rl", cfg, find(seed, backend=policy), mpc_backend=name, policy_backend=policy)
    if letter == CONTROL:
        getattr(c, "base", c).mpc_class = other_step()
    return c


def check(letter: str, controller, policy: str | None = None):
    """After a lap: did it drive with what it should?"""
    mpc = getattr(controller, "base", controller).mpc
    assert type(mpc).__name__ == CLASSES[letter], type(mpc)
    if hasattr(controller, "policy"):
        assert type(controller.policy.model).__name__ == {"sb3": "PPO", "numpy": "NumpyPolicy"}[policy], type(controller.policy.model)
