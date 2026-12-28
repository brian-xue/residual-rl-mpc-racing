"""The controllers that Phase V-A compares: configs/phase5a.yaml, ``variants``. Used by same.py, measure.py and start.py, with the code of this repository or, for
the variants "before", with that of the commit before the phase, whichever ``pilot`` the process imports."""

import pathlib

import yaml

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = yaml.safe_load((ROOT / "configs/phase5a.yaml").read_text())
RELEASED = 2  # the policy of the recommended controller


def parts_of(variant: str) -> tuple:
    """(code, MPC, walls, policy) of a variant."""
    return tuple(C["variants"][variant])


def file_of(variant: str, seed=RELEASED):
    """The policy file of a variant, or None. Asks the code of this repository, so call it there."""
    from pilot.checkpoints import find

    who = parts_of(variant)[3]
    return None if who == "none" else str(find(seed, backend=who))


def make(variant: str, cfg: dict, file=None):
    """The controller. ``file``: from ``file_of``; None for SlipMPC alone."""
    from pilot.control import make_controller

    code, mpc, walls, policy = parts_of(variant)
    name = "slip-rl" if file else "slip-mpc"
    if code == "old":
        from pilot import fastmpc

        fastmpc.enable(mpc == "fast")
        return make_controller(name, cfg, file)
    c = make_controller(name, cfg, file, mpc_backend=mpc, **(dict(policy_backend=policy) if file else {}))
    if file and walls == "first step":
        c.prepare = lambda ref: None  # for the comparison only: the wall distances are left to the first control step, as before the phase
    return c


def check(variant: str, controller):
    """After a lap: did it drive with what it should?"""
    _, mpc, _, policy = parts_of(variant)
    base = getattr(controller, "base", controller)
    assert type(base.mpc).__name__ == {"fast": "FastSlipMPC", "reference": "SlipMPC"}[mpc], type(base.mpc)
    if hasattr(controller, "policy") and policy != "none":
        assert type(controller.policy.model).__name__ == {"sb3": "PPO", "numpy": "NumpyPolicy"}[policy], type(controller.policy.model)
