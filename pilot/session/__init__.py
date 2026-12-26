"""A run that can be driven step by step, looked into, and driven again with another decision (docs/console.md).

    from pilot.session import Change, Session, Setup, branch

    run = Session(Setup(track="SaoPaulo", direction="reverse", line="L2", plan="v12_a4_b4", mu_scale=0.6, controller="slip-rl", seed=0))
    while (frame := run.step()) is not None:              # one control interval, 50 ms
        print(frame["t"], frame["v"], frame["delta_mpc"], frame["delta_res"], frame["flags"])
    other, same = branch(run, Change(at=130, residual=0.0))   # the same run up to 6.5 s, then without the learned residual
    print(same["identical"], other.advance() and other.outcome)

This package is the simulation side only. It knows nothing about screens, servers or browsers: ``pilot.console`` is one user of it, a game engine
could be another. It adds nothing to the physics or the controllers. ``pilot.closedloop.LapSim`` drives, the controllers are those of
``pilot.control``, and a run is the same to the last bit as one of ``pilot.runner.run``.

    setup.py    what defines a run: track, line, speed profile, friction, controller, seed, start
    core.py     Session: the run, one frame per control interval
    probe.py    reads the memory of car, actuators, MPC, solver and policy; the MPC's prediction on the map; tires; limits
    push.py     forces and moments from outside: the pushes of Phase II, at a time or place of your own
    branch.py   Change, branch, compare: another decision from a chosen moment, and proof that nothing else changed
    verdict.py  completed, safe, qualifying: three different things, by the rules of the benchmarks; and when the first rule was broken
    experiment.py  a run and its branches in one file, and whether their trajectories are the same when it is opened
    cases.py    the saved failures of Phase II and saved laps, as setups, and how much comes out again: exact trajectory, endpoint only, not reproduced
    check.py    python -m pilot.session: does all of this hold on this computer?
"""

from .branch import Change, branch, compare
from .core import Session
from .push import Push
from .setup import Setup

__all__ = ["Change", "Push", "Session", "Setup", "branch", "compare"]
