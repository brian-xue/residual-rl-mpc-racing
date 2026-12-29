"""Real inputs of the dynamics: what the MPC was given at every control step of the laps and hard cases that Phase V-B replayed (results/phase5b/replay.py). Driven by C."""

from __future__ import annotations

import pathlib
import sys
import warnings
from typing import Any, NamedTuple

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backends as V  # noqa: E402

replay = V.load("phase5b_replay", "results/phase5b/replay.py")
same5a, base = replay.same5a, replay.base


class Step(NamedTuple):
    """What ``solve`` was called with, and the solution before it."""

    x: np.ndarray  # (5,) measured
    u: tuple  # commands in force
    s0: float
    tau: float
    guess: Any  # (N, 7) or None
    lookups: tuple  # v_ref_at, a_ref_at, kappa_at


class Keeping:
    """While it is open, every controller made by ``V.make`` keeps the inputs of its MPC in ``mpc.kept``. The numbers are not touched."""

    def __enter__(self):
        self.real = real = V.make

        def make(*a, **k):
            c = real(*a, **k)
            b = getattr(c, "base", c)

            class Kept(b.mpc_class):
                def __init__(self, *a, **k):
                    super().__init__(*a, **k)
                    self.kept = []

                def solve(self, e_y, e_psi, beta, r, v, delta, a, s0, *lookups, tau=0.0, v_min=0.5):
                    self.kept.append(Step(np.array([e_y, e_psi, beta, r, v], float), (delta, a), s0, tau, None if self.guess is None else self.guess.copy(), lookups))
                    return super().solve(e_y, e_psi, beta, r, v, delta, a, s0, *lookups, tau=tau, v_min=v_min)

            b.mpc_class = Kept
            return c

        V.make = make
        return self

    def __exit__(self, *_):
        V.make = self.real


class Driver(replay.Driver):
    """A recorded hard case, driven by one of the backends of this phase."""

    def controller(self, cfg):
        self.made = V.make(self.variant, cfg, self.seed, self.policy if self.seed is not None else None)
        return self.made


def runs_of(task):
    """(set, run, mpc with its inputs, log) for every run of a task of ``replay.tasks``."""
    from pilot import runner
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    with Keeping():
        if task[0] == "hard":
            seed = task[1][0]["controller"].partition(":")[2]
            d = Driver("C", int(seed) if seed else None, "numpy")
            for row in task[1]:
                s = setup_of(row)
                r, _ = d.drive(s, same5a.on_rust(track_of(s)))
                yield "hard cases", row["case"], getattr(d.made, "base", d.made).mpc, r.log
            return
        _, track, seed, names = task
        names = [n for n in names if base.scenarios()[n]["track"] == track]
        tk = base.tracks_of(names, "rust")[track]
        for n in names:
            c = V.make("C", tk.cfg, seed, None if seed is None else "numpy")
            log = base.one(runner.run, tk, c, base.scenarios()[n])[0].log
            yield "laps with the residual" if seed is not None else "laps without the residual", n, getattr(c, "base", c).mpc, log


def problem(mpc, step: Step):
    """(QP by stages, points of the 20 linearisations, inputs of the delay compensation) as ``mpc`` makes them from these inputs, whoever drove."""
    seen, real = [], type(mpc)._disc_all
    mpc._disc_all = lambda X, U, kap, T: seen.append((X.copy(), U.copy(), kap.copy(), T)) or real(mpc, X, U, kap, T)
    v_ref_at, a_ref_at, kappa_at = step.lookups
    try:
        mpc.guess, kappa = None if step.guess is None else step.guess.copy(), float(kappa_at(step.s0))
        x0 = mpc.predict(step.x, step.u, kappa, step.tau)
        qp = mpc.stages(x0, *step.u, step.s0 + step.tau * step.x[4], v_ref_at, a_ref_at, kappa_at, 0.5)
    finally:
        del mpc._disc_all
    return qp, seen[-1], (step.x, step.u, kappa, step.tau)
