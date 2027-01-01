"""Tests of Phase V-B: the experimental solvers of the MPC's QP (docs/phase5b.md). About a minute:

    uv run python tests/run.py -k phase5b

What they promise: nobody gets them who does not ask, the problem is the one of FastSlipMPC, an attempt without limits is accepted only if it is the
solution, and whatever is uncertain goes to OSQP with everything OSQP needs. No test looks at how long something takes.
"""

import copy
import functools
import hashlib
import json
import platform
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import osqp
import pandas as pd

from pilot import checkpoints, demo, fastmpc, optin, riccati, runner
from pilot.closedloop import ROOT
from pilot.control import BACKENDS, OPT_IN, make_controller
from pilot.kernel import rust_available
from pilot.runner import load_config

sys.path[:0] = [str(ROOT / "results/phase5b"), str(ROOT / "results/performance")]
import bench  # noqa: E402, the laps of the performance baseline
import replay  # noqa: E402

RAW = ROOT / "results/phase5b/raw"
KERNEL = "rust" if rust_available() else "python"
ROUNDING = 0.0 if (platform.system(), platform.machine()) == ("Darwin", "arm64") else 1e-6  # where bits are compared. As in tests/test_phase5a.py
COMMAND = 1e-3  # [rad, or m/s^2 x 0.01] what two solvers of the same problem may differ by in a short lap: OSQP's own tolerance where polishing fails


def drive(scenario, make, duration=None, laps=1):
    """(log without the computing times, end, metrics, the MPC) of the last of ``laps`` laps."""
    sc = bench.scenarios()[scenario]
    track = bench.tracks_of([scenario], KERNEL)[sc["track"]]
    c = make(track.cfg)
    for _ in range(laps):
        r = bench.one(runner.run, track, c, sc, **({} if duration is None else dict(duration=duration)))[0]
    return r.log.drop(columns=["solve_ms", "act_ms"]), r.end, {k: v for k, v in r.metrics.items() if "_ms" not in k}, getattr(c, "base", c).mpc


def of(backend, seed=None):
    return lambda cfg: make_controller("slip-mpc", cfg, mpc_backend=backend) if seed is None else make_controller("slip-rl", cfg, checkpoints.find(seed, backend="numpy"), mpc_backend=backend)


@functools.lru_cache(maxsize=1)
def problems():
    """QPs from driving, and their exact solutions: a lap with pushes on a slippery track, in which limits matter in some steps and in others not."""
    with replay.Keeping():
        mpc = drive("Spielberg pushes", of("fast"), 20.0)[3]
    exact = replay.Exact(mpc)
    return mpc, exact, [exact.solve(qp) for qp in mpc.kept]


@functools.lru_cache(maxsize=1)
def everything():
    """(results/phase5b/analysis.py, its tables, its verdicts, the tables of the report), from the raw results."""
    analysis = replay.V.load("phase5b_analysis", "results/phase5b/analysis.py")  # by its path: earlier phases have an analysis.py too
    return analysis, *analysis.everything(analysis.read(RAW))


def results():
    return everything()[:3]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mpc, cls.exact, cls.solutions = problems()
        cls.free = [i for i, e in enumerate(cls.solutions) if e["room"] > 1e-3]
        cls.bound = [i for i, e in enumerate(cls.solutions) if e["room"] < 0]

    def setUp(self):
        self.enterContext(mock.patch.object(fastmpc, "FOR_STUDIES", None))  # whatever another test has called

    def solver(self, cls=optin.EqualitySlipMPC, **change):
        return replay.fresh(self.mpc, cls, **change)

    def assertClose(self, a, b, atol=COMMAND):
        """Two laps that ended the same way, with commands that differ by what a solver's tolerance allows."""
        self.assertEqual((len(a[0]), a[1]["outcome"], a[2]["safe"], a[2]["solver_failures"]), (len(b[0]), b[1]["outcome"], b[2]["safe"], b[2]["solver_failures"]))
        for column, limit in (("delta_cmd", atol), ("accel_cmd", 100 * atol), ("x", 10 * atol), ("y", 10 * atol)):
            self.assertLess(np.abs(a[0][column] - b[0][column]).max(), limit, column)


class Phase5bNames(Base):
    """An experiment is driven only by who asks for it by name."""

    def test_the_default_is_as_before(self):
        cfg = load_config()
        self.assertEqual(BACKENDS["mpc"], ("fast", "reference"))
        self.assertLessEqual(set(optin.BACKENDS), set(OPT_IN["mpc"]))  # Phase V-C added names of its own
        for c in (make_controller("slip-mpc", cfg), make_controller("slip-rl", cfg, checkpoints.find(2, backend="numpy"))):
            self.assertEqual(c.backends["mpc"], "fast")
            self.assertIs(getattr(c, "base", c).mpc_class, fastmpc.FastSlipMPC)
        self.assertNotIn("backends", cfg)

    def test_by_name_and_by_config(self):
        cfg = load_config()
        for name, cls in optin.BACKENDS.items():
            for c in (make_controller("slip-mpc", cfg, mpc_backend=name), make_controller("slip-mpc", {**cfg, "backends": {"mpc": name}})):
                c.reset(None)
                self.assertIs(type(c.mpc), cls)
                self.assertEqual(c.backends["mpc"], name)
        with self.assertRaisesRegex(ValueError, "unknown backend for mpc"):
            make_controller("slip-mpc", cfg, mpc_backend="riccati")

    def test_who_does_not_ask_does_not_load_it(self):
        code = "import sys; from pilot.control import make_controller; from pilot.runner import load_config; make_controller('slip-mpc', load_config()).reset(None); print([m for m in ('pilot.optin', 'pilot.riccati') if m in sys.modules])"
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(r.stdout.strip(), "[]")

    def test_the_command_line_takes_them(self):
        for name in OPT_IN["mpc"]:
            with mock.patch("sys.stdout"):
                demo.main(["--track", "Spielberg", "--mpc-backend", name])


class Phase5bProblem(Base):
    """The problem is that of FastSlipMPC."""

    def test_without_both_ideas_the_same_bits(self):
        plain = type("Plain", (optin.OptInSlipMPC,), {})
        for scenario, seed in (("Austin low", None), ("Silverstone pushes", 2)):
            def make(cfg):
                c = of("fast", seed)(cfg)  # noqa: B023
                getattr(c, "base", c).mpc_class = plain
                return c

            a, b = drive(scenario, of("fast", seed), 10.0, laps=2), drive(scenario, make, 10.0, laps=2)
            self.assertIs(type(b[3]), plain)
            if ROUNDING:
                self.assertLess(np.nanmax(np.abs(a[0].to_numpy(float) - b[0].to_numpy(float))), ROUNDING)
            else:
                pd.testing.assert_frame_equal(a[0], b[0], check_exact=True)
                self.assertEqual(a[1:3], b[1:3])

    def test_nobody_changes_what_he_was_given(self):
        """OSQP keeps the matrix of setup() and writes into it. That must not reach the QP, nor an earlier solution."""
        for cls in (optin.OptInSlipMPC, *optin.BACKENDS.values()):
            m, found = self.solver(cls), []
            for i in (*self.free[:3], *self.bound[:3], *self.free[3:5]):
                qp = self.mpc.kept[i].copy()
                x, y = m.full(m.answer(qp)[0])
                found.append((x, x.copy(), y, y.copy()))
                self.assertTrue(replay.equal(qp, self.mpc.kept[i]))
            if m.start is not None:  # the start of the next step is a copy
                for x, was_x, y, was_y in found:
                    np.testing.assert_array_equal((x, y[:200]), (was_x, was_y[:200]))


class Phase5bAttempt(Base):
    """Accepted is only what is the solution of the whole QP."""

    def test_enough_of_both_kinds(self):
        self.assertGreater(len(self.free), 100)
        self.assertGreater(len(self.bound), 10)

    def test_accepted_is_the_exact_solution(self):
        m = self.solver()
        for i, (qp, e) in enumerate(zip(self.mpc.kept, self.solutions)):
            found = m.attempt(qp)
            self.assertEqual(m.code == riccati.ACCEPTED, e["room"] >= riccati.MARGIN, i)
            if m.code:
                self.assertEqual(m.code, riccati.LIMIT)
                continue
            x, y = m.full(found)
            q, l, u, A = self.exact.arrays(qp)  # noqa: E741
            _, violation, stationary, complementary = self.exact.quality(x, y, q, l, u, A)
            self.assertLess(np.abs(x - e["x"]).max(), 1e-9)
            self.assertLess(max(violation, stationary, complementary), 1e-8)
            self.assertEqual(e["limits"] + e["steps"] + e["slip"], 0)

    def test_every_limit_of_every_stage_is_looked_at(self):
        """The margin is the smallest distance to a row of the matrix that OSQP gets, computed there without the code of the attempt. Rows are made the closest one by one."""
        m, rows = self.solver(), slice(140, 320)
        qp = self.mpc.kept[self.free[0]]

        def margins(qp):
            z, u, _ = m.attempt(qp)
            _, l, up, A = self.exact.arrays(qp)  # noqa: E741
            ax = A @ np.concatenate([z.ravel(), u.ravel(), np.zeros(20)])
            return m.about[2], np.minimum(up - ax, ax - l)[rows]

        for i in (*self.free[::7], *self.bound):
            got, all_ = margins(self.mpc.kept[i])
            self.assertAlmostEqual(got, all_.min(), delta=1e-9)
        closest = set()
        z = m.attempt(qp)[0].copy()
        for k in range(20):  # the upper limit of the acceleration, and the slip angles through speed and yaw rate of their linearisation
            a_up = qp.a_up.copy()
            a_up[k] = z[k, 6] - 0.01
            got, all_ = margins(qp._replace(a_up=a_up))
            self.assertAlmostEqual(got, -0.01, delta=1e-9)
            self.assertEqual((int(all_.argmin()), m.code), (3 * k + 1, riccati.LIMIT))
            for sign in (1, -1):
                for other in ("front", "rear"):
                    vb, rb = qp.vb.copy(), qp.rb.copy()
                    vb[k], rb[k] = 0.5 * vb[k], sign * 100.0
                    got, all_ = margins(qp._replace(vb=vb, rb=rb, **{other: 100.0}))
                    self.assertAlmostEqual(got, all_.min(), delta=1e-9)
                    self.assertEqual(m.code, riccati.LIMIT)
                    closest.add(int(all_.argmin()))
        self.assertEqual(closest, set(range(100, 180)))  # each of the four rows of each stage was the closest one
        for change in (dict(front=1e-3), dict(rear=1e-3), dict(v_min=30.0)):
            got, all_ = margins(qp._replace(**change))
            self.assertAlmostEqual(got, all_.min(), delta=1e-9)
            self.assertEqual(m.code, riccati.LIMIT)
        for name in ("s_max", "du_max", "a_max"):
            with mock.patch.object(m, name, 1e-4), mock.patch.object(self.exact.m, name, 1e-4):
                got, all_ = margins(qp)
                self.assertAlmostEqual(got, all_.min(), delta=1e-9)
        with mock.patch.dict(m.w, da_max=1e-4), mock.patch.dict(self.exact.m.w, da_max=1e-4):
            got, all_ = margins(qp)
            self.assertAlmostEqual(got, all_.min(), delta=1e-9)

    def test_almost_at_a_limit_is_not_accepted(self):
        """The margin is on the safe side: a solution that keeps a limit by less is given to OSQP though it is right."""
        m, qp = self.solver(), self.mpc.kept[self.free[0]]
        top = m.attempt(qp)[0][7, 6]
        for spare, want in ((-1e-9, False), (0.0, False), (0.5 * riccati.MARGIN, False), (2 * riccati.MARGIN, True)):
            a_up = qp.a_up.copy()
            a_up[7] = top + spare
            m.attempt(qp._replace(a_up=a_up))
            self.assertEqual(m.code == riccati.ACCEPTED, want, spare)

    def test_whatever_is_not_finite_is_not_accepted(self):
        m, qp = self.solver(), self.mpc.kept[self.free[0]]
        for name, x in qp._asdict().items():
            for bad in (np.nan, np.inf, -np.inf):
                if name in ("front", "rear", "v_min"):
                    changed = [qp._replace(**{name: bad})]
                else:
                    changed = []
                    for at in np.random.default_rng(1).choice(x.size, min(x.size, 6), replace=False):
                        y = x.copy()
                        y.flat[at] = bad
                        changed.append(qp._replace(**{name: y}))
                for q in changed:
                    with np.errstate(all="ignore"):
                        m.attempt(q)
                    self.assertNotEqual(m.code, riccati.ACCEPTED, (name, bad))

    def test_an_inaccurate_result_is_not_accepted(self):
        """With tolerances that nothing can meet, the checks of the dynamics and of the gradient reject."""
        m, qp = self.solver(), self.mpc.kept[self.free[0]]
        for tol, want in (((1e-20, 1e-9, 1e-4), riccati.DYNAMICS), ((1e-12, 1e-20, 1e-4), riccati.GRADIENT), ((np.nan, 1e-9, 1e-4), riccati.DYNAMICS)):
            m._tol = np.array(tol)
            m.attempt(qp)
            self.assertEqual(m.code, want)

    def test_the_margin_follows_the_rule_of_the_plan(self):
        import backends

        accept, chosen = backends.C["accept"], backends.C["chosen"]
        self.assertEqual((riccati.DYNAMICS_TOL, riccati.GRADIENT_TOL, riccati.MARGIN), (accept["dynamics"], accept["gradient"], chosen["margin"]))
        self.assertGreaterEqual(riccati.MARGIN, accept["margin"])
        gains = pd.read_csv(ROOT / "results/phase5b/raw/gains.csv")
        self.assertGreaterEqual(riccati.MARGIN, 10 * gains.gain.max() * riccati.GRADIENT_TOL)

    def test_compiled_for_one_kind_of_arrays(self):
        """Else a control step in the middle of a lap would have to wait for the compiler."""
        drive("Spielberg pushes", of("equality-shifted", 2), 5.0)
        self.assertEqual(len(riccati.attempt.signatures), 1)


class Phase5bFallback(Base):
    """Whatever is not accepted is solved by OSQP, whole, whatever it had solved before."""

    def test_osqp_gets_the_whole_problem(self):
        """Limits, then a long pause, then limits again: the same solution as from a solver that was made for this QP."""
        for cls in (optin.EqualitySlipMPC, optin.EqualityShiftedSlipMPC):
            m = self.solver(cls)
            for i in self.bound[:: max(len(self.bound) // 8, 1)]:
                for j in self.free[:15]:
                    m.answer(self.mpc.kept[j])
                    self.assertEqual((m.code, m.iterations), (riccati.ACCEPTED, 0))
                found = m.answer(self.mpc.kept[i])[0]
                self.assertEqual(m.code, riccati.LIMIT)
                self.assertGreater(m.iterations, 0)
                if m.polished == 1:
                    np.testing.assert_allclose(found[0][140:142], self.solutions[i]["x"][140:142], atol=1e-6)
                q, l, u, A = m.sparse(self.mpc.kept[i])  # noqa: E741
                alone = osqp.OSQP()
                import scipy.sparse as sp

                M = sp.csc_matrix(m._mask.astype(float))
                M.data = A
                alone.setup(m._P, q, M, l, u, verbose=False, eps_abs=1e-9, eps_rel=1e-9, polishing=True, max_iter=100_000)
                np.testing.assert_allclose(found[0][140:142], alone.solve().x[140:142], atol=COMMAND)

    def test_settings_are_those_of_fastslipmpc(self):
        seen, real = [], osqp.OSQP.setup
        with mock.patch.object(osqp.OSQP, "setup", lambda s, *a, **k: seen.append(k) or real(s, *a, **k)):
            for name in ("fast", *optin.BACKENDS):
                drive("Spielberg pushes", of(name), 0.5)
        self.assertEqual(len(seen), 4)  # one solver per lap, made in its first step
        for k in seen[1:]:
            self.assertEqual(k, seen[0])
        self.assertTrue(seen[0]["polishing"] and seen[0]["warm_starting"])

    def test_the_same_driving(self):
        """Pushes on a slippery track, with and without the residual, so that steps with and without limits take turns."""
        for scenario, seed in (("Spielberg pushes", None), ("Silverstone pushes", 2), ("Austin low", 2)):
            a = drive(scenario, of("fast", seed), 20.0)
            for name in optin.BACKENDS:
                with self.subTest(scenario=scenario, seed=seed, backend=name):
                    self.assertClose(a, drive(scenario, of(name, seed), 20.0, laps=2))

    def test_a_failed_solve(self):
        """OSQP gives up in some steps: the last command is repeated, nothing of that solve is used, and the next step is solved as if it were the first."""
        real = osqp.OSQP.solve
        for name in optin.BACKENDS:
            n, starts = [], []

            def solve(solver, *a, **k):
                r = real(solver, *a, **k)
                n.append(1)  # noqa: B023
                if len(n) % 3:  # noqa: B023
                    return r
                kind = len(n) // 3 % 3  # noqa: B023
                return SimpleNamespace(info=SimpleNamespace(status_val=7 if kind == 0 else 1, iter=1, status_polish=0), x=None if kind == 1 else np.full_like(r.x, np.nan) if kind == 2 else r.x, y=r.y)

            warm = osqp.OSQP.warm_start
            with mock.patch.object(osqp.OSQP, "solve", solve), mock.patch.object(osqp.OSQP, "warm_start", lambda s, x=None, y=None: starts.append((x, y)) or warm(s, x, y)):  # noqa: B023
                log, _, metrics, mpc = drive("Spielberg pushes", of(name), 20.0)
            failed = log.index[log.solver_ok == 0]
            self.assertEqual((metrics["solver_failures"], len(failed)), (len(n) // 3, len(n) // 3))
            self.assertGreater(len(failed), 3)
            np.testing.assert_array_equal(log.accel_cmd[failed], log.accel_cmd[failed - 1])
            for x, y in starts:
                self.assertTrue(np.isfinite(x).all() and np.isfinite(y).all())

    def test_a_new_lap_remembers_nothing(self):
        for name in optin.BACKENDS:
            a, b = (drive("Spielberg pushes", of(name), 12.0, laps=n) for n in (1, 2))
            pd.testing.assert_frame_equal(a[0], b[0], check_exact=True)


class Clock:
    """Stands for the clock of the solvers. It moves only when one of the parts below is called, each by an amount of its own, so the sum says which parts were counted
    and how often. The parts themselves are the real ones."""

    PARTS = dict(attempt=1, sparse=10, setup=100, update=1_000, warm_start=10_000, solve=100_000)

    def __init__(self, test):
        self.now, self.called = 0, []
        for part, owner in (("attempt", riccati), ("sparse", optin.OptInSlipMPC), ("setup", osqp.OSQP), ("update", osqp.OSQP), ("warm_start", osqp.OSQP), ("solve", osqp.OSQP)):
            test.enterContext(mock.patch.object(owner, part, self.part(part, getattr(owner, part))))
        for module in (optin, fastmpc):
            test.enterContext(mock.patch.object(module, "time", SimpleNamespace(perf_counter=lambda: self.now)))

    def part(self, name, real):
        def call(*a, **k):
            self.now += self.PARTS[name]
            self.called.append(name)
            return real(*a, **k)

        return call

    def of(self, *parts):
        return sum(self.PARTS[p] for p in parts)


class Phase5bSolverTime(Base):
    """What ``solve_ms`` counts: as in FastSlipMPC everything OSQP is asked for in the step, its setup too, and not the assembly of the matrix. And the attempt."""

    def answer(self, mpc, i, clock):
        """(time, parts that were called) for problem ``i``."""
        clock.called.clear()
        found, spent = mpc.answer(self.mpc.kept[i].copy())
        self.assertIsNotNone(found)
        return spent, clock.called.copy()

    def test_first_step_accepted(self):
        for cls in (optin.EqualitySlipMPC, optin.EqualityShiftedSlipMPC):
            with self.subTest(cls=cls.__name__):
                mpc, clock = self.solver(cls), Clock(self)
                spent, called = self.answer(mpc, self.free[0], clock)
                self.assertEqual((mpc.code, mpc.iterations), (riccati.ACCEPTED, 0))
                self.assertEqual(called, ["attempt", "sparse", "setup"])
                self.assertEqual(spent, clock.of("attempt", "setup"))

    def test_first_step_rejected(self):
        for cls in (optin.EqualitySlipMPC, optin.EqualityShiftedSlipMPC):
            with self.subTest(cls=cls.__name__):
                mpc, clock = self.solver(cls), Clock(self)
                spent, called = self.answer(mpc, self.bound[0], clock)
                self.assertNotEqual(mpc.code, riccati.ACCEPTED)
                self.assertEqual(called, ["attempt", "sparse", "setup", "solve"])  # set up once, and nothing to begin with yet
                self.assertEqual(spent, clock.of("attempt", "setup", "solve"))

    def test_later_steps(self):
        """Accepted ones cost the attempt and nothing else. Rejected ones never set up again, whichever kind the first step was."""
        for first in (self.free[0], self.bound[0]):
            for cls in (optin.EqualitySlipMPC, optin.EqualityShiftedSlipMPC):
                with self.subTest(cls=cls.__name__, first="accepted" if first == self.free[0] else "rejected"):
                    mpc, clock = self.solver(cls), Clock(self)
                    self.answer(mpc, first, clock)
                    for i in (self.free[1], self.free[2]):
                        spent, called = self.answer(mpc, i, clock)
                        self.assertEqual((mpc.code, called, spent), (riccati.ACCEPTED, ["attempt"], clock.of("attempt")))
                    for i in (self.bound[1], self.bound[2]):
                        spent, called = self.answer(mpc, i, clock)
                        self.assertNotEqual(mpc.code, riccati.ACCEPTED)
                        self.assertEqual(called, ["attempt", "sparse", "update", "warm_start", "solve"])
                        self.assertEqual(spent, clock.of("attempt", "update", "warm_start", "solve"))
                    self.assertEqual(self.answer(mpc, self.free[3], clock), (clock.of("attempt"), ["attempt"]))

    def test_the_convention_is_that_of_fastslipmpc(self):
        """In whole laps, as the log has it. FastSlipMPC: setup and solve in the first step, then update and solve. With the attempt its time is added, and what is not
        asked for is not counted. Every new lap sets OSQP up again."""
        clock = Clock(self)
        for backend in ("fast", "shifted", "equality", "equality-shifted"):
            sc = bench.scenarios()["Spielberg pushes"]
            track = bench.tracks_of(["Spielberg pushes"], KERNEL)[sc["track"]]
            c = of(backend)(track.cfg)
            for lap in range(2):
                codes, real = [], optin.OptInSlipMPC.answer
                with mock.patch.object(optin.OptInSlipMPC, "answer", lambda mpc, qp: (real(mpc, qp), codes.append(mpc.code))[0]):  # noqa: B023
                    log = bench.one(runner.run, track, c, sc, duration=12.0)[0].log
                got, tried = np.round(log.solve_ms.to_numpy() / 1e3).astype(int), backend.startswith("equality")
                self.assertEqual(len(codes), 0 if backend == "fast" else len(log))
                asked = np.array(codes) != riccati.ACCEPTED if tried else np.ones(len(log), bool)
                later = clock.of("update", "solve") + (clock.of("warm_start") if backend != "fast" else 0)
                want = np.where(asked, later, 0) + (clock.of("attempt") if tried else 0)
                want[0] = clock.of("setup") + (clock.of("solve") if asked[0] else 0) + (clock.of("attempt") if tried else 0)
                with self.subTest(backend=backend, lap=lap):
                    np.testing.assert_array_equal(got, want)
                    if tried:
                        self.assertFalse(asked[0])  # the case that was not counted
                        self.assertGreater(asked.sum(), 5)


class Phase5bShift(Base):
    def test_every_block_moves_by_one_stage(self):
        """Variables: states, inputs, slacks. Multipliers: dynamics, limits, steps, slip angles, slacks."""
        m, N = self.solver(optin.ShiftedSlipMPC), 20
        blocks = lambda widths: np.concatenate([(100 * b + 1000 * np.arange(N)[:, None] + np.arange(w)).ravel() for b, w in enumerate(widths, 1)]).astype(float)  # noqa: E731
        want = lambda v: np.where(v >= 1000 * (N - 1), v, v + 1000)  # noqa: E731
        x, y = blocks((7, 2, 1)), blocks((7, 3, 2, 4, 1))
        self.assertEqual((len(x), len(y)), (m.nx, m.m))
        for was, now in zip((x, y), m.shifted((x, y), self.mpc.kept[0])):
            np.testing.assert_array_equal(now, want(was))

    def test_blocks_are_where_the_matrix_has_them(self):
        """A row of a stage has entries of this stage, or in the dynamics also of the one before. So the order that is moved is the order of the problem."""
        m = self.solver(optin.ShiftedSlipMPC)
        stage_x = np.concatenate([np.repeat(np.arange(20), n) for n in (7, 2, 1)])
        stage_y = np.concatenate([np.repeat(np.arange(20), n) for n in (7, 3, 2, 4, 1)])
        rows, cols = m._mask.nonzero()
        off = stage_y[rows] - stage_x[cols]
        self.assertEqual(set(off[rows < 140]), {0, 1})
        self.assertEqual(set(off[rows >= 140]), {0})

    def test_the_start_is_what_osqp_gets(self):
        """Primal and dual, of the last step, whether OSQP or the attempt had solved it. None in the first step."""
        for cls, moved in ((optin.ShiftedSlipMPC, True), (optin.EqualitySlipMPC, False), (optin.EqualityShiftedSlipMPC, True)):
            m, got, warm = self.solver(cls), [], osqp.OSQP.warm_start
            with mock.patch.object(osqp.OSQP, "warm_start", lambda s, x=None, y=None: got.append((x.copy(), y.copy())) or warm(s, x, y)):  # noqa: B023
                m.answer(self.mpc.kept[self.bound[0]])
                self.assertEqual(got, [])
                for i in (self.free[0], self.bound[1], self.bound[2]):
                    last = [v.copy() for v in m.full(m.last)]
                    m.answer(self.mpc.kept[i])
                    if m.iterations:
                        want = m.shifted(tuple(last), self.mpc.kept[i]) if moved else last
                        for a, b in zip(got[-1], want):
                            np.testing.assert_array_equal(a, b)
            self.assertEqual(len(got), 2 if cls.first_without_limits else 3)

    def test_the_rolled_out_stage_is_stationary(self):
        """The other last stage that was tried: it continues the plan and its multipliers balance its cost."""
        m = self.solver(optin.ShiftedSlipMPC, terminal="rollout")
        i = self.free[4]
        x, y = m.shifted(m.full(self.solver().answer(self.mpc.kept[i - 1])[0]), self.mpc.kept[i])
        q, l, u, A = self.exact.arrays(self.mpc.kept[i])  # noqa: E741
        self.assertLess(np.abs((self.exact.P @ x + q + A.T @ y)[133:140]).max(), 1e-9)
        self.assertLess(np.abs((A @ x - l)[133:140]).max(), 1e-9)


class Phase5bStudy(Base):
    def test_the_plan_was_not_changed_afterwards(self):
        """Everything above the line is the file of the commit in which nothing was implemented yet."""
        text = (ROOT / "configs/phase5b.yaml").read_text()
        head = text[: text.index("\n# ------", 200) + 1]
        self.assertEqual(hashlib.sha256(head.encode()).hexdigest(), PLAN)

    def test_the_copies_with_marks_still_fit_the_code(self):
        """The programs with marks drive the same lap, and every stage is found. Which core a step ran on is read with a function that only macOS has: elsewhere
        that one number is left out here. The measurements themselves need a Mac."""
        import timing

        m = timing.marks()
        if not hasattr(m._lib, "pthread_cpu_number_np"):
            self.enterContext(mock.patch.object(m, "cpu", lambda: 0))
        for scenario, name in (("Spielberg pushes", "equality-shifted"),):
            with m.Marks("stages") as tape:
                sc = bench.scenarios()[scenario]
                track = bench.tracks_of([scenario], KERNEL)[sc["track"]]
                a = bench.one(tape.run, track, of(name)(track.cfg), sc, duration=12.0)[0]
            b = drive(scenario, of(name), 12.0)
            pd.testing.assert_frame_equal(a.log.drop(columns=["solve_ms", "act_ms"]), b[0], check_exact=True)
            t = tape.take(bench.clock())
            solved = t.n[1:-1, m.ID["mpc/solve"]] > 0
            self.assertEqual(len(t.solver), solved.sum())
            self.assertTrue((t.n[1:-1, m.ID["mpc/attempt"]] > 0).all())
            self.assertGreater(solved.sum(), 5)
            self.assertLess(solved.sum(), len(solved) / 2)

    def test_the_programs_that_were_timed(self):
        """The measurements are those of the programs that are here."""
        from changed_since import measured_hash

        runs = json.loads((RAW / "machine.json").read_text())
        for r in runs:
            for name, sha in r["source_sha256"].items():
                if "/" in name:
                    self.assertEqual(measured_hash(name, hashlib.sha256((ROOT / name).read_bytes()).hexdigest()), sha, name)

    def test_a_missed_margin_is_a_missed_criterion(self):
        """Of C and D, which rest on it. B has no attempt."""
        analysis, T, J = results()
        J = copy.deepcopy(J)
        J["criteria"]["margin"]["met"] = False
        r = analysis.recommend(T, J)
        for b in "CD":
            self.assertEqual((r[b]["correct"], r[b]["missed"], r[b]["by_the_rule"]), (False, ["margin"], "research"))
        self.assertEqual(r["B"], J["recommend"]["B"])

    def test_any_other_missed_criterion(self):
        analysis, T, J = results()
        for b in "BCD":
            for k in J["criteria"][b]:
                x = copy.deepcopy(J)
                x["criteria"][b][k]["met"] = False
                r = analysis.recommend(T, x)
                with self.subTest(backend=b, criterion=k):
                    # where only D misses one, C is still there to be chosen instead. Where only C does, D has to be judged by itself
                    self.assertEqual({x: r[x]["by_the_rule"] for x in "BCD"}, dict(B=dict(B="research", C="optional", D="not worth it"), C=dict(B="optional", C="research", D="optional"), D=dict(B="optional", C="optional", D="not worth it"))[b])
                    self.assertEqual({x: r[x]["missed"] for x in "BCD"}, {x: [k] if x == b else [] for x in "BCD"})
                    self.assertFalse(r[b]["correct"])

    def test_times_that_are_not_stable_support_nothing(self):
        """configs/phase5b.yaml, "stable": more than 5% between the processes is "used for no verdict". A comparison has two sides."""
        analysis, T, J = results()
        limit = analysis.C["stable"]["spread_percent"]
        self.assertEqual((limit, J["unstable"]), (5.0, []))

        def verdicts(value, *who):
            s = T["spread"].copy()
            at = [tuple(k) in who for k in s[["part", "backend", "residual"]].to_numpy()]
            self.assertEqual(sum(at), len(who))
            s.loc[at, "spread_percent"] = value
            r = analysis.recommend({**T, "spread": s}, J)
            return {b: r[b]["by_the_rule"] for b in "BCD"}, r

        valid = {b: J["recommend"][b]["by_the_rule"] for b in "BCD"}
        for residual in analysis.RESIDUAL:
            for who, hit in (("A", "BCD"), ("B", "B"), ("C", "CD"), ("D", "D")):  # A is the baseline of all, and D is weighed against C too
                for value in (limit + 0.1, np.nan):
                    with self.subTest(who=who, residual=residual, spread=value):
                        got, r = verdicts(value, ("laps", who, residual))
                        self.assertEqual(got, {b: "no verdict" if b in hit else v for b, v in valid.items()})
                        for b in hit:
                            self.assertEqual(r[b]["unstable"], [f"laps {who} {residual}"])
        self.assertEqual(verdicts(limit, ("laps", "A", "numpy"))[0], valid)  # the limit itself is allowed
        self.assertEqual(verdicts(50.0, ("paced", "A", "numpy"), ("hard", "C", "numpy"))[0], valid)  # no recommendation uses them
        s = T["spread"]
        gone = analysis.recommend({**T, "spread": s[~((s.part == "laps") & (s.backend == "A") & (s.residual == "none"))]}, J)
        self.assertEqual({b: gone[b]["by_the_rule"] for b in "BCD"}, dict.fromkeys("BCD", "no verdict"))  # never measured is not stable

    def test_not_stable_never_hides_a_missed_criterion(self):
        """Both at once: no verdict, and the criterion is still named."""
        analysis, T, J = results()
        s, J = T["spread"].copy(), copy.deepcopy(J)
        s["spread_percent"], J["criteria"]["margin"]["met"] = 9.0, False
        r = analysis.recommend({**T, "spread": s}, J)
        self.assertEqual({b: (r[b]["by_the_rule"], r[b]["missed"]) for b in "BCD"}, dict(B=("no verdict", []), C=("no verdict", ["margin"]), D=("no verdict", ["margin"])))

    def test_the_recommendations_of_the_report(self):
        """The measurements as they are."""
        _, _, J = results()
        self.assertEqual({b: J["recommend"][b]["by_the_rule"] for b in "BCD"}, dict(B="optional", C="optional", D="not worth it"))
        for b in "BCD":
            self.assertEqual((J["recommend"][b]["correct"], J["recommend"][b]["missed"], J["recommend"][b]["unstable"]), (True, [], []))

    def test_the_report_says_what_the_tables_say(self):
        """Every table with measured numbers comes out of the raw results again, and the verdicts are those that were saved."""
        _, _, verdicts, tables = everything()
        text = (ROOT / "docs/phase5b.md").read_text()
        for name, t in tables.items():
            with self.subTest(table=name):
                self.assertIn(t, text)
        saved = json.loads((ROOT / "results/phase5b/tables/checks.json").read_text())
        same = lambda a, b: a == b if not isinstance(b, float) else abs(a - b) <= 1e-9 * max(abs(b), 1e-300)  # noqa: E731

        def compare(a, b, at=""):
            if isinstance(b, dict):
                self.assertEqual(set(a), set(b), at)
                for k in b:
                    compare(a[k], b[k], f"{at} {k}")
            else:
                self.assertTrue(same(a, b), (at, a, b))

        compare(json.loads(json.dumps(verdicts, default=float)), saved)

    def test_no_table_uses_the_solver_time_of_the_first_step(self):
        """In the measurements it lacks OSQP's setup where C and D accepted the first attempt (results/phase5b/README.md, "solve")."""
        analysis, T, _ = results()
        D = analysis.read(RAW)
        for k in ("steps", "hard_steps"):
            D[k].loc[D[k].step == 0, "solve"] = np.nan
        for name in ("fallback", "latency", "spread", "hard_runs", "paced"):  # those made from the two files
            pd.testing.assert_frame_equal(getattr(analysis, name)(D), T[name], check_exact=True)

    def test_far_apart_but_the_same_end(self):
        """deviations.csv has exactly the runs that it should have, with the distances of the comparison, and the report says what is in it."""
        analysis, _, J = results()
        got = pd.read_csv(RAW / "deviations.csv").set_index(["case", "by", "backend"]).sort_index()
        want = []
        for p in ("sb3", "numpy"):
            d = pd.read_csv(RAW / f"driving_recorded_{p}.csv.xz", low_memory=False)
            d["failure"] = d.failure.fillna("")
            want.append(d[~analysis.what_differs(d).drop(columns="steering").any(axis=1) & (d.position_off > 0.03)])
        want = pd.concat(want).set_index(["case", "by", "backend"]).sort_index()
        self.assertEqual(list(got.index), list(want.index))
        for c in ("position_off", "steer_off"):
            np.testing.assert_allclose(got[c], want[c], rtol=1e-4)
        x = J["deviations"]
        self.assertEqual((x["runs"], x["cases"], x["begins_in_accepted"], x["begins_with_inexact_osqp"], x["one_step_is_enough"], x["a_further_from_exact"]), (36, 12, 0, 36, 18, 10))
        self.assertLess(x["attempts_only_max"], 5.5e-6)
        self.assertLess(x["before_max"], 4e-9)

    def test_recorded_hard_cases_end_as_saved(self):
        """A few of the 6,814, with many fallbacks and little grip, among those that all four end in the same way: outcome, verdict and number of control steps."""
        import warnings

        from pilot.session.cases import setup_of
        from pilot.session.setup import track_of

        d = pd.read_csv(RAW / "driving_recorded_numpy.csv.xz", low_memory=False)
        same = d.groupby("case").agg(ends=("outcome", "nunique"), verdicts=("safe", "nunique"), steps=("steps", "nunique"), off=("steer_off", "max"), solves=("solves", "min"), track=("case", "size"))
        pick = same[(same.ends == 1) & (same.verdicts == 1) & (same.steps == 1) & (same.off < 1e-6)].sort_values("solves").index[-3:]
        rows = replay.same5a.recorded_rows().set_index("case", drop=False).loc[pick]
        d = d.set_index(["case", "backend"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for row in rows.astype(object).where(rows.notna(), None).to_dict("records"):
                s = setup_of(row)
                track = replay.same5a.on_rust(track_of(s)) if KERNEL == "rust" else track_of(s)
                for b in "CD":
                    r, pushes = replay.Driver(b, int(row["controller"].partition(":")[2]), "numpy").drive(s, track)
                    got, want = replay.same5a.judged(row, s, track, r, pushes), d.loc[(row["case"], b)]
                    with self.subTest(case=row["case"], backend=b):
                        self.assertEqual((got["outcome"], got["safe"], got["solver_failures"], len(r.log)), (want.outcome, want.safe, want.solver_failures, want.steps))


PLAN = "e500421d002763af53ba1a342a898ad225294523ceaa237721321f56f8aa699f"

if __name__ == "__main__":
    unittest.main()
