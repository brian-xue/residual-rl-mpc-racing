"""Tests of Phase V-C: the dynamics of the MPC in closed form (docs/phase5c.md). About a minute:

    uv run python tests/run.py -k phase5c

What they promise: nobody gets them who does not ask, the matrices are those of the model with exact derivatives, also where other closed forms divide by zero, and what is not a
number is rejected as before. No test looks at how long something takes.
"""

import copy
import functools
import hashlib
import importlib.util
import json
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from scipy.linalg import expm

from pilot import checkpoints, demo, dynamics, fastmpc, mpc, optin, riccati, runner, structured
from pilot.closedloop import ROOT
from pilot.control import BACKENDS, OPT_IN, make_controller
from pilot.kernel import rust_available
from pilot.runner import load_config

sys.path[:0] = [str(ROOT / "results/performance")]
import bench  # noqa: E402, the laps of the performance baseline

RAW = ROOT / "results/phase5c/raw"
KERNEL = "rust" if rust_available() else "python"
NAMES = ("structured", "structured-fused")
PLAN = "67ae1ec0a736c06e1ebdd59d494e802ca6d2ef7186156b51ad84ebe846079810"


@functools.lru_cache(maxsize=None)
def program(name):
    """A program of results/phase5c by its path. The earlier phases have programs of the same names, and their tests may run in this process: what they imported stays as it is."""
    keep = {n: sys.modules[n] for n in ("replay", "backends") if n in sys.modules}
    try:
        if name == "backends":
            s = importlib.util.spec_from_file_location("phase5c_backends", ROOT / "results/phase5c/backends.py")
            m = importlib.util.module_from_spec(s)
            s.loader.exec_module(m)
            return m
        return program("backends").load(f"phase5c_{name}", f"results/phase5c/{name}.py")
    finally:
        for n in ("replay", "backends"):
            sys.modules.pop(n, None)
        sys.modules.update(keep)


@functools.lru_cache(maxsize=1)
def everything():
    """(results/phase5c/analysis.py, its tables, its verdicts, the tables of the report), from the raw results."""
    analysis = program("analysis")
    return analysis, *analysis.everything(analysis.read(RAW))


def an_mpc(backend="structured", **config):
    with mock.patch.object(fastmpc, "FOR_STUDIES", None):
        c = make_controller("slip-mpc", load_config(), mpc_backend=backend)
        c.reset(None)
    return c.mpc


def random_points(n, seed=0):
    r = np.random.default_rng(seed)
    v = r.uniform(0.0, 20.0, n)
    v[::3] = r.uniform(0.0, 1.0, len(v[::3]))
    X = np.c_[r.uniform(-1, 1, n), r.uniform(-1.5, 1.5, n), r.uniform(-1.2, 1.2, n), r.uniform(-15, 15, n), v]
    return X, np.c_[r.uniform(-0.42, 0.42, n), r.uniform(-9.51, 9.51, n)], r.uniform(-1.5, 1.5, n)


def complex_step(m, x, u, kappa):
    """[A B c] by complex steps through the model written once more. Exact to rounding, and without anything of pilot/dynamics.py."""
    p = m.p
    L = p["lf"] + p["lr"]

    def f(y):
        _, e_psi, beta, r, v, delta, a = y
        v = v if v.real >= 0.5 else 0.5
        fzf, fzr = p["m"] * (9.81 * p["lr"] - a * p["h"]) / L, p["m"] * (9.81 * p["lf"] + a * p["h"]) / L
        fyf, fyr = p["mu"] * p["C_Sf"] * fzf * (delta - beta - p["lf"] * r / v), p["mu"] * p["C_Sr"] * fzr * (-beta + p["lr"] * r / v)
        return np.array([v * np.sin(e_psi + beta), r - v * kappa, (fyf + fyr) / (p["m"] * v) - r, (p["lf"] * fyf - p["lr"] * fyr) / p["I"], a], complex)

    y = np.concatenate([x, u]).astype(complex)
    J = np.array([f(y + 1e-30j * np.eye(7)[i]).imag / 1e-30 for i in range(7)]).T
    return np.c_[J, f(y).real - J @ y.real]


def reference(m, x, u, kappa, T):
    M = np.zeros((8, 8))
    M[:5] = complex_step(m, x, u, kappa)
    return expm(M * T)[:5]


def compiled(m, X, U, kap, T):
    Phi, Gam, w = m._disc_all(X, U, kap, T)
    return np.concatenate([Phi, Gam, w[:, :, None]], 2)


def drive(scenario, make, duration=None, laps=1):
    sc = bench.scenarios()[scenario]
    track = bench.tracks_of([scenario], KERNEL)[sc["track"]]
    c = make(track.cfg)
    for _ in range(laps):
        r = bench.one(runner.run, track, c, sc, **({} if duration is None else dict(duration=duration)))[0]
    return r, getattr(c, "base", c).mpc


def of(backend, seed=None):
    return lambda cfg: make_controller("slip-mpc", cfg, mpc_backend=backend) if seed is None else make_controller("slip-rl", cfg, checkpoints.find(seed, backend="numpy"), mpc_backend=backend)


class Base(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(fastmpc, "FOR_STUDIES", None))  # whatever another test has called

    def assertNear(self, a, b, limit, what=""):
        off = np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(1.0, np.abs(b))
        self.assertLess(off.max(), limit, what)


class Phase5cNames(Base):
    def test_the_default_is_as_before(self):
        cfg = load_config()
        self.assertEqual(BACKENDS["mpc"], ("fast", "reference"))
        self.assertIs(make_controller("slip-mpc", cfg).mpc_class, fastmpc.FastSlipMPC)
        self.assertEqual(set(OPT_IN["mpc"]), {*optin.BACKENDS, *structured.BACKENDS})
        self.assertEqual(set(structured.BACKENDS), set(NAMES))

    def test_by_name_and_by_config(self):
        cfg = load_config()
        for name, cls in structured.BACKENDS.items():
            for c in (make_controller("slip-mpc", cfg, mpc_backend=name), make_controller("slip-mpc", {**cfg, "backends": {"mpc": name}})):
                self.assertIs(c.mpc_class, cls)
                self.assertEqual(c.backends["mpc"], name)
            with mock.patch("sys.stdout"):
                demo.main(["--track", "Spielberg", "--mpc-backend", name])

    def test_who_does_not_ask_does_not_load_it(self):
        code = ("import sys; from pilot.control import make_controller; from pilot.runner import load_config\n"
                "for b in (None, 'equality'): make_controller('slip-mpc', load_config(), mpc_backend=b).reset(None)\n"
                "print([m for m in ('pilot.structured', 'pilot.dynamics') if m in sys.modules])")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(r.stdout.strip(), "[]")


class Phase5cMathematics(Base):
    @classmethod
    def setUpClass(cls):
        cls.m = an_mpc()

    def test_the_model_is_that_of_slip_mpc(self):
        """The reference of these tests has the model of the frozen SlipMPC, and today's finite differences agree with it within their own error."""
        X, U, kap = random_points(300)
        for x, u, k in zip(X, U, kap):
            M = complex_step(self.m, x, u, k)
            self.assertNear(M[:, :7] @ np.r_[x, u] + M[:, 7], mpc.SlipMPC.f(self.m, x, u, k), 1e-12)
        keep = (X[:, 4] < 0.5 - 1e-5) | (X[:, 4] > 0.5)  # just below the clamp a forward difference sees both sides
        old = np.concatenate([a if a.ndim == 3 else a[:, :, None] for a in fastmpc.FastSlipMPC._disc_all(self.m, X[keep], U[keep], kap[keep], 0.05)], 2)
        self.assertNear(compiled(self.m, X[keep], U[keep], kap[keep], 0.05), old, 1e-4)

    def test_all_stages_against_the_exponential(self):
        X, U, kap = random_points(600, 1)
        for T in (0.05, 0.03):
            E = compiled(self.m, X, U, kap, T)
            for i in range(len(X)):
                self.assertNear(E[i], reference(self.m, X[i], U[i], kap[i], T), 1e-12, (T, X[i], U[i]))

    def test_the_delay_is_the_linearisation_applied_to_its_own_point(self):
        X, U, kap = random_points(600, 2)
        for x, u, k in zip(X, U, kap):
            E = reference(self.m, x, u, k, 0.03)
            self.assertNear(self.m.predict(x, tuple(u), k, 0.03), E @ np.r_[x, u, 1.0], 1e-12, (x, u))

    def test_the_clamp(self):
        """At 0.5 m/s the derivative in the speed is that of above, as for a forward difference. Below there is none."""
        X, U, kap = random_points(60, 3)
        for v in (0.0, 0.3, np.nextafter(0.5, 0), 0.5, np.nextafter(0.5, 1), 0.501):
            X[:, 4] = v
            E = compiled(self.m, X, U, kap, 0.05)
            for i in range(len(X)):
                self.assertNear(E[i], reference(self.m, X[i], U[i], kap[i], 0.05), 1e-12, v)
            if v < 0.5:
                self.assertTrue((E[:, :4, 4] == 0.0).all())

    def test_phi_functions(self):
        """Against the exponential of a block matrix, for matrices that are singular, have equal eigenvalues, are zero, stiff, unstable or large."""
        r, Z = np.random.default_rng(4), []
        for scale in (0.0, 1e-9, 1e-3, 0.5, 1.9, 2.1, 6.0, 14.0):
            for _ in range(6):
                A = r.normal(size=(2, 2))
                Z.append(scale * A / max(np.abs(np.linalg.eigvals(A)).max(), 1e-9))
            a, b = r.normal(size=2), r.normal(size=2)
            Z.append(scale * np.outer(a, b) / max(abs(a @ b), 1e-9))  # singular
            Z.append(np.array([[-scale, 3.0], [0.0, -scale]]))  # one eigenvalue, no basis of eigenvectors
            Z.append(np.array([[-scale, 0.0], [0.0, -scale * (1 + 1e-9)]]))
        for z in Z:
            M = np.zeros((10, 10))
            M[:2, :2] = z
            for k in range(4):
                M[2 * k: 2 * k + 2, 2 * k + 2: 2 * k + 4] = np.eye(2)
            E, x = expm(M)[:2], dynamics.phis(z[0, 0] + z[1, 1], z[0, 0] * z[1, 1] - z[0, 1] * z[1, 0])
            size = max(1.0, np.abs(E[:, :2]).max())
            for k in range(5):
                self.assertLess(np.abs(x[2 * k] * np.eye(2) + x[2 * k + 1] * z - E[:, 2 * k: 2 * k + 2]).max(), 2e-12 * size, (k, z))

    def test_two_halves_are_a_whole(self):
        """Zero-order hold: the step over T is the step over T / 2 twice. No reference is needed for this."""
        X, U, kap = random_points(300, 5)
        half, whole = compiled(self.m, X, U, kap, 0.025), compiled(self.m, X, U, kap, 0.05)
        for a, b in zip(half, whole):
            H, W = np.eye(8), np.eye(8)
            H[:5], W[:5] = a, b
            self.assertNear(H @ H, W, 1e-12)

    def test_not_a_number(self):
        """It ends, stays not a number, and the attempt rejects it."""
        for i in range(5):
            for bad in (np.nan, np.inf):
                X, U, kap = random_points(20, 6)
                X[7, i] = bad
                E = compiled(self.m, X, U, kap, 0.05)
                if i > 0:  # nothing but itself depends on the lateral error, so no matrix has it
                    self.assertFalse(np.isfinite(E[7]).all(), (i, bad))
                self.assertTrue(np.isfinite(np.delete(E, 7, 0)).all())
                self.assertFalse(np.isfinite(self.m.predict(X[7], (0.0, 0.0), 0.0, 0.03)).all())


class Phase5cDriving(Base):
    def test_the_frozen_code_with_the_closed_forms(self):
        """What only the frozen SlipMPC can do uses the same methods: one stage and all stages give the same."""
        m, (X, U, kap) = an_mpc(), random_points(20, 7)
        E = compiled(m, X, U, kap, 0.05)
        for i in range(20):
            Phi, Gam, w = m._disc(X[i], tuple(U[i]), kap[i], 0.05)
            self.assertTrue(np.array_equal(np.c_[Phi, Gam, w], E[i]))

    def test_laps(self):
        """Pushes and low friction: the same end as with ``equality``, nearly the same commands, and both new backends the same bits. Two laps with the same controller."""
        for scenario, seed in (("Spielberg pushes", 2), ("Austin low", None)):
            (a, _), (b, m), (c, n) = (drive(scenario, of(k, seed), 12.0, laps=2) for k in ("equality", *NAMES))
            self.assertEqual((type(m), type(n)), tuple(structured.BACKENDS[k] for k in NAMES))
            self.assertEqual(bench.digest(b.log), bench.digest(c.log), scenario)
            self.assertEqual((len(a.log), a.end["outcome"], a.metrics["solver_failures"]), (len(b.log), b.end["outcome"], b.metrics["solver_failures"]))
            self.assertLess(np.abs(a.log.delta_cmd - b.log.delta_cmd).max(), 1e-3)
            self.assertLess(np.hypot(a.log.x - b.log.x, a.log.y - b.log.y).max(), 1e-2)

    def test_both_ways_through_the_fused_step(self):
        """A lap with pushes has steps that the attempt solves and steps that OSQP solves, and the fused backend counts its own time."""
        codes, real = [], optin.OptInSlipMPC.answer

        def answer(self, qp):
            r = real(self, qp)
            codes.append((self.code, self.iterations > 0))
            return r

        with mock.patch.object(optin.OptInSlipMPC, "answer", answer):
            r, _ = drive("Spielberg pushes", of("structured-fused"), 12.0)
        self.assertIn((riccati.ACCEPTED, False), codes)
        self.assertIn((riccati.LIMIT, True), codes)
        self.assertEqual(len(codes), len(r.log))
        self.assertGreater(r.log.solve_ms.min(), 0)

    def test_after_a_failed_solve(self):
        """OSQP fails once: both repeat the last command and go on from the steady state, with the same bits."""
        out = []
        for name in NAMES:
            n, real = [0], optin.OptInSlipMPC.answer

            def answer(self, qp):
                n[0] += 1  # noqa: B023
                if n[0] != 40:  # noqa: B023
                    return real(self, qp)  # noqa: B023
                real(self, qp)  # noqa: B023
                self.last = None
                return None, 0.0

            with mock.patch.object(optin.OptInSlipMPC, "answer", answer):
                r, _ = drive("Austin normal", of(name), 6.0)
            self.assertEqual(r.metrics["solver_failures"], 1)
            self.assertEqual(r.log.delta_mpc[39], r.log.delta_mpc[38])
            out.append(bench.digest(r.log))
        self.assertEqual(*out)

    def test_without_a_delay_and_with_other_limits(self):
        """What the controller does not use but the interface has: tau = 0, scaled slip limits, another smallest speed."""
        s = dict(v_ref_at=lambda s: 7.0 + 0.1 * np.sin(np.asarray(s)), a_ref_at=lambda s: 0.1 * np.cos(np.asarray(s)), kappa_at=lambda s: 0.1 * np.sin(np.asarray(s) / 3))
        for tau, scale, v_min in ((0.0, (1.0, 1.0), 0.5), (0.03, (0.7, 0.8), 0.5), (0.03, (1.0, 1.0), 3.0)):
            got = []
            for name in NAMES:
                m, x, cmd = an_mpc(name), np.array([0.05, -0.03, 0.01, 0.2, 7.0]), (0.02, 0.3)
                m.set_limit_scale(*scale)
                for i in range(4):
                    steer, accel, ok, _, pred = m.solve(*x, *cmd, 3.0 + 0.35 * i, **s, tau=tau, v_min=v_min)
                    self.assertTrue(ok)
                    x, cmd = pred[0, :5].copy(), (steer, accel)
                    got.append((steer, accel, *pred.ravel()))
            self.assertTrue(np.array_equal(got[:4], got[4:]), (tau, scale, v_min))


class Phase5cStudy(Base):
    def test_the_plan_was_not_changed_afterwards(self):
        """The file of the commit in which nothing was implemented yet."""
        self.assertEqual(hashlib.sha256((ROOT / "configs/phase5c.yaml").read_bytes()).hexdigest(), PLAN)

    def test_the_programs_that_were_timed(self):
        """The measurements are those of the programs that are here."""
        for r in json.loads((RAW / "machine.json").read_text()):
            for name, sha in r["source_sha256"].items():
                if "/" in name:
                    self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), sha, name)

    def test_the_marks_still_fit_the_code(self):
        """The program with marks drives the same lap, and every stage is found. Which core a step ran on is read with a function that only macOS has: elsewhere it is left out here."""
        m = program("timing").marks()
        if not hasattr(m._lib, "pthread_cpu_number_np"):
            self.enterContext(mock.patch.object(m, "cpu", lambda: 0))
        for name in NAMES:
            with m.Marks("stages") as tape:
                sc = bench.scenarios()["Spielberg pushes"]
                track = bench.tracks_of(["Spielberg pushes"], KERNEL)[sc["track"]]
                a = bench.one(tape.run, track, of(name)(track.cfg), sc, duration=12.0)[0]
            b, _ = drive("Spielberg pushes", of(name), 12.0)
            self.assertEqual(bench.digest(a.log), bench.digest(b.log))
            t = tape.take(bench.clock())
            fused, solved = t.n[1:-1, m.ID["mpc/fused"]] > 0, t.n[1:-1, m.ID["mpc/solve"]] > 0
            if name == "structured-fused":
                self.assertEqual((bool(fused[0]), bool(fused[1:].all())), (False, True))  # the first step has no last solution, and is left to the class before it
            else:
                self.assertFalse(fused.any())
            self.assertGreater(solved.sum(), 5)
            self.assertLess(solved.sum(), len(solved) / 2)

    def test_the_control_differs_only_in_the_step(self):
        V = program("backends")
        cfg = load_config()
        c, h = V.make("C", cfg), V.make("H", cfg)
        self.assertEqual({k for k in vars(h.mpc_class) if not k.startswith("__")}, {"_disc_all", "_disc"})
        self.assertIs(h.mpc_class.__bases__[0], c.mpc_class)
        (X, U, kap), m = random_points(50, 8), an_mpc("equality")
        X[:, 4] += 1.0  # not at the clamp
        exact = [compiled(self_, X, U, kap, 0.05) for self_ in (an_mpc(), m)]
        n = object.__new__(h.mpc_class)
        n.__dict__.update(m.__dict__)
        other = compiled(n, X, U, kap, 0.05)
        ratio = np.median(np.abs(other - exact[0])[np.abs(exact[1] - exact[0]) > 1e-8]) / np.median(np.abs(exact[1] - exact[0])[np.abs(exact[1] - exact[0]) > 1e-8])
        self.assertTrue(0.3 < ratio < 0.8, ratio)  # half the step, half the error

    def test_a_missed_criterion_is_never_hidden(self):
        """Any single one. A criterion that S and F share counts for both."""
        analysis, T, J, _ = everything()
        for who, k in [*(("", k) for k in analysis.SHARED), *((b, k) for b in "SF" for k in J["criteria"][b])]:
            x = copy.deepcopy(J)
            (x["criteria"][who] if who else x["criteria"])[k]["met"] = False
            r = analysis.recommend(T, x)
            for b in "SF":
                hit = who in ("", b)
                with self.subTest(criterion=k, of=who or "both", backend=b):
                    self.assertEqual((r[b]["correct"], r[b]["missed"]), (not hit, [k] if hit else []))
                    if hit:
                        self.assertNotIn(r[b]["by_the_rule"], ("adopt", "optional"))
                    else:
                        self.assertEqual(r[b]["by_the_rule"], J["recommend"][b]["by_the_rule"])

    def test_times_that_are_not_stable_support_nothing(self):
        """configs/phase5c.yaml, "stable": more than 5% between the processes is used for no verdict. What is said about F rests on S too."""
        analysis, T, J, _ = everything()
        limit, valid = analysis.C["stable"]["spread_percent"], {b: J["recommend"][b]["by_the_rule"] for b in "SF"}
        shaky = set(J["unstable"])
        for residual in analysis.RESIDUAL:
            for who, hit in (("C", "SF"), ("S", "SF"), ("F", "F")):
                for value in (limit + 0.1, np.nan):
                    s = T["spread"].copy()
                    at = (s.part == "laps") & (s.backend == who) & (s.residual == residual)
                    self.assertEqual(at.sum(), 1)
                    s.loc[at, "spread_percent"] = value
                    r = analysis.recommend({**T, "spread": s}, J)
                    self.assertEqual({b: r[b]["by_the_rule"] for b in "SF"}, {b: "no verdict" if b in hit else valid[b] for b in "SF"}, (who, residual, value))
        self.assertFalse({x for x in shaky if x.startswith("laps")} and "no verdict" not in valid.values())

    def test_the_report_says_what_the_tables_say(self):
        """Every table with measured numbers comes out of the raw results again, and the verdicts are those that were saved."""
        _, _, verdicts, tables = everything()
        text = (ROOT / "docs/phase5c.md").read_text()
        for name, t in tables.items():
            with self.subTest(table=name):
                self.assertIn(t, text)
        saved = json.loads((ROOT / "results/phase5c/tables/checks.json").read_text())

        def compare(a, b, at=""):
            if isinstance(b, dict):
                self.assertEqual(set(a), set(b), at)
                for k in b:
                    compare(a[k], b[k], f"{at} {k}")
            elif isinstance(b, float):
                self.assertLessEqual(abs(a - b), 1e-9 * max(abs(b), 1e-300), at)
            else:
                self.assertEqual(a, b, at)

        compare(json.loads(json.dumps(verdicts, default=float)), saved)

    def test_the_runs_are_those_of_before(self):
        """The timed runs are the runs of the notes, and C ends every recorded hard case as it did in Phase V-B."""
        x = everything()[2]["consistent"]
        self.assertEqual((x["not_as_noted"], x["c_against_phase5b"]), (0, dict(runs=6814, other=0)))

    def test_every_run_that_ends_differently_was_looked_at(self):
        analysis = everything()[0]
        d = pd.read_csv(RAW / "driving_recorded.csv.xz", low_memory=False)
        f = analysis.what_differs(d.assign(failure=d.failure.fillna("")))
        want = set(d.case[f.drop(columns="steering").any(axis=1)])
        got = pd.read_csv(RAW / "differences.csv") if (RAW / "differences.csv").exists() else pd.DataFrame(dict(case=[]))
        self.assertEqual(set(got.case), want)

    def test_every_run_that_drifts_apart_was_looked_at(self):
        d, far = pd.read_csv(RAW / "driving_recorded.csv.xz", low_memory=False), pd.read_csv(RAW / "deviations.csv")
        want = set(d.case[(d.position_off > 1e-3) | (d.steer_off > 1e-4)]) - set(pd.read_csv(RAW / "differences.csv").case)
        self.assertEqual(set(far.case), want)
        x = far[far.backend.isin(["S", "F", "H"])].merge(d[["case", "backend", "position_off"]], on=["case", "backend"], suffixes=("", "_saved"))
        self.assertEqual(len(x), 3 * len(want))
        self.assertLess((x.position_off / x.position_off_saved - 1).abs().max(), 1e-3)  # driven again, they are the same runs

    @unittest.skipUnless(KERNEL == "rust", "the simulated car in Rust")
    def test_the_simulated_car_sets_two_runs_apart_at_the_steering_stop(self):
        """Not a property of the MPC, and nothing to change here: it explains why no other rounding reproduces every hard case (docs/phase5c.md)."""
        import pilot_core

        from pilot.sim import vehicle_params

        p, dt, sv = vehicle_params(0.8), 0.01, 1.5
        x = np.array([0.0, 0.0, p["s_max"] - dt * sv, 4.0, 0.1, -1.5, 0.5])
        short, there = (p["s_max"] - pilot_core.rk4_step(x, np.array([sv + e / dt, -1.5]), dt, p)[2] for e in (-1e-12, 1e-12))
        self.assertLess(short, 1e-11)
        self.assertAlmostEqual(there, dt * sv / 6, places=9)

    def test_recorded_hard_cases_end_as_saved(self):
        """A few of the 6,814, with many fallbacks and little grip, among those that all end in the same way: outcome, verdict and number of control steps."""
        import warnings

        from pilot.session.cases import setup_of
        from pilot.session.setup import track_of

        points = program("points")
        d = pd.read_csv(RAW / "driving_recorded.csv.xz", low_memory=False)
        d = d[d.by == "numpy"]
        same = d.groupby("case").agg(ends=("outcome", "nunique"), verdicts=("safe", "nunique"), steps=("steps", "nunique"), off=("steer_off", "max"), solves=("solves", "min"))
        pick = same[(same.ends == 1) & (same.verdicts == 1) & (same.steps == 1) & (same.off < 1e-6)].sort_values("solves").index[-3:]
        rows = points.same5a.recorded_rows().set_index("case", drop=False).loc[pick]
        d = d.set_index(["case", "backend"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for row in rows.astype(object).where(rows.notna(), None).to_dict("records"):
                s = setup_of(row)
                track = points.same5a.on_rust(track_of(s)) if KERNEL == "rust" else track_of(s)
                for b in "SF":
                    r, pushes = points.Driver(b, int(row["controller"].partition(":")[2]), "numpy").drive(s, track)
                    got, want = points.same5a.judged(row, s, track, r, pushes), d.loc[(row["case"], b)]
                    with self.subTest(case=row["case"], backend=b):
                        self.assertEqual((got["outcome"], got["safe"], got["solver_failures"], len(r.log)), (want.outcome, want.safe, want.solver_failures, want.steps))


if __name__ == "__main__":
    unittest.main()
