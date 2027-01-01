"""Tests of the performance baseline (results/performance/, docs/performance_baseline.md). About half a minute:

    uv run python tests/run.py -k performance

No test looks at how long something takes: that depends on the computer. They check that the marks add nothing but marks, that a lap with them is the same lap,
that the saved results fit together, and that the report says what the tables say. Those with the released policies are skipped without the files.
"""

import ast
import inspect
import json
import sys
import textwrap
import unittest

import numpy as np
import pandas as pd

from pilot import checkpoints, fastmpc, runner
from pilot.checkpoints import CheckpointError
from pilot.closedloop import ROOT
from pilot.kernel import rust_available

HERE = ROOT / "results/performance"
sys.path.insert(0, str(HERE))
import actors  # noqa: E402
import afterwards  # noqa: E402
import bench  # noqa: E402
import marks  # noqa: E402

REPORT = ROOT / "docs/performance_baseline.md"


def policies() -> bool:
    try:
        checkpoints.find(bench.C["policy"])
    except CheckpointError:
        return False
    return True


def analysis():
    """By its path: other phases have an analysis.py too."""
    import importlib.util

    s = importlib.util.spec_from_file_location("performance_analysis", HERE / "analysis.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


class PerformanceMarks(unittest.TestCase):
    def test_nothing_but_marks_is_added(self):
        """Without the marks, every function is the one in the file again."""
        tables = [(owner, name, m) for t in marks.TABLE.values() for (owner, name), m in t.items()] + [(runner, "run", marks.RUN)]
        self.assertGreater(len(tables), 15)
        for owner, name, m in tables:
            source = textwrap.dedent(inspect.getsource(getattr(owner, name)))
            with self.subTest(name=f"{owner.__name__}.{name}"):
                marked = marks.insert(source, m)
                self.assertNotEqual(ast.dump(marked), ast.dump(ast.parse(source).body[0]))
                self.assertEqual(ast.dump(marks.without(marked)), ast.dump(ast.parse(source).body[0]))

    def test_changed_code_is_noticed(self):
        for source in ("def f():\n    a = 2\n", "def f():\n    a = 1\n    a = 1\n"):  # gone, or there twice
            with self.assertRaisesRegex(ValueError, "found once"):
                marks.insert(source, [("a = 1", "loop")])

    def lap(self, controller, tier, kernel):
        """Three seconds with moderate pushes, without and with marks."""
        name, sc = "Spielberg pushes", bench.scenarios()["Spielberg pushes"]
        fastmpc.enable(bench.C["controllers"][controller][1])
        self.addCleanup(fastmpc.enable, None)
        track = bench.tracks_of([name], kernel)[sc["track"]]
        c = bench.controller_of(controller, track.cfg)
        m = marks.Marks(tier)
        before = {k: getattr(*k) for k in m.new}
        plain = bench.one(runner.run, track, c, sc, duration=3.0)[0]
        with m:
            self.assertNotEqual({k: getattr(*k) for k in m.new}, before)
            start = marks.time.perf_counter_ns()
            marked = bench.one(m.run, track, c, sc, duration=3.0)[0]
            end = marks.time.perf_counter_ns()
        self.assertEqual({k: getattr(*k) for k in m.new}, before)  # everything is as it was
        tape = m.take(end)
        self.assertEqual(bench.digest(plain.log), bench.digest(marked.log))
        n = len(plain.log)
        self.assertEqual((len(tape.ns), len(tape.solver), len(tape.cores)), (n + 2, n, n))
        self.assertLessEqual(tape.ns.sum(), end - start)  # every moment once
        self.assertTrue((tape.ns >= 0).all())
        np.testing.assert_array_equal(tape.solver[:, 0] % 25, 0)  # OSQP looks every 25 iterations
        return tape

    def test_a_lap_with_marks_is_the_same_lap(self):
        rust = "rust" if rust_available() else "python"
        for controller in ("slip", "fast"):
            for tier, kernel in (("stages", rust), ("deep", rust), ("plant", "python")):
                with self.subTest(controller=controller, tier=tier):
                    tape = self.lap(controller, tier, kernel)
                    inside = tape.inside()
                    self.assertEqual(("mpc/solve", "osqp/native") in inside, tier == "deep")
                    self.assertEqual(("plant", "phys/rk4") in inside, tier == "plant")
                    if tier == "plant":
                        self.assertTrue((inside["plant", "phys/rk4"][1][1:-1] == 5).all())  # physics steps per control interval

    @unittest.skipUnless(policies(), "the released policies are not here")
    def test_with_the_residual_too(self):
        for controller in ("slip_rl", "fast_rl"):
            with self.subTest(controller=controller):
                self.assertIn(("rl/observation", "obs/base"), self.lap(controller, "deep", "rust" if rust_available() else "python").inside())

    def test_one_linear_system_gives_the_command(self):
        """What the report says about the QP, on four seconds with a push: without limits where none matters, otherwise with those that hold."""
        before = {k: getattr(marks.osqp.OSQP, k) for k in ("setup", "update", "solve")}
        self.addCleanup(fastmpc.enable, None)
        t = afterwards.drive("fast", ["Silverstone pushes"], duration=4.0)
        self.assertEqual({k: getattr(marks.osqp.OSQP, k) for k in before}, before)
        t = t[t.step > 0]
        free = t.beyond_without_limits <= 1e-9
        self.assertGreater(min(free.sum(), (~free).sum()), 5)  # both kinds
        self.assertTrue((t.slip[free] == 0).all() and (t.steps[free] == 0).all() and (t.limits[free] == 0).all())  # OSQP does not see a limit there either
        self.assertTrue((t.polished == 1).all())
        self.assertLess(t.steering_off.max(), 1e-10)
        self.assertLess(t.acceleration_off.max(), 1e-8)

    def test_nobody_else_uses_the_benchmark(self):
        """The other ways to evaluate the policy, and the marks, stay out of the programs that drive."""
        for f in [*(ROOT / "pilot").glob("*.py"), *(ROOT / "pilot_core/src").glob("*.rs")]:
            text = f.read_text()
            for word in ("results/performance", "import actors", "import marks", "import afterwards", "NumpyActor", "TorchActor"):
                self.assertNotIn(word, text, f.name)


class PerformancePolicy(unittest.TestCase):
    @unittest.skipUnless(policies(), "the released policies are not here")
    def test_the_other_actors_give_the_same_action(self):
        from stable_baselines3 import PPO

        rng = np.random.default_rng(0)
        for seed in (0, 1, 2):
            model = PPO.load(checkpoints.find(seed), device="cpu")
            X = rng.normal(size=(300, model.observation_space.shape[0])).clip(-5, 5).astype(np.float32)
            ref = np.array([model.predict(x, deterministic=True)[0] for x in X])
            for actor in (actors.NumpyActor(actors.weights(model)), actors.TorchActor(model), actors.TorchPolicy(model)):
                a = np.array([actor.predict(x)[0] for x in X])
                self.assertEqual((a.shape, a.dtype), (ref.shape, ref.dtype))
                self.assertLessEqual(np.abs(a - ref).max(), bench.C["criteria"]["policy_action"], (seed, type(actor).__name__))


class PerformanceResults(unittest.TestCase):
    """The saved run: raw/, tables/ and the report."""

    @classmethod
    def setUpClass(cls):
        cls.an = analysis()
        cls.laps = pd.read_csv(HERE / "raw/laps.csv")

    def test_the_freeze_holds(self):
        """Settings and programs are those of the measured run."""
        from changed_since import measured_hash

        now = {k: measured_hash(k, v) for k, v in bench.source_hashes().items() if "/" in k}
        for run in json.loads((HERE / "raw/machine.json").read_text()):
            self.assertEqual({k: run["source_sha256"][k] for k in now}, now)

    def test_every_scenario_is_one_lap(self):
        """Bit for bit: with and without marks, both plants, SlipMPC and FastSlipMPC, every process."""
        w = self.laps.assign(residual=self.laps.controller.str.endswith("rl"))
        self.assertEqual(set(w.outcome), {"completed"})
        self.assertTrue(w.safe.all())
        self.assertEqual(w.groupby(["scenario", "residual"]).digest.nunique().max(), 1)
        self.assertEqual(len(w.groupby(["scenario", "residual"])), 2 * len(bench.scenarios()))
        ref = self.an.reference(dict(laps=self.laps))
        self.assertEqual((len(ref), int(ref.same.sum())), (32, 32))  # 4 controllers, 4 tracks, normal and low grip

    def test_the_tables_come_out_of_the_raw_results_again(self):
        D = self.an.read(HERE / "raw")
        tables, verdicts, text = self.an.everything(D)
        for name, t in tables.items():
            with self.subTest(table=name):
                saved = pd.read_csv(HERE / f"tables/{name}.csv")
                self.assertEqual(list(saved), list(t))
                self.assertEqual(len(saved), len(t))
                for c in saved.select_dtypes("number"):
                    np.testing.assert_allclose(saved[c].to_numpy(float), pd.to_numeric(t[c]).to_numpy(float), rtol=2e-5, atol=1e-9, err_msg=c)
        saved = json.loads((HERE / "tables/checks.json").read_text())
        for h, v in verdicts["hypotheses"].items():
            self.assertEqual((v["claim"], v["holds"]), (saved["hypotheses"][h]["claim"], saved["hypotheses"][h]["holds"]), h)
        report = REPORT.read_text()
        for name, table in text.items():
            self.assertIn(table, report, f"the report does not have the table {name!r} as analysis.py writes it")


if __name__ == "__main__":
    unittest.main()
