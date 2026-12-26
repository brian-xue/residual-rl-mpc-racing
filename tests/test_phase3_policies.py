"""Tests with the real Phase I policies: the failures that Phase II ended with, branches of them, recorded pushes, and saved experiments. Under a
minute. They need the three policy files of the release:

    uv run python -m pilot.checkpoints --download https://github.com/brian-xue/residual-rl-mpc-racing/releases/download/v1.0.0
    uv run python tests/run.py --no-skips -k phase3_policies

Without the files every test here is skipped, and ``tests/run.py`` says so. CI downloads them and accepts no skip.

Two runs on one computer have to be the same to the last bit, at every control step. Phase II saved no trajectories, only how a run ended and about thirty
values. A run that is compared with those has to have the same outcome, the same safety verdict, and values within a thousandth: ``pilot.session.cases.judge``,
and ``test_another_rounding_of_the_network`` below.
"""

import contextlib
import dataclasses
import hashlib
import io
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from pilot import checkpoints
from pilot.checkpoints import CheckpointError
from pilot.closedloop import ROOT
from pilot.session import Change, Push, Session, branch, cases, compare, experiment

SEEDS = [e["seed"] for e in checkpoints.manifest()["checkpoints"]]
HOW = "the policy files are not on this computer (docs/reproducing.md, 'Get the policy')"


def missing() -> list:
    out = []
    for s in SEEDS:
        try:
            checkpoints.find(s)  # reads the file and compares its SHA-256
        except CheckpointError:
            out.append(s)
    return out


def finished(setup, *changes):
    s = Session(setup, changes)
    s.advance()
    return s


def yaw(run):
    return np.concatenate([f["fine"]["yaw"] for f in run.frames])


class Rounded:
    """The network as another processor might compute it: the last digit of its single precision comes out in another way."""

    def __init__(self, model):
        self.model, self.rng = model, np.random.default_rng(0)

    def predict(self, obs, **kw):
        a, state = self.model.predict(obs, **kw)
        return (a + np.finfo(np.float32).eps / 2 * self.rng.uniform(-1, 1, a.shape)).astype(np.float32), state


@unittest.skipIf(missing(), HOW)
class WithTheReleasedPolicies(unittest.TestCase):
    def assertEndsAsSaved(self, row, run):
        r = cases.reproduced(row, run)
        self.assertEqual((r["level"], r["trajectory"]), ("endpoint", "not saved"), f"{row['case']}: {r['text']}")
        return r

    def test_the_files_are_the_released_ones(self):
        self.assertEqual(SEEDS, [0, 1, 2])
        for e in checkpoints.manifest()["checkpoints"]:
            data = checkpoints.find(e["seed"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), e["sha256"])
            with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(CheckpointError, "does not match the SHA-256"):  # one bit is enough
                (pathlib.Path(tmp) / e["asset"]).write_bytes(data[:999] + bytes([data[999] ^ 1]) + data[1000:])
                checkpoints.find(e["seed"], tmp)

    def story(self, name, end, first, *branches):
        """A saved failure ends as it did, a branch without a change is the same run, and the residual switched off from some moments on ends as told.
        ``first``: the rule that was broken first, and when."""
        row = cases.row_of(name)
        self.assertEqual((row["controller"], row["direction"], row["line"], row["mu_scale"]), ("slip-rl:0", "reverse", "L2", 0.6))
        a = finished(cases.setup_of(row))
        self.assertEqual((a.verdict["completed"], a.verdict["safe"], a.verdict["qualifying"]), (False, False, False))
        self.assertEndsAsSaved(row, a)
        self.assertEqual((a.verdict["failure"], a.first_violation["rule"]), (row["failure"], first[0]))
        self.assertAlmostEqual(a.first_violation["t"], first[1], delta=0.011)
        self.assertGreater(a.memory[5]["policy memory"].size, 0)
        same, before = branch(a, Change(len(a.frames) // 2))
        same.advance()
        self.assertTrue(before["identical"] and compare(a, same)["identical"])
        for at, change, want in ((None, None, end), *((at, Change(at, residual=0.0), want) for at, want in branches)):
            with self.subTest(name, at=at):
                b = a
                if change:
                    b, before = branch(a, change)
                    self.assertTrue(before["identical"], before["first"])
                    b.advance()
                    self.assertEqual(compare(a, b)["first"]["step"], at)
                    self.assertTrue(all(f["delta_res"] == 0 for f in b.frames[at:]))
                self.assertEqual(b.outcome, want[0])
                self.assertAlmostEqual(b.t, want[1], delta=0.011)
                self.assertEqual((b.verdict["completed"], b.verdict["safe"], b.verdict["qualifying"]), (True, True, False) if want[0] == "completed" else (False, False, False))

    def test_saopaulo(self):
        """Without the residual the lap is completed and safe, unless it is switched off too late. It is too slow to qualify, as the plan is."""
        self.story("saopaulo", ("spin", 7.98), ("spin", 7.98), (0, ("completed", 43.35)), (79, ("completed", 43.34)), (119, ("spin", 7.77)))

    def test_yasmarina(self):
        """The car is too far from the line a quarter of a second before it hits the wall. Without the residual it fails too, in other places."""
        self.story("yasmarina", ("wall_collision", 4.39), ("tracking", 4.15), (0, ("wall_collision", 25.57)), (44, ("spin", 6.00)), (60, ("spin", 4.26)))

    def test_another_seed(self):
        short = dataclasses.replace(cases.setup_of(cases.row_of("saopaulo")), duration=2.0)
        swapped = finished(short, Change(0, seed=1))
        self.assertEqual(yaw(swapped).tobytes(), yaw(finished(dataclasses.replace(short, seed=1))).tobytes())
        self.assertEqual((swapped.seed_at(0), finished(short, Change(9, seed=1, steps=3)).seed_at(12)), (1, 0))
        self.assertEqual(yaw(finished(dataclasses.replace(short, controller="slip-mpc"), Change(0, seed=0))).tobytes(), yaw(finished(short)).tobytes())  # a residual where there was none

    def test_another_rounding_of_the_network(self):
        """Then hardly a number is the same any more, but the failure is, and the saved values are close. The trajectory is another one, and is called that.
        A branch without a change has the same rounding and stays the same to the last bit, on every computer."""
        for name in ("saopaulo", "yasmarina"):
            with self.subTest(name):
                row = cases.row_of(name)
                a = Session(cases.setup_of(row))
                a.controller.policy.model.model = Rounded(a.controller.policy.model.model)
                a.advance()
                self.assertTrue(0 < self.assertEndsAsSaved(row, a)["largest"] < cases.CLOSE)
                self.assertEqual((a.outcome, f"{a.t:.2f}"), (row["outcome"], f"{row['time_s']:.2f}"))
                with tempfile.TemporaryDirectory() as tmp:
                    x = experiment.load(experiment.save(pathlib.Path(tmp) / "x", [finished(a.setup)])).runs[0]
                x.session = a
                r = x.reproduced()
                self.assertEqual((r["level"], r["trajectory"]), ("endpoint", "different"), r["text"])
                self.assertLess(r["first"], 5)

    def test_recorded_pushes(self):
        """One saved failure for each line, seed and kind of push, and one where the undisturbed run fails as well. All 4,802:
        ``python -m pilot.session --all pushes``."""
        t = cases.table()
        p = t[t.kind == "pushes"]
        some = [*p.groupby(["line", "controller", "push"]).case.first(), p[p.twin_failure.notna()].case.iloc[0]]
        self.assertEqual(len(some), 13)
        for case in some:
            with self.subTest(case):
                row = cases.row_of(case)
                s = cases.setup_of(row)
                self.assertEqual((len(s.pushes), s.pushes[0].steps, s.until_normal), (1, 2, row["twin_failure"] is None))
                a = finished(s)
                self.assertEndsAsSaved(row, a)
                self.assertFalse(a.verdict["safe"])
                self.assertEqual(sum("pushed" in f["flags"] for f in a.frames), 2)

    def test_a_push_and_what_would_have_been_without_it(self):
        row = cases.row_of("pushed")
        self.assertEqual((row["push"], row["value"], row["side"]), ("side", 35.0, 1))
        a = finished(cases.setup_of(row))
        self.assertEndsAsSaved(row, a)
        self.assertEqual([f["k"] for f in a.frames if f["push_force"]], [40, 41])
        b, before = branch(a, Change(at=40, push=0.0))
        b.advance()
        self.assertTrue(before["identical"])
        self.assertEqual((b.verdict["safe"], b.stopped), (True, True))  # back to normal, because it never left it
        by_time = dataclasses.replace(a.setup, pushes=(Push(force=35.0, at=40),))  # instead of the place that Phase II gave
        self.assertEqual(yaw(finished(by_time)).tobytes(), yaw(a).tobytes())

    def test_an_experiment_in_another_process(self):
        """A failure, a branch, a branch of the branch and one of that, saved here and driven again by a program that was started for it."""
        a = finished(cases.setup_of(cases.row_of("yasmarina")))
        b, _ = branch(a, Change(44, residual=0.0))
        b.advance()
        c, _ = branch(b, Change(70, steps=10, seed=2))
        c.advance()
        d, _ = branch(c, Change(75, steps=2, force=-20.0, moment=0.4))
        d.advance(3)  # saved before its end
        with tempfile.TemporaryDirectory() as tmp:
            f = experiment.save(pathlib.Path(tmp) / "nested", [d, b, a, c], "nested", "yasmarina")
            r = subprocess.run([sys.executable, "-W", "ignore", "-m", "pilot.session", "--experiment", str(f)], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(re.findall(r"(\d+)\. (?:from (\d))?.*: exact trajectory\. .* All (\d+) control steps of the trajectory are the same to the last bit", r.stdout), [("0", "", "88"), ("1", "0", str(len(b.frames))), ("2", "1", str(len(c.frames))), ("3", "2", "78")])

    def test_the_examples_of_the_guide(self):
        """The Python code in docs/console.md that uses a policy, as it is written there."""
        blocks = [c for c in re.findall(r"```python\n(.*?)```", (ROOT / "docs/console.md").read_text(), re.S) if "cases" in c]
        self.assertTrue(blocks)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
            for code in blocks:
                exec(code.replace("runs/console/", f"{tmp}/"), {})
        self.assertRegex(out.getvalue(), r"(?m)^Spun at 7\.98 s\nCompleted and safe, 43\.34 s\n\{'step': 79, ")
        self.assertRegex(out.getvalue(), r"(?m)^Spun at 3\.37 s\nSafe, stopped after 3\.05 s, back to normal\nSpun at 3\.54 s\n(exact trajectory\. .*\n){3}")


if __name__ == "__main__":
    unittest.main()
