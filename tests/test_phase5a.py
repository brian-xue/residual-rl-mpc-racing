"""Tests of Phase V-A: the same driving with less computing (docs/phase5a.md). About a minute:

    uv run python tests/run.py -k phase5a

No test looks at how long something takes: that depends on the computer. Those with the released policies are skipped without the files.
"""

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import osqp
import pandas as pd
import yaml

from pilot import checkpoints, closedloop, demo, fastmpc, mpc, runner
from pilot.checkpoints import CheckpointError
from pilot.closedloop import ROOT
from pilot.control import BACKENDS, ReferenceData, SteeringResidualController, make_controller
from pilot.kernel import rust_available
from pilot.runner import CONFIG, load_config

sys.path.insert(0, str(ROOT / "results/performance"))
import bench  # noqa: E402, the laps of the performance baseline

KERNEL = "rust" if rust_available() else "python"


def policies() -> bool:
    try:
        checkpoints.find(2)
    except CheckpointError:
        return False
    return True


class Base(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(fastmpc, "FOR_STUDIES", None))  # whatever another test has called

    def folder(self) -> pathlib.Path:
        return pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

    def lap(self, scenario, make, duration=None, laps=1):
        """The last of ``laps`` laps of the performance baseline that ``make(cfg)`` drives: everything that was logged except the computing times, and the end."""
        sc = bench.scenarios()[scenario]
        track = bench.tracks_of([scenario], KERNEL)[sc["track"]]
        c = make(track.cfg)
        for _ in range(laps):
            r = bench.one(runner.run, track, c, sc, **({} if duration is None else dict(duration=duration)))[0]
        return r.log.drop(columns=["solve_ms", "act_ms"]), r.end, {k: v for k, v in r.metrics.items() if "_ms" not in k}

    def assertSameLap(self, a, b, **about):
        with self.subTest(**about):
            pd.testing.assert_frame_equal(a[0], b[0], check_exact=True)
            self.assertEqual(a[1:], b[1:])
            self.assertGreater(len(a[0]), 20)


class Phase5aMpc(Base):
    """FastSlipMPC and the frozen SlipMPC, chosen by name."""

    def test_who_computes(self):
        """The caller decides, then the config, then the default. ``enable`` is for the programs of finished studies and only moves the default."""
        cfg = load_config()
        for enabled, said, asked, want in ((None, None, None, "fast"), (None, None, "reference", "reference"), (None, "reference", None, "reference"), (None, "reference", "fast", "fast"),
                                           (True, None, None, "fast"), (False, None, None, "reference"), (False, "fast", None, "fast"), (True, None, "reference", "reference")):
            with self.subTest(enabled=enabled, config=said, caller=asked):
                fastmpc.enable(enabled)
                c = make_controller("slip-mpc", {**cfg, "backends": {"mpc": said}} if said else cfg, mpc_backend=asked)
                c.reset(None)
                self.assertIs(type(c.mpc), {"fast": fastmpc.FastSlipMPC, "reference": mpc.SlipMPC}[want])
                self.assertEqual(c.backends["mpc"], want)

    def test_a_wrong_name_is_an_error(self):
        cfg = load_config()
        for k in (dict(mpc_backend="Fast"), dict(mpc_backend="rust")):
            with self.assertRaisesRegex(ValueError, "unknown backend for mpc"):
                make_controller("slip-mpc", cfg, **k)
        for said, why in (({"mpc": "rust"}, "unknown backend for mpc"), ({"solver": "fast"}, "there is no solver")):
            with self.assertRaisesRegex(ValueError, why):
                make_controller("slip-mpc", {**cfg, "backends": said})

    def test_the_original_experiment_keeps_the_frozen_code(self):
        """The policies were trained with ``LapSim`` and its own MPC, and pilot.baseline compares with it. No choice reaches it."""
        fastmpc.enable()
        self.assertIs(closedloop.SlipMPC, mpc.SlipMPC)
        self.assertIsNot(mpc.SlipMPC, fastmpc.FastSlipMPC)
        self.assertNotIn("backends", load_config())  # nor does the frozen config choose

    def test_the_same_lap_with_pushes(self):
        """To the last bit. The second lap of a controller, so that the reset is in it."""
        for scenario in ("Austin low", "Silverstone pushes"):
            a, b = (self.lap(scenario, lambda cfg: make_controller("slip-mpc", cfg, mpc_backend=x), 12.0, laps=2) for x in ("reference", "fast"))  # noqa: B023
            self.assertSameLap(a, b, scenario=scenario)

    @unittest.skipUnless(policies(), "the released policies are not here")
    def test_the_same_lap_with_the_residual(self):
        for seed in (0, 1, 2):
            a, b = (self.lap("Spielberg pushes", lambda cfg: make_controller("slip-rl", cfg, checkpoints.find(seed), mpc_backend=x), 10.0) for x in ("reference", "fast"))  # noqa: B023
            self.assertSameLap(a, b, seed=seed)

    def test_a_failed_solve_has_the_same_consequences(self):
        """Every ninth time OSQP gives up, in three ways. Both repeat their last command and start the next solve without the last prediction."""
        real = osqp.OSQP.solve

        def lap(backend):
            n = []

            def solve(solver, *a, **k):
                r = real(solver, *a, **k)
                n.append(1)
                if len(n) % 9:
                    return r
                kind = len(n) // 9 % 3
                return SimpleNamespace(info=SimpleNamespace(status_val=7 if kind == 0 else 1), x=None if kind == 1 else np.full_like(r.x, np.nan) if kind == 2 else r.x)

            with mock.patch.object(osqp.OSQP, "solve", solve):
                return self.lap("Austin low", lambda cfg: make_controller("slip-mpc", cfg, mpc_backend=backend), 6.0)

        a, b = lap("reference"), lap("fast")
        self.assertEqual(a[2]["solver_failures"], len(a[0]) // 9)
        self.assertSameLap(a, b)
        failed = a[0].index[a[0].solver_ok == 0]
        np.testing.assert_array_equal(a[0].accel_cmd[failed], a[0].accel_cmd[failed - 1])

    def test_command_line_and_saved_laps_say_who_computed(self):
        out = self.folder()
        config = yaml.safe_load(CONFIG.read_text()) | {"backends": {"mpc": "reference"}}
        (out / "mine.yaml").write_text(yaml.safe_dump(config))
        saved = []
        for i, (args, want) in enumerate([((), "fast"), (("--mpc-backend", "reference"), "reference"), (("--config", str(out / "mine.yaml")), "reference")]):
            with contextlib.redirect_stdout(io.StringIO()) as text:
                demo.main(["--track", "Spielberg", "--telemetry", "--out", str(out / str(i)), *args])
            self.assertRegex(text.getvalue(), rf"backends +mpc: {want}\n")
            meta = next((out / str(i)).glob("*.json"))
            self.assertEqual(json.loads(meta.read_text())["backends"], {"mpc": want})
            saved.append(pd.read_csv(next((out / str(i)).glob("*.csv.gz")), float_precision="round_trip").drop(columns=["solve_ms", "act_ms"], errors="ignore"))
        for x in saved[1:]:
            pd.testing.assert_frame_equal(saved[0], x, check_exact=True)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            demo.main(["--mpc-backend", "rust"])
        self.assertEqual(BACKENDS["mpc"][0], "fast")


class Phase5aWalls(Base):
    """The distances to the walls, which the policy observes: computed before the first control step, once per track, and only if they are observed."""

    def new_track(self, **residual):
        """(track, its calls of the search for walls). Nothing is computed on it yet. Two calls make a table: left and right."""
        cfg = load_config(track="Spielberg")
        cfg["residual"] = {**cfg["residual"], **residual}
        track, calls = closedloop.Track(cfg), []
        search = track.geo.ray_wall_distance
        self.enterContext(mock.patch.object(track.geo, "ray_wall_distance", lambda *a: calls.append(1) or search(*a)))
        return track, calls

    def controller(self, cfg, **k):
        return make_controller("slip-rl", cfg, checkpoints.find(2), **k)

    def drive(self, track, c, calls):
        """A second on ``track``: the log, and how often walls were searched for before the first step and in all."""
        before, act = [], c.act
        with mock.patch.object(c, "act", lambda obs: before.append(len(calls)) or act(obs)):
            r = runner.run(track, c, 8.0, 0.8, 0.0, duration=1.0)
        return r.log.drop(columns=["solve_ms", "act_ms"]), before[0], len(calls)

    @unittest.skipUnless(policies(), "the released policies are not here")
    def test_before_the_first_step_and_once_per_track(self):
        track, calls = self.new_track()
        c = self.controller(track.cfg)
        self.assertEqual(calls, [])
        self.assertEqual(self.drive(track, c, calls)[1:], (2, 2))
        self.assertEqual(self.drive(track, c, calls)[1:], (2, 2))  # the next lap
        self.assertEqual(self.drive(track, self.controller(track.cfg), calls)[1:], (2, 2))  # and another controller

    @unittest.skipUnless(policies(), "the released policies are not here")
    def test_who_loads_ahead_can_ask_for_it(self):
        track, calls = self.new_track()
        c = self.controller(track.cfg)
        c.prepare(ReferenceData(track.ref, None, None, track.wall_side_clearance))
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.drive(track, c, calls)[1:], (2, 2))

    @unittest.skipUnless(policies(), "the released policies are not here")
    def test_the_numbers_and_the_laps_are_the_same(self):
        """Against a controller that computes them in its first step, as before Phase V-A."""
        tables, laps = [], []
        for early in (True, False):
            track, calls = self.new_track()
            c = self.controller(track.cfg)
            with contextlib.nullcontext() if early else mock.patch.object(c, "prepare", lambda ref: None):
                log, before, after = self.drive(track, c, calls)
            self.assertEqual((before, after), (2 if early else 0, 2))
            tables.append(track.wall_side_clearance())
            laps.append(log)
        for a, b in zip(*tables):
            np.testing.assert_array_equal(a, b)
        pd.testing.assert_frame_equal(*laps, check_exact=True)

    def test_not_without_need(self):
        """Neither for SlipMPC alone nor for a policy that does not observe walls."""
        track, calls = self.new_track()
        self.drive(track, make_controller("slip-mpc", track.cfg), calls)
        self.assertEqual(calls, [])
        for walls in (False, True):
            track, calls = self.new_track(obs_wall_clearance=walls)
            c = SteeringResidualController.__new__(SteeringResidualController)
            c.policy = SimpleNamespace(wall_obs=walls)
            c.prepare(ReferenceData(track.ref, None, None, track.wall_side_clearance))
            self.assertEqual(len(calls), 2 * walls)


if __name__ == "__main__":
    unittest.main()
