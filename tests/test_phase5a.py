"""Tests of Phase V-A: the same driving with less computing (docs/phase5a.md). About a minute:

    uv run python tests/run.py -k phase5a

No test looks at how long something takes: that depends on the computer. Those that compare with Stable-Baselines3 are skipped where it or the released
archives are missing. The exported policies are in the repository, so everything else runs everywhere.
"""

import contextlib
import io
import importlib.util
import json
import os
import pathlib
import platform
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import numpy as np
import osqp
import pandas as pd
import yaml

from pilot import checkpoints, closedloop, demo, fastmpc, mpc, policy, inference, runner
from pilot.checkpoints import CheckpointError
from pilot.closedloop import ROOT
from pilot.control import BACKENDS, ReferenceData, SteeringResidualController, make_controller
from pilot.kernel import rust_available
from pilot.runner import CONFIG, load_config

sys.path[:0] = [str(ROOT / "results/phase5a"), str(ROOT / "results/performance")]
import bench  # noqa: E402, the laps of the performance baseline
import noise  # noqa: E402
import same  # noqa: E402


def program(name):
    """results/phase5a/<name>.py. The performance baseline has programs of the same names."""
    s = importlib.util.spec_from_file_location(f"phase5a_{name}", ROOT / f"results/phase5a/{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


KERNEL = "rust" if rust_available() else "python"
SEEDS = (0, 1, 2)
NEEDS = "needs Stable-Baselines3 and the released archives"
# Where FastSlipMPC and SlipMPC were compared: there every bit must agree. Another linear algebra library may round differently in one of them
ROUNDING = 0.0 if (platform.system(), platform.machine()) == ("Darwin", "arm64") else 1e-6


def policies() -> bool:
    """Can Stable-Baselines3 evaluate the released policies here? The exported ones are in the repository."""
    try:
        checkpoints.find(2)
    except CheckpointError:
        return False
    return importlib.util.find_spec("stable_baselines3") is not None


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
            self.assertGreater(len(a[0]), 20)
            if not ROUNDING:
                pd.testing.assert_frame_equal(a[0], b[0], check_exact=True)
                self.assertEqual(a[1:], b[1:])
                return
            off = np.nanmax(np.abs(a[0].to_numpy(float) - b[0].to_numpy(float)))
            print(f"largest difference in the log {off:.1e}", about, end=" ")
            self.assertEqual(list(a[0].shape), list(b[0].shape))
            self.assertLessEqual(off, ROUNDING)
            self.assertEqual([a[2][k] for k in ("outcome", "safe", "solver_failures")], [b[2][k] for k in ("outcome", "safe", "solver_failures")])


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

    def test_the_same_lap_with_the_residual(self):
        for seed, who in [*((s, "numpy") for s in SEEDS), *([(2, "sb3")] if policies() else [])]:
            a, b = (self.lap("Spielberg pushes", lambda cfg: make_controller("slip-rl", cfg, checkpoints.find(seed, backend=who), mpc_backend=x), 10.0) for x in ("reference", "fast"))  # noqa: B023
            self.assertSameLap(a, b, seed=seed, policy=who)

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
            pd.testing.assert_frame_equal(saved[0], x, **(dict(rtol=0, atol=ROUNDING) if ROUNDING else dict(check_exact=True)))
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
        return make_controller("slip-rl", cfg, checkpoints.find(2, backend="numpy"), **k)

    def drive(self, track, c, calls):
        """A second on ``track``: the log, and how often walls were searched for before the first step and in all."""
        before, act = [], c.act
        with mock.patch.object(c, "act", lambda obs: before.append(len(calls)) or act(obs)):
            r = runner.run(track, c, 8.0, 0.8, 0.0, duration=1.0)
        return r.log.drop(columns=["solve_ms", "act_ms"]), before[0], len(calls)

    def test_before_the_first_step_and_once_per_track(self):
        track, calls = self.new_track()
        c = self.controller(track.cfg)
        self.assertEqual(calls, [])
        self.assertEqual(self.drive(track, c, calls)[1:], (2, 2))
        self.assertEqual(self.drive(track, c, calls)[1:], (2, 2))  # the next lap
        self.assertEqual(self.drive(track, self.controller(track.cfg), calls)[1:], (2, 2))  # and another controller

    def test_who_loads_ahead_can_ask_for_it(self):
        track, calls = self.new_track()
        c = self.controller(track.cfg)
        c.prepare(ReferenceData(track.ref, None, None, track.wall_side_clearance))
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.drive(track, c, calls)[1:], (2, 2))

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


class Phase5aPolicy(Base):
    """The exported policies against Stable-Baselines3, and every reason not to use a file."""

    def make(self, seed=2, **k):
        return lambda cfg: make_controller("slip-rl", cfg, checkpoints.find(seed, backend="numpy"), **k)

    def test_recorded_answers(self):
        """Works without Stable-Baselines3: its answers to observations from driving are in the repository."""
        for seed, n, off in policy.check():
            with self.subTest(seed=seed):
                self.assertGreater(n, 200)
                self.assertLessEqual(off, policy.TOLERANCE)

    def test_the_files_say_what_they_are(self):
        original, exported = checkpoints.manifest(), checkpoints.manifest("numpy")
        self.assertEqual([e["seed"] for e in exported["checkpoints"]], list(SEEDS))
        self.assertEqual(exported["default_seed"], original["default_seed"])
        for e, o in zip(exported["checkpoints"], original["checkpoints"]):
            path = checkpoints.find(e["seed"], backend="numpy")  # compares the SHA-256
            meta = policy.load(path).meta
            self.assertEqual((e["source_sha256"], e["source_asset"], e["size_bytes"]), (o["sha256"], o["asset"], path.stat().st_size))
            self.assertEqual(meta["source"], dict(file=o["asset"], sha256=o["sha256"], format="Stable-Baselines3 PPO", training_steps=o["training_steps"], seed=o["seed"]))
            self.assertEqual(meta["network"], dict(sizes=[38, 128, 128, 2], activation="tanh", outputs="clipped to -1..1", dtype="float32"))
            self.assertEqual(meta["interface"], checkpoints.interface(load_config()["residual"]))
            self.assertEqual((len(meta["observation"]["inputs"]), len(meta["action"]["outputs"])), (38, 2))
            self.assertEqual(checkpoints.identify(path), dict(file=e["asset"], sha256=e["sha256"], phase1_seed=e["seed"], exported_from=o["sha256"]))

    @unittest.skipUnless(policies(), NEEDS)
    def test_exporting_again_gives_the_same_bytes(self):
        from pilot import export_policy

        for e in checkpoints.manifest("numpy")["checkpoints"]:
            out = self.folder()
            (out / "elsewhere.zip").write_bytes(checkpoints.find(e["seed"]).read_bytes())  # wherever the archive lies, and under any name
            self.assertLessEqual(export_policy.export(out / "elsewhere.zip", out / e["asset"]), policy.TOLERANCE)
            self.assertEqual(checkpoints.sha256(out / e["asset"]), e["sha256"])

    @unittest.skipUnless(policies(), NEEDS)
    def test_only_networks_that_come_out_the_same_are_exported(self):
        import gymnasium
        import torch
        from stable_baselines3 import PPO

        from pilot import export_policy

        released, out = PPO.load(checkpoints.find(2), device="cpu"), self.folder()

        class Env(gymnasium.Env):
            observation_space, action_space = released.observation_space, released.action_space

        for name, kw, why in (("relu", dict(activation_fn=torch.nn.ReLU), "tanh"), ("squashed", dict(use_sde=True, squash_output=True), "squashes")):
            PPO("MlpPolicy", Env(), use_sde="use_sde" in kw, policy_kwargs={k: v for k, v in kw.items() if k != "use_sde"}, device="cpu").save(out / f"{name}.zip")
            with self.assertRaisesRegex(CheckpointError, why):
                export_policy.export(out / f"{name}.zip", out / f"{name}.npz")
            self.assertEqual(list(out.glob("*.npz*")), [])

    def test_single_precision_one_observation_no_noise(self):
        p = policy.load(checkpoints.find(2, backend="numpy"))
        x = np.random.default_rng(1).normal(size=38)
        a, state = p.predict(x, deterministic=True)
        self.assertEqual((a.dtype, a.shape, state), (np.float32, (2,), None))
        np.testing.assert_array_equal(a, p.predict(x.astype(np.float32))[0])
        self.assertTrue(np.isnan(p.predict(np.full(38, np.nan))[0]).all())  # as Stable-Baselines3: a broken input does not become a command
        w, b = p.last
        np.testing.assert_array_equal(np.abs(policy.NumpyPolicy([*p.hidden, (1e4 * w, b)]).predict(x)[0]), 1.0)  # clipped
        for bad in (x[:-1], np.zeros((2, 38)), np.float32(0)):
            with self.assertRaisesRegex(ValueError, "one observation"):
                p.predict(bad)
        with self.assertRaisesRegex(ValueError, "noise"):
            p.predict(x, deterministic=False)

    def test_files_that_are_not_used(self):
        out, good = self.folder(), checkpoints.find(2, backend="numpy")
        p, data = policy.load(good), good.read_bytes()
        layers, about = [*p.hidden, p.last], {k: v for k, v in p.meta.items() if k not in ("format", "version", "network", "sha256")}

        def rewritten(change, name):
            """The file with other content, and a SHA-256 that fits it unless ``change`` sets one."""
            with np.load(good) as f:
                arrays = {k: f[k].copy() for k in f.files}
            meta = json.loads(arrays.pop("meta").tobytes())
            change(meta, arrays)
            if meta.get("sha256") == p.meta["sha256"]:
                meta["sha256"] = policy._digest(meta, arrays)
            np.savez(out / name, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrays)

        (out / "short.npz").write_bytes(data[:-3000])
        (out / "text.npz").write_text("not a policy")
        flipped = bytearray(data)
        flipped[len(data) // 2] ^= 1
        (out / "flipped.npz").write_bytes(flipped)
        np.savez(out / "other.npz", a=np.zeros(3))
        np.savez(out / "objects.npz", meta=np.array([{"format": policy.FORMAT}], dtype=object))
        rewritten(lambda m, a: a["weights_1"].__setitem__((3, 4), 0.5) or m.update(sha256="0" * 64), "changed.npz")
        rewritten(lambda m, a: m.update(version=2), "newer.npz")
        rewritten(lambda m, a: a.pop("bias_2"), "missing_layer.npz")
        rewritten(lambda m, a: a.update(bias_2=a["bias_2"].astype(np.float64)), "double.npz")
        rewritten(lambda m, a: a["weights_0"].__setitem__((0, 0), np.nan), "nan.npz")
        rewritten(lambda m, a: m["network"].update(activation="relu"), "relu.npz")
        policy.save(out / "small.npz", [(layers[0][0][:, :30], layers[0][1]), *layers[1:]], about)
        cfg = load_config()
        for name, why in (("none.npz", "does not exist"), ("short.npz", "cannot read"), ("text.npz", "cannot read"), ("flipped.npz", "cannot read|damaged"), ("other.npz", "not an exported policy"), ("objects.npz", "cannot read"),
                          ("changed.npz", "damaged or was changed"), ("newer.npz", "version 2"), ("missing_layer.npz", "does not hold"), ("double.npz", "does not hold"), ("nan.npz", "does not hold"), ("relu.npz", "does not hold"),
                          ("small.npz", "does not fit this controller")):
            with self.subTest(file=name), self.assertRaisesRegex(CheckpointError, why):
                make_controller("slip-rl", cfg, out / name, policy_backend="numpy")
        self.assertEqual(policy.save(out / "same.npz", layers, about).read_bytes(), data)

    def test_a_config_that_the_policy_was_not_trained_with(self):
        cfg, path = load_config(), checkpoints.find(2, backend="numpy")
        for change, why in ((dict(r_max=0.3), "r_max is 0.3, the policy was trained with 0.2"), (dict(accel_r_max=1.0), "accel_r_max"), (dict(obs_a_mpc=False), "inputs, outputs"), (dict(obs_wall_clearance=False), "inputs, outputs")):
            with self.assertRaisesRegex(CheckpointError, why):
                make_controller("slip-rl", {**cfg, "residual": {**cfg["residual"], **change}}, path)

    def test_who_evaluates(self):
        """The file decides. Who asks for the other one gets an error, never the other policy."""
        cfg, exported = load_config(), checkpoints.find(2, backend="numpy")
        for k, c in ((None, cfg), ("numpy", cfg), (None, {**cfg, "backends": {"policy": "numpy"}}), ("numpy", {**cfg, "backends": {"policy": "sb3"}})):
            self.assertEqual(make_controller("slip-rl", c, exported, policy_backend=k).backends, {"mpc": "fast", "policy": "numpy"})
        for k, c in (("sb3", cfg), (None, {**cfg, "backends": {"policy": "sb3"}})):
            with self.assertRaisesRegex(CheckpointError, "is an exported policy, but"):
                make_controller("slip-rl", c, exported, policy_backend=k)
        with self.assertRaisesRegex(ValueError, "unknown backend for policy"):
            make_controller("slip-rl", cfg, exported, policy_backend="onnx")
        with self.assertRaisesRegex(ValueError, "takes no checkpoint"):
            make_controller("slip-mpc", cfg, policy_backend="numpy")
        empty = self.folder()
        with self.assertRaisesRegex(CheckpointError, "not found"):
            checkpoints.find(2, empty, "numpy")
        (empty / "arm-r-seed2.npz").write_bytes(checkpoints.find(1, backend="numpy").read_bytes())  # an intact policy, but not the one asked for
        with self.assertRaisesRegex(CheckpointError, "does not match the SHA-256"):
            checkpoints.find(2, empty, "numpy")

    @unittest.skipUnless(policies(), NEEDS)
    def test_an_archive_is_not_read_as_an_exported_policy(self):
        with self.assertRaisesRegex(CheckpointError, "not an exported policy"):
            make_controller("slip-rl", load_config(), checkpoints.find(2), policy_backend="numpy")
        self.assertEqual(make_controller("slip-rl", load_config(), checkpoints.find(2)).backends, {"mpc": "fast", "policy": "sb3"})

    @unittest.skipUnless(policies(), NEEDS)
    def test_laps_agree_with_stable_baselines3(self):
        """Not to the last bit: the same end, and commands that differ less than a servo can follow."""
        for seed, scenario in zip(SEEDS, ("Austin low", "Silverstone pushes", "Spielberg pushes")):
            a, b = (self.lap(scenario, lambda cfg: make_controller("slip-rl", cfg, checkpoints.find(seed, backend=x)), 12.0) for x in ("sb3", "numpy"))  # noqa: B023
            with self.subTest(seed=seed):
                self.assertEqual((len(a[0]), a[1]["outcome"], a[2]["safe"], a[2]["solver_failures"]), (len(b[0]), b[1]["outcome"], b[2]["safe"], b[2]["solver_failures"]))
                for column, limit in (("delta_cmd", 1e-5), ("delta_res", 1e-5), ("accel_cmd", 1e-4), ("e_y", 1e-5), ("x", 1e-4)):
                    self.assertLess(np.abs(a[0][column] - b[0][column]).max(), limit, column)

    def test_the_acceleration_output_is_there_and_not_used(self):
        """The network keeps both outputs. The controller applies the first, and the policy sees 0 as its last acceleration residual."""
        cfg = load_config(track="Spielberg")
        c, seen = self.make()(cfg), []
        real = c.policy.model
        c.policy.model = SimpleNamespace(predict=lambda obs, **k: seen.append((obs.copy(), real.predict(obs)[0])) or (seen[-1][1], None))
        log = runner.run(closedloop.Track(cfg), c, 8.0, 0.65, 0.0, duration=3.0).log
        obs, said = (np.array(x) for x in zip(*seen))
        self.assertGreater(np.abs(said[:, 1]).max(), 0.05)
        self.assertEqual((np.abs(log.a_res).max(), np.abs(obs[:, 22]).max()), (0.0, 0.0))
        np.testing.assert_array_equal(log.delta_res, said[:, 0].astype(float) * cfg["residual"]["r_max"])
        np.testing.assert_allclose(obs[1:, 9], said[:-1, 0], atol=1e-6)  # and its own last steering residual
        first = c.policy.model.predict(obs[5])[0]
        np.testing.assert_array_equal(first, said[5])  # nothing is kept from the calls in between

    def test_without_pytorch(self):
        """In a process in which neither can be imported: the exported policy drives, and asking for the archive is an error that says so."""
        code = """
import sys
sys.modules["torch"] = sys.modules["stable_baselines3"] = None
from pilot import checkpoints, demo, policy
demo.main(["--track", "Spielberg", "--controller", "slip-rl", "--policy-backend", "numpy"])
policy.check()
from pilot.control import make_controller
from pilot.runner import load_config
with open(sys.argv[1], "wb") as f:
    import zipfile
    zipfile.ZipFile(f, "w").writestr("data", "{}")
try:
    make_controller("slip-rl", load_config(), sys.argv[1])
except checkpoints.CheckpointError as e:
    print(e)
"""
        r = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", "-c", code, str(self.folder() / "archive.zip")], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertRegex(r.stdout, r"backends +mpc: fast, policy: numpy\n")
        self.assertRegex(r.stdout, "needs PyTorch and Stable-Baselines3, and they are not installed here")

    def test_only_numpy_is_imported(self):
        """``pilot.policy`` can be used by itself, for example in a program that has its own simulator."""
        code = "import sys, pilot.policy; print(sorted({m.split('.')[0] for m in sys.modules} - set(sys.stdlib_module_names) - {'pilot', 'numpy', '__main__'}))"
        r = subprocess.run([sys.executable, "-S", "-c", f"import sys; sys.path += {[p for p in sys.path if p]!r}; {code}"], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(r.stdout.strip(), "[]")


class Phase5aReplacedPolicy(Base):
    """Another file under the same name is another policy. That is noticed by its content whenever a controller is made, and never looked at in a control step."""

    BACKENDS = ("numpy", "sb3") if policies() else ("numpy",)  # .github/workflows/checks.yml runs both

    def setUp(self):
        super().setUp()
        self.file, self.cfg = self.folder() / "policy", load_config()
        self.x = np.random.default_rng(0).normal(size=38).astype(np.float32)
        self.enterContext(mock.patch.dict(inference._MODELS))  # what these tests leave there is gone afterwards
        self.enterContext(mock.patch.dict(inference._READ))

    def released(self, seed, backend) -> bytes:
        return checkpoints.find(seed, backend=backend).read_bytes()

    def put(self, data: bytes):
        """Into the same file, with the date it had: only the content can tell."""
        old = self.file.stat() if self.file.exists() else None
        with open(self.file, "r+b" if old else "wb") as f:
            f.write(data)
            f.truncate()
        if old:
            os.utime(self.file, ns=(old.st_atime_ns, old.st_mtime_ns))
            self.assertEqual((self.file.stat().st_ino, self.file.stat().st_mtime_ns), (old.st_ino, old.st_mtime_ns))

    def controller(self, **k):
        return make_controller("slip-rl", self.cfg, self.file, **k)

    def lap(self):
        """What ``run_lap`` of the experiments gets for a lap."""
        return inference.ResidualPolicy.from_rc(str(self.file), self.cfg["residual"])()

    def assertSays(self, model, seed, backend):
        """``model`` answers as the released policy, read by itself."""
        want = inference.load_model(checkpoints.find(seed, backend=backend)).predict(self.x, deterministic=True)[0]
        np.testing.assert_array_equal(model.predict(self.x, deterministic=True)[0], want)

    def test_another_seed_under_the_same_name(self):
        for backend in self.BACKENDS:
            with self.subTest(backend=backend):
                self.put(self.released(0, backend))
                old = self.controller()
                self.assertSays(old.policy.model, 0, backend)
                self.put(self.released(2, backend))
                for new in (self.controller().policy, self.lap()):
                    self.assertSays(new.model, 2, backend)
                self.assertSays(old.policy.model, 0, backend)  # a controller keeps the policy that it was made with
                other = self.file.with_name("other")
                other.write_bytes(self.released(1, backend))
                other.replace(self.file)
                self.assertSays(self.lap().model, 1, backend)
        self.assertEqual(len({len(self.released(s, "numpy")) for s in SEEDS}), 1)  # so the size says nothing either

    def test_one_backend_after_the_other(self):
        for backend in (*self.BACKENDS, *self.BACKENDS):
            self.put(self.released(2, backend))
            self.assertEqual(self.controller().backends["policy"], backend)
        self.put(self.released(2, "numpy"))
        with self.assertRaisesRegex(CheckpointError, "is an exported policy, but"):
            self.controller(policy_backend="sb3")

    def test_a_damaged_file(self):
        """An error every time it is asked for, and the old policy is not used in its place."""
        for backend in self.BACKENDS:
            good = self.released(2, backend)
            flipped = bytearray(good)
            flipped[len(good) // 2] ^= 1
            for what, bad in (("one bit", bytes(flipped)), ("cut off", good[:-3000]), ("text", b"not a policy"), ("empty", b"")):
                with self.subTest(backend=backend, damage=what):
                    self.put(good)
                    self.controller()
                    self.put(bad)
                    for _ in range(2):
                        with self.assertRaises(CheckpointError):
                            self.controller()
                        with self.assertRaises(Exception):
                            self.lap()
                    self.put(good)
                    self.assertSays(self.controller().policy.model, 2, backend)
        self.file.unlink()
        with self.assertRaisesRegex(CheckpointError, "does not exist"):
            self.controller()
        with self.assertRaises(FileNotFoundError):
            self.lap()

    def test_a_policy_that_does_not_fit(self):
        p, out = policy.load(checkpoints.find(2, backend="numpy")), self.folder()
        layers, about = [*p.hidden, p.last], {k: v for k, v in p.meta.items() if k not in ("format", "version", "network", "sha256")}
        policy.save(out / "small.npz", [(layers[0][0][:, :30], layers[0][1]), *layers[1:]], about)
        policy.save(out / "other_scale.npz", layers, {**about, "interface": {**about["interface"], "r_max": 0.3}})
        cases = [("numpy", (out / "small.npz").read_bytes(), "inputs, outputs"), ("numpy", (out / "other_scale.npz").read_bytes(), "r_max is 0.2, the policy was trained with 0.3")]
        if "sb3" in self.BACKENDS:
            import gymnasium
            from stable_baselines3 import PPO

            class Env(gymnasium.Env):
                observation_space, action_space = gymnasium.spaces.Box(-5, 5, (30,), np.float32), gymnasium.spaces.Box(-1, 1, (2,), np.float32)

            PPO("MlpPolicy", Env(), device="cpu").save(out / "small.zip")
            cases.append(("sb3", (out / "small.zip").read_bytes(), "inputs, outputs"))
        for backend, bad, why in cases:
            with self.subTest(backend=backend, why=why):
                self.put(self.released(2, backend))
                self.controller()
                self.put(bad)
                for _ in range(2):
                    with self.assertRaisesRegex(CheckpointError, why):
                        self.controller()

    def test_an_unchanged_file_is_read_into_one_model(self):
        for backend in self.BACKENDS:
            self.put(self.released(2, backend))
            with self.subTest(backend=backend), mock.patch.object(inference, "load_model", wraps=inference.load_model) as load:
                model = self.controller().policy.model
                for change in (lambda: None, lambda: os.utime(self.file), lambda: self.put(self.released(2, backend)), lambda: self.file.unlink() or self.put(self.released(2, backend))):  # noqa: B023
                    change()  # new dates, written again, a new file: the same content
                    self.assertIs(self.controller().policy.model, model)
                    self.assertIs(self.lap().model, model)
                self.assertEqual(load.call_count, 1)

    def test_no_file_and_no_hash_in_a_control_step(self):
        """Nor at the start of a lap: a controller drives on when its file is gone."""
        self.put(self.released(2, "numpy"))
        c = self.controller()
        track = bench.tracks_of(["Spielberg pushes"], KERNEL)["Spielberg"]
        want = runner.run(track, c, 8.0, 0.8, 0.0, duration=1.0).log
        self.file.unlink()
        with mock.patch.object(inference, "model_in", side_effect=AssertionError), mock.patch.object(inference.hashlib, "sha256", side_effect=AssertionError):
            log = runner.run(track, c, 8.0, 0.8, 0.0, duration=1.0).log
        self.assertEqual(len(log), 20)
        np.testing.assert_array_equal(log.delta_cmd, want.delta_cmd)

    def test_what_was_checked_drives(self):
        """Even if the file is replaced while it is being checked."""
        self.put(self.released(0, "numpy"))
        real = checkpoints.interface
        with mock.patch.object(checkpoints, "interface", lambda rc: self.put(self.released(2, "numpy")) or real(rc)):
            c = self.controller()
        self.assertSays(c.policy.model, 0, "numpy")
        self.assertSays(self.controller().policy.model, 2, "numpy")

    def test_several_threads(self):
        """As in the console: one reads the file, the others wait for it."""
        self.put(self.released(2, "numpy"))
        real = inference.load_model
        with mock.patch.object(inference, "load_model", side_effect=lambda *a: time.sleep(0.05) or real(*a)) as load, ThreadPoolExecutor(8) as pool:
            models = [f.result() for f in [pool.submit(inference.model_in, str(self.file)) for _ in range(8)]]
        self.assertEqual((load.call_count, len(set(map(id, models)))), (1, 1))

    def test_the_baseline_check(self):
        """It keeps its controllers, to test their resets, but not when their policy has been replaced."""
        from pilot import baseline

        class Enough(Exception):
            pass

        drove = []
        with mock.patch.object(baseline, "run", lambda track, c, *a, **k: drove.append(c) or (_ for _ in ()).throw(Enough)), mock.patch.dict(baseline._C):
            for seed in (0, 2, 2):
                self.put(self.released(seed, "numpy"))
                with self.assertRaises(Enough):
                    baseline.pair(("Spielberg", "slip-rl:2", (8.0, 0.8, 0), False), checkpoint=self.file)
                self.assertSays(drove[-1].policy.model, seed, "numpy")
        self.assertIs(drove[1], drove[2])

    def test_programs_of_the_performance_baseline(self):
        """They put a model of their own in the place of the one that was read. It is used until the file has other content."""
        self.put(self.released(2, "numpy"))
        for known in (False, True):  # before anybody has read the file (cold.py), and after (bench.py)
            inference._MODELS[str(self.file)] = own = policy.NumpyPolicy([*(p := policy.load(self.file)).hidden, p.last], p.meta)
            with self.subTest(known=known):
                self.assertIs(self.controller().policy.model, own)
        self.put(self.released(1, "numpy"))
        self.assertSays(self.controller().policy.model, 1, "numpy")


class Phase5aNoise(unittest.TestCase):
    """The noise of a run can be repeated: it depends on the name of the run only, and who looks at a run later sees the one that was compared."""

    @classmethod
    def setUpClass(cls):
        rows = same.recorded_rows()
        cls.rows = rows.astype(object).where(rows.notna(), None).set_index("case", drop=False)

    def row(self, case) -> dict:
        return self.rows.loc[case].to_dict()

    def test_the_seed_of_a_run(self):
        self.assertEqual((noise.seed_of("L2-pushes-7876"), noise.seed_of("L0-p2-6816")), (176059229, 1092232267))  # saved results depend on it
        learned = self.rows[self.rows.controller.str.contains(":")].case
        self.assertEqual((len(learned), len({noise.seed_of(c) for c in learned})), (noise.N["runs"], noise.N["runs"]))
        first = noise.first_seeds()  # in the frozen comparison many runs had the same one
        self.assertEqual((len({first[c] for c in learned}), sum(first[c] == noise.seed_of(c) for c in learned)), (628, 628))

    @unittest.skipUnless(policies(), NEEDS)
    def test_groups_order_and_processes_do_not_matter(self):
        pushed = self.row("L2-pushes-8924")  # compared with an undisturbed run, which has noise too
        rows = [pushed, *map(self.row, self.rows[(self.rows.kind == "p2") & (self.rows.controller == pushed["controller"])].case[:3])]
        together = pd.DataFrame(noise.drive(rows)[0]).set_index("case")
        with contextlib.redirect_stdout(io.StringIO()):
            alone = pd.DataFrame([r for x in same.spread(noise.drive, [[r] for r in reversed(rows)], 2, "alone") for r in x[0]]).set_index("case")
        self.assertGreater(together.steer_off.min(), 0.0)
        pd.testing.assert_frame_equal(together, alone.loc[together.index], check_exact=True)

    @unittest.skipUnless(policies(), NEEDS)
    def test_the_replay_is_the_run_that_was_compared(self):
        """With the seed of either comparison. With another seed it is another run, and that is noticed."""
        afterwards, case = program("afterwards"), "L2-pushes-8924"
        group = next(t for t in same.recorded_tasks(same.recorded_rows()) if any(r["case"] == case for r in t))
        self.assertNotEqual(group[0]["case"], case)
        first = pd.DataFrame(same.recorded_task([group[0], self.row(case)])[0])
        again = pd.DataFrame(noise.drive([self.row(case)])[0])
        seeds = dict(noise=noise.first_seeds()[case], noise_again=int(again.noise_seed[0]))
        found = pd.DataFrame(afterwards.look((self.row(case), seeds)))
        self.assertEqual(list(found.variant), ["original", "all", "noise", "noise_again"])
        self.assertEqual(afterwards.not_the_same(found, first, again), [])
        wrong = pd.DataFrame(afterwards.look((self.row(case), {**seeds, "noise": noise.seed_of(case)})))  # as before the review
        self.assertEqual(afterwards.not_the_same(wrong, first, again), [(case, "noise")])


class Phase5aDifferences(unittest.TestCase):
    """Which recorded runs count as different from the run with Stable-Baselines3, and are looked at."""

    THINGS = ["outcome", "verdict", "solver_failures", "steps", "end_time", "lap_time", "steering"]

    def found(self, **change) -> list:
        """What is said about a run that differs from the other one in this, and in nothing else."""
        run = dict(case="a", variant="original", failure="spin", safe=False, outcome="spin", solver_failures=0, lap_time=np.nan, time_s=4.6, steps=92, steer_off=0.0)
        d = self.an.what_differs(pd.DataFrame([run, {**run, "variant": "all", **change}, {**run, "case": "b"}, {**run, "case": "b", "variant": "all"}]))
        self.assertEqual(list(d), self.THINGS)
        self.assertFalse(d.drop(index=1).any(axis=None))  # never the other runs
        return list(d.columns[d.loc[1]])

    @classmethod
    def setUpClass(cls):
        cls.an = program("analysis")

    def test_each_by_itself(self):
        for change, want in ((dict(), []), (dict(outcome="wall_collision"), ["outcome"]), (dict(failure="tracking"), ["outcome"]), (dict(failure=None), ["outcome"]), (dict(safe=True), ["verdict"]), (dict(solver_failures=1), ["solver_failures"]),
                             (dict(steps=93), ["steps"]), (dict(time_s=4.59), ["end_time"]), (dict(time_s=4.61), ["end_time"]), (dict(lap_time=60.0), ["lap_time"]), (dict(steer_off=1.1e-4), ["steering"]),
                             (dict(steps=91, time_s=4.55, steer_off=0.02), ["steps", "end_time", "steering"])):
            with self.subTest(change=change):
                self.assertEqual(self.found(**change), want)

    def test_rounding_is_no_difference(self):
        """The simulation ends runs at whole steps of 10 ms. The limit is half of that."""
        for change in (dict(time_s=4.6 + 1e-9), dict(time_s=4.6 - 1e-9), dict(time_s=np.nextafter(4.6, 5)), dict(steer_off=1e-4)):
            self.assertEqual(self.found(**change), [])
        self.assertEqual(self.an.REVIEW["different"]["end_time_s"], 0.01 / 2)
        self.assertEqual(self.found(time_s=round(4.6 - 0.01, 2)), ["end_time"])

    def test_the_run_that_was_missed(self):
        """L2-pushes-9950 ends at 4.60 s and with NumPy at 4.59 s, both with 92 control steps."""
        d = pd.read_csv(ROOT / "results/phase5a/raw/same_recorded.csv.xz", low_memory=False)
        x = self.an.what_differs(d)[d.variant == "all"].set_axis(d.case[d.variant == "all"])
        self.assertEqual(list(x.columns[x.loc["L2-pushes-9950"]]), ["end_time"])
        self.assertEqual(x.sum().to_dict(), dict(outcome=1, verdict=0, solver_failures=0, steps=2, end_time=3, lap_time=0, steering=9))
        self.assertEqual((len(x), int(x.any(axis=1).sum())), (6496, 11))
        self.assertFalse(self.an.what_differs(d)[d.variant.isin(["original", "fast"])].any(axis=None))


class Phase5aParting(unittest.TestCase):
    """What sets two runs apart (results/phase5a/afterwards.py), on runs that are made up: 20 control steps of 50 ms, 100 steps of the plant."""

    STOP, DT = 0.4189, 0.01

    @classmethod
    def setUpClass(cls):
        cls.after, cls.an = program("afterwards"), program("analysis")

    def run_(self, slip=0.0, solved=None, wheel=None, target=None, point=None):
        """The same run every time, except for: the slip angle, OSQP's solution in a control step, wheel and target in a step of the plant, the point of the line."""
        t = np.arange(1, 101) * self.DT
        steps = np.array([t, np.full(100, 0.1), np.full(100, self.STOP), np.full(100, 1.2), 0.3 + slip * np.ones(100)])
        said, points = [(50, 1, 1e-3, 0.5) for _ in range(20)], np.arange(20)
        for k, x in (solved or {}).items():
            said[k] = (75, -1, *x)
        for row, change in ((1, wheel), (2, target)):
            for k, x in (change or {}).items():
                steps[row, k:] = x
        for k in point or ():
            points[k] += 1
        return pd.DataFrame(dict(t=np.arange(20) * 0.05)), SimpleNamespace(said=said), np.tile([1e-3, 0.5], (20, 1)), steps, points

    def apart(self, **change) -> dict:
        return self.after.parting(self.run_(), self.run_(**change), self.STOP, self.DT)

    def test_two_equal_runs(self):
        x = self.apart()
        self.assertTrue(np.isnan([x[k] for k in ("osqp_t", "stop_t", "point_t", "apart_t")]).all())
        self.assertEqual((x["point_steps"], self.an.set_apart(x)), (0, "–"))

    def test_osqp(self):
        x = self.apart(solved={7: (1e-3 + 5e-5, 0.5), 9: (2e-3, 0.5)}, slip=2e-5)
        self.assertEqual([x[f"osqp_{k}_{who}"] for k in ("iterations", "polished") for who in ("original", "this")], [50, 75, True, False])
        np.testing.assert_allclose([x["osqp_t"], x["osqp_steer"], x["osqp_steer_exact"]], [0.35, 5e-5, 0.0])
        a, b = self.run_(), self.run_(solved={7: (1e-3 + 5e-5, 0.5)})
        b[2][7, 0] += 5e-5  # the problems differ as much as the solutions: OSQP did nothing
        self.assertTrue(np.isnan(self.after.parting(a, b, self.STOP, self.DT)["osqp_t"]))

    def test_the_steering_stop(self):
        x = self.apart(wheel={40: 0.1 + 0.002})
        np.testing.assert_allclose([x["stop_t"], x["stop_wheel_before"], x["stop_wheel"], x["stop_sixth"]], [0.41, 0.0, 0.002, 0.002])
        self.assertTrue(np.isnan(self.apart(wheel={40: 0.102}, target={40: 0.3})["stop_t"]))  # another command is another reason

    def test_the_point_of_the_line_and_which_came_first(self):
        x = self.apart(point=[12, 13])
        self.assertEqual((round(x["point_t"], 9), x["point_steps"]), (0.6, 2))
        for t, want in ((dict(stop_t=2.9), "steering stop, 2.90 s"), (dict(stop_t=2.9, osqp_t=2.8), "OSQP, 2.80 s"), (dict(stop_t=3.1), "–"), (dict(point_t=3.0, osqp_t=3.2), "point of the line, 3.00 s"), (dict(stop_t=1.0, apart_t=np.nan), "–")):
            with self.subTest(**t):
                self.assertEqual(self.an.set_apart(pd.Series({**dict(stop_t=np.nan, osqp_t=np.nan, point_t=np.nan, apart_t=3.0), **t})), want)


class Phase5aResults(unittest.TestCase):
    """The saved run of results/phase5a: raw/, tables/ and the report say the same."""

    HERE = ROOT / "results/phase5a"

    @classmethod
    def setUpClass(cls):
        cls.an = program("analysis")
        cls.D = cls.an.read(cls.HERE / "raw")

    def test_the_freeze_holds(self):
        """Settings and programs are those of the measured run."""
        from changed_since import measured_hash

        for run in [r for f in (self.HERE / "raw").glob("machine*.json") for r in json.loads(f.read_text())]:
            for f, h in run["source_sha256"].items():
                if "/" in f:
                    self.assertEqual(measured_hash(f, checkpoints.sha256(ROOT / f)), h, f)

    def test_the_timed_laps_are_the_laps_of_the_baseline(self):
        """Bit for bit in every process, except with the NumPy policy: there every process gives the same laps, and they are not those of Stable-Baselines3."""
        w = self.D["laps"][self.D["laps"].part != "paced"]
        self.assertEqual(set(w.outcome), {"completed"})
        self.assertTrue(w.safe.all())
        old = pd.read_csv(ROOT / "results/performance/raw/laps.csv")
        old = old.assign(residual=old.controller.str.endswith("rl")).groupby(["residual", "scenario"]).digest.first()
        for (v, n), g in w.groupby(["variant", "scenario"]):
            self.assertEqual(g.digest.nunique(), 1, (v, n))
            (self.assertNotEqual if v in ("numpy", "all") else self.assertEqual)(g.digest.iloc[0], old[not v.startswith("mpc_"), n], (v, n))

    def test_every_run_had_noise_of_its_own(self):
        """The control with noise after the review: all runs, each with the seed of its name, and what noise.py checked on the way."""
        d, run = self.D["noise_again"], json.loads((self.HERE / "raw/machine_noise.json").read_text())[-1]
        self.assertEqual((len(d), d.case.nunique()), (noise.N["runs"], noise.N["runs"]))
        self.assertEqual(d.noise_seed.tolist(), [noise.seed_of(c) for c in d.case])
        self.assertFalse(run["few"])
        self.assertEqual({k: v for k, v in run["checks"].items() if k.endswith("_differ")}, dict(reference_that_differ=[], groups_that_differ=[]))
        self.assertGreater(run["checks"]["sample"], 200)

    def test_the_runs_looked_at_are_those_of_the_comparisons(self):
        """Every value and every seed, and no run is missing that differs in anything."""
        d, first, again = (self.D[k] for k in ("differences_again", "same_recorded", "noise_again"))
        self.assertEqual(program("afterwards").not_the_same(d, first, again), [])
        self.assertEqual(set(d.case), set(first.case[(first.variant == "all") & self.an.what_differs(first).any(axis=1)]))
        self.assertIn("L2-pushes-9950", set(d.case))
        shared = noise.first_seeds()
        for v, seed in (("noise", shared.get), ("noise_again", noise.seed_of)):
            x = d[d.variant == v]
            self.assertEqual((len(x), x.noise_seed.tolist()), (d.case.nunique(), [seed(c) for c in x.case]), v)
        x = d[d.stop_t <= d.apart_t]
        self.assertEqual(sorted(x.case[x.variant == "all"]), ["L2-pushes-10927", "L2-pushes-7876", "L2-pushes-9950"])
        np.testing.assert_allclose(x.stop_wheel, x.stop_sixth, rtol=1e-4)  # what the last stage of a step of the plant counts

    def test_the_first_version_is_kept(self):
        """differences.csv is from before the review. It has ten runs, and in eight of them the noise is not that of the comparison. The report does not use it."""
        d, first = (self.D[k].set_index(["case", "variant"]).steer_off for k in ("differences", "same_recorded"))
        self.assertEqual((d.index.unique("case").size, "L2-pushes-9950" in d.index.unique("case")), (10, False))
        self.assertEqual({v: int((d.xs(v, level="variant") != first.loc[d.index].xs(v, level="variant")).sum()) for v in ("original", "all", "noise")}, dict(original=0, all=0, noise=8))

    def test_exported_seeds_have_every_digit(self):
        """tables/other_endings.csv says which noise a run had. The other runs have no seed. Because of these gaps pandas once made the column a float, and 176059229
        was written as 1.76059e+08."""
        raw = pd.read_csv(self.HERE / "raw/noise_again.csv.xz", dtype={"noise_seed": "Int64"}).set_index("case").noise_seed
        now = self.an.same_recorded(self.D)[1].to_csv(index=False, float_format="%.6g")  # as analysis.py writes it
        for where, file in (("tables/", self.HERE / "tables/other_endings.csv"), ("written now", io.StringIO(now))):
            with self.subTest(where):
                t = pd.read_csv(file, dtype={"noise_seed": str})
                own = t.variant == "noise_again"
                self.assertIn("L2-pushes-7876", set(t.case[own]))
                self.assertEqual([int(x) for x in t.noise_seed[own]], raw.loc[t.case[own]].tolist())  # int() accepts whole numbers only
                self.assertTrue(t.noise_seed[~own].isna().all())

    def test_the_tables_and_the_report_come_out_of_the_raw_results(self):
        tables, verdicts, text = self.an.everything(self.D)
        for name, t in tables.items():
            f = self.HERE / f"tables/{name}.csv"
            if not isinstance(t, pd.DataFrame) or not f.exists():  # the others are in raw/ as they are
                self.assertIn(name, ("prepare", "infer", "differences", "sizes", "load"))
                continue
            with self.subTest(table=name):
                saved = pd.read_csv(f)
                self.assertEqual((list(saved), len(saved)), (list(t), len(t)))
                for c in saved.select_dtypes("number"):
                    if pd.api.types.is_integer_dtype(t[c]):  # counts and seeds: no digit may be missing
                        pd.testing.assert_series_equal(saved[c].astype("Int64"), t[c].astype("Int64").reset_index(drop=True), check_exact=True)
                        continue
                    np.testing.assert_allclose(saved[c].to_numpy(float), pd.to_numeric(t[c]).to_numpy(float), rtol=2e-5, atol=1e-9, err_msg=c)
        saved = json.loads((self.HERE / "tables/checks.json").read_text())
        flags = lambda j: {(a, k): v.get("met", v.get("holds")) for a, d in j.items() for k, v in d.items()}  # noqa: E731
        self.assertEqual(flags(verdicts), flags(saved))
        report = (ROOT / "docs/phase5a.md").read_text()
        for name, table in text.items():
            self.assertIn(table, report, f"the report does not have the table {name!r} as analysis.py writes it")


if __name__ == "__main__":
    unittest.main()
