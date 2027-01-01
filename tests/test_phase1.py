"""Regression tests of the packaged Phase I controllers. About 30 s:

    uv run python -m unittest discover -s tests -v

The policy files are not in git. Tests that need them are skipped without them; the same code paths are then covered with
a small stand-in policy (random weights, right shape), which is also compared with the original runner.
"""

import contextlib
import dataclasses
import io
import pathlib
import platform
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

from pilot import baseline, checkpoints, demo, residual_env, telemetry
from pilot.checkpoints import CheckpointError
from pilot.closedloop import LapSim, Scenario
from pilot.control import BACKENDS, Command, Observation, ReferenceData, SteeringResidualController, make_controller
from pilot.runner import CONFIG, load_config, run, standard_starts

SIGNALS = ["t", "x", "y", "yaw", "v", "delta", "slip", "yaw_rate", "delta_cmd", "accel_cmd", "delta_res", "a_res"]


def stand_in_policy(path, n_obs=38, n_act=2):
    """An untrained PPO policy with the arm R layout; output scaled up so that both residuals are clearly non-zero."""
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO

    class Env(gym.Env):
        observation_space = gym.spaces.Box(-5, 5, (n_obs,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (n_act,), np.float32)

    m = PPO("MlpPolicy", Env(), policy_kwargs=dict(net_arch=[128, 128]), seed=0, device="cpu")
    with torch.no_grad():
        m.policy.action_net.weight.mul_(20)
        m.policy.action_net.bias.copy_(torch.tensor([0.02, 0.5][:n_act]))
    m.save(path)
    return pathlib.Path(path)


def have_policies():
    try:
        checkpoints.find(2)
        return True
    except CheckpointError:
        return False


class Phase1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = pathlib.Path(tmp.name)
        cls.track = baseline.tracks("Austin")
        cls.fake = stand_in_policy(cls.tmp / "stand_in.zip")

    def controller(self):
        return make_controller("slip-rl", self.track.cfg, self.fake)

    def assertSameLap(self, a, b):
        for c in SIGNALS:
            np.testing.assert_array_equal(a.log[c], b.log[c], err_msg=c)
        self.assertEqual(a.end, b.end)

    # ---- equivalence with the original experiment
    def test_recorder_captures_the_observation_used_by_the_policy(self):
        from pilot import inference

        observation = np.arange(38, dtype=np.float32)
        model = mock.Mock()
        model.predict.return_value = (np.zeros(2), None)
        with mock.patch.object(inference, "model_in", return_value=model), \
                mock.patch.object(inference, "build_obs", return_value=observation):
            policy = inference._LapResidual(None, 0.1)
            with baseline.Recorder() as seen:
                policy(None)
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0], model.predict.call_args.args[0])

    def test_config_matches_the_experiment(self):
        ours, theirs = load_config(), baseline.original().CFG
        for k in ours:
            if k == "residual":
                for r in set(ours[k]) - {"apply_accel"}:
                    self.assertEqual(ours[k][r], theirs[k][r], r)
            else:
                self.assertEqual(ours[k], theirs[k], k)
        self.assertEqual((ours["speed_plan"]["v_cap"], ours["speed_plan"]["a_lat_cap"]), (8.4, 4.93906))

    def test_slip_mpc_equals_original(self):
        """With both backends of the MPC. The original experiment has the frozen code. On Apple Silicon the fast one agrees to the last bit; with another
        linear algebra library it may round differently."""
        for backend in BACKENDS["mpc"]:
            limit = 0.0 if backend == "reference" or (platform.system(), platform.machine()) == ("Darwin", "arm64") else 1e-6
            for job in baseline.jobs(False, ("slip-mpc",)):
                row, d = baseline.pair(job, mpc_backend=backend)
                self.assertEqual({k: v for k, v in d.items() if v > limit}, {}, (backend, row))

    @unittest.skipUnless(have_policies(), "policy files missing")
    def test_steering_residual_equals_original(self):
        for job in baseline.jobs(False, ("slip-rl:2",)):
            row, d = baseline.pair(job)
            self.assertEqual({k: v for k, v in d.items() if v}, {}, row)

    def test_stand_in_policy_equals_original(self):
        """Runs without the policy files: the original wrapper and ours must treat any policy the same way."""
        _, d = baseline.pair(("Austin", "slip-rl:2", (8.0, 0.8, 0), False), checkpoint=self.fake)
        self.assertEqual({k: v for k, v in d.items() if v}, {})

    def test_original_runner_finds_a_downloaded_policy(self):
        """In a fresh clone the policy is in checkpoints/ and the training folders are empty."""
        com = baseline.original()
        with mock.patch.object(com, "ResidualPolicy", com.ResidualPolicy):
            baseline.use_policy(com, self.fake)
            g = com.ResidualPolicy.from_rc(str(self.tmp / "training_folder/ckpt.zip"), com.CFG["residual"])
            self.assertEqual(g.model_path, str(self.fake))
            g = com.ResidualPolicy.from_rc(str(self.fake), com.CFG["residual"])
            self.assertEqual(g.model_path, str(self.fake))

    def test_comparison_notices_a_change(self):
        cfg = load_config(track="Austin")
        cfg["mpc"]["q_y"] *= 1.001
        with mock.patch.dict(baseline._C, {("ctrl", "slip-mpc", "Austin", "None", None): make_controller("slip-mpc", cfg)}):
            _, d = baseline.pair(("Austin", "slip-mpc", (8.0, 0.6, 0), False))
        self.assertGreater(d["steering command"], 0)
        self.assertGreater(d["trajectory"], 0)

    def test_reference_laps(self):
        """The frozen reference. Loose limits: it was made on one machine, and this test also runs on others."""
        import pandas as pd

        ref = pd.read_csv(baseline.DIR / "reference_laps.csv")
        for mu in (1.0, 0.6):
            m = run(self.track, make_controller("slip-mpc", self.track.cfg), 8.0, mu, 0.0).metrics
            r = ref[(ref.controller == "slip-mpc") & (ref.track == "Austin") & (ref.a_lat == 8) & (ref.mu_scale == mu) & (ref.start_s == 0) & (ref.ey0 == 0)].iloc[0]
            self.assertEqual(m["outcome"], r.outcome)
            self.assertAlmostEqual(m["max_ey"], r.max_ey, delta=0.01)
            if m["lap_time"]:
                self.assertAlmostEqual(m["lap_time"], r.lap_time, delta=0.05)

    # ---- controller behavior
    def test_repeat_and_reset(self):
        """Same lap twice, and again after a different lap in between, with one controller object and with a new one."""
        c = self.controller()
        first = run(self.track, c, mu_scale=0.8)
        self.assertSameLap(first, run(self.track, c, mu_scale=0.8))
        run(self.track, c, mu_scale=0.6, start_s=standard_starts(self.track)[1], ey0=0.2)
        self.assertSameLap(first, run(self.track, c, mu_scale=0.8))
        self.assertSameLap(first, run(self.track, self.controller(), mu_scale=0.8))

    def test_acceleration_residual_is_zero(self):
        c, wanted = self.controller(), []
        predict = c.policy.model.predict
        seen = []

        def spy(obs, **k):
            a = predict(obs, **k)
            seen.append(obs)
            wanted.append(a[0][1])
            return a

        with mock.patch.object(c.policy.model, "predict", spy):
            r = run(self.track, c, mu_scale=0.8)
        self.assertGreater(np.abs(wanted).min(), 0)  # the policy does ask for one ...
        self.assertTrue((r.log.a_res == 0).all())  # ... it is not applied ...
        np.testing.assert_array_equal(r.log.accel_cmd, r.log.a_mpc)
        self.assertTrue((np.array(seen)[:, residual_env.OBS_DIM] == 0).all())  # ... nor observed as the previous one
        self.assertGreater(r.log.delta_res.abs().max(), 0)
        np.testing.assert_allclose(np.array(seen)[1:, 9], r.log.delta_res[:-1] / 0.2, atol=1e-6)  # previous steering residual is

    def test_same_start_for_every_controller(self):
        cols = ["t", "s", "x", "y", "yaw", "v", "delta", "slip", "yaw_rate", "v_plan"]
        a, b = (run(self.track, c, mu_scale=0.6, start_s=404.586) for c in (make_controller("slip-mpc", self.track.cfg), self.controller()))
        self.assertEqual(a.scenario, b.scenario)
        np.testing.assert_array_equal(a.log.loc[0, cols].to_numpy(float), b.log.loc[0, cols].to_numpy(float))

    def test_controllers_are_not_told_the_friction(self):
        names = {f.name for c in (Observation, ReferenceData) for f in dataclasses.fields(c)}
        self.assertFalse([n for n in names if "mu" in n or "fric" in n or "sim" in n or "param" in n], names)
        got = []

        class Spy:
            name = "spy"

            def reset(self, ref, steer, accel):
                got.append(ref)

            def act(self, obs):
                got.append(obs)
                return Command(0.0, 0.0)

        sim = LapSim(self.track, Scenario(8.0, 0.6, 0.0), 0.0, self.track.cfg, trim_init=True, controller=Spy())
        sim.plan()
        sim.close()
        self.assertEqual([type(g) for g in got], [ReferenceData, Observation])

    def test_bad_command_is_an_error(self):
        class Bad:
            name = "bad"

            def reset(self, *a): ...

            def act(self, obs):
                return Command(float("nan"), 0.0)

        with self.assertRaisesRegex(ValueError, "non-finite"):
            run(self.track, Bad())

    # ---- checkpoints
    def test_missing_or_wrong_checkpoint(self):
        cfg = self.track.cfg
        text = self.tmp / "text.zip"
        text.write_text("no archive")
        small = stand_in_policy(self.tmp / "small.zip", n_obs=22, n_act=1)
        for path, msg in ((self.tmp / "none.zip", "does not exist"), (text, "not a Stable-Baselines3"), (small, "does not fit")):
            with self.assertRaisesRegex(CheckpointError, msg):
                make_controller("slip-rl", cfg, path)
        with self.assertRaisesRegex(ValueError, "needs a policy"):
            make_controller("slip-rl", cfg)
        with self.assertRaisesRegex(CheckpointError, "not found"):
            checkpoints.find(2, self.tmp)
        (self.tmp / checkpoints.entry(2)["asset"]).write_bytes(b"altered")
        with self.assertRaisesRegex(CheckpointError, "SHA-256"):
            checkpoints.find(2, self.tmp)

    def test_applying_the_acceleration_output_is_refused(self):
        cfg = load_config()
        cfg["residual"]["apply_accel"] = True
        with self.assertRaisesRegex(ValueError, "apply_accel"):
            SteeringResidualController(None, self.fake, cfg)

    def test_download_keeps_only_verified_files(self):
        src, dst = self.tmp / "src", self.tmp / "dst"
        src.mkdir()
        e = dict(seed=0, asset="p.zip", sha256=checkpoints.sha256(self.fake))
        with mock.patch.object(checkpoints, "manifest", lambda: dict(checkpoints=[e])), contextlib.redirect_stdout(io.StringIO()):
            (src / "p.zip").write_bytes(b"altered")
            with self.assertRaisesRegex(CheckpointError, "SHA-256"):
                checkpoints.download(src.as_uri(), dst)
            self.assertEqual(list(dst.iterdir()), [])
            (src / "p.zip").write_bytes(self.fake.read_bytes())
            checkpoints.download(src.as_uri(), dst)
        self.assertEqual([p.name for p in dst.iterdir()], ["p.zip"])

    def test_missing_policy_stops_the_command(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as e:
            demo.main(["--controller", "slip-rl", "--checkpoint-dir", str(self.tmp / "empty")])
        self.assertIn("No other controller was used", str(e.exception.code))
        self.assertEqual(out.getvalue(), "")

    # ---- telemetry and replay
    def test_telemetry_round_trip_and_replay(self):
        from pilot import replay

        r = run(self.track, self.controller(), mu_scale=0.6)
        tel = telemetry.from_result(r, self.track, checkpoints.identify(self.fake))
        path = telemetry.save(tel, self.tmp / "lap")
        back = telemetry.load(path)
        for c in ("t", "x", "y", "yaw", "v", "delta_cmd", "tire_use_rear"):
            np.testing.assert_array_equal(tel.data[c], back.data[c])
        self.assertEqual(set(back.data), set(back.meta["columns"]))
        self.assertEqual(set(telemetry.COLUMNS) - set(back.data), set())
        self.assertLessEqual(back.data[["tire_use_front", "tire_use_rear"]].to_numpy().max(), 1 + 1e-9)
        self.assertEqual(back.meta["end"]["outcome"], r.metrics["outcome"])
        self.assertNotIn(str(pathlib.Path.home()), path.with_name("lap.json").read_text())
        with mock.patch.object(residual_env, "_LapResidual", side_effect=AssertionError("replay must not load a policy")):
            img = replay.render([back], self.tmp / "f.png", track=self.track, still=1.0)
        self.assertGreater(img.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
