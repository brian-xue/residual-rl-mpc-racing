"""Tests of the Phase II benchmark (pilot.bench, pilot.score, pilot.line). About a minute; no policy file is needed:

    uv run python -m unittest discover -s tests -k phase2
"""

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from pilot import bench, line, score
from pilot.closedloop import LapSim, Scenario, Track
from pilot.control import make_controller
from pilot.runner import run
from pilot.sim import agent


def rows(plan, safe, times=None, mus=(0.6, 1.0), tracks=("A", "B"), starts=3):
    """A small results table: ``safe`` and ``times`` are given per run, in order track, friction, scenario."""
    cells = [(t, m, k) for t in tracks for m in mus for k in range(starts)]
    times = times if times is not None else [60.0] * len(cells)
    return pd.DataFrame([dict(plan=plan, controller="c", track=t, direction="forward", mu_scale=m, scenario=k, safe=bool(s), failure="" if s else "spin",
                              lap_time_exact=x if s else None) for (t, m, k), s, x in zip(cells, safe, times)])


class Phase2Scenarios(unittest.TestCase):
    def test_saved_scenarios_come_from_the_code(self):
        sc, tk = bench.load_scenarios(), bench.bench_track("Austin")
        starts = bench.make_starts(tk)
        for name, new in (("starts", starts), ("gates", bench.make_gates(tk, float(starts.s[0]))), ("p2_draws", bench.make_draws(tk, "phase2-p2-Austin")[0])):
            old = sc[name][sc[name].track == "Austin"].reset_index(drop=True)[list(new)]
            pd.testing.assert_frame_equal(old, new.reset_index(drop=True), check_exact=False, atol=1e-5, rtol=0)

    def test_scenarios_are_balanced_and_leave_the_final_tracks_alone(self):
        sc, c = bench.load_scenarios(), bench.spec()
        n = sc["p2_draws"].groupby(["track", "mu_scale"]).size()
        self.assertEqual(set(n), {c["p2"]["draws_per_track"] // len(c["mu_scale"]["main"])})
        self.assertEqual(set(sc["starts"].track), set(c["tracks"]["dev"] + c["tracks"]["val"]))
        self.assertFalse(set(sc["starts"].track) & set(c["tracks"]["final_new"] + c["tracks"]["final_reverse"]))

    def test_changed_settings_or_files_are_refused(self):
        with mock.patch.dict(bench._C, {"spec": {**bench.spec(), "a_lat": 7.0}}), self.assertRaisesRegex(ValueError, "has changed"):
            bench.load_scenarios()

    def test_each_limit_acts_alone(self):
        tk = bench.bench_track("Austin")
        v0, _ = bench.speeds(tk)
        for limits, lo, hi in (({"a_acc": 4.93906}, 4.0, 4.93906), ({"a_dec": 4.93906}, 4.93906, 4.0)):
            new = bench.with_plan(tk, limits)
            v, _ = bench.speeds(new)
            a = np.diff(np.r_[v, v[0]] ** 2) / (2 * tk.ref.ds)  # acceleration between neighbouring points
            self.assertGreaterEqual(a.min(), -lo - 1e-6)
            self.assertLessEqual(a.max(), hi + 1e-6)
            self.assertGreater(max(a.max(), -a.min()), 4.5)
            self.assertTrue((v >= v0 - 1e-9).all())
            self.assertEqual({k: x for k, x in new.cfg.items() if k != "speed_plan"}, {k: x for k, x in tk.cfg.items() if k != "speed_plan"})
        self.assertEqual(tk.cfg["speed_plan"]["a_acc"], 4.0)


class Phase2Driving(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = bench.bench_track("Austin")
        cls.gates = bench.scenarios_of("Austin")["gates"]
        cls.ctrl = make_controller("slip-mpc", cls.tk.cfg)
        cls.resets = []
        reset = cls.ctrl.reset
        with mock.patch.object(cls.ctrl, "reset", lambda *a: (cls.resets.append(1), reset(*a))):
            cls.stint = run(cls.tk, cls.ctrl, 8.0, 0.8, 0.0, goal_m=2 * cls.tk.ref.length + 3.0)
        cls.lap = run(cls.tk, cls.ctrl, 8.0, 0.8, 0.0)

    def test_laps_continue_without_a_reset(self):
        n, L = len(self.lap.log), self.tk.ref.length
        self.assertEqual(len(self.resets), 1)
        self.assertEqual(self.stint.metrics["outcome"], "completed")
        self.assertAlmostEqual(self.stint.end["progress"], 2 * L + 3, delta=0.15)
        a, b = self.stint.log.iloc[:n], self.lap.log
        for c in ("t", "x", "y", "v", "yaw", "yaw_rate", "slip", "delta", "delta_cmd", "accel_cmd"):
            np.testing.assert_array_equal(a[c], b[c], c)
        np.testing.assert_allclose(a.progress, b.progress, atol=1e-9)
        p = self.stint.log
        jump = np.hypot(np.diff(p.x), np.diff(p.y))  # the car moves on across the line, without a jump
        self.assertLess(jump.max(), 0.05 * p.v.max() * 1.05)

    def test_sectors_add_up_and_flying_lap_is_close_to_the_plan(self):
        t = bench.gate_times(self.stint, self.tk, self.gates, 0.0, 1)
        self.assertEqual(t.shape, (1, len(self.gates) + 1))
        self.assertTrue((np.diff(t[0]) > 0).all())
        self.assertAlmostEqual(np.diff(t[0]).sum(), t[0, -1] - t[0, 0], places=9)
        self.assertAlmostEqual(t[0, -1] - t[0, 0], self.lap.metrics["plan_lap_time"], delta=0.2)

    def test_crossing_times_match_the_100_hz_simulation(self):
        """Gate times come from samples every 50 ms. Compare with the position after every physics step."""
        cfg = {**self.tk.cfg, "kernel": "python"}
        sim = LapSim(self.tk, Scenario(8.0, 0.8, 0.0), 0.0, cfg, trim_init=True, controller=make_controller("slip-mpc", cfg), goal_m=90.0)
        fine, physics = [], sim._physics
        sim._physics = lambda: (physics(), fine.append((sim.t, *agent(sim.env).state[:2])))[0]
        while not sim.done:
            sim.plan(), sim.apply(), sim.advance_interval()
        log = pd.DataFrame(sim.rows)
        log["progress"] -= sim.progress0
        sim.close()
        t, x, y = np.array(fine).T
        for g in self.gates.iloc[1:5].itertuples():
            got = bench.crossing(log, g, g.s)
            d = (x - g.x) * np.cos(g.psi) + (y - g.y) * np.sin(g.psi)
            k = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0) & (np.abs(t[:-1] - got) < 0.5))[0]
            true = t[k] - d[k] * (t[k + 1] - t[k]) / (d[k + 1] - d[k])
            self.assertAlmostEqual(got, true, delta=1e-4, msg=g.sector)

    def test_wrong_direction_and_missing_crossings(self):
        g = pd.Series(dict(x=5.0, y=0.0, psi=0.0))
        t = np.arange(0, 2, 0.05)
        log = pd.DataFrame(dict(t=t, progress=1 + 4 * t + t**2, x=1 + 4 * t + t**2, y=0.1, v=4 + 2 * t, yaw=0.0, slip=0.0))
        self.assertAlmostEqual(bench.crossing(log, g, 5.0), np.sqrt(8) - 2, places=9)  # constant acceleration is exact
        self.assertIsNone(bench.crossing(log, pd.Series(dict(x=5.0, y=0.0, psi=np.pi)), 5.0))
        self.assertIsNone(bench.crossing(log.iloc[:10], g, 5.0))

    def test_recovery_and_time_lost(self):
        same = bench.recovery(self.lap, self.lap, self.tk.ref.length)
        self.assertEqual((same["recovered"], same["recovery_s"], same["time_lost"]), (True, 0.0, 0.0))
        d = bench.scenarios_of("Austin")["p2_draws"].iloc[3]
        row, _ = bench.simulate(dict(kind="recovery", plan=bench.reference_plan(), controller="slip-mpc", track="Austin", direction="forward", mu_scale=float(d.mu_scale), scenario=3))
        self.assertTrue(row["safe"] and row["recovered"])
        self.assertGreater(row["recovery_s"], 0.0)
        self.assertLess(abs(row["time_lost"]), 0.5)

    def test_failure_place_and_traces(self):
        from pilot import telemetry

        job = dict(kind="laps", plan=bench.reference_plan(), controller="slip-mpc", track="Austin", direction="forward", mu_scale=0.6, scenario=0)
        with tempfile.TemporaryDirectory() as tmp:
            row, _ = bench.simulate(job, traces=tmp)
            tel = telemetry.load(next(pathlib.Path(tmp).glob("laps/*.csv.gz")))
        self.assertEqual((row["failure"], row["fail_sector"]), ("wall_collision", "S2"))
        self.assertEqual(tel.meta["end"]["s"], row["fail_s"])
        log = self.lap.log.copy()
        log.loc[100:104, "e_y"] = 0.6
        with mock.patch.object(self.lap, "log", log):
            self.assertEqual(bench.failure_place("tracking", self.lap), (log.s[100], log.progress[100]))

    def test_reverse(self):
        fwd, rev = self.tk, bench.bench_track("Austin", "reverse")
        a, b = fwd.ref, rev.ref
        self.assertEqual(a.n, b.n)
        flip = lambda z: np.r_[z[0], z[:0:-1]]  # noqa: E731  (the same map points, in the other order)
        np.testing.assert_allclose(b.x, flip(a.x), atol=1e-6)
        np.testing.assert_allclose(b.kappa, -flip(a.kappa), atol=1e-6)
        np.testing.assert_allclose(np.cos(b.psi - flip(a.psi)), -1.0, atol=1e-9)
        (_, left, right), (_, rleft, rright) = fwd.wall_side_clearance(), rev.wall_side_clearance()
        np.testing.assert_allclose(rleft[:-1], flip(right[:-1]), atol=2e-3)
        np.testing.assert_allclose(rright[:-1], flip(left[:-1]), atol=2e-3)
        # driving backwards swaps braking and acceleration, so the passes must swap too
        va, _ = bench.speeds(bench.with_plan(fwd, dict(a_acc=4.0, a_dec=4.93906)))
        vb, _ = bench.speeds(bench.with_plan(rev, dict(a_acc=4.93906, a_dec=4.0)))
        np.testing.assert_allclose(vb, flip(va), atol=1e-6)
        row, sec = bench.simulate(dict(kind="laps", plan=bench.reference_plan(), controller="slip-mpc", track="Austin", direction="reverse", mu_scale=1.0, scenario=0))
        self.assertTrue(row["safe"], row["failure"])
        g = bench.scenarios_of("Austin", "reverse")["gates"]
        rel = np.mod(g.s.to_numpy()[1:] - g.s.iloc[0], b.length)
        self.assertTrue((np.diff(rel) > 0).all())

    def test_generated_line_is_drivable(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = pathlib.Path(tmp) / "line.csv"
            cfg = {**self.tk.cfg, "reference": {**self.tk.cfg["reference"], "source": "centerline"}}
            np.savetxt(f, np.c_[line.min_curvature(Track(cfg), 0.03)], delimiter=",", header="x, y")
            g = line.inspect(Track({**cfg, "reference": {**cfg["reference"], "line_file": str(f)}}))
        self.assertTrue(line.valid(g), g)
        self.assertLess(g["plan_time_s"], 1.015 * self.lap.metrics["plan_lap_time"])


class Phase2Scores(unittest.TestCase):
    def test_safety_is_judged_per_friction_level(self):
        ref = rows("r", [1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
        cand = rows("c", [1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1])  # one rescued at 0.6, one lost at 1.0: same total
        s = score.safety(ref, cand)
        self.assertEqual((s["unsafe_ref"], s["unsafe"], s["ok"]), (1, 1, False))
        self.assertEqual((s["lost"], s["rescued"]), (["A 1 #1: spin"], ["A 0.6 #1: spin"]))
        self.assertTrue(score.safety(ref, ref)["ok"])

    def test_pace_weights_cells_equally_and_reports_what_is_missing(self):
        ref = rows("r", [1] * 12)
        t = [54.0] * 3 + [60.0] * 9
        g = score.pace(ref, rows("c", [1, 0, 0] + [1] * 9, t))  # 10% faster in one of four cells, of which one pair is left
        self.assertAlmostEqual(g["percent"], 2.5)
        self.assertEqual((g["pairs"], g["pairs_total"], g["cells"], g["missing"]), (10, 12, 4, []))
        g = score.pace(ref, rows("c", [0, 0, 0] + [1] * 9, t))
        self.assertEqual((g["cells"], g["cells_total"], g["missing"], g["progress"]), (3, 4, ["A forward 0.6"], False))

    def test_unpaired_runs_are_refused(self):
        with self.assertRaisesRegex(ValueError, "differ"):
            score.safety(rows("r", [1] * 12), rows("c", [1] * 12).iloc[:-1])

    def test_disturbance_limit(self):
        ref = rows("r", [1] * 400, starts=100)
        for failed, ok in ((4, True), (5, False)):
            self.assertEqual(score.disturbances(ref, rows("c", [0] * failed + [1] * (400 - failed), starts=100))["ok"], ok)

    def test_starts_that_nobody_survives_are_counted(self):
        a = rows("p", [0, 0, 1, 1], starts=1)
        b = rows("p", [0, 1, 0, 1], starts=1).assign(controller="d")
        self.assertEqual(score.fail_for_all(pd.concat([a, b])).to_dict(), {"p": 1})

    def test_consistency(self):
        d = rows("p", [1, 1, 1, 0], starts=1).assign(**{f"lap{i}": 60 + 0.01 * i for i in range(1, 6)})
        k = score.consistency(d)
        self.assertEqual((k["stints"], k["failed"]), (4, 1))
        self.assertAlmostEqual(k["sd_ms"], 1e3 * np.std(0.01 * np.arange(1, 6), ddof=1), places=6)


if __name__ == "__main__":
    unittest.main()
