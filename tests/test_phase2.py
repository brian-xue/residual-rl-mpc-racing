"""Tests of the Phase II benchmark (pilot.bench, pilot.score, pilot.line) and its experiments. A few minutes; no policy file is needed:

    uv run python -m unittest discover -s tests -k phase2
"""

import pathlib
import runpy
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import yaml

from pilot import bench, disturb, line, oracle, room, score
from pilot.closedloop import LapSim, Scenario, Track
from pilot.control import make_controller
from pilot.disturb import Disturbance
from pilot.runner import load_config, run
from pilot.sim import NOMINAL_PARAMS, agent, set_plant
from pilot.trim import nearest_trim_state, trim_state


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
        for name, new in (("starts", starts), ("gates", bench.make_gates(tk, float(starts.s[0]))), ("p2_draws", bench.make_draws(tk, "Austin")[0])):
            old = sc[name][sc[name].track == "Austin"].reset_index(drop=True)[list(new)]
            new = new.reset_index(drop=True)
            if name == "p2_draws":
                old["failed_screen"] = old.failed_screen.fillna("")
            pd.testing.assert_frame_equal(old, new, check_exact=False, atol=1e-5, rtol=0, check_dtype=False)

    def test_scenarios_are_balanced_and_leave_the_final_tracks_alone(self):
        sc, c = bench.load_scenarios(), bench.spec()
        d = sc["p2_draws"]
        for flag in ("raw", "screened"):  # both sets have every slot once, at the friction of the raw draw
            x = d[d[flag]]
            self.assertEqual(set(x.groupby(["track", "mu_scale"]).size()), {c["p2"]["draws_per_track"] // len(c["mu_scale"]["main"])})
            self.assertTrue((x.groupby("track").slot.apply(lambda s: sorted(s) == list(range(100)))).all())
        self.assertTrue((d.raw | d.screened).all())
        new = d[d.replaces >= 0]
        self.assertTrue(((new.draw == 100 + new.replaces) & ~new.raw & new.screened).all())
        self.assertEqual(sorted(zip(new.track, new.replaces)), sorted(zip(*d[~d.screened][["track", "draw"]].to_numpy().T)))
        self.assertTrue((d.failed_screen.notna() == ~d.screened).all())
        self.assertEqual(set(sc["starts"].track), set(c["tracks"]["dev"] + c["tracks"]["val"]))
        self.assertFalse(set(sc["starts"].track) & set(c["tracks"]["final_new"] + c["tracks"]["final_reverse"]))

    def test_raw_draws_are_those_of_version_1(self):
        old = pd.read_csv(bench.V1 / "p2_draws.csv")
        new = bench.load_scenarios()["p2_draws"]
        pd.testing.assert_frame_equal(new[new.raw][list(old)].reset_index(drop=True), old)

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
        d = bench.limits_check(steps=10)  # no plan changes a constraint or a command of SlipMPC that sees the same reference
        self.assertEqual(len(d), 16)
        self.assertTrue(d.same_mpc_limits.all() and d.same_commands.all())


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
        d = bench.scenarios_of("Austin")["p2_draws"].set_index("draw").loc[3]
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

    def test_sector_profile(self):
        d = pd.DataFrame(bench.sector_profile(self.stint.log, self.tk, self.gates, 0.0, 1, 0.8))
        t = np.diff(bench.gate_times(self.stint, self.tk, self.gates, 0.0, 1)[0])
        self.assertEqual(list(d.sector), list(self.gates.sector))
        self.assertAlmostEqual(d.length.sum(), self.tk.ref.length, places=6)
        self.assertAlmostEqual(d.plan_time.sum(), self.lap.metrics["plan_lap_time"], delta=0.02)
        np.testing.assert_allclose(d.v_out.to_numpy()[:-1], d.v_in.to_numpy()[1:], atol=1e-9)
        self.assertTrue(((d.v_min <= d.v_apex + 1e-9) & (d.v_apex <= d.v_max + 1e-9) & (d.wall_min > 0)).all())
        self.assertTrue((d.length / d.v_max <= t + 0.02).all() and (d.length / d.v_min >= t - 0.02).all())

    def test_replacement_draws_are_found_by_their_number(self):
        d = bench.scenarios_of("Austin")["p2_draws"]
        d = d[d.replaces >= 0].iloc[0]
        row, _ = bench.simulate(dict(kind="p2", plan=bench.reference_plan(), controller="slip-mpc", track="Austin", direction="forward", mu_scale=float(d.mu_scale), scenario=int(d.draw)))
        self.assertEqual((row["start_s"], row["ey0"], row["raw"], row["screened"], row["slot"]), (d.s, d.ey0, False, True, d.replaces))

    def test_input_recorder(self):
        from pilot.diagnostics import InputRecorder

        class Net:
            def predict(self, obs, deterministic):
                return obs * 2, None

        r = InputRecorder(Net(), pd.DataFrame(dict(lo=[0.0, -1.0], hi=[1.0, 1.0])))
        for x in ([0.5, 0.0], [1.005, 0.0], [1.2, -3.0], [-0.5, 0.0]):  # 1.005 is within the margin
            np.testing.assert_array_equal(r.predict(np.array(x), deterministic=True)[0], 2 * np.array(x))
        t = r.take()
        self.assertEqual((t["steps"], t["any"], list(t["below"]), list(t["above"]), list(t["lo"])), (4, 2, [1, 1], [1, 0], [-0.5, -3.0]))
        self.assertEqual(r.seen, [])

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


class Phase2Disturbances(unittest.TestCase):
    """pilot.disturb: pushes and displacements of a driving car."""

    @classmethod
    def setUpClass(cls):
        cls.tk = bench.bench_track("Austin")
        cls.ctrl = make_controller("slip-mpc", cls.tk.cfg)

    def drive(self, d=None, track=None, **kw):
        return run(track or self.tk, self.ctrl, 8.0, **{**dict(mu_scale=0.8, start_s=30.0, duration=2.5), **kw}, disturb=d)

    def test_both_kernels_agree_and_nothing_changes_before(self):
        slow, plain = Track({**self.tk.cfg, "kernel": "python"}), self.drive()
        for kw in (dict(force=30.0, moment=-1.0), dict(offset=dict(ey0=0.1, epsi0=-0.05, dv0=0.3))):
            a, b = Disturbance(6.0, **kw), Disturbance(6.0, **kw)
            x, y = self.drive(a), self.drive(b, slow)
            self.assertEqual((a.t, a.m), (b.t, b.m))
            for c in ("x", "y", "v", "yaw", "yaw_rate", "slip", "delta", "delta_cmd", "accel_cmd", "e_y"):
                np.testing.assert_array_equal(x.log[c], y.log[c], c)
            n = int(round(a.t / 0.05))
            np.testing.assert_array_equal(x.log[["x", "y", "v", "slip"]][:n], plain.log[["x", "y", "v", "slip"]][:n])
            self.assertGreater(np.abs(x.log.e_y[n:] - plain.log.e_y[n:]).max(), 0.02)
        never = Disturbance(1e6, force=50.0)
        np.testing.assert_array_equal(self.drive(never).log.drop(columns=["solve_ms", "act_ms"]), plain.log.drop(columns=["solve_ms", "act_ms"]))
        self.assertIsNone(never.t)

    def test_a_push_adds_its_impulse(self):
        """With almost no friction the tires do not push back: the course and the yaw rate change by impulse / inertia."""
        x, y = self.drive(Disturbance(0.0, force=20.0, moment=0.2), mu_scale=1e-3, duration=0.2), self.drive(mu_scale=1e-3, duration=0.2)
        diff = lambda c: x.log[c].iloc[-1] - y.log[c].iloc[-1]  # noqa: E731
        self.assertAlmostEqual((diff("yaw") + diff("slip")) * x.log.v.iloc[-1], 20.0 * 0.1 / NOMINAL_PARAMS["m"], delta=0.01)
        self.assertAlmostEqual(diff("yaw_rate"), 0.2 * 0.1 / NOMINAL_PARAMS["I"], delta=0.01)

    def test_a_moved_car_is_where_a_p2_start_would_be_and_keeps_its_history(self):
        o, d, resets = dict(ey0=0.15, epsi0=-0.06, dv0=0.4), Disturbance(6.0, offset=dict(ey0=0.15, epsi0=-0.06, dv0=0.4)), []
        reset = self.ctrl.reset
        with mock.patch.object(self.ctrl, "reset", lambda *a: (resets.append(1), reset(*a))):
            x = self.drive(d)
        self.assertEqual(len(resets), 1)
        k = int(round(d.t / 0.05))
        a, b = x.log.iloc[k], self.drive(start_s=d.s, duration=0.05, **o).log.iloc[0]
        for c in ("x", "y", "v"):
            self.assertAlmostEqual(a[c], b[c], places=6)
        self.assertAlmostEqual(a.yaw + a.slip, b.yaw + b.slip, places=6)  # the same course
        self.assertEqual((a.yaw_rate, a.slip, a.delta), (d.before["yaw_rate"], d.before["beta"], d.before["delta"]))

    def test_one_case(self):
        ev = [dict(kind="side", level="mild", value=15.0, side=1), dict(kind="yaw", level="strong", value=9.0, side=-1)]
        p = disturb.places("Austin").iloc[0]
        r = disturb.simulate(dict(track="Austin", corner=p.corner, place=p.place, turn=p.turn, s=p.s, plan=bench.reference_plan(), controller="slip-mpc", mu_scale=0.8, events=ev))
        self.assertLess(max(abs(x["place_error"]) for x in r), disturb.NEAR + 1e-9)
        self.assertEqual((r[0]["safe"], r[0]["recovered"], r[1]["safe"], r[0]["twin_failure"]), (True, True, False, ""))
        self.assertGreater(r[0]["peak_dey"], 0.01)
        self.assertLess(abs(r[0]["time_lost"]), 0.05)
        self.assertGreater(r[1]["fail_t"], 0.0)
        # a car that crashes on its own before it could be pushed: reported, not driven
        with mock.patch.dict(disturb._C, crash=bench._Constant(0.4, 0.0)):
            r = disturb.simulate(dict(track="Austin", corner=p.corner, place=p.place, turn=p.turn, s=p.s, plan=bench.reference_plan(), controller="crash", mu_scale=0.8, events=ev))
        self.assertEqual({x["failure"] for x in r}, {disturb.BEFORE})
        self.assertTrue(all(x["twin_failure"] for x in r))

    def test_places(self):
        d, g = disturb.places("Catalunya"), bench.scenarios_of("Catalunya")["gates"].set_index("sector")
        fixed = d[d.plan == ""].set_index(["corner", "place"]).s
        for c in d.corner.unique():
            self.assertAlmostEqual(fixed[c, "entry"], g.s[c], places=5)
            self.assertAlmostEqual((fixed[c, "entry"] - fixed[c, "approach"]) % self.tk.ref.length, 10.0, places=5)
        self.assertGreaterEqual(d.straight_m.min(), disturb.spec()["places"]["min_straight_m"])
        own = d[d.place == "braking"].pivot(index="corner", columns="plan", values="s")
        gap = np.array([(fixed[c, "entry"] - own.loc[c]) % bench.bench_track("Catalunya").ref.length for c in own.index])
        self.assertTrue((np.diff(gap[:, [list(own).index(p) for p in disturb.spec()["plans"]]], axis=1) >= 0).all())  # faster plans brake earlier


class Phase2Oracle(unittest.TestCase):
    """pilot.oracle: speed plans that know the friction, and nothing else that does."""

    def test_plans(self):
        ref = bench.limits_of(bench.reference_plan())
        base = bench.bench_track("Austin")
        cap = base.cfg["speed_plan"]["a_lat_cap"]
        self.assertEqual(oracle.limits("c0.80_v8.4", 0.6), {**ref, "a_lat_cap": cap})  # Phase I itself
        v = lambda n, mu: bench.speeds(bench.with_plan(base, oracle.limits(n, mu)))[0]  # noqa: E731
        np.testing.assert_array_equal(v("c0.80_v8.4", 0.6), bench.speeds(base)[0])
        np.testing.assert_array_equal(v("c0.75_v10", 0.6), v("f0.75_v10", 1.0))  # f plans keep the cap for friction 0.6
        self.assertAlmostEqual(oracle.limits("c0.80_v10", 1.0)["a_lat_cap"] / cap, 1 / 0.6, places=5)
        x = oracle.limits("c0.80_v10_x", 1.0)
        self.assertAlmostEqual(x["a_dec"] / x["a_lat_cap"], ref["a_dec"] / cap, places=5)
        self.assertGreater(v("c0.80_v10", 1.0).max(), 9.99)
        self.assertGreater((v("c0.90_v8.4", 1.0) ** 2 * np.abs(base.ref.kappa)).max(), 9.0)  # a cap above the usual request of 8 m/s^2 is driven
        with self.assertRaises(ValueError):
            oracle.limits("c0.80", 0.6)

    def test_only_the_planner_knows(self):
        """The same SlipMPC on every plan: model, weights and limits. The friction is in no input of a controller."""
        base = bench.bench_track("Austin")
        want = None
        for n, mu in (("c0.80_v8.4", 0.6), ("c0.90_v14_x", 1.0)):
            c = make_controller("slip-mpc", bench.with_plan(base, oracle.limits(n, mu)).cfg)
            c.reset(None)
            m = {k: v for k, v in vars(c.mpc).items() if isinstance(v, (int, float, str, dict, tuple, type(None)))}
            self.assertEqual(m, want or m)
            want = m

    def test_starts_beyond_the_grip(self):
        cfg = load_config(track="Austin")
        set_plant(cfg["model"], cfg["tire"])
        a, b = trim_state(6.0, -1.0, 0.15, 0.6), nearest_trim_state(6.0, -1.0, 0.15, 0.6)
        self.assertEqual(a, {k: b[k] for k in a})  # where a steady state exists, it is the one that is used
        for k in (0.2, -0.2):
            with self.assertRaises(ValueError):
                trim_state(6.0, -1.0, k, 0.6)
            z = nearest_trim_state(6.0, -1.0, k, 0.6)
            self.assertTrue(0.93 < max(z["use_f"], z["use_r"]) <= 0.95 and 0 < z["kappa"] / k < 1)

    def test_stages_follow_the_results(self):
        runs = {"stints": pd.DataFrame(dict(plan=["c0.75_v8.4", "v10_a4_b4"], mu_scale=[0.6, 0.6]))}
        ok = {0.6: [("c0.75_v8.4", "residual"), ("c0.75_v10", "residual"), ("f0.75_v10", "residual"), ("v10_a4_b4", "residual")], 0.65: [], 0.8: [("c0.80_v8.4", "SlipMPC")], 1.0: [("c0.90_v8.4", "residual"), ("c0.85_v8.4", "residual")]}
        table = lambda j: pd.DataFrame([dict(mu_scale=j, plan=p, family=f, ok=True, gain=np.nan, lap_gain=float(i)) for i, (p, f) in enumerate(ok[j])], columns=["mu_scale", "plan", "family", "ok", "gain", "lap_gain"])  # noqa: E731
        with mock.patch.object(oracle, "judge", lambda r, mu: mu), mock.patch.object(oracle, "eligible", table):
            self.assertEqual(oracle.cells_of("both", runs), [("c0.75_v10", 0.6), ("c0.75_v14", 0.6), ("c0.80_v10", 0.8), ("c0.80_v14", 0.8), ("c0.85_v10", 1.0), ("c0.85_v14", 1.0), ("c0.90_v10", 1.0), ("c0.90_v14", 1.0)])
            self.assertEqual(oracle.cells_of("fixed_cap", runs), [("f0.75_v10", mu) for mu in (0.65, 0.8, 1.0)])
            self.assertEqual(oracle.cells_of("longitudinal", runs), [("c0.80_v8.4_x", 0.8), ("c0.85_v8.4_x", 1.0)])
            self.assertEqual(oracle.cells_of("stints", runs), [("c0.75_v10", 0.6), ("c0.80_v8.4", 0.8), ("c0.90_v8.4", 1.0), ("c0.85_v8.4", 1.0)])
        self.assertEqual(len(oracle.cells_of("cap", {})), 20)

    def test_added_plans(self):
        with mock.patch.dict(bench._C):
            oracle.register()
            tk = bench.planned_track("Austin", "c0.90_v10@1")
            self.assertEqual((tk.cfg["speed_plan"]["v_cap"], tk.cfg["start"]["beyond_grip"]), (10.0, "nearest"))
            self.assertGreater(bench.requested(tk), 9.2)
            self.assertNotIn("start", bench.bench_track("Austin").cfg)
            self.assertNotIn("start", bench.planned_track("Austin", bench.reference_plan()).cfg)
            r = run(tk, make_controller("slip-mpc", tk.cfg), bench.requested(tk), 1.0, 30.0, duration=1.0)
            np.testing.assert_allclose(r.log.v_plan, np.interp(r.log.s, tk.ref.s, bench.speeds(tk)[0]), atol=1e-6)
            with self.assertRaises(ValueError):
                bench.add_plans({bench.reference_plan(): {}})

    def test_added_cells_skip_only_what_another_cell_beats(self):
        with mock.patch.object(sys, "path", [str(bench.ROOT / "results/phase2"), *sys.path]):
            import step2a0_added as added
        rows = [("slow", 1.0, (0, 0), (0, 0)), ("fast", 3.0, (1, 0), (1, 1)), ("worse", 2.0, (1, 1), (1, 1)), ("same", 3.0, (1, 0), (1, 1)), ("risky", 4.0, (4, 0), (4, 1))]
        d = pd.DataFrame([dict(plan=p, controller=c, lap_gain=g, more=m[i], more_raw=r[i]) for p, g, m, r in rows for i, c in enumerate(("slip-rl:0", "slip-rl:1"))])
        self.assertEqual(added.undominated(d), ["fast", "risky", "slow"])  # "worse" is slower than "fast" with more failures, "same" is its equal
        self.assertEqual(added.cells_of("cap"), [("c0.65_v8.4", 0.8), ("c0.50_v8.4", 1.0), ("c0.55_v8.4", 1.0), ("c0.60_v8.4", 1.0), ("c0.65_v8.4", 1.0)])


    def test_every_cell_counts_once(self):
        """At friction 0.6 a plan that keeps the cap of 0.6 has two names. Two stages drove it once under each."""
        with mock.patch.object(sys, "path", [str(bench.ROOT / "results/phase2"), *sys.path]):
            runs = runpy.run_path(str(bench.ROOT / "results/phase2/step2a0_added.py"), run_name="added")["load"]()
        for mu in bench.spec()["mu_scale"]["main"]:
            for kind, d in oracle.at_level(runs, mu).items():
                if kind in ("laps", "p2", "stints"):
                    key = ["plan", "controller", "track", "scenario", *(["raw", "screened"] if kind == "p2" else [])]
                    self.assertFalse(d.duplicated(key).any(), (kind, mu))


class Phase2Friction(unittest.TestCase):
    """The friction estimators of step 2A-1 (results/phase2), on a made-up stretch of cornering."""

    @classmethod
    def setUpClass(cls):
        with mock.patch.object(sys, "path", [str(bench.ROOT / "results/phase2"), *sys.path]):
            import step2a1_estimators as e
            import step2a1_observability as o
        e.set_up()
        cls.e, cls.o, cls.col = e, o, {k: i for i, k in enumerate(("v", "yaw_rate", "slip", "delta"))}

    def corner(self, mu, n=140, share=0.8):
        """7 s in a corner at ``share`` of the grip, with the steering and the speed moving a little."""
        t, k = trim_state(5.0, 0.0, share * mu * NOMINAL_PARAMS["mu"] * 9.81 / 25, mu), np.arange(n)
        d = np.zeros((n, 4))
        d[:, 0], d[:, 3] = 5 + 0.2 * np.sin(k / 9), t["delta"] * (1 + 0.1 * np.sin(k / 6))
        d[0, 1:3] = 5.0 * share * mu * NOMINAL_PARAMS["mu"] * 9.81 / 25, t["beta"]
        for i in range(n - 1):
            d[i + 1, 1:3] = self.o.step(d[i:i + 2], self.col, mu)[0]
        return d

    def test_the_one_step_model_is_the_plant(self):
        self.assertLess(self.o.check(self.corner(0.8), self.col, 0.8)[0], 1e-9)

    def test_finds_the_friction_and_never_promises_too_much(self):
        for mu in (0.6, 0.8):
            for assumed in (1.0, 1 / 1.05, 1 / 0.95):  # the stiffness the estimator assumes
                *_, tires = self.e.inputs(self.corner(mu), self.col, None, assumed, 1)
                self.assertLess(abs(tires[-1, 0] - mu), 0.04, (mu, assumed))
                self.assertLessEqual(tires[:, 1].max(), mu + 0.05, (mu, assumed))
                self.assertGreater(tires[0, 2], tires[-1, 2])  # evidence adds up

    def test_sees_only_the_past_and_not_the_start(self):
        d, k = self.corner(0.8), 60
        want = self.e.inputs(d, self.col, "low", 1.05, 1)
        early, late = d.copy(), d.copy()
        early[: self.e.SKIP - 1] = 7.0
        late[self.e.SKIP + k:] = 7.0
        for a, b, c in zip(want, self.e.inputs(early, self.col, "low", 1.05, 1), self.e.inputs(late, self.col, "low", 1.05, 1)):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(a[:k], c[:k], rtol=0, atol=1e-9)

    def test_unknown_tires_is_an_average_over_the_stiffness(self):
        """Against a plain sum over a fine grid of front and rear stiffness errors."""
        rng, sd = np.random.default_rng(0), self.e.TIRES
        j = rng.normal(size=(3, 6, 2)) * 15  # three friction levels, six residuals each: change with the stiffness
        r = rng.normal(size=(3, 6)) * 2
        c, b = (r**2).sum(axis=1), np.einsum("nk,nki->ni", r, j)
        a = np.stack([(j[..., 0] ** 2).sum(1), (j[..., 0] * j[..., 1]).sum(1), (j[..., 1] ** 2).sum(1)], axis=1)
        g = np.linspace(-6 * sd, 6 * sd, 401)
        f, q = np.meshgrid(g, g, indexing="ij")
        for n in range(3):
            e = r[n][:, None, None] - j[n, :, 0][:, None, None] * f - j[n, :, 1][:, None, None] * q
            want = np.log((np.exp(-0.5 * (e**2).sum(axis=0) - 0.5 * (f**2 + q**2) / sd**2)).sum() * (g[1] - g[0]) ** 2 / (2 * np.pi * sd**2))
            self.assertAlmostEqual(self.e.unknown_tires(c[n:n + 1], b[n:n + 1], a[n:n + 1])[0], want, places=4)


class Phase2Room(unittest.TestCase):
    """pilot.room: the Phase I line with more room to the walls, and nothing else that changes."""

    def test_the_saved_line_comes_from_the_code_and_has_the_room(self):
        old = bench.bench_track("Catalunya")
        xy, m = room.move(old)
        np.testing.assert_allclose(np.loadtxt(room.DIR / "Catalunya.csv", delimiter=","), xy, atol=1e-3)
        self.assertLess(np.abs(m).max(), 0.4)
        with mock.patch("builtins.print"):
            self.assertTrue(room.check(["Catalunya"]))
        a, b = room.fast_part(old), room.fast_part(room.new_track("Catalunya"))
        self.assertGreater(0.02, abs(a.mean() - b.mean()))
        self.assertTrue((np.minimum(*room.room(old))[a] < 0.35).mean() > 0.4)  # what the Phase I line has there

    def test_only_the_line_changes(self):
        old, before = bench.bench_track("Austin"), {k: d.copy() for k, d in bench.scenarios_of("Austin").items()}
        with mock.patch.dict(bench._C):
            room.register()
            new, after = bench.bench_track("Austin"), bench.scenarios_of("Austin")
            plan = bench.planned_track("Austin", "v10_a4_b4_r35")
            self.assertEqual({k: v for k, v in new.cfg.items() if k != "reference"}, {k: v for k, v in old.cfg.items() if k != "reference"})
            self.assertEqual({k: v for k, v in new.cfg["reference"].items() if k != "line_file"}, old.cfg["reference"])
            self.assertEqual({k: plan.cfg["speed_plan"][k] for k in ("v_cap", "a_acc", "a_dec", "a_lat_cap")}, {**bench.plans()["v10_a4_b4"], "a_lat_cap": old.cfg["speed_plan"]["a_lat_cap"]})
            for k in ("starts", "gates", "p2_draws"):
                pd.testing.assert_frame_equal(before[k].drop(columns="s"), after[k].drop(columns="s"))  # places on the map, friction and offsets
                xy = np.array([new.ref.pose_at(s)[:2] for s in after[k].s])
                self.assertLess(np.hypot(*(xy - before[k][["x", "y"]].to_numpy()).T).max(), 0.45)
            self.assertEqual(len(new.geo.wall_boxes), len(old.geo.wall_boxes))
        self.assertIs(bench.bench_track("Austin"), old)

    def test_with_the_phase1_line_it_is_the_benchmark(self):
        jobs = [dict(kind=k, controller="slip-mpc", track="Austin", direction="forward", mu_scale=0.8, scenario=n) for k, n in (("laps", 1), ("p2", 2), ("p2", 6))]
        want = [bench.simulate({**j, "plan": "v10_a4_b4"})[0] for j in jobs]
        with mock.patch.dict(bench._C), mock.patch.object(room, "new_track", lambda name: bench.bench_track(name, line_file="")):
            room.register()
            got = [bench.simulate({**j, "plan": "v10_a4_b4_r35"})[0] for j in jobs]
        for a, b in zip(want, got):
            self.assertEqual((a["outcome"], a["failure"], a["fail_sector"]), (b["outcome"], b["failure"], b["fail_sector"]))
            self.assertAlmostEqual(a["start_s"], b["start_s"], delta=0.06)  # draws snap to the points of the line, 10 cm apart
            self.assertAlmostEqual(a["max_ey"], b["max_ey"], delta=0.002)
        self.assertAlmostEqual(want[0]["lap_time_exact"], got[0]["lap_time_exact"], delta=0.002)

    def test_places_are_found_again(self):
        old = bench.bench_track("Austin")
        d = pd.DataFrame(dict(s=[10.0, 200.0], x=old.ref.x[[100, 2000]], y=old.ref.y[[100, 2000]]))
        self.assertAlmostEqual(room.on_line(old, d).s.iloc[1], old.ref.s[2000], places=6)
        with self.assertRaisesRegex(ValueError, "more than"):
            room.on_line(old, d.assign(x=d.x + 3.0))

    def test_what_counts_as_confirmed(self):
        """V1 to V4 of the validation: each one just met and just missed."""
        with mock.patch.object(sys, "path", [str(bench.ROOT / "results/phase2"), *sys.path]):
            import step2b0_analysis as a

        def shown(passes=True, raw=(20, 24, 26), near=40, other=10, points=-1.0, hi=-0.1, mpc_ok=False):
            v = pd.DataFrame([dict(plan=a.NEW_TEN, family="residual", passes=passes), dict(plan=a.NEW_TEN, family="SlipMPC", passes=True)])
            new = dict(zip(a.CTL, (99, *raw)))
            each = pd.DataFrame([dict(plan=p, controller=c, raw=n, unsafe=3, unsafe_ref=0, laps_ok=mpc_ok) for p in (a.TEN, a.NEW_TEN) for c, n in (dict.fromkeys(a.CTL, 27) if p == a.TEN else new).items()])
            place = pd.DataFrame([dict(family=f, where=w, drop_at_10=n) for f in a.FAMS for w, n in (("fast, wall near", near), ("fast, no wall near", 0), ("not faster", other))])
            push = pd.DataFrame([dict(where="straight and approach", comparison="new line instead of the Phase I line, at 10 m/s", controller=c, points=points if c == "slip-rl:1" else -9.0, hi=hi if c == "slip-rl:1" else -5.0) for c in (*a.CTL, "residual")])
            t = a.confirmed(v, each, place, push)
            return "".join(str(int(x)) for x in t.shown)

        self.assertEqual(shown(), "1111")
        self.assertEqual(shown(passes=False), "0111")
        self.assertEqual([shown(raw=r) for r in ((20, 24, 27), (27, 27, 27), (0, 0, 28))], ["1011"] * 3)  # one seed without a gain is enough
        self.assertEqual([shown(near=n, other=m) for n, m in ((39, 11), (0, 0), (-1, -1))], ["1011"] * 3)
        self.assertEqual([shown(points=-0.9), shown(hi=0.1), shown(mpc_ok=True)], ["1101", "1101", "1110"])

    def test_the_validation_uses_the_same_rule_for_the_line(self):
        """The settings of the validation against those of the development test, and its saved lines against their manifest. Needs no map."""
        dev, val = (yaml.safe_load((bench.ROOT / f"configs/{n}.yaml").read_text()) for n in ("phase2_step2b0", "phase2_step2b0_val"))
        for k in ("line", "suffix", "more_starts", "pushes"):
            self.assertEqual(dev[k], val[k])
        self.assertEqual(val["tracks"], bench.spec()["tracks"]["val"])
        self.assertEqual(val["min_gain_percent"], bench.spec()["selection"]["min_validation_gain_percent"])
        self.assertEqual({val["push_plans"]["new_line"][0], val["line"]["fast_plan"], val["driven"][0]}, {"v10_a4_b4"})
        with mock.patch.object(room, "CONFIG", bench.ROOT / "configs/phase2_step2b0_val.yaml"), mock.patch.object(room, "DIR", bench.ROOT / "benchmarks/phase2_step2b0_val"), mock.patch.dict(room._C, clear=True):
            m = room.frozen()
        self.assertEqual((m["name"], [g["track"] for g in m["geometry"]]), ("phase2-step2b0-val", val["tracks"]))
        self.assertGreaterEqual(min(g["new"]["room_fast_min"] for g in m["geometry"]), val["line"]["room_m"] - 1e-9)
        self.assertEqual(room.spec()["tracks"], bench.spec()["tracks"]["dev"])

    def test_the_rule(self):
        """The verdict of the line test: every limit of the protocol, just met and just missed, and one bad seed is enough."""
        with mock.patch.object(sys, "path", [str(bench.ROOT / "results/phase2"), *sys.path]):
            import step2b0_analysis as a
        times = {a.REF: 60.0, a.TEN: 56.0, a.NEW_REF: 60.2, a.NEW_TEN: 56.4}

        def judged(who="slip-rl:1", raw=0, screened=0, laps=0, stints=0, time=56.4):
            parts = []
            for p in times:
                for c in a.CTL:
                    bad = p == a.NEW_TEN and c == who
                    n = lambda k, total: [0] * (k if bad else 0) + [1] * (total - (k if bad else 0))  # noqa: E731
                    p2 = rows(p, [1] * 440, starts=110).assign(raw=lambda d: d.scenario < 100, screened=lambda d: d.scenario >= 10)
                    p2.loc[p2.index[p2.raw & ~p2.screened][: raw if bad else 0], ["safe", "failure"]] = [False, "spin"]
                    p2.loc[p2.index[p2.screened & ~p2.raw][: screened if bad else 0], ["safe", "failure"]] = [False, "spin"]
                    st = rows(p, n(stints, 4), starts=1).assign(**{f"lap{i}": time if bad else times[p] for i in range(1, 6)})
                    parts.append({k: d.assign(controller=c) for k, d in dict(laps=rows(p, n(laps, 12)), p2=p2, stints=st).items()})
            v, each = a.verdict({k: pd.concat([x[k] for x in parts], ignore_index=True) for k in parts[0]})
            self.assertEqual(len(each), 12)
            return {x.family: x.fails or "passes" for x in v[v.plan == a.NEW_TEN].itertuples()}

        with mock.patch.dict(room.spec(), min_gain_percent=5.0):  # the limit on the validation tracks
            self.assertEqual([judged(time=t)["residual"] for t in (56.99, 57.1)], ["passes", "gain"])
        self.assertEqual(judged(), dict(SlipMPC="passes", residual="passes"))
        self.assertEqual(judged(raw=4, screened=4, time=58.19), dict(SlipMPC="passes", residual="passes"))  # 58.19 s: 3.02%
        for change, name in ((dict(raw=5), "P2-raw"), (dict(screened=5), "P2-screened"), (dict(laps=1), "laps"), (dict(stints=1), "flying-lap runs"), (dict(time=58.3), "gain")):
            self.assertEqual(judged(**change), dict(SlipMPC="passes", residual=name))
            self.assertEqual(judged("slip-mpc", **change), dict(SlipMPC=name, residual="passes"))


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

    def test_the_two_p2_sets(self):
        d = rows("p", [0, 1, 1, 0, 1, 1], mus=(1.0,), tracks=("A",), starts=6).assign(raw=[True] * 4 + [False] * 2, screened=[False, False, True, True, True, True])
        s = score.p2_sets(d)
        self.assertEqual({k: list(x.scenario) for k, x in s.items()}, {"raw": [0, 1, 2, 3], "screened": [2, 3, 4, 5]})
        x = score.screened_out(d).iloc[0]
        self.assertEqual((x.draws, x.survived, x.failed), (2, 1, 1))
        q = score.disturbances(s["screened"], s["screened"].assign(safe=[False, True, True, True], failure=["spin", "", "", ""]))
        self.assertEqual((q["failed_ref"], q["failed"], q["lost"], q["rescued"]), (1, 1, ["A 1 #2: spin"], ["A 1 #3: spin"]))

    def test_selection(self):
        """Plans that differ in one rule each; residual seeds 0 and 1 share one plan."""
        names = list(bench.plans())
        ref, good, fast_raw, unsafe, ten = names[0], names[12], names[15], names[14], names[4]
        lap = {ref: 60.0, good: 54.0, fast_raw: 52.0, unsafe: 50.0, ten: 56.0}

        def runs_of(ctl, plan, seed_shift):
            laps = rows(plan, [plan != unsafe] + [1] * 11)
            st = rows(plan, [1] * 4, starts=1).assign(**{f"lap{i}": lap[plan] + seed_shift * (plan != ref) for i in range(1, 6)})
            n = 100  # per cell; raw fails more often on the fastest plan only
            p2 = rows(plan, [1] * 400, starts=n).assign(raw=lambda d: d.scenario < 90, screened=lambda d: d.scenario >= 10)
            if plan == fast_raw:
                p2.loc[p2.scenario < 5, ["safe", "failure"]] = [False, "wall_collision"]
            return {k: d.assign(controller=ctl) for k, d in dict(laps=laps, stints=st, p2=p2).items()}

        parts = [runs_of(c, p, s) for p in lap for c, s in (("slip-mpc", 0.0), ("slip-rl:0", 0.0), ("slip-rl:1", 0.6))]
        runs = {k: pd.concat([x[k] for x in parts], ignore_index=True) for k in parts[0]}
        j, single = score.judge(runs, ref, 1.0)
        r = j[j.family == "residual"].set_index("plan")
        self.assertEqual(r.status.to_dict(), {ref: "reference", good: "qualified", fast_raw: "trade-off", unsafe: "fails laps", ten: "qualified"})
        self.assertAlmostEqual(r.worst_gain[good], 9.0)  # the slower seed counts
        self.assertEqual(score.shortlist(j, "residual"), [good, ten, fast_raw])
        self.assertEqual((score.winner(j, "residual"), score.winner(j, "residual", ("trade-off",))), (good, fast_raw))
        self.assertEqual(set(single.budget), {"own", "common"})
        self.assertIn("shortlist", score.select_text(runs, ref, "dev"))
        self.assertEqual(set(score.next_stints(runs, ref)), {ref, good, fast_raw, ten})
        partial = {**runs, "stints": runs["stints"][runs["stints"].plan != ten]}
        r = score.judge(partial, ref, 1.0)[0].query("family == 'residual'").set_index("plan")
        self.assertEqual((r.status[good], r.status[ten], r.status[unsafe]), ("qualified", "fails stints", "fails laps"))
        self.assertIsNone(score.winner(score.judge(runs, ref, 20.0)[0], "residual"))
        self.assertEqual((score.fastest(j, "residual"), score.fastest(j, "SlipMPC")), ((good, good), (good, good)))  # here both families are equally safe
        self.runs, self.plans = runs, (ref, good, fast_raw, unsafe, ten)

    def test_validation_selects_from_the_frozen_shortlist_only(self):
        self.test_selection()
        runs, (ref, good, fast_raw, unsafe, ten) = self.runs, self.plans
        text = lambda listed, other=(): score.select_text(runs, ref, "val", dict(SlipMPC=[], residual=listed), other)  # noqa: E731
        end = lambda t: t[t.index("residual:"):]  # noqa: E731
        self.assertIn(f"selected: {good};", end(text([good, ten, fast_raw], [unsafe])))
        self.assertIn(f"trade-off candidate: {fast_raw}", end(text([good, ten, fast_raw], [unsafe])))
        # the fastest qualified plan is only descriptive: the next one on the list is selected, not this one
        t = end(text([ten], [good, fast_raw, unsafe]))
        self.assertIn(f"selected: {ten};", t)
        self.assertIn("trade-off candidate: none", t)
        self.assertRegex(t, rf"{good}\s+descriptive\s+qualified")
        # an empty shortlist selects nothing, whatever qualifies
        t = text([], [good, ten, fast_raw, unsafe])
        self.assertEqual(t.count(f"selected: none (the shortlist is empty), keep {ref}"), 2)
        with self.assertRaisesRegex(ValueError, f"neither on the frozen shortlist nor named as descriptive: .*{unsafe}"):
            text([good, ten, fast_raw])
        with self.assertRaisesRegex(ValueError, "not only descriptive"):
            text([good, ten, fast_raw], [unsafe, good])
        with self.assertRaisesRegex(ValueError, "needs the shortlist"):
            score.select_text(runs, ref, "val")
        self.assertIn("on the shortlist but not driven: v12_a4_b4", end(text([good, ten, fast_raw, "v12_a4_b4"], [unsafe])))

    def test_step1_verdict_is_unchanged(self):
        """The saved step 1 runs: nothing is selected, although the descriptive 10 m/s plan passes every limit on validation."""
        here, ref = bench.ROOT / "results/phase2", bench.reference_plan()
        listed = score.read_shortlist(here / "step1_shortlist.txt")
        self.assertEqual(listed, dict(SlipMPC=[], residual=[]))
        runs = bench.load(here / "step1_val")
        t = score.select_text(runs, ref, "val", listed, ["v10_a4_b4"])
        self.assertEqual(t.count(f"selected: none (the shortlist is empty), keep {ref}; fastest trade-off candidate: none"), 2)
        self.assertRegex(t[t.index("residual:"):], r"v10_a4_b4\s+descriptive\s+qualified")
        with self.assertRaisesRegex(ValueError, "v10_a4_b4"):
            score.select_text(runs, ref, "val", listed)

    def test_step1_report_says_what_its_tables_say(self):
        with self.assertRaises(SystemExit) as end, mock.patch("builtins.print"):
            runpy.run_path(str(bench.ROOT / "results/phase2/check_step1_report.py"))
        self.assertEqual(end.exception.code, False)

    def test_step2_reports_say_what_their_tables_say(self):
        with self.assertRaises(SystemExit) as end, mock.patch("builtins.print"), mock.patch.object(sys, "argv", ["check"]):
            runpy.run_path(str(bench.ROOT / "results/phase2/check_step2_reports.py"), run_name="__main__")
        self.assertEqual(end.exception.code, False)

    def test_common_safety_budget(self):
        """SlipMPC keeps its own Phase I failures on every plan, but has more of them than the residual even on the Phase I plan."""
        ref, fast = "v8.4_a4_b4", "v10_a4_b4"
        def one(plan, ctl, failed, lap):  # noqa: E306
            p2 = rows(plan, [0] * failed + [1] * (400 - failed), starts=100).assign(raw=True, screened=True)
            return dict(laps=rows(plan, [1] * 12), stints=rows(plan, [1] * 4, starts=1).assign(**{f"lap{i}": lap for i in range(1, 6)}), p2=p2), ctl
        parts = [one(ref, "slip-mpc", 20, 60.0), one(fast, "slip-mpc", 20, 56.0), one(ref, "slip-rl:0", 5, 60.0), one(fast, "slip-rl:0", 8, 56.0)]
        runs = {k: pd.concat([x[k].assign(controller=c) for x, c in parts], ignore_index=True) for k in ("laps", "stints", "p2")}
        j, _ = score.judge(runs, ref, 1.0)
        self.assertEqual((score.fastest(j, "SlipMPC"), score.fastest(j, "residual")), ((fast, None), (fast, fast)))
        self.assertIn(f"limits of every residual seed on {ref}: none, not even {ref}", score.select_text(runs, ref, "dev"))

    def test_shortlist_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = pathlib.Path(tmp) / "list.txt"
            f.write_text("notes\nSlipMPC: counts\nshortlist for validation: none\nresidual: counts\nshortlist for validation: v10_a4_b4, v12_a4_b4\n")
            self.assertEqual(score.read_shortlist(f), dict(SlipMPC=[], residual=["v10_a4_b4", "v12_a4_b4"]))
            f.write_text("SlipMPC: counts\nshortlist for validation: none\n")
            with self.assertRaisesRegex(ValueError, "no complete shortlist"):
                score.read_shortlist(f)
            f.write_text("SlipMPC: x\nshortlist for validation: v99\nresidual: x\nshortlist for validation: none\n")
            with self.assertRaisesRegex(ValueError, "v99"):
                score.read_shortlist(f)

    def test_presets_change_the_top_speed_only(self):
        base = load_config()
        for name, v, plan in (("performance", 10.0, "v10_a4_b4"), ("aggressive", 14.0, "v14_a4_b4")):
            cfg = load_config(bench.ROOT / f"configs/phase2_{name}.yaml")
            self.assertEqual(cfg, {**base, "speed_plan": {**base["speed_plan"], "v_cap": v}})
            self.assertEqual({k: cfg["speed_plan"][k] for k in ("v_cap", "a_acc", "a_dec")}, bench.plans()[plan])

    def test_consistency(self):
        d = rows("p", [1, 1, 1, 0], starts=1).assign(**{f"lap{i}": 60 + 0.01 * i for i in range(1, 6)})
        k = score.consistency(d)
        self.assertEqual((k["stints"], k["failed"]), (4, 1))
        self.assertAlmostEqual(k["sd_ms"], 1e3 * np.std(0.01 * np.arange(1, 6), ddof=1), places=6)


if __name__ == "__main__":
    unittest.main()
