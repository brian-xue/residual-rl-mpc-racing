"""Tests of the debugging console, Phase III (pilot.session and pilot.console). Under a minute; no policy file is needed:

    uv run python tests/run.py -k phase3_console

Everything that says "the same" here means the same to the last bit, on one computer. What needs the real policies is in test_phase3_policies.py.
``uv run python -m pilot.session`` drives every saved failure again.
"""

import ast
import contextlib
import copy
import dataclasses
import http.client
import io
import json
import math
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from pilot import bench, disturb, telemetry
from pilot.closedloop import ROOT, qualifies
from pilot.console import server
from pilot.control import Command, SlipMPCController, SteeringResidualController, make_controller
from pilot.runner import run as drive
from pilot.session import Change, Push, Session, Setup, branch, cases, check, compare, experiment, probe, verdict
from pilot.session.check import opened
from pilot.session.core import FIELDS, FINE, TIMES, TIRES
from pilot.session.setup import listen, start_of, track_of
from pilot.tires import axle_forces
from test_phase1 import stand_in_policy

MOSCOW = Setup(track="MoscowRaceway", controller="slip-mpc", start=1)  # SlipMPC alone spins after 4.7 s
MONZA = Setup(track="Monza", direction="forward", line="L0", plan="v8.4_a4_b4", mu_scale=0.8, controller="slip-mpc", ey0=0.1, epsi0=-0.05, dv0=0.3, duration=2.0)
CAR = ("t", "x", "y", "delta", "v", "yaw", "yaw_rate", "slip", "s", "e_y", "steer_rate")


def car(run, first=0):
    """What the car did, at every physics step."""
    return np.concatenate([np.column_stack([f["fine"][c] for c in CAR]) for f in run.frames[first:]])


class Follow:
    """A controller of one's own, as a game engine or another planner would bring it: only name, reset and act. It may show its memory."""

    name = "follow"

    def __init__(self, cfg=None):
        pass

    def reset(self, ref, steer=0.0, accel=0.0):
        self.ref, self.sum = ref, 0.0

    def act(self, obs):
        self.sum += obs.e_y
        return Command(float(np.clip(-0.35 * obs.e_y - 0.9 * obs.e_psi + 0.33 * self.ref.line.kappa_at(obs.s + 0.6), -0.4, 0.4)), 2.0 * (obs.v_plan - obs.v), info=dict(delta_mpc=0.0, a_mpc=0.0))

    def memory(self):
        return {"sum": [self.sum]}


def finished(setup, *changes, controller=None):
    s = Session(setup, changes, controller)
    s.advance()
    return s


def branched(run, change):
    """The branch, driven to its end. Before the change it has to be the run."""
    b, before = branch(run, change)
    assert before["identical"], before["first"]
    b.advance()
    return b


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.policy = stand_in_policy(pathlib.Path(tmp.name) / "policy.zip")

    def with_policy(self, cfg):
        """SlipMPC with an untrained policy whose residual is clearly not zero."""
        return listen(SteeringResidualController(SlipMPCController(cfg), self.policy, cfg), 0)

    def assertSame(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.tobytes(), b.tobytes())


class ASessionIsAnOrdinaryRun(Base):
    def test_like_the_runner_and_telemetry(self):
        """Watching changes nothing: log, end and metrics are those of ``pilot.runner.run`` with either kernel, and a frame is a telemetry row."""
        for setup, make in ((MONZA, None), (MONZA, self.with_policy), (MOSCOW, None)):
            with self.subTest(setup.label(), policy=make is not None):
                s, tk = finished(setup, controller=make), track_of(setup)
                got = s.result()
                for kernel in ("python", "rust"):  # without the Rust kernel this is the Python loop twice
                    q = copy.copy(tk)
                    q.cfg = {**tk.cfg, "kernel": kernel}
                    want = drive(q, make(q.cfg) if make else make_controller(setup.controller, q.cfg), bench.requested(q), setup.mu_scale, start_of(setup, tk), setup.ey0, setup.epsi0, setup.dv0, duration=setup.duration)
                    drop = [c for c in TIMES if c in want.log]
                    pd.testing.assert_frame_equal(got.log.drop(columns=drop), want.log.drop(columns=drop), check_exact=True)
                    self.assertEqual(got.end, want.end)
                    self.assertEqual({k: v for k, v in got.metrics.items() if "_ms" not in k}, {k: v for k, v in want.metrics.items() if "_ms" not in k})
                for name, column in telemetry.from_result(want, tk).data.items():
                    if name not in TIMES and name in s.frames[0]:
                        self.assertSame(column.to_numpy(float), np.array([f[name] for f in s.frames], float))

    def test_step_by_step_and_side_by_side(self):
        """Two runs on two tracks, one step at a time in turns, are the same as each of them alone."""
        alone = [finished(MONZA), finished(dataclasses.replace(MOSCOW, duration=2.0))]
        a, b = Session(MONZA), Session(dataclasses.replace(MOSCOW, duration=2.0))
        while a.step() is not None:
            self.assertIsNotNone(b.step())
        self.assertIsNone(b.step())
        for x, y in zip((a, b), alone):
            self.assertTrue(compare(x, y)["identical"])
            self.assertEqual((x.done, x.outcome, len(x.frames), len(x.memory)), (True, "running", 40, 41))

    def test_every_physics_step_is_there_once(self):
        s = finished(MONZA)
        t = np.concatenate([f["fine"]["t"][:-1] for f in s.frames])
        np.testing.assert_allclose(t, 0.01 * np.arange(200), atol=1e-9)
        for a, b in zip(s.frames, s.frames[1:]):
            for n in FINE:
                if not n.startswith("steer_rate"):  # the end of one interval is the start of the next; rates belong to a step
                    self.assertEqual(a["fine"][n][-1], b["fine"][n][0])
        rate, delta = (np.concatenate([f["fine"][n][:-1] for f in s.frames]) for n in ("steer_rate", "delta"))
        np.testing.assert_allclose(np.diff(delta), 0.01 * np.clip(rate, -3.2, 3.2)[:-1], atol=1e-12)  # the rate that acts moves the wheels
        asked = np.concatenate([f["fine"]["steer_rate_cmd"][:-1] for f in s.frames])
        self.assertSame(rate[2:], asked[:-2])  # and acts two steps after the servo asked for it

    def test_saved_as_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = finished(MOSCOW)
            f = s.save(pathlib.Path(tmp) / "lap")
            again, changes, tel = cases.open_lap(f)
            self.assertEqual((again, changes), (dataclasses.replace(MOSCOW, start=0, start_s=s.start_s), ()))  # recognized as the benchmark's config
            r = cases.same_as_lap(tel, finished(again))
            self.assertEqual((r["level"], r["trajectory"], r["steps"]), ("exact", "same", 94), r["text"])
            self.assertEqual(tel.meta["session"]["first_violation"], s.first_violation)
            other = finished(MOSCOW, Change(at=40, steer_add=0.01), Change(at=50, steps=2, force=12.5))  # a branch of a branch, with a push
            again, changes, tel = cases.open_lap(other.save(pathlib.Path(tmp) / "changed"))
            self.assertEqual(changes, other.changes)
            self.assertEqual(np.flatnonzero(tel.data.push_force).tolist(), [50, 51])
            self.assertEqual(tel.meta["columns"]["push_force"]["unit"], "N")
            r = cases.same_as_lap(tel, finished(again, *changes))
            self.assertEqual(r["level"], "exact", r["text"])
            self.assertNotIn("push_force", s.telemetry().data)
            cfg = copy.deepcopy(track_of(MONZA).cfg)
            cfg["mpc"]["r_du"] *= 2
            own = finished(Setup(config=cfg, controller="slip-mpc", mu_scale=0.8, start_s=100.0, duration=1.0))
            again, _, tel = cases.open_lap(own.save(pathlib.Path(tmp) / "own"))
            self.assertEqual((again.config, again.duration, again.place()["track"]), (cfg, 1.0, "Monza"))
            self.assertEqual(cases.same_as_lap(tel, finished(again))["level"], "exact")
            self.assertFalse(np.array_equal(car(own), car(finished(dataclasses.replace(MONZA, ey0=0.0, epsi0=0.0, dv0=0.0, start_s=100.0, duration=1.0)))))
            mine = finished(MONZA, controller=Follow)
            with self.assertRaisesRegex(ValueError, "follow"):
                cases.open_lap(mine.save(pathlib.Path(tmp) / "mine"))

    def test_wrong_settings_are_refused(self):
        for bad in (dict(track="Nowhere"), dict(plan="fast"), dict(controller="pid"), dict(mu_scale="x"), dict(mu_scale=9), dict(line="L1"), dict(start=3), dict(seed=9), dict(duration=0), dict(duration=0.02), dict(goal_m=-1), dict(what=1), dict(until_normal=True), dict(pushes=3), dict(pushes=[3]), dict(pushes=[dict(force=1.0)])):
            with self.subTest(bad), self.assertRaises(ValueError):
                Setup.of(bad)

    def test_a_map_that_cannot_be_had(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("pilot.session.setup.MAPS", pathlib.Path(tmp)), mock.patch("pilot.session.setup.Track", side_effect=ConnectionError("no network")):
            with self.assertRaisesRegex(ValueError, "map of Spa is not on this computer and could not be downloaded: no network"):
                track_of(Setup(track="Spa", controller="slip-mpc"))


class Branches(Base):
    def test_without_a_change_it_is_the_same_run(self):
        """Wherever it is branched: car, actuator queues, memory of MPC, solver and policy, commands, predictions, the end."""
        for setup, make, groups in ((MOSCOW, None, 8), (MONZA, self.with_policy, 9)):
            a = finished(setup, controller=make)
            self.assertEqual(sum(v.size > 0 for v in a.memory[1].values()), groups)
            for at in (0, 1, len(a.frames) // 2, len(a.frames)):
                with self.subTest(setup.label(), at=at):
                    b, before = branch(a, Change(at))
                    self.assertTrue(before["identical"], before["first"])
                    self.assertEqual((before["steps"], len(b.frames)), (at, at))
                    b.advance()
                    whole = compare(a, b)
                    self.assertTrue(whole["identical"], whole["first"])
                    self.assertEqual((whole["steps"], b.end), (len(a.frames), a.end))
                    self.assertGreater(sum(whole["numbers"].values()), 1000 * len(a.frames))

    def test_any_difference_is_found(self):
        """The last bit of one number anywhere is enough, and the place is named."""
        setup = dataclasses.replace(MONZA, pushes=(Push(force=5.0, at=3),))
        a = finished(setup, controller=self.with_policy)
        self.assertTrue(all(a.memory[7][g].size for g in probe.MEMORY))
        for g in a.memory[7]:
            b = copy.copy(a)
            b.memory = [dict(m) for m in a.memory]
            x = b.memory[7][g].copy()
            x[-1] = np.nextafter(x[-1], 99.0)
            b.memory[7][g] = x
            r = compare(a, b)
            self.assertEqual((r["identical"], r["first"]["step"], r["first"]["group"]), (False, 7, f"memory: {g}"))
            self.assertTrue(compare(a, b, 6)["identical"])
            self.assertFalse(compare(a, b, 7)["identical"])  # what a branch at step 7 would start from
        for g, change in (("physics steps", lambda f: f["fine"].__setitem__("yaw", np.nextafter(f["fine"]["yaw"], 99.0))), ("MPC prediction", lambda f: f["plan"].__setitem__("e_y", f["plan"]["e_y"] + 1e-9)), ("command and log", lambda f: f.__setitem__("delta_res", f["delta_res"] + 1e-15)),
                          ("policy inputs", lambda f: f.__setitem__("policy", np.nextafter(f["policy"], 99.0)))):
            b = copy.copy(a)
            b.frames = [{**f, "fine": dict(f["fine"]), "plan": dict(f["plan"])} for f in a.frames]
            change(b.frames[9])
            r = compare(a, b)["first"]
            self.assertEqual((r["step"], r["group"]), (9, g))
        b = copy.copy(a)
        b.memory = [{**m, "more": np.ones(1)} for m in a.memory]
        for x, y in ((a, b), (b, a)):  # something that only one of them remembers
            self.assertEqual((compare(x, y)["first"]["group"], compare(x, y)["first"]["name"]), ("memory: more", "how many"))
        self.assertEqual(compare(a, finished(dataclasses.replace(setup, duration=1.0), controller=self.with_policy))["first"]["name"], "how many intervals")

    def test_the_change_acts_where_it_should_and_nowhere_before(self):
        a = finished(MONZA, controller=self.with_policy)
        for what in (dict(residual=0.0), dict(residual=0.5), dict(steer=0.05), dict(steer_add=0.02), dict(accel=-2.0), dict(accel_add=1.0), dict(speed=0.8)):
            with self.subTest(what):
                b, before = branch(a, Change(at=20, **what))
                b.advance()
                self.assertTrue(before["identical"])
                self.assertSame(car(a)[:120], car(b)[:120])
                self.assertEqual(compare(a, b)["first"]["step"], 20)

    def test_no_residual_is_the_mpc_alone_and_factor_1_changes_nothing(self):
        for name, setup, change, other in (("off from the start", MONZA, Change(0, residual=0.0), finished(MONZA)), ("factor 1", MONZA, Change(15, residual=1.0), finished(MONZA, controller=self.with_policy)), ("nothing added", MONZA, Change(15, steer_add=0.0, accel_add=0.0, speed=1.0), finished(MONZA, controller=self.with_policy))):
            with self.subTest(name):
                self.assertSame(car(finished(setup, change, controller=self.with_policy)), car(other))

    def test_who_is_told_about_a_command(self):
        """A command instead of the MPC's is its last one from then on. A command on top of it is not, like the residual."""
        a = finished(MONZA, controller=self.with_policy)
        b = branch(a, Change(20, steps=3, steer=-0.03, accel=-3.0))[0]
        b.advance(3)
        f = b.frames[20]
        self.assertEqual((f["delta_cmd"], f["accel_cmd"], f["delta_res"]), (-0.03, -3.0, 0.0))
        self.assertNotEqual(f["delta_policy"], 0.0)
        np.testing.assert_array_equal(b.memory[23]["mpc memory"], [-0.03, -3.0])
        np.testing.assert_array_equal(b.memory[23]["policy memory"], [0.0, 0.0])
        f = b.step()  # after the change: the MPC goes on from there, as far as it may in one step
        self.assertLessEqual(abs(f["delta_mpc"] + 0.03), 0.16 + 1e-6)
        self.assertLessEqual(abs(f["a_mpc"] + 3.0), 2.0 + 1e-6)
        self.assertAlmostEqual(f["delta_cmd"], f["delta_mpc"] + f["delta_res"], places=12)
        self.assertNotEqual(f["delta_res"], 0.0)
        c = branch(a, Change(20, steps=1, steer_add=0.05))[0]
        f, g = c.step(), a.frames[20]
        self.assertAlmostEqual(f["delta_cmd"] - g["delta_cmd"], 0.05, places=12)
        self.assertEqual((f["delta_mpc"], f["delta_res"]), (g["delta_mpc"], g["delta_res"]))
        self.assertSame(c.memory[21]["mpc memory"], a.memory[21]["mpc memory"])
        self.assertSame(c.memory[21]["policy memory"], a.memory[21]["policy memory"])

    def test_branches_of_branches(self):
        """They keep what was changed before. Where two say something about the same thing, the later one counts."""
        a = finished(MONZA, controller=self.with_policy)
        b = branch(a, Change(10, residual=0.0))[0]
        b.advance()
        c, before = branch(b, Change(25, residual=1.0, steps=5))
        c.advance()
        self.assertTrue(before["identical"])
        on = [f["delta_res"] != 0 for f in c.frames]
        self.assertEqual(on, [True] * 10 + [False] * 15 + [True] * 5 + [False] * 10)
        self.assertEqual(c.changes[0].label(), "residual off from 0.50 s")
        self.assertEqual(c.changes[1].label(), "residual x 1 from 1.25 s for 0.25 s")

    def test_impossible_changes_are_refused(self):
        a = finished(MONZA)
        for bad in (dict(at=-1), dict(at=1.5), dict(at=True), dict(at=1, steps=0), dict(at=1, residual=5), dict(at=1, steer=math.nan), dict(at=1, seed=9), dict(at=1, x=1), dict()):
            with self.subTest(bad), self.assertRaises((ValueError, TypeError)):
                Change.of(bad)
        with self.assertRaisesRegex(ValueError, "cannot branch"):
            branch(a, Change(at=41))

    def test_a_controller_of_your_own(self):
        """It can be driven, branched and pushed, and what it shows of its memory is compared too."""
        a = finished(MONZA, controller=Follow)
        self.assertEqual((a.outcome, len(a.frames), a.frames[3]["plan"], a.memory[5]["solver"].size), ("running", 40, None, 0))
        self.assertLess(abs(a.end["e_y"]), 0.3)
        self.assertGreater(a.memory[9]["sum"][0], a.memory[1]["sum"][0])
        meta = finished(dataclasses.replace(MONZA, duration=0.1, controller="slip-mpc"), controller=Follow).telemetry().meta
        self.assertEqual((meta["controller"], meta["checkpoint"], meta["session"]["own_controller"]), ("follow", None, True))
        b, before = branch(a, Change(20))
        b.advance()
        self.assertTrue(before["identical"] and compare(a, b)["identical"])
        self.assertFalse(np.array_equal(car(finished(MONZA, Change(20, steer_add=0.02), controller=Follow)), car(a)))
        with self.assertRaisesRegex(ValueError, "SlipMPC"):
            branch(a, Change(20, residual=0.0))
        b, before = branch(a, Change(20, steps=2, force=8.0))
        b.advance()
        self.assertTrue(before["identical"])
        self.assertSame(car(b), car(finished(dataclasses.replace(MONZA, pushes=(Push(force=8.0, at=20),)), controller=Follow)))


class Verdicts(Base):
    """Completed, safe and qualifying are three things, and the benchmarks' own functions decide about them."""

    def test_against_the_benchmarks(self):
        lap = dataclasses.replace(MONZA, mu_scale=1.0, ey0=0.0, epsi0=0.0, dv0=0.0, duration=None)
        for setup, want, text in (
            (lap, (True, True, True), "Completed and safe, 54.64 s"), (dataclasses.replace(lap, plan="v12_a4_b4"), (True, True, False), "Completed and safe, 44.60 s"),  # faster, but further behind its request
            (MOSCOW, (False, False, False), "Spun at 4.70 s"), (dataclasses.replace(lap, goal_m=12.0), (True, True, None), None), (dataclasses.replace(lap, duration=1.0), (None, True, None), "Safe, stopped after 1.00 s, as set"),
        ):
            with self.subTest(text):
                s = Session(setup)
                self.assertEqual([s.verdict[k] for k in verdict.LEVELS], [None] * 3)
                self.assertEqual((s.verdict["level"], s.verdict["text"]), ("note", "Not started"))
                s.advance()
                v, m = s.verdict, s.result().metrics
                self.assertEqual(tuple(v[k] for k in verdict.LEVELS), want)
                self.assertEqual(v["safe"], not bench.failure({**m, "outcome": m["outcome"] or "running"}))
                if want[2] is not None:
                    self.assertEqual((v["safe"], v["qualifying"]), (m["safe"], m["qualifying"]))
                self.assertEqual(v["level"], "good" if v["safe"] else "critical")
                self.assertIn(text or "Completed and safe", v["text"])
                self.assertEqual(v["first_violation"] is None, v["safe"])

    def test_a_completed_lap_that_is_not_safe(self):
        """A saved lap that finished 81 cm from the line. It is never called a success: not by the core, not by the server, and not before its end."""
        c = server.Console()
        i = c.start(case="L0-laps-688")["id"]
        seen = []
        while not seen or not seen[-1]["over"]:
            seen.append(c.advance(i)["state"]["verdict"])
        v = seen[-1]
        self.assertEqual([v[k] for k in verdict.LEVELS], [True, False, False])
        self.assertEqual((v["level"], v["failure"], v["text"]), ("critical", "tracking", "Completed but unsafe: 0.81 m from the line, 0.5 m allowed"))
        self.assertEqual([x["level"] for x in seen], ["note", "critical", "critical", "critical"])  # 20, 40, 60 and 69.6 s
        self.assertIsNone(seen[0]["first_violation"])
        self.assertEqual({(x["first_violation"]["rule"], f"{x['first_violation']['t']:.2f}") for x in seen[1:]}, {("tracking", "28.27")})  # 41 s before the end, and it stays
        self.assertEqual(c.describe(c.run(i))["reproduced"]["level"], "endpoint")
        run = c.run(i).session
        self.assertEqual((run.outcome, run.result().metrics["safe"]), ("completed", False))

    def test_since_when_a_run_is_not_safe(self):
        """The earliest broken rule, by time and to the physics step, whatever ended the run later. Here it is found in another way: each rule for itself, over
        the whole run. The benchmark's reason goes by the order of its list. It stays what was saved."""
        for case, first, reason, end in (
            ("L0-p2-5524", ("tracking", 2.23), "off_track", 3.0), ("L2-p2-5623", ("tracking", 2.03), "off_track", 3.0),  # off the track at 2.53 s, and at 2.04 s, in the same control interval
            ("L2-p2-4863", ("off_track", 2.18), "off_track", 3.0), ("L2-p2-4785", ("tracking", 1.75), "tracking", 3.0),
            ("L2-p2-4867", ("spin", 0.89), "spin", 0.89), ("moscow", ("spin", 4.70), "spin", 4.70),  # nothing before the end; in the first the car is too far from the line in the same step
        ):
            with self.subTest(case):
                row = cases.row_of(case)
                s = finished(cases.setup_of(row))
                got, v = s.first_violation, s.verdict
                self.assertEqual(got["rule"], first[0])
                self.assertAlmostEqual(got["t"], first[1], delta=0.011)
                self.assertAlmostEqual(s.t, end, delta=0.011)
                self.assertEqual((v["failure"], row["failure"]), (reason, reason))
                t, e_y, tires = (np.concatenate([f["fine"][n] for f in s.frames]) for n in ("t", "e_y", "tires_in"))
                broken = [t[tires == 0], t[np.abs(e_y) > 0.5], [s.t] if s.outcome != "running" else []]
                self.assertEqual(got["t"], min(float(x[0]) for x in broken if len(x)))
                self.assertTrue(s.frames[got["step"]]["t"] < got["t"] <= s.frames[got["step"]]["fine"]["t"][-1])
                self.assertEqual((v["first_violation"]["t"], v["first_violation"]["text"]), (got["t"], f"{verdict.WHY[first[0]]} at {got['t']:.2f} s"))

    def test_the_first_of_several_rules(self):
        """In one control interval: the earliest, and of two in the same physics step the one that the benchmark names. A solver that failed did so at the start."""
        t = np.array([1.0, 1.01, 1.02, 1.03, 1.04, 1.05])
        frame = lambda ended="", tires=(4,) * 6, e_y=(0.0,) * 6, ok=1: dict(k=20, ended=ended, solver_ok=ok, fine=dict(t=t, tires_in=np.array(tires), e_y=np.array(e_y)))  # noqa: E731
        far = (0.1, 0.4, -0.6, -0.7, 0.2, 0.0)
        for f, want in ((frame(), None), (frame("completed"), None), (frame(e_y=(0.5,) * 6), None), (frame(e_y=far), ("tracking", 1.02)), (frame("spin", e_y=far), ("tracking", 1.02)), (frame("spin", ok=0, e_y=far), ("solver", 1.0)),
                        (frame(tires=(4, 2, 0, 0, 1, 4), e_y=far), ("off_track", 1.02)), (frame(tires=(4, 2, 1, 0, 1, 4), e_y=far), ("tracking", 1.02)), (frame("wall_collision", (4, 4, 4, 4, 1, 0), (0, 0, 0, 0, 0, 0.6)), ("wall_collision", 1.05)),
                        (frame(tires=(0,) * 6, ok=0), ("off_track", 1.0)), (frame("timeout"), ("timeout", 1.05)), (frame("completed", e_y=far), ("tracking", 1.02))):
            got = verdict.first_violation(f, 0.5)
            self.assertEqual(got, want and dict(rule=want[0], t=want[1], step=20))

    def test_a_start_too_far_from_the_line(self):
        """The benchmark counts the start as well: such a run is not safe before it has driven. To the right it goes on, to the left there is a wall."""
        for ey0, end in ((-0.6, "tracking"), (0.6, "wall_collision")):
            s = Session(dataclasses.replace(MONZA, ey0=ey0, duration=0.5))
            want = dict(rule="tracking", t=0.0, step=0)
            self.assertEqual((s.first_violation, s.verdict["failure"], s.verdict["level"]), (want, "tracking", "critical"))
            s.advance()
            self.assertEqual((s.first_violation, s.verdict["failure"]), (want, end))
        self.assertIsNone(finished(dataclasses.replace(MONZA, ey0=-0.45, duration=0.05)).first_violation)

    def test_the_rules_are_those_of_the_benchmark(self):
        q = track_of(MONZA).cfg["qualifying"]
        base = dict(outcome="completed", off_track_steps=0, solver_failures=0, max_ey=0.1, lap_time_ratio=1.0)
        for change in ({}, dict(off_track_steps=1), dict(solver_failures=1), dict(max_ey=0.5), dict(max_ey=0.501), dict(outcome="spin"), dict(outcome="timeout"), dict(outcome="wall_collision", max_ey=2.0), dict(off_track_steps=2, max_ey=1.0), dict(outcome=None, max_ey=0.6)):
            m = {**base, **change}
            why = verdict.failure(m, q["max_abs_ey_m"])
            self.assertEqual(why, bench.failure({**m, "outcome": m["outcome"] or "running"}), change)
            self.assertEqual(not why and m["outcome"] == "completed", qualifies(m, q)[0], change)  # at this lap time
            self.assertIn(why, ("", *verdict.WHY))


class Pushes(Base):
    """Forces from outside: those of Phase II, step 1.5, at any time and place."""

    def test_as_in_phase_2(self):
        """A pushed session is the run that ``pilot.runner.run`` drives with ``pilot.disturb``, with and without its stop rule, and with either kernel."""
        base = dataclasses.replace(MONZA, ey0=0.0, epsi0=0.0, dv0=0.0, duration=4.0)
        tk, s0, early = track_of(base), start_of(base, track_of(base)), 0
        for make in (None, self.with_policy):
            new = make or (lambda cfg: make_controller("slip-mpc", cfg))
            twin = drive(tk, new(tk.cfg), bench.requested(tk), 0.8, s0, duration=5.0)
            for push in (Push(force=20.0, at_m=5.0), Push(moment=-1.2, at_m=5.0), Push(force=-10.0, moment=0.5, steps=5, at_m=2.0)):
                for stop in (False, True):
                    with self.subTest(push.label(), stop=stop, policy=make is not None):
                        s = finished(dataclasses.replace(base, pushes=(push,), until_normal=stop), controller=make)
                        for kernel in ("python", "rust"):
                            q, d = copy.copy(tk), disturb.Disturbance(push.at_m, push.force, push.moment, push.steps)
                            q.cfg = {**tk.cfg, "kernel": kernel}
                            want = drive(q, new(q.cfg), bench.requested(q), 0.8, s0, duration=4.0, disturb=d, stop=disturb._BackToNormal(twin.log, d) if stop else None)
                            got, drop = s.result(), [c for c in TIMES if c in want.log]
                            pd.testing.assert_frame_equal(got.log.drop(columns=drop), want.log.drop(columns=drop), check_exact=True)
                            self.assertEqual(got.end, want.end)
                            mine = s.pushes.own[0][1]
                            self.assertEqual((mine.t, mine.s, mine.m, mine.before), (d.t, d.s, d.m, d.before))
                        self.assertEqual(s.stopped, stop and not s.sim.done and len(s.frames) < 80)
                        early += s.stopped
                        self.assertEqual([f["k"] for f in s.frames if "pushed" in f["flags"]], [f["k"] for f in s.frames if f["push_force"] or f["push_moment"]])
                        self.assertEqual(sum(bool(f["push_force"] or f["push_moment"]) for f in s.frames), push.steps)
        self.assertGreaterEqual(early, 3)  # the rule did stop runs

    def test_a_push_as_a_branch(self):
        """The same as in the setup, and nothing else changes: the controller is not told, and not replaced."""
        a = finished(MONZA, controller=self.with_policy)
        for what in (dict(force=20.0), dict(moment=-1.2), dict(force=-5.0, moment=0.4)):
            with self.subTest(what):
                b, before = branch(a, Change(at=15, steps=3, **what))
                b.advance()
                self.assertTrue(before["identical"])
                self.assertSame(car(b), car(finished(dataclasses.replace(MONZA, pushes=(Push(at=15, steps=3, **what),)), controller=self.with_policy)))
                self.assertEqual(compare(a, b)["first"]["step"], 15)
                self.assertEqual((a.frames[15]["delta_cmd"], a.controller.name), (b.frames[15]["delta_cmd"], b.controller.name))  # decided before it is felt

    def test_with_the_pushes_of_the_setup(self):
        pushed = dataclasses.replace(MONZA, pushes=(Push(force=20.0, at=10), Push(moment=0.8, at=20)))
        a, free = finished(pushed), finished(MONZA)
        self.assertEqual([(f["push_force"], f["push_moment"]) for f in a.frames[9:23]], [(0, 0), (20, 0), (20, 0), *[(0, 0)] * 8, (0, 0.8), (0, 0.8), (0, 0)])
        self.assertSame(car(branched(a, Change(0, push=0.0))), car(free))
        self.assertSame(car(branched(a, Change(10, steps=2, push=0.0))), car(finished(dataclasses.replace(MONZA, pushes=pushed.pushes[1:]))))
        self.assertSame(car(branched(a, Change(5, push=1.0))), car(a))
        self.assertEqual([f["push_force"] for f in branched(a, Change(0, push=-0.5)).frames[10:12]], [-10.0, -10.0])
        self.assertEqual([f["push_force"] for f in branched(a, Change(11, steps=3, force=5.0)).frames[10:15]], [20.0, 25.0, 5.0, 5.0, 0.0])  # they add up
        b = branched(a, Change(25, force=5.0))
        self.assertEqual([f["push_force"] for f in branched(b, Change(27, steps=2, force=-3.0)).frames[24:31]], [0.0, 5.0, 5.0, -3.0, -3.0, 5.0, 5.0])  # of two changes the later one counts
        half = finished(dataclasses.replace(MONZA, pushes=(Push(force=8.0, at=10), Push(force=12.0, at=10))))
        np.testing.assert_allclose(car(half), car(finished(dataclasses.replace(MONZA, pushes=(Push(force=20.0, at=10),)))), atol=1e-9)

    def test_a_branch_has_a_second_to_show_what_it_does(self):
        """The stop rule of Phase II counts from the push. In a branch it counts from the change, or it would end the run before anything can happen."""
        a = finished(dataclasses.replace(MONZA, ey0=0.0, epsi0=0.0, dv0=0.0, duration=6.0, pushes=(Push(force=3.0, at=5),), until_normal=True))
        n = len(a.frames)
        self.assertTrue(a.stopped)
        self.assertLess(n, 60)
        self.assertTrue(compare(a, branched(a, Change(at=n - 1)))["identical"])  # nothing was changed: it ends where it did
        for change in (Change(at=n - 1, steps=2, force=2.0), Change(at=n - 1, steer_add=0.0), Change(at=n - 1, push=0.0)):
            b = branched(a, change)
            self.assertTrue(b.stopped)
            self.assertGreaterEqual(len(b.frames), n - 1 + 21)
        b = branched(a, Change(at=n - 1, steps=2, force=60.0))  # one that ends badly is not called safe because it was stopped too early
        self.assertEqual((b.stopped, b.verdict["safe"], b.verdict["level"]), (False, False, "critical"))

    def test_it_pushes_where_it_says(self):
        """Newton: a force to the left for 0.1 s moves the car to the left, a moment turns it, by about as much as a free body."""
        still = Setup(track="Monza", direction="forward", line="L0", plan="v8.4_a4_b4", controller="slip-mpc", duration=0.6)
        a = finished(still)
        for side in (1, -1):
            b = finished(dataclasses.replace(still, pushes=(Push(force=side * 20.0, at=2),)))
            self.assertGreater(side * (b.end["e_y"] - a.end["e_y"]), 0.005)
            b = finished(dataclasses.replace(still, pushes=(Push(moment=side * 1.0, at=2, steps=1),)))
            turned = b.frames[2]["fine"]["yaw_rate"][1] - a.frames[2]["fine"]["yaw_rate"][1]
            self.assertAlmostEqual(turned, side * 1.0 / a.car["I"] * 0.01, delta=0.03)  # one physics step, before the tires answer

    def test_impossible_pushes_are_refused(self):
        for bad in (dict(at=1), dict(force=5.0), dict(force=5.0, at=1, at_m=2.0), dict(force=500.0, at=1), dict(moment=math.nan, at=1), dict(force="5", at=1), dict(force=5.0, at=-1), dict(force=5.0, at=1.5), dict(force=5.0, at=1, steps=0), dict(force=5.0, at_m=-1.0), dict(force=5.0, at_m=math.inf), dict(force=True, at=1), dict(force=5.0, at=1, x=1)):
            with self.subTest(bad), self.assertRaises(ValueError):
                Push.of(bad)
        with self.assertRaises(ValueError):
            Change(at=1, force=201.0)


class Experiments(Base):
    """A run with its branches in one file. Opened again, every run has to be the same to the last bit."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)

    def family(self, setup=dataclasses.replace(MONZA, pushes=(Push(force=11.123456789012345, at_m=3.3333333333333335),)), controller=None):
        """A run, two branches of it, a branch of the second, and one of that, which is saved after a few steps."""
        a = finished(setup, controller=controller)
        b, c = branched(a, Change(12, steer_add=0.012345678901234567)), branched(a, Change(12, push=0.0))
        d = branched(c, Change(20, steps=4, accel_add=-1.1))
        e = branch(d, Change(30, steps=2, moment=0.7))[0]
        e.advance(4)
        return [a, b, c, d, e]

    def test_nested_branches_come_back(self):
        runs = self.family()
        f = experiment.save(self.tmp / "more" / "nested", [runs[i] for i in (4, 2, 0, 3, 1)], "nested")  # in any order
        self.assertEqual(f.name, "nested.experiment.json")
        x = experiment.load(f)
        self.assertEqual((x.name, x.setup), ("nested", runs[0].setup))  # with every digit
        self.assertEqual({r.session.changes: r.parent and x.runs[r.parent].session.changes for r in x.runs}, {r.changes: r.changes[:-1] if r.changes else None for r in runs} | {runs[1].changes: 0, runs[2].changes: 0})
        done = x.drive()
        self.assertEqual({r["level"] for r in done}, {"exact"}, done)
        for r in x.runs:
            old = next(o for o in runs if o.changes == r.session.changes)
            self.assertTrue(compare(old, r.session)["identical"])
            self.assertEqual((r.record["verdict"]["text"], r.record["first_violation"], r.steps), (old.verdict["text"], old.first_violation, len(old.frames)))
        last = next(r.session for r in x.runs if r.steps == 34)  # an ordinary run: it can go on
        last.advance()
        self.assertEqual(len(last.frames), 40)
        with self.assertRaisesRegex(ValueError, "saved after 34 control steps"):
            next(r for r in x.runs if r.steps == 34).reproduced()

    def test_in_another_process(self):
        f = experiment.save(self.tmp / "x", self.family()[:4], "x")
        ask = lambda: subprocess.run([sys.executable, "-W", "ignore", "-m", "pilot.session", "--experiment", str(f)], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
        r = ask()
        self.assertEqual((r.returncode, r.stdout.count(": exact trajectory. Same outcome and safety verdict (running, safe). ")), (0, 4), r.stdout + r.stderr)
        self.assertIn("4 runs. exact trajectory: 4, endpoint only: 0, not reproduced: 0", r.stdout)
        d = json.loads(f.read_text())
        for steer, level, count in ((0.0123, "endpoint only", "exact trajectory: 3, endpoint only: 1, not reproduced: 0"), (0.03, "not reproduced", "exact trajectory: 3, endpoint only: 0, not reproduced: 1")):
            d["runs"][1]["changes"][0]["steer_add"] = steer
            f.write_text(json.dumps(d))
            r = ask()
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)  # also if only the way is another one
            self.assertRegex(r.stdout, rf": {level}\. .*\. The trajectory is different from 0\.60 s on ")
            self.assertIn(count, r.stdout)

    def test_any_difference_is_found(self):
        a = finished(MONZA)
        f = experiment.save(self.tmp / "x", [a], "x")
        for change, first in ((lambda s: s.memory[7]["servo"].__setitem__(0, np.nextafter(s.memory[7]["servo"][0], 9.0)), 7), (lambda s: s.frames[9]["fine"]["yaw"].__setitem__(3, np.nextafter(s.frames[9]["fine"]["yaw"][3], 9.0)), 9),
                              (lambda s: s.frames[11].__setitem__("delta_cmd", s.frames[11]["delta_cmd"] + 1e-15), 11), (lambda s: s.memory[40]["car"].__setitem__(2, np.nextafter(s.memory[40]["car"][2], 9.0)), 40)):
            x = experiment.load(f).runs[0]
            x.session.advance()
            r = x.reproduced()
            self.assertEqual((r["level"], r["trajectory"], r["steps"], r["first"]), ("exact", "same", 40, None))
            change(x.session)
            r = x.reproduced()  # the same end, every value of it, does not make it the same trajectory
            self.assertEqual((r["level"], r["trajectory"], r["first"], r["largest"]), ("endpoint", "different", first, 0.0))
            self.assertRegex(r["text"], rf"^endpoint only\. .* All 11 other saved values are the same\. The trajectory is different from {0.05 * first:.2f} s on \(how far is not known, ")
        x = experiment.load(f).runs[0]
        x.session = finished(MONZA, Change(30, steer_add=0.01))
        r = x.reproduced()
        self.assertEqual((r["level"], r["first"]), ("failed", 30))
        self.assertRegex(r["text"], r"^not reproduced\. Same outcome and safety verdict \(running, safe\)\. \d+ of 11 other saved values are further away than 0\.001: \w+ \(\S+ → \S+\), .*\. The trajectory is different from 1\.50 s on ")
        x.session = finished(MONZA, Change(30, force=150.0, steps=10))
        self.assertRegex(x.reproduced()["text"], r"^not reproduced\. Another outcome or safety verdict \(outcome: running → \w+, failure: none → \w+, safe: yes → no\)\. ")

    def test_another_verdict_is_another_run(self):
        """However good the numbers are: outcome and safety verdict are compared for themselves. A file from before the reason was saved can still be read."""
        f = experiment.save(self.tmp / "x", [finished(MONZA)], "x")
        good = json.loads(f.read_text())
        for change, level, words in ((dict(outcome="spin"), "failed", "outcome: spin → running"), (dict(verdict={**good["runs"][0]["verdict"], "safe": False, "failure": "tracking"}), "failed", "failure: tracking → none, safe: no → yes"),
                                     (dict(verdict=dict(completed=None, safe=True, qualifying=None, text="")), "exact", "Same outcome and safety verdict (running, safe)")):
            with self.subTest(change):
                f.write_text(json.dumps({**good, "runs": [{**good["runs"][0], **change}]}))
                r = experiment.load(f).drive()[0]
                self.assertEqual((r["level"], r["trajectory"], r["largest"]), (level, "same", 0.0))
                self.assertIn(words, r["text"])

    def test_a_run_that_had_ended_is_compared_at_its_end(self):
        """Also if it ends later now than it did, or earlier. Stopped after as many steps it would only be "running", and that says nothing about its outcome."""
        f = experiment.save(self.tmp / "x", [finished(MOSCOW)], "x")
        d = json.loads(f.read_text())
        for steer, steps, t in ((0.01, 98, "4.87"), (-0.01, 91, "4.54")):
            d["runs"][0]["changes"] = [Change(60, steer_add=steer).as_dict()]
            f.write_text(json.dumps(d))
            x = experiment.load(f)
            c = server.Console(save_to=self.tmp)
            i = c.open_experiment(str(f))["runs"][0]["id"]
            for r, run in ((x.drive()[0], x.runs[0].session), (c.advance(i)["state"]["reproduced"], c.run(i).session)):
                self.assertEqual((len(run.frames), f"{run.t:.2f}", run.outcome), (steps, t, "spin"))
                self.assertEqual((r["level"], r["trajectory"], r["first"]), ("failed", "different", 60))
                self.assertIn("Same outcome and safety verdict (spin, not safe). ", r["text"])
                self.assertIn("t", r["different"])

    def test_controllers_and_configs_of_ones_own(self):
        a = finished(dataclasses.replace(MONZA, duration=0.5), controller=Follow)
        f = experiment.save(self.tmp / "own", [a, branched(a, Change(3, force=5.0))])
        with self.assertRaisesRegex(ValueError, "controller=make"):
            experiment.load(f)
        self.assertEqual({r["level"] for r in experiment.load(f, controller=Follow).drive()}, {"exact"})
        cfg = copy.deepcopy(track_of(MONZA).cfg)
        cfg["mpc"]["r_du"] *= 2
        a = finished(Setup(config=cfg, controller="slip-mpc", mu_scale=0.8, start_s=100.0, duration=0.5))
        x = experiment.load(experiment.save(self.tmp / "config", [a, branched(a, Change(3, speed=0.9))]))
        self.assertEqual(x.setup.config, cfg)
        self.assertEqual({r["level"] for r in x.drive()}, {"exact"})

    def test_what_is_refused(self):
        a = finished(dataclasses.replace(MONZA, duration=0.2))
        with self.assertRaisesRegex(ValueError, "same setup"):
            experiment.save(self.tmp / "x", [a, finished(dataclasses.replace(MONZA, duration=0.3))])
        with self.assertRaises(ValueError):
            experiment.save(self.tmp / "x", [])
        f = experiment.save(self.tmp / "x", [a, branched(a, Change(2, force=1.0))])
        good = json.loads(f.read_text())
        for change, words in ((dict(version=2), "version 2"), (dict(format="else"), "not an experiment"), (dict(policies={"0": "00"}), "another policy file"), (dict(setup=dict(track="Nowhere")), "Nowhere"), (dict(runs=[good["runs"][1]]), "not before it")):
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                f.write_text(json.dumps({**good, **change}))
                experiment.load(f)
        for text in ("", "[]", "{", json.dumps({k: v for k, v in good.items() if k != "runs"})):
            f.write_text(text)
            with self.subTest(text[:9]), self.assertRaises(ValueError):
                experiment.load(f)
        with self.assertRaisesRegex(SystemExit, "error: .* is incomplete: no runs"):  # the command says it in one line
            opened(f)
        with self.assertRaises(ValueError):
            experiment.load(self.tmp / "nothing.experiment.json")


class WhatIsShown(Base):
    def test_predictions_are_where_the_mpc_put_them(self):
        """The places on the line are those at which the MPC looked up the curvature, also in the first solve, which has no earlier prediction."""
        asked, real = [], SlipMPCController.act

        def act(self, obs):
            line = self.ref.line
            with mock.patch.object(type(line), "kappa_at", autospec=True, side_effect=lambda me, s, _f=type(line).kappa_at: (asked[-1].append(np.array(s, float)), _f(me, s))[1]):
                asked.append([])
                return real(self, obs)

        with mock.patch.object(SlipMPCController, "act", act):
            s = finished(MONZA)
        n = 0
        for f, places in zip(s.frames, asked):
            want = [p for p in places if p.ndim == 1 and len(p) == 21]
            self.assertTrue(want)
            L = s.track.ref.length
            np.testing.assert_allclose((f["plan"]["s"] - want[-1][1:] + L / 2) % L, L / 2, atol=1e-9)
            n += 1
        self.assertEqual(n, 40)

    def test_predictions_come_true_on_the_map(self):
        """With nominal friction and a calm start the car is where the MPC said, a tenth of a second later: position, speed, heading."""
        s = finished(dataclasses.replace(MONZA, mu_scale=1.0, ey0=0.0, epsi0=0.0, dv0=0.0))
        fine = {n: np.concatenate([f["fine"][n][:-1] for f in s.frames]) for n in ("t", "x", "y", "v", "delta")}
        for f in s.frames[5:30]:
            p, t = f["plan"], f["plan"]["t"][1]  # 0.13 s ahead
            at = {n: np.interp(t, fine["t"], fine[n]) for n in fine}
            self.assertAlmostEqual(t, f["t"] + 0.13, places=9)
            self.assertLess(math.hypot(p["x"][1] - at["x"], p["y"][1] - at["y"]), 0.02)
            self.assertLess(abs(p["v"][1] - at["v"]), 0.05)

    def test_tires_slide_beyond_the_largest_side_force(self):
        """``slide`` passes 1 exactly where the tire law of the plant has its peak."""
        p = Session(dataclasses.replace(MONZA, duration=0.05)).car
        slip = np.linspace(0.0, 0.6, 1201)
        out = [probe.tires([0, 0, 0, 6.0, 0, 0, b], 0.0, p) for b in slip]
        for k in ("front", "rear"):
            force, slide = np.array([abs(o[f"fy_{k}"]) for o in out]), np.array([o[f"slide_{k}"] for o in out])
            peak = int(force.argmax())
            self.assertTrue(0 < peak < 1200)
            self.assertAlmostEqual(slide[peak], 1.0, delta=0.01)
            self.assertTrue((np.diff(slide) > 0).all())
        x = np.array([0, 0, 0.1, 6.0, 0, 1.0, 0.05])
        f, t = axle_forces(x, 0.0, p, p["tire_model"]), probe.tires(x, 0.0, p)
        self.assertEqual((t["fy_front"], t["alpha_rear"]), (f["fyf"], f["ar"]))

    def test_limits(self):
        s = finished(MOSCOW)
        self.assertEqual(s.outcome, "spin")
        self.assertIn("spin", s.frames[-1]["flags"])
        self.assertFalse(any("spin" in f["flags"] for f in s.frames[:-1]))
        for f in s.frames:
            self.assertEqual("slip_rear" in f["flags"], bool(np.abs(f["fine"]["alpha_rear"]).max() > 0.12))
            self.assertEqual("steer_rate" in f["flags"], bool(np.abs(f["fine"]["steer_rate_cmd"]).max() >= 3.2 - 1e-9))
            self.assertEqual("slide_rear" in f["flags"], bool(f["fine"]["slide_rear"].max() > 1))
            self.assertNotIn("solver_failed", f["flags"])
            self.assertEqual(f["solver_status"], "solved")
        self.assertEqual(set(probe.LANES), {f[0] for f in probe.FLAGS.values()})

    def test_a_failed_solve_is_shown(self):
        """The MPC repeats its last command then, and there is no prediction."""
        from pilot.fastmpc import FastSlipMPC  # which drives if nobody chooses

        real, n = FastSlipMPC.solve, []

        def solve(self, *a, **k):
            n.append(1)
            if len(n) != 11:
                return real(self, *a, **k)
            self.guess = None
            return a[5], a[6], False, 0.001, None  # as SlipMPC.solve returns it

        with mock.patch.object(FastSlipMPC, "solve", solve):
            s = finished(dataclasses.replace(MONZA, duration=1.0))
        f = s.frames[10]
        self.assertIn("solver_failed", f["flags"])
        self.assertEqual((f["solver_ok"], f["plan"], f["delta_mpc"]), (0, None, s.frames[9]["delta_mpc"]))
        self.assertEqual([x["k"] for x in s.frames if "solver_failed" in x["flags"]], [10])
        self.assertIsNotNone(s.frames[11]["plan"])
        self.assertEqual(s.memory[11]["mpc plan"].size, 0)


class SavedFailures(Base):
    def test_a_failure_of_slipmpc_comes_out_again(self):
        row = cases.row_of("moscow")
        self.assertEqual((row["failure"], row["time_s"], row["fail_sector"]), ("spin", 4.7, "C4"))
        self.assertEqual(cases.setup_of(row), MOSCOW)
        s = finished(cases.setup_of(row))
        r = cases.reproduced(row, s)
        self.assertEqual((r["level"], r["trajectory"], r["steps"]), ("endpoint", "not saved", 0), r["text"])
        self.assertGreater(r["compared"], 20)
        for x in r["rows"]:  # to all nine digits on the computer that saved them; another one may round differently
            a, b = x["saved"], x["now"]
            try:
                self.assertAlmostEqual(float(a), float(b), delta=1e-6 * max(abs(float(a)), 1.0), msg=x["name"])
            except ValueError:
                self.assertEqual(a, b, x["name"])
        s = finished(cases.setup_of(row), Change(at=60, steer_add=0.01))
        r = cases.reproduced(row, s)
        self.assertEqual(r["level"], "failed")
        self.assertRegex(r["text"], r"^not reproduced\. Same outcome and safety verdict \(spin, not safe\)\. \d+ of 24 other saved values are further away than 0\.001: \w+ \(\S+ → \S+\), .*, …\. No trajectory was saved, so none was compared$")

    def test_only_a_compared_trajectory_can_be_exact(self):
        """The three levels, for everything that can be compared. The same outcome, verdict and end are never enough."""
        was, end = dict(outcome="spin", failure="spin", safe=False), dict(t=4.7, x=-23.5)
        near, off = {**end, "x": -23.5001}, {**end, "x": -24.0}
        for now, there, way, level, trajectory in (
            (was, end, "", "exact", "same"), (was, end, None, "endpoint", "not saved"), (was, end, "from 1.00 s on", "endpoint", "different"),
            (was, near, "", "endpoint", "different"), (was, near, None, "endpoint", "not saved"), (was, near, "from 1.00 s on", "endpoint", "different"),  # where it ended belongs to the trajectory
            *((n, e, w, "failed", {None: "not saved", "": "same" if e is end else "different"}.get(w, "different")) for w in ("", None, "from 1.00 s on")
              for n, e in ((was, off), (dict(outcome="completed", failure="tracking", safe=False), end), (dict(outcome="spin", failure="spin", safe=True), end), (dict(outcome="spin", failure="", safe=True), near))),
        ):
            with self.subTest(now=now, there=there, way=way):
                r = cases.judge(was, now, {k: (v, there[k]) for k, v in end.items()}, way, 94)
                self.assertEqual((r["level"], r["trajectory"]), (level, trajectory), r["text"])
                self.assertTrue(r["text"].startswith(f"{cases.LEVELS[level]}. {'Same' if now is was else 'Another'} outcome "))
                self.assertEqual("the same to the last bit" in r["text"], trajectory == "same")
                self.assertEqual("No trajectory was saved, so none was compared" in r["text"], way is None)

    def test_a_lap_that_only_ends_like_the_saved_one(self):
        """A saved lap holds the way, so differences are found and measured there. The file is changed here, not the run."""
        with tempfile.TemporaryDirectory() as tmp:
            s = finished(MOSCOW)
            f = s.save(pathlib.Path(tmp) / "lap")
            for change, level, trajectory, text in (
                (lambda tel: None, "exact", "same", "All 94 control steps of the trajectory are the same to the last bit"),
                (lambda tel: tel.data.loc.__setitem__((40, "e_y"), tel.data.e_y[40] + 0.3), "endpoint", "different", "The trajectory is different from 2.00 s on, by 3e-01 at most (e_y at 2.00 s)"),
                (lambda tel: tel.data.loc.__setitem__((40, "e_y"), np.nextafter(tel.data.e_y[40], 9.0)), "endpoint", "different", "The trajectory is different from 2.00 s on, by "),
                (lambda tel: tel.data.drop(index=93, inplace=True), "endpoint", "different", "The trajectory is different in length: 93 → 94 control steps"),
                (lambda tel: tel.meta["end"].__setitem__("x", np.nextafter(tel.meta["end"]["x"], 99.0)), "endpoint", "different", "The trajectory is different after its last control step"),
                (lambda tel: tel.meta["end"].__setitem__("x", tel.meta["end"]["x"] + 0.1), "failed", "different", "1 of 11 other saved values are further away than 0.001: x ("),
                (lambda tel: tel.meta["metrics"].update(outcome="completed"), "failed", "same", "Another outcome or safety verdict (outcome: completed → spin, failure: none → spin, safe: yes → no)"),
            ):
                with self.subTest(text):
                    tel = cases.open_lap(f)[2]
                    change(tel)
                    r = cases.same_as_lap(tel, s)
                    self.assertEqual((r["level"], r["trajectory"]), (level, trajectory), r["text"])
                    self.assertIn(text, r["text"])
            tel = cases.open_lap(f)[2]
            r = cases.same_as_lap(tel, finished(MOSCOW, Change(at=90, steer_add=1e-9)))
            self.assertEqual((r["level"], r["trajectory"]), ("endpoint", "different"))
            self.assertIn("The trajectory is different from 4.50 s on, by ", r["text"])

    def test_how_far_a_run_is_from_the_saved_one(self):
        """With the size of the largest difference. Another outcome or another verdict is another run, however small the numbers."""
        row = cases.row_of("moscow")
        s = finished(cases.setup_of(row))
        for changed, level, text in (({}, "endpoint", "Same outcome and safety verdict (spin, not safe). All 24 other saved values are the same."), ({"max_ey": row["max_ey"] + 2e-5}, "endpoint", "23 of 24 other saved values are the same, the rest differ by 2e-05 at most (max_ey)."),
                                     ({"max_ey": row["max_ey"] + 2e-3}, "failed", "1 of 24 other saved values are further away than 0.001: max_ey ("), ({"failure": "wall_collision"}, "failed", "(failure: wall_collision → spin). All 24 other saved values are the same."),
                                     ({"failure": "", "safe": True}, "failed", "(failure: none → spin, safe: yes → no). All 24 other saved values are the same."), ({"outcome": "completed"}, "failed", "(outcome: completed → spin). All 24 ")):
            with self.subTest(changed):
                r = cases.reproduced({**row, **changed}, s)
                self.assertEqual((r["level"], r["different"], r["trajectory"]), (level, list(changed), "not saved"))
                self.assertIn(text, r["text"])
        r = lambda case, network, largest, branches=(), level="endpoint": dict(case=case, network=network, level=level, largest=largest, worst="v", branches=[dict(same=x) for x in branches])  # noqa: E731
        self.assertEqual(check.summary([r("a", False, 0.0, (True,)), r("b", True, 0.0), r("c", True, 0.0, (True, False)), r("d", True, 0.0, level="failed")], 3.2).split("\n"), [
            "2 of 4 cases end as saved: same outcome, same safety verdict, every other value the same. 3 s", "    their trajectories were not saved, so they were not compared"])
        self.assertEqual(check.summary([r("a", False, 0.0), r("b", True, 0.0), r("c", True, 4e-7), r("d", True, 2e-5), r("e", True, 0.5, level="failed")], 3.2).split("\n"), [
            "4 of 5 cases end as saved: same outcome, same safety verdict, other values within 0.001. 3 s", "    their trajectories were not saved, so they were not compared",
            "    every saved value is the same in 1 of 1 cases without the policy network and in 1 of 4 with it", "    1 of the 2 others are within 1e-06. The largest differences: 2e-05 (v in d), 4e-07 (v in c)"])
        self.assertEqual([cases.apart(*x) for x in ((2000.0, 2001.0), (0.001, 0.002), ("spin", "spin"), ("spin", "wall"), ("", 1.0), (math.nan, math.nan), (math.nan, 1.0))], [1 / 2001, 0.001, 0.0, math.inf, math.inf, 0.0, math.inf])

    def test_the_catalog(self):
        t = cases.table()
        self.assertEqual(t.groupby(["line", "kind"]).size().to_dict(), {("L0", "laps"): 124, ("L0", "p2"): 360, ("L0", "recovery"): 23, ("L0", "stints"): 4, ("L2", "laps"): 126, ("L2", "p2"): 220, ("L2", "recovery"): 19, ("L2", "stints"): 6,
                                                                              ("L0", "pushes"): 1322, ("L2", "pushes"): 3480})  # 4,802 pushes, as docs/phase2_step5.md counts them
        self.assertTrue(t.case.is_unique)
        self.assertEqual(set(t.failure), set(cases.WHY) & set(t.failure))
        for name in ("saopaulo", "yasmarina"):
            r = cases.row_of(name)
            self.assertEqual((r["direction"], r["controller"], r["mu_scale"], r["line"]), ("reverse", "slip-rl:0", 0.6, "L2"))
        with self.assertRaises(ValueError):
            cases.row_of("nothing")
        self.assertEqual(cases.title(cases.row_of("pushed")), "SaoPaulo reverse: spun 1.37 s after a side force of +35 N (residual, seed 0)")
        self.assertEqual(cases.title(cases.row_of("L0-laps-688")), "Shanghai reverse: too far from the line within 69.63 s (SlipMPC)")

    def test_a_disturbed_start(self):
        t = cases.table()
        row = cases.row_of(t[(t.kind == "p2") & (t.controller == "slip-mpc")].sort_values("time_s").case.iloc[0])
        s = cases.setup_of(row)
        self.assertEqual((s.duration, s.goal_m), (3.0, None))
        self.assertNotEqual((s.ey0, s.epsi0, s.dv0), (0.0, 0.0, 0.0))
        d = server.Console().start(case=row["case"])["setup"]
        self.assertEqual([d[k] for k in ("start_s", "ey0", "epsi0", "dv0", "duration")], [s.start_s, s.ey0, s.epsi0, s.dv0, 3.0])  # all digits
        r = finished(s)
        self.assertEqual((r.outcome, f"{r.end['t']:.2f}"), (row["outcome"], f"{row['time_s']:.2f}"))


class TheServer(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.console = server.Console(save_to=tmp.name)
        cls.server = server.serve(0, cls.console)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)

    def ask(self, method, path, body=None, raw=False, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        self.addCleanup(c.close)
        c.request(method, path, None if body is None else json.dumps(body), {**({} if method == "GET" else {"Content-Type": "application/json"}), **headers})
        r = c.getresponse()
        data = r.read()
        return (r.status, data, r) if raw else (r.status, json.loads(data, parse_constant=lambda x: self.fail(f"{x} is not JSON")))

    def good(self, method, path, body=None):
        code, x = self.ask(method, path, body)
        self.assertEqual(code, 200, x)
        return x

    def test_a_whole_session_over_http(self):
        """What the page does: a saved failure, driven on in pieces, branched, compared, looked into, saved, removed."""
        o = self.good("GET", "/api/options")
        self.assertEqual((len(o["tracks"]), [s["seed"] for s in o["seeds"]], len(o["demo"])), (22, [0, 1, 2], len(cases.DEMO)))
        self.assertEqual(len(self.good("GET", "/api/cases")["cases"]), len(cases.table()))
        r = self.good("POST", "/api/runs", dict(case="moscow"))
        i = r["id"]
        self.assertEqual((r["done"], r["steps"], r["setup"]["track"]), (False, 0, "MoscowRaceway"))
        own = {f.name for f in dataclasses.fields(Setup)} - {"config"}
        self.assertEqual(Setup.of({k: v for k, v in r["setup"].items() if k in own}), MOSCOW)  # what the page gets is enough to start the same run
        first = self.good("POST", f"/api/runs/{i}/advance", dict(steps=10))
        self.assertEqual((first["first"], first["count"], len(first["fine"]["x"]), first["state"]["done"]), (0, 10, 50, False))
        rest = self.good("POST", f"/api/runs/{i}/advance", dict(first=10))
        want = finished(cases.setup_of(cases.row_of("moscow")))  # the same run without a server, from another thread
        self.assertEqual((rest["count"], rest["state"]["outcome"]), (len(want.frames) - 10, "spin"))
        self.assertEqual(rest["state"]["reproduced"]["different"], cases.reproduced(cases.row_of("moscow"), want)["different"])
        self.assertEqual((first["state"]["verdict"]["level"], rest["state"]["verdict"]["level"], rest["state"]["verdict"]["text"]), ("note", "critical", "Spun at 4.70 s"))
        self.assertEqual((first["state"]["verdict"]["first_violation"], rest["state"]["verdict"]["first_violation"]), (None, dict(rule="spin", t=4.7, step=93, text="spun at 4.70 s")))
        np.testing.assert_allclose(first["columns"]["delta_cmd"] + rest["columns"]["delta_cmd"], [f["delta_cmd"] for f in want.frames], atol=5.1e-7)
        np.testing.assert_allclose(first["fine"]["yaw_rate"] + rest["fine"]["yaw_rate"] + [rest["last"]["yaw_rate"]], np.r_[np.concatenate([f["fine"]["yaw_rate"][:-1] for f in want.frames]), want.end["yaw_rate"]], atol=5.1e-7)
        self.assertEqual(rest["flags"], [f["flags"] for f in want.frames[10:]])
        self.assertTrue(self.good("POST", f"/api/runs/{i}/verify")["identical"])
        b = self.good("POST", f"/api/runs/{i}/branch", dict(at=60, steer_add=0.01))
        self.assertEqual((b["parent"], b["at"], b["steps"], b["same"]["identical"], b["same"]["steps"]), (i, 60, 60, True, 60))
        self.good("POST", f"/api/runs/{b['id']}/advance", {})
        c = self.good("GET", f"/api/runs/{i}/compare?with={b['id']}")
        self.assertEqual((c["identical"], c["first"]["step"]), (False, 60))
        n = self.good("POST", f"/api/runs/{i}/branch", dict(at=60))
        self.good("POST", f"/api/runs/{n['id']}/advance", {})
        self.assertTrue(self.good("GET", f"/api/runs/{i}/compare?with={n['id']}")["identical"])
        inside = self.good("GET", f"/api/runs/{i}/inside?k=60")
        self.assertEqual([m["group"] for m in inside["memory"]], list(probe.MEMORY))
        self.assertEqual(inside["memory"][0]["values"], want.memory[60]["car"].tolist())  # all digits
        track = self.good("GET", f"/api/runs/{i}/track")
        self.assertEqual(len(track["line"]["x"]), len(want.track.ref.x))
        saved = self.good("POST", f"/api/runs/{i}/save")
        self.assertEqual(saved["rows"], len(want.frames))
        self.assertEqual(cases.same_as_lap(cases.open_lap(saved["file"])[2], want)["level"], "exact")
        lap = self.good("POST", "/api/runs", dict(lap=saved["file"]))["id"]
        levels = [self.good("POST", f"/api/runs/{k}/advance")["state"]["reproduced"]["level"] for k in (lap, i)]
        self.assertEqual(levels, ["exact", "endpoint"])  # the same run twice: against a file with its trajectory, and against a row without one
        self.assertEqual({x["id"] for x in self.good("GET", "/api/runs")["runs"]} & {i, b["id"], n["id"]}, {i, b["id"], n["id"]})
        self.good("DELETE", f"/api/runs/{n['id']}")
        self.assertEqual(self.ask("GET", f"/api/runs/{n['id']}")[0], 404)

    def test_what_was_found_about_a_run_does_not_outlive_it(self):
        """A check says something about the steps that had been driven. One step further it is gone, and it does not come back by itself."""
        i = self.good("POST", "/api/runs", dict(setup=dataclasses.asdict(MONZA)))["id"]
        state = lambda: self.good("GET", f"/api/runs/{i}")  # noqa: E731
        self.good("POST", f"/api/runs/{i}/advance", dict(steps=10))
        self.assertIsNone(state()["checked"])
        r = self.good("POST", f"/api/runs/{i}/verify")
        self.assertEqual((r["identical"], r["steps"], r["driven"]), (True, 10, 10))
        self.assertEqual(state()["checked"], r)
        self.assertEqual(self.good("POST", f"/api/runs/{i}/advance", dict(steps=0))["state"]["checked"], r)  # nothing was driven
        self.assertIsNone(self.good("POST", f"/api/runs/{i}/advance", dict(steps=1))["state"]["checked"])
        self.assertIsNone(state()["checked"])
        self.good("POST", f"/api/runs/{i}/advance")
        self.assertEqual((state()["done"], state()["checked"]), (True, None))
        self.good("POST", f"/api/runs/{i}/verify")
        self.assertEqual(state()["checked"]["steps"], 40)
        self.assertEqual(self.console.run(i).session.verdict["level"], "good")

    def test_experiments_over_http(self):
        """Saved on the page and opened again: the family with its changes, driven to where it was, compared there, and driven on."""
        setup = dict(dataclasses.asdict(MONZA), pushes=[dict(force=9.0, at=10)])
        a = self.good("POST", "/api/runs", dict(setup=setup))["id"]
        self.good("POST", f"/api/runs/{a}/advance")
        b = self.good("POST", f"/api/runs/{a}/branch", dict(at=8, push=0))["id"]
        self.good("POST", f"/api/runs/{b}/advance", dict(steps=10))
        c = self.good("POST", f"/api/runs/{b}/branch", dict(at=15, steps=2, moment=-0.5))["id"]
        self.good("POST", f"/api/runs/{c}/advance", dict(steps=5))
        for bad in ({}, dict(name=" "), dict(name="x" * 81), dict(name=3), dict(what=1)):
            self.assertEqual(self.ask("POST", f"/api/runs/{c}/experiment", bad)[0], 400, bad)
        saved = self.good("POST", f"/api/runs/{c}/experiment", dict(name="First try, 9 N"))
        self.assertEqual((pathlib.Path(saved["file"]).name, saved["runs"]), ("First-try-9-N.experiment.json", [a, b, c]))
        self.assertEqual(self.good("POST", f"/api/runs/{a}/experiment", dict(name="First try, 9 N"))["file"], saved["file"])  # the same runs: the same file
        self.good("DELETE", f"/api/runs/{c}")
        other = self.good("POST", f"/api/runs/{a}/experiment", dict(name="First try, 9 N"))
        self.assertEqual(pathlib.Path(other["file"]).name, "First-try-9-N-2.experiment.json")  # nothing that is in a file gets lost
        listed = {x["file"]: x for x in self.good("GET", "/api/experiments")["experiments"]}
        self.assertEqual((listed[saved["file"]]["runs"], listed[other["file"]]["runs"], listed[saved["file"]]["name"]), (3, 2, "First try, 9 N"))
        x = self.good("POST", "/api/experiments", dict(file=saved["file"]))
        ids = [r["id"] for r in x["runs"]]
        self.assertEqual([(r["parent"], r["at"], r["saved"], r["steps"]) for r in x["runs"]], [(None, None, 40, 0), (ids[0], 8, 18, 0), (ids[1], 15, 20, 0)])
        self.assertEqual(x["runs"][2]["changes"][1]["moment"], -0.5)
        self.assertEqual(x["runs"][0]["setup"]["pushes"][0]["force"], 9.0)
        for r in x["runs"]:
            self.assertIsNone(r["reproduced"])
            s = self.good("POST", f"/api/runs/{r['id']}/advance")["state"]  # asks for more, and stops where it was saved
            self.assertEqual((s["steps"], s["reproduced"]["level"], s["same"] and s["same"]["identical"]), (r["saved"], "exact", r["parent"] and True), s["reproduced"])
        s = self.good("POST", f"/api/runs/{ids[2]}/advance", dict(steps=1))["state"]
        self.assertEqual((s["steps"], s["reproduced"]), (21, None))  # it is more than what was saved now
        for bad in (dict(file="README.md"), dict(file="../../etc/hosts"), dict(file="runs/none.experiment.json"), {}):
            self.assertEqual(self.ask("POST", "/api/experiments", bad)[0], 400, bad)
        broken = pathlib.Path(self.console.save_to) / "broken.experiment.json"
        broken.write_text("{}")
        self.assertIn("not an experiment", next(e for e in self.good("GET", "/api/experiments")["experiments"] if e["file"].endswith("broken.experiment.json"))["error"])

    def test_the_outline_of_the_track(self):
        """Drawn as checked: the walls exactly, the white lines within 2 mm."""
        import shapely

        s = Session(MOSCOW)
        s.close()
        out, geo = server._outline(s.track.geo), s.track.geo
        poly = lambda rings: shapely.union_all([shapely.Polygon(r[0], r[1:]) for r in rings])  # noqa: E731
        self.assertLess(poly(out["walls"]).symmetric_difference(shapely.union_all(geo.wall_boxes)).area, 0.05)  # rounded to 0.1 mm
        self.assertLess(poly(out["legal"]).hausdorff_distance(geo.legal), 0.003)

    def test_what_is_refused(self):
        run = self.good("POST", "/api/runs", dict(setup=dict(dataclasses.asdict(MONZA), duration=0.1)))["id"]
        for want, method, path, body, headers in (
            (403, "GET", "/api/options", None, dict(Host="example.com")), (403, "GET", "/", None, dict(Host="example.com:80")), (403, "POST", "/api/runs", {}, dict(Origin="http://example.com")), (415, "POST", "/api/runs", {}, {"Content-Type": "text/plain"}),
            (404, "GET", "/api/nothing", None, {}), (404, "GET", "/../server.py", None, {}), (404, "GET", "/%2e%2e/server.py", None, {}), (404, "GET", "/api/runs/999", None, {}), (404, "DELETE", "/api/runs/999", None, {}),
            (400, "POST", "/api/runs", {}, {}), (400, "POST", "/api/runs", dict(setup=dict(track="X")), {}), (400, "POST", "/api/runs", dict(setup={}, case="moscow"), {}), (400, "POST", "/api/runs", dict(lap="../../etc/hosts"), {}), (400, "POST", "/api/runs", dict(lap="README.md"), {}),
            (400, "POST", f"/api/runs/{run}/branch", dict(at=99), {}), (400, "POST", f"/api/runs/{run}/branch", dict(at=0, seed=9), {}), (400, "POST", f"/api/runs/{run}/branch", [], {}), (400, "POST", f"/api/runs/{run}/advance", dict(steps=-1), {}), (400, "GET", f"/api/runs/{run}/inside?k=99", None, {}),
        ):
            with self.subTest(path=path, body=body, headers=headers):
                code, x = self.ask(method, path, body, **headers)
                self.assertEqual(code, want, x)
                self.assertTrue(x["error"])
        code, data, r = self.ask("POST", "/api/runs", None, raw=True, **{"Content-Length": "9999999"})
        self.assertEqual(code, 413)
        self.assertEqual(self.server.server_address[0], "127.0.0.1")  # not reachable from other computers

    def test_the_oldest_runs_make_room_but_not_the_family(self):
        c = server.Console(keep=3)
        tiny = dict(dataclasses.asdict(MONZA), duration=0.1)
        a = c.start(tiny)["id"]
        c.advance(a)
        b = c.branch(a, dict(at=1))["id"]
        x = c.start(tiny)["id"]
        d = c.branch(b, dict(at=1))["id"]
        self.assertEqual(sorted(c.runs), [a, b, d])  # x had to go, not the runs that d comes from
        self.assertNotIn(x, c.runs)

    def test_the_page(self):
        """The files are served, and names in the scripts exist on the other side: there is no compiler that would notice."""
        page, js = (server.STATIC / "index.html").read_text(), {f.name: f.read_text() for f in server.STATIC.glob("*.js")}
        for f, kind in [("", "text/html"), ("style.css", "text/css"), ("icon.svg", "image/svg+xml"), *((n, "text/javascript") for n in js)]:
            code, data, r = self.ask("GET", f"/{f}", raw=True)
            self.assertEqual((code, r.headers["Content-Type"].split(";")[0]), (200, kind), f)
            self.assertIn("default-src 'self'", r.headers["Content-Security-Policy"])
        ids = set(re.findall(r'id="([\w-]+)"', page))
        used = {m for t in js.values() for m in re.findall(r'\$\("#([\w-]+)', t)}
        self.assertEqual(used - ids, set())
        self.assertEqual({m for t in js.values() for m in re.findall(r'icon\("([\w-]+)"', t)} - {i[2:] for i in ids if i.startswith("i-")}, set())
        panels = js["plots.js"].split("const PANELS = [")[1].split("].map(")[0]
        named = set(re.findall(r'\["(\w+)", "[^"]*", "', panels))
        self.assertGreater(len(named), 15)
        self.assertEqual(named - {*server.SCALARS, *FINE, *TIRES}, set())
        self.assertEqual(set(re.findall(r'pred: "(\w+)"', panels)) - set(server.PLAN), set())
        limits = Session(dataclasses.replace(MONZA, duration=0.05)).limits
        self.assertEqual({x for m in re.findall(r'limits: \[([^\]]*)\]', panels) for x in re.findall(r'"(\w+)"', m)} - set(limits), set())
        self.assertEqual(set(server.SCALARS) - set(FIELDS), set())  # every number has a unit and a meaning
        self.assertNotRegex("".join(js.values()), r"innerHTML|insertAdjacentHTML|https?://(?!www\.w3\.org)")
        asked = {m for t in js.values() for m in re.findall(r"""["`](/api/[a-z]+(?:/\$\{[^}]+\}(?:/[a-z]+)?)?)""", t)}
        self.assertGreater(len(asked), 8)
        for path in asked:  # every address that the page asks for exists
            self.assertTrue(any(re.fullmatch(r[1], re.sub(r"\$\{[^}]+\}", "1", path)) for r in server.ROUTES), path)
        self.assertNotRegex("".join(js.values()), r"outcome\s*[!=]==?")  # whether a run was a success is not decided on the page: pilot.session.verdict does
        said = {m for t in js.values() for m in re.findall(r"verdict\.(\w+)", t)}
        self.assertIn("first_violation", said)
        self.assertEqual(said - set(finished(dataclasses.replace(MONZA, duration=0.05)).verdict), set())
        self.assertEqual(dict(re.findall(r'(\w+): \["\w+", "Saved run: ([^"]+)"\]', js["panels.js"])), cases.LEVELS)  # nor how much of a saved run came out again


class TheGuide(unittest.TestCase):
    def test_its_examples_run(self):
        """The Python code in docs/console.md, as it is written there. Those with a saved failure need a policy: test_phase3_policies.py."""
        blocks = [c for c in re.findall(r"```python\n(.*?)```", (ROOT / "docs/console.md").read_text(), re.S) if "cases" not in c]
        self.assertTrue(blocks)
        for code in blocks:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                exec(code, {})
            self.assertRegex(out.getvalue(), r"(?m)^\[-?\d")  # the car at every physics step; before it Gym-Khana may say that it downloads a map


class Apart(unittest.TestCase):
    """The console is an addition. Nothing that existed before knows it, and the simulation side does not know the screen."""

    @staticmethod
    def imports(f):
        out = set()
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.Import):
                out |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                out |= {f"{'.' * n.level}{n.module or ''}", *(f"{'.' * n.level}{n.module + '.' if n.module else ''}{a.name}" for a in n.names)}
        return out

    def test_who_knows_whom(self):
        # Studies and the build-time exporter are leaf programs. No simulation,
        # console or session module may start depending on either of them.
        leaves = r"counterfactual|export_runtime"
        for f in (ROOT / "pilot").glob("*.py"):
            if f.stem == "counterfactual":
                self.assertFalse({x for x in self.imports(f) if re.search(r"\bexport_runtime\b", x)}, f.name)
                continue
            blocked = {x for x in self.imports(f) if re.search(rf"\b(session|console|{leaves})\b", x)}
            if f.stem == "export_runtime":
                # The exporter reads the authoritative session setup, never the UI.
                self.assertEqual(blocked, {".session", ".session.setup"}, f.name)
            else:
                self.assertFalse(blocked, f.name)
        for f in [*(ROOT / "pilot/session").glob("*.py"), *(ROOT / "pilot/console").glob("*.py")]:
            self.assertFalse({x for x in self.imports(f) if re.search(rf"\b({leaves})\b", x)}, f.name)
        for f in (ROOT / "pilot/session").glob("*.py"):
            self.assertFalse({x for x in self.imports(f) if re.search(r"console|http|socket|webbrowser|matplotlib", x)}, f.name)

    def test_the_session_loads_without_a_server(self):
        code = "import sys, pilot.session.cases, pilot.session.branch; print([m for m in sys.modules if m.startswith('pilot.console') or m == 'http.server'])"
        self.assertEqual(subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
