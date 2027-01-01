"""Tests of Phase II, step 2C-1 (pilot.replan and the rule that judges it). Under a minute. The residual controllers need their policy files:

    uv run python -W ignore -m unittest discover -s tests -k Step2c1
"""

import copy
import inspect
import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "results/phase2"), str(ROOT / "tests")]
import step2c0_run as old  # noqa: E402
import step2c1_run as run  # noqa: E402
from changed_since import PHASE_5A, runtime_sources  # noqa: E402
from test_phase2_step2c0 import a_push  # noqa: E402

from pilot import control, disturb, replan  # noqa: E402
from pilot import recover as rc  # noqa: E402

S = replan.spec()["planner"]


def with_belief(mu, settings=None, cls=replan.Replanner):
    return lambda inner: cls(inner, mu, settings or S)


class Step2c1Causal(unittest.TestCase):
    """The controller knows what it measures, what it has sent and the map. Nothing else."""

    @classmethod
    def setUpClass(cls):
        cls.r, = rc.prepare(a_push(mu=0.65, value=2.7))
        cls.o = replan.drive(cls.r, with_belief(0.70))

    def test_it_is_a_controller_like_any_other(self):
        """It is given an observation and the reference, and these hold neither the friction nor the push."""
        self.assertEqual(list(inspect.signature(replan.Replanner.act).parameters), ["self", "obs"])
        self.assertEqual(list(inspect.signature(replan.Replanner.reset).parameters), ["self", "ref", "steer", "accel"])
        names = {f.lower() for c in (control.Observation, control.ReferenceData) for f in c.__dataclass_fields__}
        self.assertFalse(names & {"mu", "mu_scale", "friction", "push", "force", "moment", "sim", "env"})

    def test_a_command_never_depends_on_what_comes_later(self):
        """Two pushes that are the same until interval n: every command sent before the difference can be measured is the same to the last bit."""
        e, sent = self.r.case["events"][0], {}
        r = copy.copy(self.r)
        for n in (1, 2, 4):
            r.case = {**self.r.case, "events": [dict(force=0.0, moment=e["value"] * e["side"], intervals=n)]}
            sent[n] = replan.drive(r, with_belief(0.70)).run.log.delta_cmd.to_numpy()
        for n, m in ((1, 2), (2, 4)):
            until = r.k0 + n + 1  # the state is the same up to and including the instant n
            np.testing.assert_array_equal(sent[n][:until], sent[m][:until])
            k = min(len(sent[n]), len(sent[m]))
            self.assertTrue((sent[n][until:k] != sent[m][until:k]).any())

    def test_it_believes_what_it_is_told(self):
        """The true friction does not reach the planner, and nobody tells it about a push."""
        seen, was = [], replan._plan
        replan._plan = lambda *a: seen.append(a) or was(*a)
        try:
            replan.drive(self.r, with_belief(0.70))
        finally:
            replan._plan = was
        self.assertEqual(self.r.case["mu_scale"], 0.65)
        self.assertEqual({a[5] for a in seen}, {tuple(rc.params_of(0.70 + d) for d in S["margin"])})
        self.assertGreater(len(seen), 3)
        for a in seen:  # state, queue, index, guesses, accelerations, models, map, body, weights, then numbers
            self.assertEqual([np.shape(x) for x in a[:5]], [(7,), (2,), (), np.shape(a[3]), (S["intervals"],)])

    def test_it_knows_its_own_steering_on_the_way(self):
        """The queue of the last 20 ms, worked out from its own commands and the measured angle, is the one in the simulator."""
        own, real, was = [], [], disturb.Disturbance.__call__

        class Watched(replan.Replanner):
            def _steering_queue(self):
                super()._steering_queue()
                own.append(self.on_the_way.copy())

        def look(self, sim):
            real.append([float(v) for v in sim.servo.pending])
            return was(self, sim)

        slow = copy.copy(self.r)
        slow.tk = copy.copy(self.r.tk)
        slow.tk.cfg = {**self.r.tk.cfg, "kernel": "python"}
        disturb.Disturbance.__call__ = look
        try:
            o = replan.drive(slow, with_belief(0.70, cls=Watched))
        finally:
            disturb.Disturbance.__call__ = was
        self.assertEqual(o.row, self.o.row)
        np.testing.assert_allclose(np.array(own), np.array(real)[:len(own)], atol=1e-9)

    def test_the_limits_of_the_steering_stay(self):
        g = self.o.run.log
        self.assertLessEqual(g.delta.abs().max(), rc.S_MAX + 1e-9)
        self.assertLessEqual(g.delta.diff().abs().max(), rc.SV_MAX * rc.TS + 1e-9)
        first = self.o.used[0][0]
        same = replan.drive(self.r).run.log
        np.testing.assert_array_equal(g[g.t < first].delta_cmd, same[same.t < first].delta_cmd)  # before the first warning it does nothing

    def test_the_same_again(self):
        o = replan.drive(self.r, with_belief(0.70))
        self.assertEqual(o.row, self.o.row)
        self.assertEqual([u[:2] for u in o.used], [u[:2] for u in self.o.used])


class Step2c1Frame(unittest.TestCase):
    """What surrounds the controller is that of step 2C-0, and nothing recommended has changed."""

    def test_without_it_the_run_is_the_original(self):
        r, = rc.prepare(a_push())
        self.assertEqual(replan.drive(r).row, r.first.row)
        o = replan.drive(r, with_belief(0.65, {**S, "trigger": 1e9}))
        self.assertEqual((o.row, o.used), (r.first.row, []))

    def test_a_slower_rate_drives_the_old_plan_on(self):
        """``hold`` 2: the same first plan, its second command one interval later, then a new plan."""
        r, = rc.prepare(a_push(mu=1.0))
        a, b = (replan.drive(r, with_belief(1.0, {**S, "hold": h})) for h in (1, 2))
        k = int(round(a.used[0][0] / rc.TS))
        self.assertEqual(a.run.log.delta_cmd[k], b.run.log.delta_cmd[k])
        t = [int(round(u[0] / rc.TS)) for u in b.used]
        self.assertEqual([y - x for x, y in zip(t, t[1:3])], [2, 2])
        self.assertEqual(S["hold"], 1)

    def test_the_settings_are_read_as_written(self):
        """YAML reads a key like ``on`` as True."""
        for part in (run.C, run.C["planner"], run.C["rules"], run.C["tuning"]):
            self.assertTrue(all(isinstance(k, str) for k in part))
        self.assertEqual(S["trigger"], old.threshold())
        self.assertEqual(S["weights"], rc.WEIGHTS.tolist())

    def test_it_is_not_among_the_controllers(self):
        self.assertEqual(control.CONTROLLERS, ("slip-mpc", "slip-rl"))
        for f in (ROOT / "pilot").glob("*.py"):
            if f.name != "replan.py":
                self.assertNotIn("replan", f.read_text(), f.name)

    def test_the_cases_are_the_frozen_ones(self):
        self.assertLessEqual(set(old.changed_code()), PHASE_5A | runtime_sources())
        frozen = pd.read_csv(old.DIR / "cases.csv", keep_default_na=False)
        self.assertEqual(frozen.role.value_counts().to_dict(), {"failed": 173, "safe": 134})
        t = run.tuning_draw()
        key = lambda x: set(x[old.IDS].itertuples(index=False, name=None))  # noqa: E731
        self.assertFalse(key(t) & key(frozen))
        self.assertFalse(key(t) & {tuple(x) for x in old.C["subset"]["tried"]})


class Step2c1Rule(unittest.TestCase):
    """At least 94 of 173 saved and at most 6 of 134 lost, with a friction that is believed 0.05 too low and with one that is 0.05 too high."""

    def rows(self, saved, lost):
        out = []
        for e, s, x in zip(("-0.05", "+0.05"), saved, lost):
            out += [dict(arm=run.MAIN, error=e, role="failed", saved=i < s, failure="" if i < s else "spin") for i in range(173)]
            out += [dict(arm=run.MAIN, error=e, role="safe", saved=False, failure="spin" if i < x else "") for i in range(134)]
        return pd.DataFrame(out)

    def test_each_error_has_to_meet_both_limits(self):
        for saved, lost, met in (((94, 94), (6, 6), True), ((93, 120), (0, 0), False), ((120, 93), (0, 0), False), ((173, 173), (7, 0), False), ((173, 173), (0, 7), False)):
            self.assertEqual(run.verdict(self.rows(saved, lost))["met"], met, (saved, lost))

    def test_saved_means_back_to_normal_and_lost_means_unsafe(self):
        d = self.rows((94, 94), (6, 6))  # its safe neighbours are safe, but not all back to normal: not lost
        self.assertTrue(run.verdict(d)["met"])
        d.loc[d.index[0], "saved"] = False  # safe, but not back to normal: not saved
        self.assertFalse(run.verdict(d)["met"])

    def test_the_slower_rates_do_not_count(self):
        d = self.rows((94, 94), (6, 6))
        self.assertTrue(run.verdict(pd.concat([d, d.assign(arm="every 100 ms", saved=False, failure="spin")]))["met"])

    def test_missing_cases_are_noticed(self):
        with self.assertRaisesRegex(ValueError, "instead of 173 and 134"):
            run.verdict(self.rows((94, 94), (6, 6)).iloc[1:])

    def test_back_at_phase_1_means_one_point_at_most(self):
        """Seed by seed, on the same places. 200 pushes, of which Phase I fails in 40 (20%)."""
        places = pd.DataFrame([dict(track="Austin", corner=f"C{i}", place="straight", controller="slip-rl:0", mu_scale=0.6, kind="yaw", level="strong", side=1) for i in range(200)])
        phase1 = places.assign(failure=["spin"] * 40 + [""] * 160)
        for now, met in ((40, True), (42, True), (43, False)):
            d = places.assign(speed=10.0, error="+0.05", before="spin", failure=["spin"] * now + [""] * (200 - now))
            q = run.against_phase1(d, phase1).iloc[0]
            self.assertEqual((q.pushes, q.before, q.now, q.phase1, q.met), (200, 100.0, now / 2, 20.0, met))
        q = run.against_phase1(d.iloc[:100], phase1).iloc[0]  # half of the places: only these are compared
        self.assertEqual((q.pushes, q.now, q.phase1), (100, 43.0, 40.0))


if __name__ == "__main__":
    unittest.main()
