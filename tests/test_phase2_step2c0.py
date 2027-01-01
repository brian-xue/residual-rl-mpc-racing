"""Tests of Phase II, step 2C-0 (pilot.recover and the rules of its analysis). About a minute. The residual controllers need their policy files:

    uv run python -W ignore -m unittest discover -s tests -k Step2c0
"""

import pathlib
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "results/phase2")]
import step2c0_analysis as analysis  # noqa: E402
import step2c0_run as run  # noqa: E402

from changed_since import PHASE_5A, runtime_sources  # noqa: E402

from pilot import bench, disturb, families  # noqa: E402
from pilot import recover as rc  # noqa: E402
from pilot.control import ReferenceData  # noqa: E402


def a_push(controller="slip-mpc", mu=0.65, value=2.2, side=1, corner="C1"):
    """One yaw push on the straight before a corner of Austin, Phase I line and plan."""
    c = next(c for c in families.push_cases("L0", ["Austin"], ["v10_a4_b4"], ["straight"], controllers=[controller]) if c["mu_scale"] == mu and c["corner"] == corner)
    return {**c, "events": [e for e in c["events"] if e["kind"] == "yaw" and e["value"] == value and e["side"] == side]}


class Step2c0Replay(unittest.TestCase):
    """A push is driven again exactly as it was, and nothing that an experiment changes stays changed."""

    @classmethod
    def setUpClass(cls):
        cls.r, = rc.prepare(a_push())

    def test_the_same_run_again(self):
        """``prepare`` has compared the run with pilot.disturb; the slower Python physics and the readings of the state change nothing."""
        o = rc.go(self.r, keep=(-2, 1, 3), dense=True)
        self.assertEqual(o.row, self.r.first.row)
        pd.testing.assert_frame_equal(o.run.log[["x", "y", "v", "yaw_rate", "slip", "delta", "delta_cmd"]], self.r.first.run.log[["x", "y", "v", "yaw_rate", "slip", "delta", "delta_cmd"]])
        self.assertEqual(sorted(o.snaps), [-2, 1, 3])

    def test_the_start_is_found_again(self):
        self.assertEqual(self.r.start, self.r.row["start_s"])
        r, = rc.prepare(a_push(), [{k: float(f"{v:.9g}") if isinstance(v, float) else v for k, v in self.r.row.items()}])  # as in the saved files
        self.assertEqual(r.first.row, self.r.first.row)

    def test_a_different_record_is_noticed(self):
        with self.assertRaisesRegex(RuntimeError, "not the same"):
            rc.prepare(a_push(), [{**self.r.row, "max_ey": self.r.row["max_ey"] + 1e-5}])
        with self.assertRaisesRegex(ValueError, "saved rows"):
            rc.prepare(a_push(), [{**self.r.row, "side": -1}])

    def test_lifted_limits_do_not_stay_lifted(self):
        rows = {x: rc.go(self.r, relax=x).row for x in rc.RELAX}
        self.assertEqual(rc.go(self.r).row, self.r.first.row)
        self.assertEqual(rc.go(self.r, keep=(1,)).row, self.r.first.row)
        for x in ("delay", "rate", "instant", "friction"):
            self.assertNotEqual(rows[x]["beta_max"], self.r.first.row["beta_max"], x)
        self.assertLess(rows["friction"]["beta_max"], self.r.first.row["beta_max"])
        if self.r.first.row["failure"] != "wall_collision":  # without walls nothing changes for a run that hits none, as long as it lasts
            self.assertEqual({k: v for k, v in rows["walls"].items() if k != "wall_min"}, {k: v for k, v in self.r.first.row.items() if k != "wall_min"})

    def test_interventions_keep_the_limits_of_the_car(self):
        o = rc.go(self.r, dict(kind="hold", steer=2.0, accel=-30.0, first=1, n=4), dense=True)  # the wrong way, so that it differs from the controller's own at once
        d = pd.DataFrame(o.dense, columns=["t", "x", "y", "delta", "v", "yaw", "yaw_rate", "slip", "steer", "accel"])
        self.assertLessEqual(d.delta.abs().max(), rc.S_MAX + 1e-9)
        self.assertLessEqual(d.delta.diff().abs().max(), rc.SV_MAX * rc.DT + 1e-9)
        was = pd.DataFrame(rc.go(self.r, dense=True).dense).iloc[:len(d)]
        n = min(len(d), len(was))
        moved = d.t[np.flatnonzero(np.abs(d.delta.to_numpy()[:n] - was[3].to_numpy()[:n]) > 1e-9)[0]]
        self.assertGreater(moved, 0.05 + 0.02 - 1e-9)  # asked for at 0.05 s, 20 ms of delay
        self.assertLess(moved, 0.05 + 0.04 + 1e-9)
        self.assertGreaterEqual(d.v.diff().min(), -rc.P["mu"] * self.r.case["mu_scale"] * 9.81 * rc.DT - 1e-6)  # no more braking than the road gives

    def test_the_rest_of_the_lap_is_held_against_the_undisturbed_one(self):
        r, = rc.prepare(a_push(mu=1.0))  # safe, and the undisturbed lap is safe
        self.assertTrue(rc.finishes(r))
        self.assertEqual(r.lap, np.inf)
        self.assertEqual(r.case["events"], a_push(mu=1.0)["events"])
        o = rc.go(r, whole=True)
        self.assertGreater(o.run.end["progress"], 0.9 * r.tk.ref.length)
        crash = dict(kind="hold", steer=0.4, first=100, n=40)  # long after the push: this one does not finish the lap
        self.assertFalse(rc.finishes(r, crash))
        r.lap = 0.0  # as if the undisturbed car had failed at once
        self.assertTrue(rc.finishes(r, crash))

    def test_the_mpc_is_told_what_replaced_its_command_but_not_what_was_added(self):
        told, v, a = {}, *bench.speeds(self.r.tk)
        at = lambda y: lambda s: np.interp(np.mod(s, self.r.tk.ref.length), self.r.tk.ref.s[:len(y)], y)  # noqa: E731
        ref = ReferenceData(self.r.tk.ref, at(v), at(a), None)
        for name, law in dict(pulse=dict(kind="pulse", steer=-0.4, against=2, first=1, n=2), brake=dict(kind="hold", accel=-4.0, first=1, n=2), noise=dict(kind="noise", first=1, n=2, add=[0.02, 0.02])).items():
            c = rc.Takeover(rc.controller("slip-mpc", self.r.tk.cfg, "told"), rc.law_of(law, self.r.tk.ref), k0=0, first=1, n=2)
            c.reset(ref)
            obs = SimpleNamespace(t=0.05, s=30.0, e_y=0.0, e_psi=0.0, beta=0.0, yaw_rate=1.5, v=8.0)
            own = rc.controller("slip-mpc", self.r.tk.cfg, "alone")
            own.reset(ref)
            sent, would = c.act(obs), own.act(obs)
            told[name] = (c.inner.steer_prev - would.steer, c.inner.accel_prev - would.accel, sent.steer - would.steer)
        self.assertAlmostEqual(told["pulse"][0], told["pulse"][2])
        self.assertNotEqual(told["pulse"][0], 0.0)
        self.assertEqual((told["pulse"][1], told["brake"][0], told["noise"][:2]), (0.0, 0.0, (0.0, 0.0)))
        self.assertNotEqual(told["brake"][1], 0.0)
        self.assertAlmostEqual(told["noise"][2], 0.02)

    def test_an_empty_intervention_is_the_original(self):
        self.assertEqual(rc.go(self.r, dict(kind="hold", first=1, n=10)).row, self.r.first.row)
        self.assertEqual(rc.go(self.r, dict(kind="countersteer", first=1, n=80, on=1e9)).row, self.r.first.row)


class Step2c0Model(unittest.TestCase):
    """The fast model of the car is the simulator, so that the search looks for the right thing."""

    def test_the_search_without_privileges_knows_neither_push_nor_friction(self):
        r, = rc.prepare(a_push(mu=0.6, value=2.7))
        seen, was = [], rc._cem
        rc._cem = lambda *a: seen.append(a) or was(*a)
        try:
            for m in (None, 1.0):
                rc.search(r, first=1, channels="steer", budget=dict(samples=20, elite=4, rounds=1, starts=1), lengths=(10,), whole=False, assume=m)
        finally:
            rc._cem = was
        push = [next(x for x in a if isinstance(x, np.ndarray) and x.shape == (10, 2)) for a in seen]
        self.assertNotEqual(push[0][0, 1], 0.0)  # interval 1 is still part of the push
        self.assertTrue((push[0][1:] == 0).all() and (push[1] == 0).all())
        for a, m in zip(seen, (0.6, 1.0)):
            self.assertIn(rc.params_of(m), [x for x in a if isinstance(x, tuple)])

    def test_the_model_is_the_simulator(self):
        for mu, value in ((0.6, 2.7), (1.0, 2.2)):
            r, = rc.prepare(a_push(mu=mu, value=value))
            law = dict(kind="sequence", first=1, n=8, steer=[-0.3, -0.4, -0.1, 0.2, 0.1, 0.0, -0.1, 0.0], accel=[2.0, -6.0, -3.0, 0.0, 3.0, 1.0, 0.0, 0.0])
            o = rc.go(r, law, keep=(1,), dense=True)
            z = o.snaps[1]
            push = np.zeros((8, 2))
            push[0, 1] = rc.push_of(r.case["events"][0])["moment"] / rc.P["I"]  # interval 1 is the second one of the push
            trace = np.full((40, 8), np.nan)
            rc._roll(z["x"].copy(), np.array(z["pending"]), np.array(law["steer"]), np.array(law["accel"]), push, rc.params_of(mu), rc.line_of(r.tk), z["i"], rc.BODY, rc.WEIGHTS, False, trace)
            sim = np.array([q[1:8] for q in o.dense if q[0] > 0.05 + 1e-9])[:40]
            n = min(len(sim), int(np.isfinite(trace[:, 0]).sum()))
            self.assertGreater(n, 25)
            np.testing.assert_allclose(trace[:n, [0, 1, 2, 3, 5, 6]], sim[:n, [0, 1, 2, 3, 5, 6]], atol=1e-9)

    def test_a_push_reaches_the_state_that_was_asked_for(self):
        r, = rc.prepare(a_push(mu=1.0))
        for beta, dr in ((0.3, -4.0), (-0.5, 2.0)):
            r.case["events"] = [rc.push_to(r, beta, dr)]
            z = rc.go(r, keep=(1,)).snaps[1]
            self.assertAlmostEqual(z["x"][6], beta, places=3)
            self.assertAlmostEqual(z["x"][5] - z["x"][3] * float(r.tk.ref.kappa_at(z["s"])), dr, places=2)

    def test_what_the_search_finds_is_driven_again(self):
        r, = rc.prepare(a_push(mu=0.6, value=2.7))
        s = rc.search(r, first=1, channels="steer", budget=dict(samples=200, elite=20, rounds=8, starts=3))
        self.assertTrue(np.array_equal(s["steer"], np.round(s["steer"], 4)))
        law = dict(kind="sequence", first=1, n=s["n"], steer=s["steer"], accel=s["accel"])
        self.assertEqual((rc.saved(rc.go(r, law).row), rc.finishes(r, law)), (s["saved"], s["whole_lap"]))


class Step2c0Rules(unittest.TestCase):
    """The draw of the cases and the counting."""

    def test_the_rule_waits_acts_and_hands_back(self):
        obs = lambda dr, beta=0.0: SimpleNamespace(s=0.0, v=10.0, yaw_rate=dr, beta=beta)  # noqa: E731
        cmd = SimpleNamespace(steer=0.1, accel=0.3)
        law = rc.law_of(dict(kind="countersteer", first=1, n=80, base="own", g=0.1, ahead=0.05, on=1.0, off=(0.5, 0.15), accel=-4.0), SimpleNamespace(kappa_at=lambda s: 0.0))
        self.assertEqual(law(obs(0.9), cmd, 1), (None, None))
        steer, accel = law(obs(2.0), cmd, 2)  # 1.1 rad/s more than before: 3.1 are expected 0.05 s later
        self.assertAlmostEqual(steer, 0.1 - 0.1 * 3.1)
        self.assertEqual(accel, -4.0)
        self.assertAlmostEqual(law(obs(0.4, beta=-0.3), cmd, 3)[0], 0.1 - 0.1 * (0.4 - 1.6))  # still sliding
        self.assertEqual(law(obs(0.4, beta=-0.1), cmd, 4), (None, None))
        self.assertEqual(law(obs(3.0), cmd, 5), (None, None))  # for good
        law = rc.law_of(dict(kind="countersteer", first=1, n=80, base="line", g=0.0, ahead=0.05, on=1.0, off=(0.5, 0.15), accel=None), SimpleNamespace(kappa_at=lambda s: 0.0))
        self.assertAlmostEqual(law(obs(2.0, beta=-0.2), cmd, 1)[0], -0.2 - 0.05 * 2.0)

    def test_every_rule_can_be_built(self):
        run._ON = 1.0
        try:
            laws = [run.law_of_rule(i) for i in range(len(run.rules()))]
        finally:
            run._ON = None
        self.assertEqual((len(laws), len({str(x) for x in laws})), (10, 10))
        for x in laws:
            rc.law_of(x, SimpleNamespace(kappa_at=lambda s: 0.0))

    def pushes(self):
        rng, rows = np.random.default_rng(3), []
        for v in run.SPEED.values():
            for mu in (0.6, 0.65, 0.8, 1.0):
                for c in run.CTL:
                    for corner in ("C1", "C2", "C3"):
                        for level in ("moderate", "strong"):
                            for side in (-1, 1):
                                bad = rng.random() < 0.3
                                rows.append(dict(line="L1", kind="yaw", track="Austin", corner=corner, place="straight", controller=c, family=analysis.b1.family(c), speed=v, mu_scale=mu, level=level, side=side, safe=not bad, failure="spin" if bad else ""))
        return pd.DataFrame(rows)

    def test_the_draw(self):
        d = self.pushes()
        a, b = run.draw(d), run.draw(d.sample(frac=1, random_state=1))
        pd.testing.assert_frame_equal(a, b)  # the order of the rows does not matter
        self.assertFalse(set(map(tuple, run.C["subset"]["tried"])) & set(a[run.IDS].itertuples(index=False, name=None)))
        f, s = a[a.role == "failed"], a[a.role == "safe"]
        self.assertLessEqual(f.groupby(["family", "stratum_speed", "stratum_mu"]).size().max(), run.C["subset"]["per_stratum"])
        self.assertFalse(f.duplicated(run.IDS).any())
        look = d.set_index(run.IDS).safe
        self.assertFalse(look.loc[list(f[run.IDS].itertuples(index=False, name=None))].any())
        self.assertTrue(look.loc[list(s[run.IDS].itertuples(index=False, name=None))].all())
        m = f.merge(s, on="pair", suffixes=("", "_s"))
        self.assertTrue(((m[["speed", "mu_scale", "level", "side"]].to_numpy() != m[["speed_s", "mu_scale_s", "level_s", "side_s"]].to_numpy()).sum(1) == 1).all())  # different in one thing
        self.assertTrue((m[["track", "corner", "place", "controller"]].to_numpy() == m[["track_s", "corner_s", "place_s", "controller_s"]].to_numpy()).all())

    def test_rotation_reversals(self):
        self.assertEqual(run.swings(np.array([0.0, 3.0, 2.0, 0.5]), 1), 0)
        self.assertEqual(run.swings(np.array([0.0, 3.0, -2.0, -0.5, 0.9, -0.2]), 1), 1)
        self.assertEqual(run.swings(np.array([0.0, -3.0, 2.0, -1.5]), -1), 2)

    def test_chance_of_at_least_one(self):
        self.assertEqual(analysis.best_of(16, 0, 16), 0.0)
        self.assertEqual(analysis.best_of(32, 32, 16), 1.0)
        self.assertAlmostEqual(analysis.best_of(4, 1, 2), 0.5)

    def test_the_rule_of_a_track_is_chosen_elsewhere(self):
        self.assertEqual(sorted(sum(run.HALVES, ())), sorted(run.C["tracks"]))
        pick = {(h, b): i for i, (h, b) in enumerate([(h, b) for h in run.HALVES for b in (False, True)])}
        self.assertEqual(run.picks("Austin", pick), {False: 0, True: 1})
        self.assertEqual(run.picks("Spielberg", pick), {False: 2, True: 3})

    def test_frozen_code(self):
        self.assertLessEqual({*families.changed_code(), *disturb.changed_code()}, PHASE_5A | runtime_sources())


@unittest.skipUnless((run.DIR / "manifest.json").exists(), "the cases have not been drawn yet")
class Step2c0Frozen(unittest.TestCase):
    def test_the_cases_and_the_code_are_those_of_the_manifest(self):
        self.assertLessEqual(set(run.changed_code()), PHASE_5A | runtime_sources())

    @unittest.skipUnless((run.OUT / "search.csv.gz").exists() and (run.OUT / "actions.csv.gz").exists(), "not driven yet")
    def test_every_case_was_driven(self):
        c = pd.read_csv(run.DIR / "cases.csv", keep_default_na=False)
        n = {"limits": len(rc.RELAX) + 1, "actions": len(run.actions(1)), "rule": len(run.rules())}
        for name, each in n.items():
            d = pd.read_csv(run.OUT / f"{name}.csv.gz", low_memory=False)
            self.assertEqual(d.groupby("case").size().to_dict(), {k: each for k in c.case}, name)
        z = run.C["search"]
        d = pd.read_csv(run.OUT / "search.csv.gz")
        self.assertEqual(d.groupby("case").size().to_dict(), {k: len(z["first"]) + len(z["steer_only"]) + 1 + len(z["blind"]["assume"]) for k in c[c.role == "failed"].case})


if __name__ == "__main__":
    unittest.main()
