"""Tests of Phase II, step 2B-1 (pilot.families, pilot.fastmpc and the rules of its analysis). About a minute; no policy file is needed:

    uv run python -m unittest discover -s tests -k step2b1
"""

import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from pilot import bench, disturb, families, fastmpc, mpc, room
from pilot.control import make_controller
from pilot.runner import run

TIMES = ["solve_ms", "act_ms"]


class Step2b1Solver(unittest.TestCase):
    """The fast solver code against the frozen one: the same runs, to the last bit."""

    def pair(self, drive):
        """What ``drive(make_controller)`` gives with the frozen and with the fast code."""
        out = []
        for on in (False, True):
            with mock.patch.object(mpc, "SlipMPC", fastmpc.FastSlipMPC if on else fastmpc.SlipMPC):
                out.append(drive())
        return out

    def test_the_frozen_code_is_the_default(self):
        self.assertIs(mpc.SlipMPC, fastmpc.SlipMPC)
        with mock.patch.object(mpc, "SlipMPC", mpc.SlipMPC):
            fastmpc.enable()
            self.assertIs(mpc.SlipMPC, fastmpc.FastSlipMPC)
            fastmpc.enable(False)
            self.assertIs(mpc.SlipMPC, fastmpc.SlipMPC)

    def test_laps_and_disturbed_starts(self):
        n = 0
        for name, plan, mu, kw in (("Austin", "v8.4_a4_b4", 0.55, dict(start_s=0.0, duration=25.0)), ("Spielberg", "v14_a4_b4", 1.0, dict(start_s=40.0, duration=20.0)),
                                   ("Catalunya", "v12_a4_b4", 0.65, dict(start_s=120.0, duration=8.0, ey0=0.2, epsi0=-0.15, dv0=0.8)), ("Silverstone", "v10_a4_b4", 0.6, dict(start_s=300.0, duration=8.0, ey0=-0.25, epsi0=0.1, dv0=-0.5))):
            tk = bench.planned_track(name, plan)
            a, b = self.pair(lambda: run(tk, make_controller("slip-mpc", tk.cfg), bench.requested(tk), mu, **kw))
            self.assertEqual({k: v for k, v in a.metrics.items() if "_ms" not in k}, {k: v for k, v in b.metrics.items() if "_ms" not in k})
            pd.testing.assert_frame_equal(a.log.drop(columns=TIMES), b.log.drop(columns=TIMES), check_exact=True)
            n += len(a.log)
        self.assertGreater(n, 700)

    def test_pushes(self):
        p = disturb.places("Austin").set_index(["corner", "place"])
        at = p[p.plan == ""].iloc[1]
        ev = [dict(kind=k, level="strong", value=v, side=i) for k, v in (("side", 55.0), ("yaw", 2.7)) for i in (1, -1)]
        case = dict(track="Austin", corner=at.name[0], place=at.name[1], turn=at.turn, s=float(at.s), plan="v14_a4_b4", controller="slip-mpc", mu_scale=0.6, events=ev)

        def drive():
            with mock.patch.dict(disturb._C):
                disturb._C.pop("slip-mpc", None)
                return pd.DataFrame(disturb.simulate(case))

        a, b = self.pair(drive)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        self.assertEqual(len(a), 4)

    def test_what_it_does_not_cover_goes_to_the_frozen_code(self):
        calls, c = [], make_controller("slip-mpc", bench.planned_track("Austin", "v8.4_a4_b4").cfg)
        with mock.patch.object(mpc, "SlipMPC", fastmpc.FastSlipMPC), mock.patch.object(fastmpc.SlipMPC, "solve", lambda self, *a, **k: calls.append(self.speed_scale)):
            c.reset(None)
            c.mpc.speed_scale = 0.9
            c.mpc.solve(*[0.0] * 4, 5.0, 0.0, 0.0, 0.0, None, None, None)
        self.assertEqual((type(c.mpc), calls), (fastmpc.FastSlipMPC, [0.9]))


class Step2b1Lines(unittest.TestCase):
    def test_the_rule_for_the_line_has_the_numbers_of_step_2b0(self):
        old, new = room.spec(), families.spec()
        self.assertEqual({k: old["line"][k] for k in new["line"]}, new["line"])
        self.assertEqual((old["pushes"], old["more_starts"], old["suffix"]), (new["pushes"], new["more_starts"], new["lines"]["L1"]))
        self.assertEqual(new["tracks"], {k: bench.spec()["tracks"][k] for k in ("dev", "val")})
        self.assertEqual([bench.plans()[p] for p in new["plans"]], [dict(v_cap=v, a_acc=4.0, a_dec=4.0) for v in (8.4, 10.0, 12.0, 14.0)])
        self.assertEqual(new["reference"], dict(line="L0", plan=bench.reference_plan()))
        self.assertEqual(new["rules"]["min_gain_percent"], dict(dev=old["min_gain_percent"], val=bench.spec()["selection"]["min_validation_gain_percent"]))
        for x in families.LINES:
            for p in new["plans"]:
                self.assertEqual(families.split(families.plan_on(x, p)), (x, p))

    def test_the_saved_line_comes_from_the_code_and_has_the_room(self):
        old = bench.bench_track("Catalunya", line_file="")
        xy, m, short = families.move(old)
        np.testing.assert_allclose(np.loadtxt(families.DIR / "Catalunya.csv", delimiter=","), xy, atol=1e-3)
        self.assertEqual((len(short), families.frozen()["name"]), (0, "phase2-step2b1"))
        self.assertLess(np.abs(m).max(), 0.4)
        near = np.minimum(*room.room(families.track_on("L2", "Catalunya")))
        self.assertGreaterEqual(near.min(), 0.35 - 1e-9)
        self.assertLess(np.minimum(*room.room(old)).min(), 0.25)
        self.assertFalse(any(families._check("Catalunya")[k] for k in ("without_room", "off_track", "wall_contacts")))

    def test_places_without_the_room_are_reported_and_get_the_middle(self):
        """Walls that do not exist, 25 cm and 35 cm away on 5 m of the track: 60 cm are not enough for twice 37 cm."""
        old = bench.bench_track("Catalunya", line_file="")
        n = old.ref.n
        left, right = np.full(n, 1.5), np.full(n, 1.5)
        left[2750:2800], right[2750:2800] = 0.25, 0.35
        _, m, short = families.move(old, left, right)
        self.assertEqual((short.min(), short.max(), len(short)), (2750, 2798, 25))
        np.testing.assert_allclose(m[short // 2], -0.05, atol=1e-3)
        _, free, none = families.move(old, np.full(n, 1.5), np.full(n, 1.5))
        self.assertEqual((len(none), float(np.abs(free).max()) < 1e-3), (0, True))  # no wall, no change

    def test_only_the_line_changes(self):
        """What ``register`` puts in place of the benchmark, for both new lines; the Phase I line stays what it is."""
        old, before = bench.bench_track("Austin", line_file=""), {k: d.copy() for k, d in bench.scenarios_of("Austin").items()}
        for x in ("L1", "L2"):
            with mock.patch.dict(bench._C), mock.patch.object(mpc, "SlipMPC", mpc.SlipMPC):
                families.register(x, ["Austin"])
                new, after, plan = bench.bench_track("Austin"), bench.scenarios_of("Austin"), bench.planned_track("Austin", families.plan_on(x, "v12_a4_b4"))
                strip = lambda c: {**c, "reference": {k: v for k, v in c["reference"].items() if k != "line_file"}}  # noqa: E731
                self.assertEqual(strip(new.cfg), strip(old.cfg))
                self.assertEqual({k: plan.cfg["speed_plan"][k] for k in ("v_cap", "a_acc", "a_dec", "a_lat_cap", "friction_ellipse")}, dict(v_cap=12.0, a_acc=4.0, a_dec=4.0, a_lat_cap=4.93906, friction_ellipse=True))
                for k in ("starts", "gates", "p2_draws"):
                    pd.testing.assert_frame_equal(before[k].drop(columns="s"), after[k].drop(columns="s"))
                    xy = np.array([new.ref.pose_at(s)[:2] for s in after[k].s])
                    self.assertLess(np.hypot(*(xy - before[k][["x", "y"]].to_numpy()).T).max(), 0.45)
                self.assertEqual(len(new.geo.wall_boxes), len(old.geo.wall_boxes))
            self.assertIs(bench.bench_track("Austin", line_file=""), old)

    def test_the_phase1_line_as_a_family_is_the_benchmark(self):
        jobs = [dict(kind=k, controller="slip-mpc", track="Austin", direction="forward", mu_scale=0.8, scenario=n) for k, n in (("laps", 1), ("p2", 2), ("p2", 6))]
        want = [bench.simulate({**j, "plan": "v12_a4_b4"})[0] for j in jobs]
        with mock.patch.dict(bench._C), mock.patch.object(mpc, "SlipMPC", mpc.SlipMPC):
            families.register("L0", ["Austin"])
            got = [bench.simulate({**j, "plan": "v12_a4_b4"})[0] for j in jobs]
        skip = ("solve_ms_median", "solve_ms_p99", "step_ms_median", "step_ms_p99", "step_ms_max")
        for a, b in zip(want, got):
            self.assertEqual({k: v for k, v in a.items() if k not in skip and v == v}, {k: v for k, v in b.items() if k not in skip and v == v})

    def test_pushes_happen_at_the_same_places_on_the_map(self):
        at = {}
        for x in families.LINES:
            cases, tk = families.push_cases(x, ["Austin"], ["v10_a4_b4"], ["straight", "approach"], controllers=["slip-mpc"]), families.track_on(x, "Austin")
            at[x] = (np.array([tk.ref.pose_at(c["s"])[:2] for c in cases]), [(c["corner"], c["place"], c["mu_scale"], c["events"]) for c in cases], {c["plan"] for c in cases})
        self.assertEqual([at[x][2] for x in families.LINES], [{"v10_a4_b4"}, {"v10_a4_b4_r35"}, {"v10_a4_b4_g35"}])
        for x in ("L1", "L2"):
            self.assertEqual(at[x][1], at["L0"][1])
            self.assertLess(np.hypot(*(at[x][0] - at["L0"][0]).T).max(), 0.45)
        self.assertEqual({e["level"] for c in at["L2"][1] for e in c[3]}, {"moderate", "strong"})


class Step2b1Rules(unittest.TestCase):
    """The rules of the protocol on made-up numbers: just met, just missed."""

    @classmethod
    def setUpClass(cls):
        with mock.patch.object(sys, "path", [str(bench.ROOT / "results/phase2"), *sys.path]):
            import step2b1_analysis
        cls.a = step2b1_analysis

    def each(self, where="dev", line="L2", speed=12.0, who="slip-rl:1", **change):
        """``against_today`` for one configuration: every controller fine, except for ``change`` in one of them."""
        rows = []
        for c in self.a.CTL:
            d = dict(gain=9.0, more_unsafe=0, more_screened=0, more_raw=0, more_stints=0, more_yaw=0.0, more_side=0.0, screened=5, raw=9, unsafe=0, failed_stints=0, common=True)
            d.update(change if c == who else {})
            lim = self.a.LIMITS[where]
            rows.append(dict(set=where, line=line, speed=speed, family=self.a.family(c), controller=c, laps_ok=d["more_unsafe"] <= 0, screened_ok=d["more_screened"] <= lim, raw_ok=d["more_raw"] <= lim, stints_ok=d["more_stints"] <= 0, **d))
        return pd.DataFrame(rows)

    def fails(self, **kw):
        v = self.a.verdict(self.each(**kw))
        return dict(zip(v.family, v.fails))

    def test_every_rule_and_one_bad_seed_is_enough(self):
        self.assertEqual(self.fails(), dict(SlipMPC="", residual=""))
        self.assertEqual(self.fails(more_raw=4, more_screened=4, gain=3.0, more_yaw=30.0), dict(SlipMPC="", residual=""))  # yaw is a separate dimension
        for change, name in ((dict(more_raw=5), "P2-raw"), (dict(more_screened=5), "P2-screened"), (dict(more_unsafe=1), "unsafe laps"), (dict(more_stints=1), "flying-lap runs"), (dict(gain=2.9), "gain")):
            self.assertEqual(self.fails(**change), dict(SlipMPC="", residual=name))
            self.assertEqual(self.fails(who="slip-mpc", **change), dict(SlipMPC=name, residual=""))
        self.assertEqual([self.fails(where="val", more_raw=n)["residual"] for n in (6, 7)], ["", "P2-raw"])
        self.assertEqual([self.fails(where="val", gain=g)["residual"] for g in (5.0, 4.9)], ["", "gain"])
        self.assertEqual(self.fails(speed=8.4, gain=-0.3), dict(SlipMPC="", residual=""))  # 8.4 m/s is not asked for a gain

    def table(self, *cells):
        """``verdict`` for the residual: (set, line, speed, meets, worst gain, screened, raw, keeps yaw)."""
        return pd.DataFrame([dict(set=w, line=x, speed=v, family="residual", meets=m, worst_gain=g, screened=s, raw=r, keeps_yaw=y) for w, x, v, m, g, s, r, y in cells])

    def test_the_fastest_eligible_configuration(self):
        dev = [("dev", "L1", 10.0, True, 6.0, 5, 5, False), ("dev", "L2", 12.0, True, 9.0, 5, 5, False), ("dev", "L2", 14.0, False, 11.0, 5, 5, False), ("dev", "L2", 8.4, True, -0.4, 0, 0, True)]
        val = lambda g12=9.0, meets=True, s10=5: [("val", "L1", 10.0, True, 6.0, s10, 5, False), ("val", "L2", 12.0, meets, g12, 8, 5, False), ("val", "L2", 14.0, True, 12.0, 0, 0, False)]  # noqa: E731
        pick = lambda *k, **kw: self.a.eligible(t := self.table(*dev, *val(*k, **kw)), self.a.candidates(t), "residual")  # noqa: E731
        self.assertEqual(len(self.a.candidates(self.table(*dev))), 2)  # neither 14 m/s, which fails on the development tracks, nor 8.4 m/s
        self.assertEqual(pick(), ("L2", 12.0))
        self.assertEqual(pick(meets=False), ("L1", 10.0))
        self.assertEqual(pick(g12=6.9), ("L1", 10.0))  # less than a point apart: fewer failures decide
        self.assertEqual(pick(g12=6.9, s10=9), ("L2", 12.0))
        self.assertIsNone(self.a.eligible(t := self.table(*dev), self.a.candidates(t), "residual"))

    def test_changes_are_counted_start_by_start(self):
        k = pd.DataFrame([dict(track=t, mu_scale=m, scenario=n) for t in "AB" for m in (0.6, 1.0) for n in range(50)])
        p2 = pd.concat([k.assign(plan=p, controller="slip-rl:0", family="residual", direction="forward", raw=True, screened=k.scenario < 40, safe=~k.scenario.isin(bad)) for p, bad in (("a", [0, 1, 2]), ("b", [2, 3]))])
        x = self.a.start_changes(p2, [("a", "b")], ["slip-rl:0"], "raw").iloc[0]
        self.assertEqual((x.runs, x.failed_a, x.failed_b, x.new, x.saved, x.points), (200, 12, 8, 4, 8, -2.0))
        self.assertTrue(x.lo < -2.0 < x.hi)

    def test_avoided_wall_hits(self):
        t = pd.DataFrame([dict(kind="k", family="residual", a="a", b="b", how_a=x, how_b=y, runs=n) for x, y, n in (("wall", "safe", 6), ("wall", "spin", 2), ("wall", "off track", 1), ("wall", "wall", 50), ("safe", "spin", 9))])
        r = self.a.avoided(t).iloc[0]
        self.assertEqual((r.avoided, r.safe, r.spin), (9, 6, 2))

    def test_the_grid_is_complete(self):
        """Saved runs and the runs of this step together: every line, speed and controller once, and what was driven twice agrees."""
        if not (self.a.NEW / "val_L2/run.json").exists():
            self.skipTest("not driven yet")
        for where, (laps, p2, stints, more, pushes) in dict(dev=(60, 433, 16, 64, 3200), val=(90, None, 24, 96, 1728)).items():
            runs, n = self.a.load(where), len(self.a.ORDER) * len(self.a.CTL)
            self.assertEqual([len(runs[k]) for k in ("laps", "stints", "more", "pushes")], [n * x for x in (laps, stints, more, pushes)])
            d = runs["p2"].groupby(["plan", "controller"])[["raw", "screened"]].sum()
            self.assertEqual((len(d), set(d.to_numpy().ravel())), (n, {400 if where == "dev" else 600}))


if __name__ == "__main__":
    unittest.main()
