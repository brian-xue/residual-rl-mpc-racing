"""Tests of the final evaluation, Phase II, step 5 (pilot.final and the rules of its analysis). About a minute; no policy file is needed:

    uv run python -m unittest discover -s tests -k step5
"""

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from changed_since import runtime_sources
from pilot import bench, disturb, families, fastmpc, final, room
from pilot.closedloop import Track
from pilot.control import make_controller
from pilot.runner import load_config, run

with mock.patch.object(sys, "path", [str(bench.ROOT / "results/phase2"), *sys.path]):
    import step5_analysis as an

NOT_COMPARED = ("solve_ms_median", "solve_ms_p99", "step_ms_median", "step_ms_p99", "step_ms_max")


class Step5Settings(unittest.TestCase):
    def test_the_tracks_are_those_of_the_plan_and_none_was_used_before(self):
        s, t = final.spec(), bench.spec()["tracks"]
        self.assertEqual(s["groups"]["new"]["tracks"], t["final_new"])
        self.assertEqual(s["groups"]["reverse"]["tracks"], t["final_reverse"])
        self.assertEqual([g["directions"] for g in s["groups"].values()], [["forward", "reverse"], ["reverse"]])
        used = {*t["dev"], *t["val"], *disturb.spec()["tracks"]["main"], *disturb.spec()["tracks"]["calibration"]}
        self.assertFalse(used & {*t["final_new"], *t["final_reverse"]})
        self.assertLessEqual({x for g in s["rehearsal"].values() for x in g["tracks"]}, used)
        self.assertEqual(set(s["maps"]["sha256"]), {f"{x}.tar.xz" for x in t["final_new"]})

    def test_the_arms_and_the_rules_are_the_selected_ones(self):
        s, b = final.spec(), bench.spec()
        self.assertEqual((s["arms"]["reference"]["line"], s["arms"]["reference"]["plan"]), ("L0", bench.reference_plan()))
        self.assertEqual((an.NAME["candidate"], bench.plans()[s["arms"]["candidate"]["plan"]]), ("v12_a4_b4_g35", dict(v_cap=12.0, a_acc=4.0, a_dec=4.0)))
        self.assertEqual(s["judged"], [c for c in b["controllers"] if c != "slip-mpc"])
        self.assertEqual({k: s["rules"][k] for k in ("max_increase_points", "min_gain_percent", "max_sd_rise_ms", "yaw_points", "bootstrap")},
                         dict(max_increase_points=b["p2"]["max_increase_points"], min_gain_percent=b["selection"]["min_validation_gain_percent"], max_sd_rise_ms=b["selection"]["max_sd_rise_ms"],
                              yaw_points=families.spec()["rules"]["material_points"], bootstrap=families.spec()["rules"]["bootstrap"]))
        self.assertEqual((s["pushes"]["levels"], s["pushes"]["places"]), (families.spec()["pushes"], families.spec()["push_places"]["val"]))

    def test_the_freeze_covers_every_module_that_the_program_loads(self):
        code = "import sys; sys.path.insert(0, 'results/phase2'); import step5_analysis; print(*{m.split('.')[1] for m in sys.modules if m.startswith('pilot.')})"
        out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=bench.ROOT, capture_output=True, text=True, check=True).stdout.split()
        self.assertIn("mpc", out)
        self.assertEqual({f"pilot/{m}.py" for m in out} - set(final.FROZEN) - runtime_sources(), set())

    def test_protocol_settings_and_verdict_are_still_the_frozen_ones(self):
        """The rest of the code may change after Phase II. ``pilot.final`` refuses to drive then, and the saved runs record what they were driven with."""
        if not (final.DIR / "protocol.json").exists():
            self.skipTest("not frozen yet")
        self.assertFalse({"the protocol", "configs/phase2_step5.yaml", "results/phase2/step5_analysis.py"} & set(final.changed()))


class Step5Tracks(unittest.TestCase):
    """Lines, both directions and the tables, on tracks that were used before."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = pathlib.Path(cls.tmp.name)
        # one supplied line in both directions, with four disturbed starts instead of 100
        few = {**bench.spec(), "p2": {**bench.spec()["p2"], "draws_per_track": 4}}
        with mock.patch.dict(bench._C, {"spec": few}):
            lines = final._lines_of((cls.folder, "Spielberg", False))
            res = [final._scenarios_of((cls.folder, "reverse", "Spielberg", d, False)) for d in ("forward", "reverse")]
        for k in ("starts", "gates", "p2_draws", "places"):
            pd.concat([r["tables"][k] for r in res], ignore_index=True).to_csv(cls.folder / f"{k}.csv", index=False, **({} if k == "places" else dict(float_format="%.6f")))
        cls.lines = lines
        m = dict(created="now", cases=[{k: r[k] for k in ("group", "track", "direction", "generated")} for r in res], sha256={f.name: final.sha256(f) for f in cls.folder.glob("*.csv")})
        (cls.folder / "manifest.json").write_text(json.dumps(m))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def registered(self, *a, **kw):
        """``register`` in a copy of the shared tables, so that no other test sees it."""
        for p in (mock.patch.dict(bench._C), mock.patch.object(fastmpc, "FOR_STUDIES", None)):
            p.start()
            self.addCleanup(p.stop)
        final.register(self.folder, *a, **kw)

    def test_the_line_is_the_frozen_one(self):
        np.testing.assert_array_equal(np.loadtxt(self.folder / "Spielberg_L2.csv", delimiter=","), np.loadtxt(families.DIR / "Spielberg.csv", delimiter=","))
        self.assertEqual(self.lines["no_room_at_s"], [])

    def test_forward_scenarios_are_those_of_the_benchmark(self):
        t, old = final.load(self.folder)[1], bench.load_scenarios()
        for k in ("starts", "gates", "p2_draws"):
            new = t[k][t[k].direction == "forward"].drop(columns=["group", "direction"]).reset_index(drop=True)
            want = old[k][old[k].track == "Spielberg"].reset_index(drop=True).fillna({"failed_screen": ""} if k == "p2_draws" else {})
            if k == "p2_draws":
                new, want = new[new.raw], want[want.draw < 4]
            pd.testing.assert_frame_equal(new[list(want)], want, check_exact=True, check_dtype=False)
        p = disturb.places("Spielberg")
        p = p[(p.plan == "") & p.place.isin(["straight", "approach"])].reset_index(drop=True)
        q = t["places"][t["places"].direction == "forward"].reset_index(drop=True)
        pd.testing.assert_frame_equal(q[["corner", "place", "s", "x", "y", "turn"]], p[["corner", "place", "s", "x", "y", "turn"]], check_exact=True)

    def test_reverse_is_the_same_line_the_other_way(self):
        for x in final.LINES:
            a, b = (final.track_on(self.folder, "Spielberg", x, d, False) for d in ("forward", "reverse"))
            i = np.array([a.ref.project(*p)[2] for p in zip(b.ref.x[::50], b.ref.y[::50])])
            self.assertLess(np.hypot(a.ref.x[i] - b.ref.x[::50], a.ref.y[i] - b.ref.y[::50]).max(), 0.06)
            np.testing.assert_allclose(np.abs(np.angle(np.exp(1j * (a.ref.psi[i] - b.ref.psi[::50])))), np.pi, atol=0.05)
            np.testing.assert_allclose(a.ref.kappa[i], -b.ref.kappa[::50], atol=0.03)
            if x == "L0":  # what the benchmark itself does with a reversed track
                np.testing.assert_array_equal(b.ref.x, bench.bench_track("Spielberg", "reverse").ref.x)

    def test_a_map_without_a_line_drives_the_saved_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = pathlib.Path(tmp)
            np.savetxt(f / "Austin_L0.csv", np.loadtxt(families.DIR / "Austin.csv", delimiter=","), delimiter=",", fmt="%.6f")
            tk = final.track_on(f, "Austin", "L0", "reverse", True)
        same = bench.bench_track("Austin", "reverse", str(families.DIR / "Austin.csv"))
        self.assertEqual((tk.cfg["reference"]["source"], tk.cfg["speed_plan"]), ("centerline", same.cfg["speed_plan"]))
        np.testing.assert_array_equal(tk.ref.x, same.ref.x)
        self.assertEqual(len(tk.geo.wall_boxes), len(same.geo.wall_boxes))

    def test_a_saved_lap_comes_out_again(self):
        """12 m/s on L2, driven through this module, against the saved run of step 2B-1. In reverse it is a safe lap of its own."""
        self.registered("L2")
        plan = an.NAME["candidate"]
        saved = pd.read_csv(bench.ROOT / "results/phase2/step2b1/dev_L2/laps.csv.gz")
        want = saved[(saved.plan == plan) & (saved.controller == "slip-mpc") & (saved.track == "Spielberg") & (saved.mu_scale == 0.8) & (saved.scenario == 1)].iloc[0]
        job = dict(kind="laps", plan=plan, controller="slip-mpc", track="Spielberg", direction="forward", mu_scale=0.8, scenario=1)
        got = bench.simulate(job)[0]
        self.assertTrue(got["safe"] and want.safe)
        for k in ("lap_time_exact", "max_ey", "rms_ey", "beta_max", "start_s", "plan_time"):
            self.assertAlmostEqual(got[k] / want[k] if want[k] else got[k] + 1, 1.0, places=8)  # the tables are saved with nine digits
        back = bench.simulate({**job, "direction": "reverse"})[0]
        self.assertTrue(back["safe"])
        self.assertNotEqual(back["lap_time_exact"], got["lap_time_exact"])
        self.assertLess(abs(back["lap_time_exact"] / got["lap_time_exact"] - 1), 0.02)

    def test_the_list_of_runs(self):
        m, n = final.load(self.folder)[0], 4  # disturbed starts per direction, no replacement needed among them
        with mock.patch.dict(bench._C), mock.patch.object(bench, "available", list):
            d = pd.concat([pd.DataFrame(final.jobs(self.folder, x)) for x in final.LINES])
        self.assertEqual(final.load(self.folder)[0], m)
        got = d.assign(arm=d.plan.map(an.ARM)).groupby(["arm", "controller", "kind"]).size()
        for arm, a in final.spec()["arms"].items():
            for c in (*an.RL, "slip-mpc"):
                kinds = [k for k in a.get(c.split(":")[0], []) if k != "pushes"]
                self.assertEqual({k: int(got.get((arm, c, k), 0)) for k in bench.KINDS}, {k: 2 * dict(laps=15, p2=n, recovery=n, stints=4)[k] if k in kinds else 0 for k in bench.KINDS})

    def test_pushes_in_reverse(self):
        """The same places on the map for both lines, in the forward place of the benchmark, where pilot.disturb looks."""
        at = {x: final.push_cases(self.folder, x, "reverse") for x in final.LINES}
        self.assertEqual({(c["plan"], c["controller"]) for c in at["L2"]}, {(an.NAME["candidate"], c) for c in an.RL})
        tk = {x: final.track_on(self.folder, "Spielberg", x, "reverse", False) for x in final.LINES}
        xy = {x: np.array([tk[x].ref.pose_at(c["s"])[:2] for c in at[x]]) for x in at}
        self.assertLess(np.hypot(*(xy["L0"] - xy["L2"]).T).max(), 0.45)
        self.registered("L2", "reverse")
        self.assertEqual(bench.bench_track("Spielberg").cfg["reference"]["direction"], "reverse")
        c = {**at["L2"][0], "controller": "slip-mpc", "mu_scale": 1.0}
        c["events"] = [e for e in c["events"] if e["level"] == "moderate" and e["kind"] == "side"]
        with mock.patch.dict(disturb._C):
            r = pd.DataFrame(disturb.simulate(c))
        self.assertEqual((list(r.twin_failure), len(r), bool((r.place_error.abs() < 0.06).all())), (["", ""], 2, True))

    def test_tables_that_were_changed_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for f in self.folder.iterdir():
                (pathlib.Path(tmp) / f.name).write_bytes(f.read_bytes())
            f = pathlib.Path(tmp) / "starts.csv"
            f.write_text(f.read_text().replace("1", "2", 1))
            with self.assertRaisesRegex(ValueError, "starts.csv"):
                final.load(tmp)


class Step5Selected(unittest.TestCase):
    def test_the_selected_configuration_as_a_file(self):
        """What ``pilot.final config`` writes drives the same car as the evaluation: line, plan and start rule."""
        cfg, base = final.selected("Austin"), load_config(track="Austin")
        self.assertEqual({k: v for k, v in cfg.items() if k not in ("reference", "speed_plan", "start")}, {k: v for k, v in base.items() if k not in ("reference", "speed_plan")})
        self.assertEqual(cfg["speed_plan"], {**base["speed_plan"], "v_cap": 12.0})
        tk = Track(cfg)
        np.testing.assert_array_equal(tk.ref.x, families.track_on("L2", "Austin").ref.x)
        r = run(tk, make_controller("slip-mpc", cfg), 8.0, 0.8, 0.0, duration=6.0)
        self.assertEqual((r.metrics["outcome"], bool(np.minimum(*room.room(tk)).min() >= 0.35 - 1e-9)), (None, True))
        self.assertEqual(final.selected("Monza", "reverse")["reference"]["direction"], "reverse")
        with self.assertRaisesRegex(ValueError, "no saved line for Nowhere"):
            final.selected("Nowhere")


class Step5Rules(unittest.TestCase):
    """The rules on made-up runs: just met, just missed. Group A has 4 track directions, as the new tracks do, and group B has 10."""

    M = dict(groups=dict(A=dict(tracks=["a", "b"], directions=["forward", "reverse"]), B=dict(tracks=list("cdefghijkl"), directions=["reverse"])))
    M["cases"] = [dict(group=g, track=t, direction=d) for g, x in M["groups"].items() for t in x["tracks"] for d in x["directions"]]

    def runs(self, gain=8.0, bad=None):
        """Both arms and all seeds without a failure, except for ``bad``: {kind: number of failures of seed 1 with the candidate in group A}."""
        out, mus = {}, bench.spec()["mu_scale"]["main"]
        for kind, cells in dict(laps=[(m, k) for m in mus for k in range(3)], stints=[(m, 0) for m in mus], p2=[(mus[k % 4], k) for k in range(100)]).items():
            d = pd.DataFrame([dict(kind=kind, arm=a, plan=an.NAME[a], controller=c, group=x["group"], track=x["track"], direction=x["direction"], mu_scale=m, scenario=k, raw=True, screened=True)
                              for a in ("reference", "candidate") for c in an.RL for x in self.M["cases"] for m, k in cells])
            t = np.where(d.arm == "candidate", 50.0 * (1 - gain / 100), 50.0)
            hit = d.index[(d.arm == "candidate") & (d.controller == an.RL[1]) & (d.group == "A")][: (bad or {}).get(kind, 0)]
            d["safe"], d["failure"] = ~d.index.isin(hit), np.where(d.index.isin(hit), "spin", "")
            out[kind] = d.assign(lap_time_exact=t, **{f"lap{i + 1}": t for i in range(5)})
        return out

    def result(self, m=None, **kw):
        return an.verdict(self.runs(**kw), m or self.M)[1:]

    def test_every_rule_and_one_bad_seed_is_enough(self):
        good = dict(A="passed", B="passed")
        self.assertEqual(self.result(), (good, "new default"))
        self.assertEqual(self.result(bad=dict(p2=4)), (good, "new default"))  # 1 point of 400
        for bad in (dict(p2=5), dict(laps=1), dict(stints=1)):
            self.assertEqual(self.result(bad=bad), (dict(A="not passed", B="passed"), "experimental, Phase I stays the default"))
        self.assertEqual(self.result(gain=5.0)[1], "new default")
        self.assertEqual(self.result(gain=4.99), (dict(A="not passed", B="not passed"), "experimental, Phase I stays the default"))

    def test_only_p2_raw(self):
        r = self.runs(bad=dict(p2=5))
        bad = r["p2"][~r["p2"].safe][an.START].apply(tuple, axis=1)
        r["p2"]["screened"] = ~r["p2"][an.START].apply(tuple, axis=1).isin(bad)  # these starts failed the fixed-action screen, for every arm and controller
        self.assertEqual(an.verdict(r, self.M)[1:], (dict(A="only P2-raw missed", B="passed"), "faster option, Phase I stays the default"))

    def test_a_missing_track_cannot_pass(self):
        m = {**self.M, "cases": self.M["cases"][1:]}
        r = {k: d[~((d.track == "a") & (d.direction == "forward"))] for k, d in self.runs().items()}
        self.assertEqual(an.verdict(r, m)[1:], (dict(A="incomplete", B="passed"), "experimental, Phase I stays the default"))

    def test_an_unsafe_lap_at_another_friction_level_does_not_make_up_for_one(self):
        r = self.runs()
        d = r["laps"]
        at = lambda arm, mu: d.index[(d.arm == arm) & (d.controller == an.RL[0]) & (d.group == "B") & (d.mu_scale == mu)][0]  # noqa: E731
        d.loc[at("reference", 0.6), "safe"] = d.loc[at("candidate", 1.0), "safe"] = False
        self.assertEqual(an.verdict(r, self.M)[1], dict(A="passed", B="not passed"))

    def test_pairs_and_intervals(self):
        r = self.runs(bad=dict(p2=40))["p2"]
        a, b = (an.pick(r, x, an.RL, group="A") for x in ("reference", "candidate"))
        x = an.compare(a, b, [*an.START, "controller"], ["scenario"], ["track", "direction", "mu_scale"])
        self.assertEqual((x["runs"], x["failed_a"], x["failed_b"], x["new"], x["saved"]), (1200, 0, 40, 40, 0))
        self.assertAlmostEqual(x["points"], 100 * 40 / 1200)
        self.assertTrue(0 < x["lo"] < x["points"] < x["hi"])
        with self.assertRaisesRegex(ValueError, "differ"):
            an.compare(a, b.iloc[1:], [*an.START, "controller"], ["scenario"], ["track"])


class Step5Results(unittest.TestCase):
    """The saved runs, once there are any."""

    def setUp(self):
        if not (an.RUNS / "cost.csv.gz").exists():
            self.skipTest("not driven yet")

    def test_the_runs_are_complete_and_the_verdict_is_the_saved_one(self):
        runs, m = an.load()
        n = len(m["cases"])
        self.assertEqual(m["not_possible"], [])
        self.assertEqual([len(runs[k]) for k in ("laps", "stints", "recovery")], [14 * n * 15, 14 * n * 4, len(runs["recovery"])])
        p = runs["p2"].groupby(["plan", "controller"])[["raw", "screened"]].sum()
        self.assertEqual((len(p), set(p.to_numpy().ravel())), (14, {100 * n}))
        for k in ("laps", "p2", "stints", "recovery"):
            self.assertFalse(runs[k].duplicated(["plan", "controller", *an.START]).any())
        each, by, say = an.verdict(runs, m)
        saved = pd.read_csv(an.OUT / "verdict.csv")
        self.assertEqual((dict(zip(saved.group, saved.status)), set(saved.recommendation)), (by, {say}))
        self.assertTrue(all(x["changed_since_freeze"] == [] for x in json.loads((an.RUNS / "run.json").read_text())))


if __name__ == "__main__":
    unittest.main()
