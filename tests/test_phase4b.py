"""Tests of Phase IV-B (results/phase4b/). About a minute and a half:

    uv run python tests/run.py -k phase4b

Those that drive a car need the policy files and are skipped without them, as in tests/test_phase4a.py.
"""

import importlib.util
import json
import unittest

import numpy as np
import pandas as pd

from pilot import checkpoints
from pilot import counterfactual as cf
from pilot.checkpoints import CheckpointError, sha256
from pilot.closedloop import ROOT
from pilot.session import experiment

RESULTS = ROOT / "results/phase4b"
_s = importlib.util.spec_from_file_location("phase4b_analysis", RESULTS / "analysis.py")  # by its path: Phase IV-A has an analysis.py too
an = importlib.util.module_from_spec(_s)
_s.loader.exec_module(an)
study = an.study


def missing() -> bool:
    try:
        for s in cf.spec()["seeds"]:
            checkpoints.find(s)
    except CheckpointError:
        return True
    return False


def read(name):
    return pd.read_csv(RESULTS / name, keep_default_na=False, na_values=[""], low_memory=False)


class Phase4bSample(unittest.TestCase):
    def test_the_freeze_holds(self):
        """Settings, cases, protocol, programs of this study and saved runs are those from before anything was driven."""
        self.assertEqual([f for f in study.changed() if f == "the protocol" or f.startswith(("configs/", "benchmarks/", "results/"))], [])
        for p in ("dev", "val", "final"):
            r = json.loads((RESULTS / f"{p}_run.json").read_text())
            self.assertEqual((r["protocol"], r["not_same_before_the_branch"], r["not_as_undisturbed_at_the_onset"]), (sha256(study.DIR / "protocol.json"), 0, 0))
            self.assertLess(r["largest_difference_to_saved_row"], 1e-7)

    def test_the_cases_are_drawn_again(self):
        pd.testing.assert_frame_equal(study.draw(), study.cases_table(), check_dtype=False)

    def test_cases_and_weights(self):
        """The pushes of Phase IV-A with their weights; the additional ones count only among the strong yaw pushes, and these weights add up to all of them."""
        d, a = study.cases_table(), cf.cases_table()
        a = a[(a.kind == "pushes") & (a.seed == study.BASE) & (a.weight > 0)].set_index("case")
        for where in ("dev", "val"):
            r = d[(d.set == where) & (d.part == "reused")].set_index("case")
            self.assertEqual(set(r.index), set(a.index[a.set == where]))
            np.testing.assert_allclose(r.weight, a.weight[r.index])
            p = cf.pairs(cf.saved(where))
            p = p[(p.kind == "pushes") & p.usable & (p.seed == study.BASE)]
            self.assertAlmostEqual(d[d.set == where].weight.sum(), len(p), places=6)
            self.assertAlmostEqual(d[d.set == where].weight_strong.sum(), ((p.push == "yaw") & (p.level == "strong")).sum(), places=6)
        self.assertTrue((d[d.part == "strong yaw"].weight == 0).all())
        self.assertAlmostEqual(d[d.set == "final"].weight.sum(), 3840, places=6)


class Phase4bAnalysis(unittest.TestCase):
    def test_shares(self):
        """The same as counted by hand, and the interval of Phase IV-A for the same resamples."""
        rng = np.random.default_rng(3)
        g, w, bad, x = rng.integers(0, 9, 80).astype(str), rng.integers(1, 5, 80), rng.random(80) < 0.5, rng.random(80) < 0.3
        v = an.Shares(g, w, bad, 3000)(bad & x)
        self.assertAlmostEqual(v[0], 100 * w[bad & x].sum() / w[bad].sum())
        np.testing.assert_allclose(v, an.old.ratio(w * (bad & x), w * bad, g, 3000))
        self.assertTrue(np.isnan(an.Shares(g, w, np.zeros(80), 100)(x)[0]))

    def test_median(self):
        self.assertEqual(an.median([3.0, 1.0, np.nan], [1, 1, 1]), 3.0)
        self.assertEqual(an.median([1.0, np.nan], [1, 3]), np.inf)

    def test_a_missing_run_is_an_error(self):
        d, r = study.cases_table(), read("val_runs.csv.gz")
        with self.assertRaises(SystemExit):
            an.grid(d[d.set == "val"].reset_index(drop=True), r.drop(r.index[(r.delay_ms == 50)][0]))

    def test_failed_before_the_change_is_not_saved(self):
        """A push that breaks a rule before the change could begin is there at every delay, and never saved."""
        for where in ("dev", "val", "final"):
            r = read(f"{where}_runs.csv.gz")
            t = r[r.delay_ms >= 0]
            self.assertTrue((t.groupby("case").size() == len(study.DELAYS) * len(study.VARIANTS)).all())
            self.assertFalse(t[t.too_late].safe.any())
            self.assertTrue((t[t.too_late].t_violation <= t[t.too_late].delay_ms / 1000 + 1e-9).all())

    def test_the_tables_come_out_of_the_runs_again(self):
        """Counted once more without the analysis code: what the four changes and the four nudges save in hindsight at every delay."""
        w = read("tables/window.csv")
        for where in ("dev", "val", "final"):
            c = study.cases_table()
            c = c[(c.set == where) & (c.weight > 0)].set_index("case").weight
            r = read(f"{where}_runs.csv.gz")
            r = r[r.case.isin(c.index)]
            was = r[r.delay_ms < 0].set_index("case").safe
            failed = [i for i in c.index if not was[i]]
            for name, vs in (("four changes", study.C["changes"]), ("four nudges", study.C["controls"])):
                for ms in study.DELAYS:
                    good = set(r[(r.delay_ms == ms) & r.variant.isin(list(vs)) & r.safe].case)
                    q = w[(w.set == where) & (w.pushes == "all pushes") & (w.option == f"hindsight: {name}") & (w.delay_ms == ms)].iloc[0]
                    self.assertEqual((q.failed, q.saved, q.lost), (len(failed), sum(i in good for i in failed), 0))
                    self.assertAlmostEqual(q.saved_share, 100 * sum(c[i] for i in failed if i in good) / sum(c[i] for i in failed), places=3)

    def test_phase_4a_comes_out_again(self):
        """The branches at 0 and 100 ms that Phase IV-A had driven end as they did there. The frozen table flags a few runs "as they were", for one reason:
        Phase IV-A noted the largest deviation of the whole run, this study that from the push on. Nothing else differs, and nothing in any branch."""
        t, u = read("tables/against_phase4a.csv").set_index("set"), read("tables/after_against_phase4a.csv").set_index("set")
        self.assertEqual(t.compared.to_dict(), dict(dev=395 * 11, val=351 * 11))
        self.assertEqual(t.different.to_dict(), u.different_largest_deviation_as_it_was.to_dict())
        self.assertEqual(int(u.drop(columns=["compared", "different_largest_deviation_as_it_was"]).to_numpy().sum()), 0)

    def test_the_rules_give_the_saved_verdict(self):
        """Every decision is the same, and every number but for the rounding of the tables (6 digits)."""
        t = {n: read(f"tables/{n}.csv") for n in ("window", "differences", "selector", "chains", "limits", "noticed", "signals")}
        a, b = {**an.verdict(t), "expected": an.expected(t)}, json.loads((RESULTS / "tables/verdict.json").read_text())

        def same(x, y, where):
            self.assertIs(type(x), type(y), where)
            if isinstance(x, dict):
                self.assertEqual(x.keys(), y.keys(), where)
                for k in x:
                    same(x[k], y[k], f"{where}, {k}")
            elif isinstance(x, list):
                self.assertEqual(len(x), len(y), where)
                for i, (p, q) in enumerate(zip(x, y)):
                    same(p, q, f"{where}, {i}")
            elif isinstance(x, float):
                np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-4, err_msg=where)
            else:
                self.assertEqual(x, y, where)

        same(a, json.loads(json.dumps(b)), "verdict")


@unittest.skipIf(missing(), "the policy files are not on this computer (docs/reproducing.md, 'Get the policy')")
class Phase4bDriven(unittest.TestCase):
    def test_one_push_of_each_set(self):
        """Driven again, a push ends as it was saved, its branches as this study recorded them, and before the change they are the same run."""
        d = study.cases_table()
        for where in ("dev", "val", "final"):
            with self.subTest(where):
                c = d[(d.set == where) & (d.failure != "") & (d.push == "yaw")].iloc[1].to_dict()
                rows, log, _, _ = study.drive(c)
                r = read(f"{where}_runs.csv.gz")
                r = r[r.case == c["case"]].reset_index(drop=True)
                self.assertTrue(all(x["same_before"] for x in rows) and rows[0]["same_at_onset"])
                self.assertEqual([(x["variant"], x["delay_ms"], bool(x["safe"]), x["steps"]) for x in rows], [(x.variant, x.delay_ms, bool(x.safe), x.steps) for x in r.itertuples()])
                a, b = (log[(log.run == n) & (log.after == 0)].iloc[0] for n in ("original", "undisturbed"))
                self.assertEqual([a[n] for n in (*an.FELT, "delta_cmd")], [b[n] for n in (*an.FELT, "delta_cmd")])  # nothing to notice when it begins
                first = min(x["wheels_ms"] for x in rows[1:] if x["wheels_ms"] == x["wheels_ms"])
                self.assertEqual(first, 30.0)  # 20 ms on their way, and one physics step until the wheels have turned

    def test_a_limit_lifted_later(self):
        """Lifted with the push, it is the tool of step 2C-0. Lifted after the end, it changes nothing."""
        from pilot import recover

        code = study.limit_tasks(study.cases_table().query("set == 'dev' and track == 'Austin'"))[0]
        saved = {k: v for k, v in study.families.bench._C.items()}
        try:
            study._lift(["Austin"])
            r = recover.prepare({**code["case"], "events": [{k: x[k] for k in ("kind", "level", "value", "side")} for x in code["rows"]]}, code["rows"])[0]
            for what in study.C["limits"]:
                self.assertEqual(repr(study.relaxed(r, what, 0).row), repr(recover.go(r, relax=what).row), what)
            self.assertEqual(repr(study.relaxed(r, "delay", 200).row), repr(r.first.row))
        finally:  # the line of this process as before
            study.families.bench._C.clear()
            study.families.bench._C.update(saved)

    def test_the_saved_experiments_open(self):
        files = sorted((RESULTS / "console").glob(f"*{experiment.SUFFIX}"))
        self.assertEqual({f.name for f in files}, set(read("console/index.csv").file))
        for f in files:
            for r in experiment.load(f).drive():
                self.assertNotEqual(r["level"], "failed", f"{f.name}: {r['label']}: {r['text']}")


if __name__ == "__main__":
    unittest.main()
