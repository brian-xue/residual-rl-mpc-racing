"""Tests of Phase IV-A (pilot.counterfactual and results/phase4a/). About a minute and a half:

    uv run python tests/run.py -k phase4a

Those that drive a car need the policy files and are skipped without them, as in tests/test_phase3_policies.py.
"""

import dataclasses
import json
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from pilot import checkpoints
from pilot import counterfactual as cf
from pilot.checkpoints import CheckpointError, sha256
from pilot.closedloop import ROOT
from pilot.session import Change, Session, branch, compare, experiment
from pilot.session.cases import CLOSE

with mock.patch.object(sys, "path", [str(ROOT / "results/phase4a"), *sys.path]):
    import analysis as an

RESULTS = ROOT / "results/phase4a"


def missing() -> bool:
    try:
        for s in cf.spec()["seeds"]:
            checkpoints.find(s)
    except CheckpointError:
        return True
    return False


def read(name):
    return pd.read_csv(RESULTS / name, keep_default_na=False, na_values=[""], low_memory=False)


class Phase4aSample(unittest.TestCase):
    def test_the_freeze_holds(self):
        """Settings, cases, protocol and saved runs are those from before the branches were driven."""
        self.assertEqual([f for f in cf.changed() if f == "the protocol" or f.startswith(("configs/", "benchmarks/", "results/"))], [])
        for p in cf.spec()["sets"]:
            r = json.loads((RESULTS / f"{p}_run.json").read_text())
            self.assertEqual((r["protocol"], r["not_same_before_the_branch"]), (sha256(cf.DIR / "protocol.json"), 0))
            self.assertLess(r["largest_difference_to_saved_row"], 1e-7)

    def test_the_cases_are_drawn_again(self):
        pd.testing.assert_frame_equal(cf.draw(), cf.cases_table(), check_dtype=False)

    def test_pairs(self):
        """Every run with a residual has exactly one partner, and the four groups add up to the failures that Phase II counted."""
        for where, runs, failed in (("dev", 400, dict(zip((0, 1, 2), (9, 9, 5)))), ("val", 600, dict(zip((0, 1, 2), (10, 11, 6))))):  # docs/phase2_step2b1.md
            p = cf.pairs(cf.saved(where))
            raw = p[(p.kind == "p2") & p.raw.eq(True)]
            for s, n in failed.items():
                d = raw[raw.seed == s]
                self.assertEqual((len(d), int(d.category.isin(["RL causes failure", "both fail"]).sum())), (runs, n))
            self.assertEqual(set(map(tuple, p[["safe_mpc", "safe", "category"]].drop_duplicates().to_numpy())), {(a, b, c) for (a, b), c in cf.CATEGORIES.items()})
        self.assertTrue(cf.pairs(cf.saved("final")).kind.ne("pushes").all())  # SlipMPC alone was not pushed there

    def test_weights_and_matches(self):
        d = cf.cases_table()
        for where in ("dev", "val"):
            p = cf.pairs(cf.saved(where))
            p = p[(p.kind == "pushes") & p.usable]
            self.assertAlmostEqual(d[(d.set == where) & (d.kind == "pushes")].weight.sum(), len(p), places=6)
        row = d.set_index("case")
        for m in d[(d.match_of != "") & (d.kind == "pushes")].itertuples():
            self.assertIn(m.category, ("both succeed", "RL rescues"))
            for of in m.match_of.split(" "):
                f = row.loc[of]
                self.assertEqual((f.set, f.seed, f.mu_scale, f.push, f.level), (m.set, m.seed, m.mu_scale, m.push, m.level))
                self.assertIn(f.category, ("RL causes failure", "both fail"))


class Phase4aAnalysis(unittest.TestCase):
    def test_auc(self):
        x, one, w = np.array([1.0, 2, 3, 4, np.nan]), np.array([False, False, True, True, True]), np.ones(5)
        self.assertEqual((an.auc(x, one, w), an.auc(-x, one, w), an.auc(np.ones(5), one, w)), (1.0, 0.0, 0.5))
        rng = np.random.default_rng(1)
        x, one, w = rng.integers(0, 6, 60).astype(float), rng.random(60) < 0.4, rng.integers(1, 4, 60)
        a, b = np.repeat(x[one], w[one]), np.repeat(x[~one], w[~one])
        self.assertAlmostEqual(an.auc(x, one, w.astype(float)), np.mean([(i > j) + (i == j) / 2 for i in a for j in b]), places=12)

    def test_ratio(self):
        x = an.ratio([1, 0, 1, 1], [1, 1, 1, 0], ["a", "a", "b", "c"], n=2000)
        self.assertAlmostEqual(x[0], 100.0)
        self.assertLessEqual(x[1], x[0])
        self.assertTrue(np.isnan(an.ratio([0], [0], ["a"])[0]))

    def test_logistic(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(4000, 2))
        y = (rng.random(4000) < 1 / (1 + np.exp(-(1.5 * X[:, 0] - 0.5)))).astype(float)
        b = an.logistic(X, y, np.ones(4000), 1.0)
        np.testing.assert_allclose(b, [1.5, 0.0, -0.5], atol=0.15)

    def test_the_tables_come_out_of_the_runs_again(self):
        """Counted once more without the analysis code: what off and half save and lose 0.1 s after the push, for every set and seed."""
        c, t = cf.cases_table().set_index("id"), read("tables/branches.csv")
        for where in ("dev", "val"):
            r = read(f"{where}_runs.csv.gz")
            was = r[r.variant == "original"].set_index("id").safe
            for seed in cf.spec()["seeds"]:
                for name, option in (("off", "residual off"), ("half", "residual halved")):
                    n = dict(failed=0, saved=0, safe=0, lost=0)
                    for i, ok in r[(r.variant == name) & (r.instant == "after")][["id", "safe"]].itertuples(index=False):
                        if c.seed[i] == seed and c.weight[i] > 0 and c.kind[i] == "pushes":
                            n["safe" if was[i] else "failed"] += 1
                            n["lost" if was[i] else "saved"] += bool(was[i]) != bool(ok)
                    q = t[(t.set == where) & (t.what == "all pushes") & (t.who == f"seed {seed}") & (t.instant == "after") & (t.option == option)].iloc[0]
                    self.assertEqual({k: int(q[k]) for k in n}, n)

    def test_the_rules_give_the_saved_verdict(self):
        """Every decision is the same, and every number but for the rounding of the tables (6 digits)."""
        a, b = an.verdict(read("tables/branches.csv"), read("tables/selector.csv")), json.loads((RESULTS / "tables/verdict.json").read_text())
        self.assertEqual((a.keys(), a["phase_4b_justified"]), (b.keys(), b["phase_4b_justified"]))
        for rule in ("room", "signal", "harm"):
            self.assertEqual((a[rule].keys(), a[rule]["met"]), (b[rule].keys(), b[rule]["met"]))
            for k in a[rule]:
                np.testing.assert_allclose(a[rule][k], b[rule][k], rtol=1e-5, err_msg=f"{rule}, {k}")


@unittest.skipIf(missing(), "the policy files are not on this computer (docs/reproducing.md, 'Get the policy')")
class Phase4aDriven(unittest.TestCase):
    def test_one_case_of_each_kind(self):
        """Driven again, a case ends as Phase II saved it, its branches as this study recorded them, and before the change they are the same run."""
        d = cf.cases_table()
        for where, kind in (("dev", "pushes"), ("val", "p2"), ("final", "p2")):
            with self.subTest(where, kind=kind):
                c = d[(d.set == where) & (d.kind == kind) & (d.category == "RL causes failure")].iloc[0].to_dict()
                rows, log, runs = cf.drive(c)
                was = read(f"{where}_runs.csv.gz")
                was = was[was.id == c["id"]].reset_index(drop=True)
                self.assertTrue(all(r["same_before"] for r in rows))
                self.assertLess(rows[0]["off_by"], CLOSE)
                self.assertEqual([(r["variant"], r["instant"], r["at"], bool(r["safe"])) for r in rows], [(r.variant, r.instant if isinstance(r.instant, str) else "", r.at, bool(r.safe)) for r in was.itertuples()])
                own = log[log.variant == "original"]
                np.testing.assert_allclose(own[f"res{c['seed']}"], own.delta_res, atol=1e-6)  # the policy asked again gives the residual that was driven

    def test_a_branch_without_a_change_is_the_same_run(self):
        c = cf.cases_table()
        c = c[(c.set == "val") & (c.kind == "pushes")].iloc[0].to_dict()
        setup, k0 = cf.setup_of(cf.row_of(c["case"]))
        a = Session(dataclasses.replace(setup, until_normal=False))
        a.advance()
        b, before = branch(a, Change(at=k0))
        b.advance()
        self.assertTrue(before["identical"] and compare(a, b)["identical"])
        self.assertAlmostEqual(next(f["t"] for f in a.frames if f["push_force"] or f["push_moment"]), k0 * cf.TS, places=6)

    def test_the_saved_experiments_open(self):
        files = sorted((RESULTS / "console").glob(f"*{experiment.SUFFIX}"))
        self.assertEqual({f.name for f in files}, set(read("console/index.csv").file))
        for f in files:
            if f.name.startswith("push-"):  # the laps take longer: python -m pilot.session --experiment FILE
                for r in experiment.load(f).drive():
                    self.assertNotEqual(r["level"], "failed", f"{f.name}: {r['label']}: {r['text']}")


if __name__ == "__main__":
    unittest.main()
