"""Verify that the product dashboard compares the same policies each week."""

import json
import unittest
from copy import deepcopy
from datetime import date
from unittest.mock import patch

from src import day19, day24


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validation = json.loads((day19.REPORT / "coverage.json").read_bytes())
        cls.test_week = json.loads((day19.REPORT / "metrics.json").read_bytes())
        cls.data = day24.load()

    def test_distinguish_eligible_customers_and_scored_buyers(self):
        self.assertEqual(self.data.eligible, 534_006)
        self.assertEqual(self.data.test, day24.Comparison(50_517, 3_328, 6_886))
        self.assertEqual(self.data.test.net, 3558)
        self.assertAlmostEqual(self.data.test.per_thousand, 70.43173585)

    def test_validation_uses_r2_and_holdout_uses_amended_h(self):
        self.assertEqual(list(self.data.weeks), [date(2020, 8, 26), date(2020, 9, 2),
                                                 date(2020, 9, 9), date(2020, 9, 16)])
        self.assertEqual([round(row.per_thousand, 1) for row in self.data.weeks.values()],
                         [53.4, 56.7, 73.1, 70.4])
        for week in self.validation["weeks"]:
            row = self.data.weeks[date.fromisoformat(week["week_start"])]
            r2 = week["overall"]["R2"]
            self.assertEqual(row.buyers, r2["buyers"])
            self.assertAlmostEqual(row.r2_hits / row.buyers, r2["HitRate@12"])
            self.assertNotAlmostEqual(row.r2_hits / row.buyers, week["overall"]["H"]["HitRate@12"])
        self.assertEqual(self.test_week["policy"], "R2")
        self.assertAlmostEqual(self.data.r2_map, self.test_week["overall"]["H"]["MAP@12"])

    def test_recency_groups_reconcile_to_the_net_gain(self):
        rows = self.data.groups
        self.assertEqual(list(rows), ["1-7", "8-30", "31-90"])
        self.assertEqual([r.buyers for r in rows.values()], [12_670, 19_416, 18_431])
        self.assertEqual([r.net for r in rows.values()], [2614, 933, 11])
        self.assertEqual(sum(r.net for r in rows.values()), self.data.test.net)
        self.assertEqual(self.data.recent_net, 3547)
        self.assertEqual(f"{self.data.recent_net / self.data.test.net:.1%}", "99.7%")

    def test_test_intervals_keep_their_units(self):
        self.assertEqual(self.data.resamples, 2000)
        self.assertEqual([round(x, 1) for x in self.data.hit_interval], [67.0, 73.5])
        self.assertEqual([round(x, 5) for x in self.data.map_interval], [.02551, .02816])
        self.assertAlmostEqual(self.data.r2_map - self.data.b0_map, .0268768334)

    def test_invalid_counts_cannot_be_rounded_into_buyers(self):
        methods = {"B0": {"HitRate@12": .3}, "R2": {"HitRate@12": .35}}
        for n in (0, -1, 10):
            with self.subTest(n=n), self.assertRaises(ValueError):
                day24.comparison(methods, n, "R2")

    def test_reject_wrong_policy_or_unordered_interval(self):
        for bad in ({"policy": "L3"}, {"evaluations": 2}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                day24.build(self.validation, {**self.test_week, **bad})
        test = deepcopy(self.test_week)
        test["H_minus_B0"]["hit_delta_ci"].reverse()
        with self.assertRaises(ValueError):
            day24.build(self.validation, test)

    def test_dashboard_has_no_scoring_dependency(self):
        with patch.object(day19, "prepare", side_effect=AssertionError("Do not reopen Test")):
            self.assertEqual(day24.load(), self.data)
