"""Check the synthetic purchase tests, Monte Carlo errors and published results."""

import json
import unittest
from math import erfc, sqrt

import numpy as np

from src import day22, day23


class PurchaseTest(unittest.TestCase):
    def test_swapping_arms_reverses_difference_and_interval(self):
        forward = day23.compare([100], [150], 1000)
        reverse = day23.compare([150], [100], 1000)
        self.assertTrue(forward.rejected[0] and reverse.rejected[0])
        self.assertAlmostEqual(forward.delta[0], .05)
        self.assertAlmostEqual(forward.lower[0], .02109468)
        self.assertAlmostEqual(forward.upper[0], .07890532)
        np.testing.assert_allclose(forward.lower, -reverse.upper)
        np.testing.assert_allclose(forward.upper, -reverse.lower)
        self.assertTrue(forward.purchase_rule[0])
        self.assertFalse(reverse.purchase_rule[0])

    def test_equal_and_degenerate_counts(self):
        with np.errstate(all="raise"):
            runs = day23.compare([0, 10, 20], [0, 10, 20], 20)
        self.assertFalse(runs.rejected.any())
        self.assertFalse(runs.purchase_rule.any())
        np.testing.assert_array_equal(runs.delta, [0, 0, 0])

    def test_pooled_test_and_unpooled_interval_are_separate(self):
        # A deliberately small arithmetic example where the two criteria disagree.
        trial = day23.compare([0], [3], 10)
        self.assertGreater(trial.lower[0], 0)
        self.assertFalse(trial.rejected[0])
        self.assertFalse(trial.purchase_rule[0])

    def test_no_rounding_before_applying_business_threshold(self):
        # 0.005 * 31,234 = 156.17. A gain of 156 buyers falls just short.
        trials = day23.compare([1500, 1500], [1656, 1657])
        self.assertTrue(trials.rejected.all())
        np.testing.assert_array_equal(trials.purchase_rule, [False, True])
        self.assertTrue(day23.compare([2000], [2200], 40000).purchase_rule[0])

    def test_invalid_buyer_counts_and_sizes(self):
        for a, b, n in [([], [], 1), ([0], [1, 2], 3), ([1.5], [2], 3), ([0], [0], 0),
                        ([-1], [0], 2), ([1], [3], 2), ([[0]], [[0]], 2), ([0], [0], True)]:
            with self.subTest(a=a, b=b, n=n), self.assertRaises(ValueError):
                day23.compare(a, b, n)


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = day23.simulate()
        cls.report = day23.summarize(cls.trials)

    def test_matches_planned_design(self):
        self.assertEqual(day23.PER_ARM, 31234)
        self.assertEqual(day23.PER_ARM, day22.plan()[1].per_arm)
        self.assertEqual(day23.SCENARIOS, {"A/A": (0., .05), "A/B": (.005, .80)})
        self.assertEqual(day23.REPETITIONS, 2000)
        self.assertEqual(day23.SEED, 42)

    def test_scalar_p_values_reproduce_all_4000_decisions(self):
        n = 31234
        for key, name, rate_b in [(0, "A/A", .05), (1, "A/B", .055)]:
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(42, spawn_key=(key,))))
            a = rng.binomial(n, .05, 2000).tolist()
            b = rng.binomial(n, rate_b, 2000).tolist()
            expected = []
            for x, y in zip(a, b, strict=True):
                # Equivalent chi-square statistic for a 2 by 2 table with equal arm sizes.
                chi2 = 2 * n * (x - y) ** 2 / ((x + y) * (2 * n - x - y))
                expected.append(erfc(sqrt(chi2 / 2)) < .05)
            np.testing.assert_array_equal(self.trials[name].rejected, expected)
            np.testing.assert_allclose(self.trials[name].delta, (np.array(b) - a) / n)

    def test_simulation_error_is_based_on_experiments(self):
        for name, count in (("A/A", 98), ("A/B", 1602)):
            row = self.report["scenarios"][name]
            stat = row["rejection"]
            self.assertEqual(row["significant_increase"] + row["significant_decrease"], count)
            self.assertEqual(stat["count"], count)
            self.assertEqual(stat["rate"], count / 2000)
            self.assertAlmostEqual(stat["mcse"], sqrt(count * (2000 - count) / 2000 ** 3))
            low, high = stat["wilson_95"]
            self.assertLess(low, stat["rate"])
            self.assertLess(stat["rate"], high)
        self.assertEqual(self.report["scenarios"]["A/B"]["purchase_rule"]["count"], 979)

    def test_wilson_limits_at_boundaries(self):
        self.assertEqual(day23.frequency(0, 2000)["wilson_95"], [0., .001917047])
        self.assertEqual(day23.frequency(2000, 2000)["wilson_95"], [.998082953, 1.])
        for k, total in [(-1, 5), (6, 5), (0, 0)]:
            with self.assertRaises(ValueError):
                day23.frequency(k, total)

    def test_seed_reproduces_summary_and_design_table(self):
        self.assertEqual(self.report, day23.summarize(day23.simulate()))
        self.assertEqual(self.report, json.loads(day23.REPORT.read_bytes()))
        design = day23.REPORT.parents[1] / "experiment_design.md"
        self.assertIn(day23.table(self.report), design.read_text(encoding="utf-8"))
