"""Check analytical planning assumptions without sampling any customer outcomes."""

import unittest
from math import inf, nan
from pathlib import Path

from src import day22


class SampleSizeTests(unittest.TestCase):
    def test_three_equal_allocation_designs(self):
        self.assertEqual(day22.BASELINE, .05)
        self.assertEqual(day22.ALPHA, .05)
        self.assertEqual(day22.TARGET_POWER, .80)
        self.assertEqual(day22.DAILY_ASSIGNMENTS, 2_000)
        self.assertEqual(day22.FOLLOWUP_DAYS, 7)
        rows = day22.plan()
        expected = [(.0025, .0525, 122_124, 123, 130),
                    (.0050, .0550, 31_234, 32, 39),
                    (.0100, .0600, 8_158, 9, 16)]
        for row, (lift, rate_b, n, days, total) in zip(rows, expected, strict=True):
            with self.subTest(lift=lift):
                self.assertEqual(row.mde, lift)
                self.assertAlmostEqual(row.rate_b, rate_b)
                self.assertEqual((row.per_arm, row.enrollment_days, row.total_days), (n, days, total))

    def test_rounded_size_reaches_target_on_each_planned_curve(self):
        for row in day22.plan():
            with self.subTest(mde=row.mde):
                probability = day22.rejection_probability
                self.assertLess(probability(.05, row.mde, row.per_arm - 1), .80)
                self.assertGreaterEqual(probability(.05, row.mde, row.per_arm), .80)

    def test_two_sided_rejection_under_equal_rates(self):
        for n in (8158, 31234, 122124):
            self.assertAlmostEqual(day22.rejection_probability(.05, 0, n), .05)

    def test_same_effect_has_different_power_at_each_size(self):
        for n, expected in ((8_158, .299023), (31_234, .800008), (122_124, .999828)):
            self.assertAlmostEqual(day22.rejection_probability(.05, .005, n), expected, places=6)

    def test_fresh_assignments_across_both_arms_drive_time_only(self):
        for traffic, total_days in ((1000, 70), (4000, 23), (62468, 8), (62467, 9)):
            with self.subTest(traffic=traffic):
                middle = day22.plan(daily_assignments=traffic)[1]
                self.assertEqual(2 * middle.per_arm, 62_468)
                self.assertEqual(middle.total_days, total_days)

    def test_baseline_changes_required_sample(self):
        middle = day22.plan(baseline=.08)[1]
        self.assertAlmostEqual(middle.rate_b, .085)
        self.assertEqual(middle.per_arm, 47_528)
        self.assertEqual(middle.total_days, 55)

    def test_reject_invalid_rates_or_effects(self):
        for a, lift in ((0, .005), (-.1, .01), (.05, 0), (.05, -.01), (.99, .01),
                        (5, .005), (nan, .005), (.05, inf), (.05, nan)):
            with self.subTest(a=a, lift=lift), self.assertRaises(ValueError):
                day22.sample_size(a, lift)

    def test_require_positive_integer_counts(self):
        for invalid in (0, -1, 1.5, True):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    day22.plan(daily_assignments=invalid)
                with self.assertRaises(ValueError):
                    day22.rejection_probability(.05, .005, invalid)

    def test_design_contains_generated_table(self):
        design = Path(__file__).resolve().parents[1] / "reports/experiment_design.md"
        self.assertIn(day22.table(day22.plan()), design.read_text(encoding="utf-8"))
