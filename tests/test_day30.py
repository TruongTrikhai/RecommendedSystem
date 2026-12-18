"""Check the public talk against saved results without scoring the holdout."""

import json
import re
import unittest

from src import day19, day24


class WalkthroughTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = day24.ROOT / "reports/day-30/walkthrough.md"
        cls.talk = path.read_text(encoding="utf-8").split("## Check the numbers")[0]

    def test_timing_covers_three_minutes_without_gaps(self):
        times = re.findall(r"^## (\d\d):([0-5]\d)–(\d\d):([0-5]\d) · ", self.talk, re.M)
        cursor = 0
        for row in times:
            m, s, end_m, end_s = map(int, row)
            self.assertEqual(60 * m + s, cursor)
            self.assertGreater(60 * end_m + end_s, cursor)
            cursor = 60 * end_m + end_s
        self.assertEqual(cursor, 180)

    def test_coverage_uses_validation_ratios_relative_to_b1(self):
        summary = json.loads((day19.REPORT / "coverage.json").read_bytes())["summary"]
        ratios = [summary[policy]["checks"]["coverage_ratio"] for policy in ("H", "R2")]
        self.assertEqual(re.findall(r"\b\d+%(?= as much| of that benchmark)", self.talk),
                         [f"{ratio:.0%}" for ratio in ratios])

    def test_buyer_rates_and_paired_interval_use_same_units_as_saved_results(self):
        data = day24.load()
        row = data.test
        low, high = data.hit_interval
        self.assertEqual(re.findall(r"\d+\.\d+%", self.talk),
                         [f"{hits / row.buyers:.2%}" for hits in (row.b0_hits, row.r2_hits)])
        self.assertIn(f"{row.per_thousand:.0f} more buyers with a match per thousand", self.talk)
        self.assertIn(f"{low:.0f} to {high:.0f} per thousand", self.talk)
