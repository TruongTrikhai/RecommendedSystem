"""Check the evidence behind the README without reading transactions or model files."""

import json
import re
import unittest

from src import day22, day24


class ReadmeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readme = (day24.ROOT / "README.md").read_text(encoding="utf-8")
        cls.summary = cls.readme.split("![", 1)[0]
        cls.data = day24.load()

    def test_summary_links_to_decision_sql_model_experiment_and_demo(self):
        targets = set(re.findall(r"\]\(([^)]+)\)", self.summary))
        expected = {
            "reports/decision_memo.md", "sql/01_customer_week.sql", "reports/offline.md",
            "reports/experiment_design.md", "#run-the-synthetic-demo",
        }
        self.assertLessEqual(expected, targets)

    def test_held_out_table_uses_buyer_denominator_and_paired_intervals(self):
        data, week = self.data, self.data.test
        self.assertIn(f"{data.eligible:,} eligible customers", self.summary)
        self.assertIn(f"{week.buyers:,} bought again", self.summary)

        def metric_row(metric):
            line, = [s for s in self.summary.splitlines() if s.startswith("|") and metric in s]
            return [v.strip() for v in line.split("|")[2:-1]]

        low, high = data.hit_interval  # Per 1,000 buyers on the dashboard.
        self.assertEqual(metric_row("HitRate@12"), [
            f"{week.b0_hits:,} ({week.b0_hits / week.buyers:.2%})",
            f"{week.r2_hits:,} ({week.r2_hits / week.buyers:.2%})",
            f"{week.per_thousand / 10:+.2f} pp ({low / 10:+.2f} to {high / 10:+.2f})",
        ])
        low, high = data.map_interval
        self.assertEqual(metric_row("MAP@12"), [
            f"{data.b0_map:.5f}", f"{data.r2_map:.5f}",
            f"{data.r2_map - data.b0_map:+.5f} ({low:+.5f} to {high:+.5f})",
        ])

    def test_recency_and_retrieval_limits_match_the_saved_breakdowns(self):
        data = self.data
        self.assertIn(f"{data.test.per_thousand:.1f} more buyers per 1,000", self.summary)
        self.assertIn(f"{data.recent_net:,} of {data.test.net:,}", self.summary)
        older = data.groups["31-90"]
        self.assertIn(f"{older.net:,} net matches among {older.buyers:,} buyers", self.readme)
        methods = json.loads((day24.ROOT / "reports/day-19/metrics.json").read_bytes())["overall"]
        gain = 1000 * (methods["H"]["HitRate@12"] - methods["B2"]["HitRate@12"])
        self.assertIn(f"{gain:.1f} more buyers per 1,000", self.readme)
        errors = json.loads((day24.ROOT / "reports/day-20/errors.json").read_bytes())
        outside = errors["overall"]["misses"]["outside_pool"]["buyers"]
        self.assertIn(f"{outside:,} of {data.test.buyers - data.test.r2_hits:,} misses", self.readme)

    def test_experiment_numbers_follow_the_proposed_design(self):
        proposed, = [s for s in day22.plan() if s.mde == day22.PROPOSED_MDE]
        for value in (
            f"{proposed.mde * 1000:.0f} additional buyers per 1,000 assigned customers",
            f"{day22.BASELINE:.0%} baseline", f"{day22.DAILY_ASSIGNMENTS:,} new assignments",
            f"{proposed.mde * 100:.2f} percentage point", f"{day22.TARGET_POWER:.0%} power",
            f"{proposed.per_arm:,} customers per arm", f"about {proposed.total_days} days",
        ):
            self.assertIn(value, self.readme)
