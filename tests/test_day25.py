"""Reconcile the product memo with the offline results and the proposed trial."""

import json
import re
import unittest

from src import day22, day23, day24


class DecisionMemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = day24.ROOT / "reports/decision_memo.md"
        cls.memo = cls.path.read_text(encoding="utf-8")
        cls.data = day24.load()

    def test_lead_asks_for_the_experiment(self):
        lead = self.memo.split("\n\n")[1]
        self.assertTrue(lead.startswith("**Run a 50/50 A/B test"))
        for phrase in ("12 personalized picks", "shared bestsellers", "past 90 days"):
            self.assertIn(phrase, lead)

    def test_observed_buyers_and_paired_intervals(self):
        d = self.data
        row = d.test
        self.assertIn(f"{d.eligible:,} eligible", self.memo)
        self.assertIn(f"{row.buyers:,} bought again", self.memo)
        self.assertIn(f"{row.per_thousand:.1f} more buyers per 1,000", self.memo)
        lo, hi = d.hit_interval
        self.assertIn(f"| {row.b0_hits / row.buyers:.2%} | {row.r2_hits / row.buyers:.2%} | "
                      f"{row.per_thousand / 10:+.2f} pp | {lo / 10:+.2f} to {hi / 10:+.2f} pp |",
                      self.memo)
        lo, hi = d.map_interval
        self.assertIn(f"| {d.b0_map:.5f} | {d.r2_map:.5f} | {d.r2_map - d.b0_map:+.5f} | "
                      f"{lo:+.5f} to {hi:+.5f} |", self.memo)

    def test_risk_matches_saved_paired_counts(self):
        errors = json.loads((day24.ROOT / "reports/day-20/errors.json").read_bytes())
        pair = errors["groups"]["31-90"]["vs_B0"]
        self.assertIn(f"{self.data.groups['31-90'].buyers:,} buyers", self.memo)
        self.assertIn(f"gained {pair['gained']:,} matches and lost {pair['lost']:,}", self.memo)
        self.assertIn(f"{pair['gained'] - pair['lost']} of the {self.data.test.net:,}", self.memo)

    def test_experiment_assumptions_and_simulation_stay_distinct(self):
        plan = next(r for r in day22.plan() if r.mde == day22.PROPOSED_MDE)
        self.assertIn(f"{plan.total_days} days** for {plan.per_arm:,} customers per arm", self.memo)
        self.assertIn(f"{day22.BASELINE:.0%} baseline and {day22.DAILY_ASSIGNMENTS:,} new assignments",
                      self.memo)
        simulation = json.loads(day23.REPORT.read_bytes())
        ab = simulation["scenarios"]["A/B"]
        self.assertIn(f"{simulation['repetitions_per_scenario']:,} simulations", self.memo)
        self.assertIn(f"{ab['rejection']['rate']:.2%} detected a difference", self.memo)
        self.assertIn(f"{ab['purchase_rule']['rate']:.2%} met the proposed purchase rule", self.memo)
        self.assertIn(f"{1000 * day23.MIN_USEFUL_GAIN:g} additional buyers per 1,000 assigned",
                      self.memo)

    def test_evidence_links_are_local_and_public(self):
        targets = re.findall(r"\]\(([^)]+)\)", self.memo)
        self.assertEqual(len(targets), 4)
        for path in targets:
            file = (self.path.parent / path).resolve()
            self.assertTrue(file.is_file())
            self.assertIn(file.relative_to(day24.ROOT).parts[0], ("reports", "output"))
