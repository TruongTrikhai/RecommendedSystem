"""Ensure the release checks compare aggregates and never open a scoring path."""

import json
import re
import unittest
from copy import deepcopy
from unittest.mock import patch

from src import day16, day19, day29, validation_report


class ReproducibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = (validation_report.REPORT / "validation.json", day19.REPORT / "coverage.json")
        cls.replay, cls.coverage = [json.loads(p.read_bytes()) for p in cls.paths]

    def test_clean_checkout_needs_no_model_database_or_test_runner(self):
        with (patch("duckdb.connect") as db, patch("lightgbm.Booster") as model,
              patch("src.day19.prepare") as score):
            replay, coverage, buyers = day29.verify_validation(self.paths)
            saved = "\n".join(day29.verify_saved_test())
        for function in (db, model, score):
            function.assert_not_called()
        self.assertEqual(replay, self.replay)
        self.assertEqual(coverage, self.coverage)
        self.assertEqual(buyers, 168_996)
        self.assertIn("R2 | 1 evaluation", saved)
        self.assertIn("50,517 buyers", saved)
        self.assertIn("252,585 buyer-method checks", saved)
        self.assertIn("propose A/B", saved)

    def test_runtime_can_change_but_must_be_valid(self):
        for report in (self.replay, self.coverage):
            rerun = dict(report, total_seconds=12.34)
            self.assertEqual(day29.compare_validation(report, rerun), report)
            self.assertEqual(rerun["total_seconds"], 12.34)
            for value in (0, True, None, float("inf"), float("nan")):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    day29.compare_validation(report, dict(report, total_seconds=value))

    def test_published_weekly_comparison_matches_both_sources(self):
        report = day16.ROOT / "reports/day-29/reproducibility.md"
        rows = [s for s in report.read_text(encoding="utf-8").splitlines()
                if s.startswith("| 2020-")]
        for line, replay, coverage in zip(rows, self.replay["weeks"], self.coverage["weeks"],
                                          strict=True):
            l3, r2 = replay["overall"]["L"], coverage["overall"]["R2"]
            self.assertEqual(replay["week_start"], coverage["week_start"])
            self.assertEqual(l3["buyers"], r2["buyers"])
            self.assertEqual(line, (
                f"| {replay['week_start']} | {l3['buyers']:,} | {l3['MAP@12']:.6f} | "
                f"{r2['MAP@12']:.6f} | {r2['HitRate@12']:.2%} |"
            ))

    def test_weekly_results_and_provenance_must_match(self):
        for report, path in [
            (self.replay, ("weeks", 0, "H_minus_B0", "hit_delta_ci", 0)),
            (self.replay, ("model_sha256",)),
            (self.coverage, ("weeks", 1, "overall", "R2", "MAP@12")),
            (self.coverage, ("weeks", 2, "segments", "31-90", "buyers")),
            (self.coverage, ("weeks", 0, "gpu_check", "R2", "verified_buyers")),
        ]:
            changed = row = deepcopy(report)
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = 0
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, path[0]):
                day29.compare_validation(report, changed)

    def test_validation_comparison_rejects_test_and_unexpected_fields(self):
        with self.assertRaisesRegex(ValueError, "Only Validation"):
            day29.compare_validation(self.replay, {"split": "test"})
        with self.assertRaisesRegex(ValueError, "fields changed"):
            day29.compare_validation(self.coverage, dict(self.coverage, extra=[]))
        with self.assertRaises(ValueError):
            day29.verify_validation(reversed(self.paths))

    def test_validation_markdown_is_checked_independently(self):
        with patch.object(validation_report, "render", return_value="stale report"):
            with self.assertRaisesRegex(ValueError, "rendered report"):
                day29.verify_validation()

    def test_public_aggregate_files_have_no_customer_records_or_credentials(self):
        # H&M customer IDs and SHA-256 digests both look like 64 hex digits.
        # Only the known provenance fields should contain such values.
        forbidden = {"customer_id", "customer_ids", "customer_key", "user_id", "article_id",
                     "private_scores", "api_key", "kaggle_key", "access_token", "password"}
        digest_fields = {"sha256", "frozen_sha256", "model_sha256", "source_sha256"}

        def check(value, field=None):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key.lower() in forbidden or re.fullmatch(r"[0-9a-fA-F]{64}", key):
                        self.fail("Unexpected identifier or private field in a public report")
                    check(item, key)
            elif isinstance(value, list):
                for item in value:
                    check(item)
            elif isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value):
                self.assertIn(field, digest_fields, "Unexpected customer-like identifier")

        for path in (day16.ROOT / "reports").glob("day-*/*.json"):
            with self.subTest(report=path.name):
                check(json.loads(path.read_bytes()))
