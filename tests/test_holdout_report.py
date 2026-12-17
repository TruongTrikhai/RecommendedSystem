"""Review the saved aggregate Test result without invoking a scoring path."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.build_day19_test_notebook import build
from src import day19, holdout_report


class ReservedReportTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((day19.REPORT / "metrics.json").read_bytes())

    def test_one_result_and_no_second_launch(self):
        self.assertEqual(holdout_report.verify(self.report), self.report["decision"])
        with TemporaryDirectory() as tmp, patch("src.day19.duckdb.connect") as db:
            dest = Path(tmp) / "never"
            with self.assertRaises(FileExistsError):
                build("owner", dest)
            with self.assertRaises(FileExistsError):
                day19.prepare(Path(tmp), Path(tmp), dest)
            db.assert_not_called()
            self.assertFalse(dest.exists())

    def test_aggregates_only_and_all_buyers_scored(self):
        report = self.report
        for private in ("customer_id", "article_id", "purchased", "private_scores"):
            self.assertNotIn(private, json.dumps(report))
        self.assertEqual(report["policy"], "R2")
        self.assertEqual(len(report["gpu_check"]), 5)
        self.assertEqual(report["buyers"] * 5,
                         sum(row["verified_buyers"] for row in report["gpu_check"].values()))
        self.assertEqual(report["L_minus_B2"]["Recall@200"], 0)

    def test_tampered_estimates_denominators_or_decision_are_rejected(self):
        for keys, value in [
            (("policy",), "R4"),
            (("evaluations",), 2),
            (("frozen_sha256",), "invalid"),
            (("decision",), "unknown"),
            (("buyers",), 0),
            (("gpu_check", "B1", "verified_buyers"), 0),
            (("overall", "H", "shown_slots"), 0),
            (("segments", "8-30", "H", "MAP@12"), -1),
            (("H_minus_B0", "map_delta"), 1),
            (("H_minus_B0", "hit_delta_ci"), [1, -1]),
            (("L_minus_B2", "Recall@200"), .1),
        ]:
            data = row = deepcopy(self.report)
            for k in keys[:-1]:
                row = row[k]
            row[keys[-1]] = value
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                holdout_report.verify(data)
