import json
import unittest
from copy import deepcopy
from pathlib import Path

import duckdb

from src.day06 import BANDS, customer_contributions, pooled, segment_counts, training_counts, weekly_counts
from src.protocol import load_config


ROOT = Path(__file__).resolve().parents[1]


class BehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads(
            (ROOT / "reports/day-06/behavior_summary.json").read_text(encoding="utf-8")
        )
        cls.rows = cls.summary["counts"]
        cls.calendar = load_config()["calendar"]

    def test_training_rates_use_summed_counts(self):
        groups = training_counts(self.rows)
        self.assertEqual([g["segment"] for g in groups], list(BANDS))
        self.assertEqual(sum(g["eligible"] for g in groups), 2167590)
        self.assertEqual(sum(g["buyers"] for g in groups), 226537)
        self.assertAlmostEqual(groups[0]["purchase_rate"], 59260 / 309320)
        self.assertAlmostEqual(groups[0]["repeat_share"], 17033 / 198899)
        self.assertAlmostEqual(groups[-1]["purchase_rate"], 81538 / 1136389)

    def test_validation_cannot_change_training_estimates(self):
        changed = deepcopy(self.rows)
        for row in changed:
            if row["split"] == "validation":
                row.update(buyers=0, distinct_items=0, repeat_items=0)
        self.assertEqual(training_counts(changed), training_counts(self.rows))

    def test_one_cluster_per_customer_across_training_dates(self):
        with duckdb.connect() as db:
            db.execute("""
                CREATE TABLE outcomes AS
                SELECT * FROM (VALUES
                    ('A', DATE '2020-07-29', 'train', 90, FALSE),
                    ('A', DATE '2020-08-05', 'train', 1, TRUE),
                    ('A', DATE '2020-08-12', 'train', 7, TRUE),
                    ('A', DATE '2020-08-19', 'train', 8, FALSE),
                    ('B', DATE '2020-08-12', 'train', 31, TRUE),
                    ('B', DATE '2020-08-19', 'train', 90, TRUE),
                    ('A', DATE '2020-08-26', 'validation', 1, TRUE),
                    ('C', DATE '2020-09-16', 'holdout_history', 30, FALSE),
                    ('D', DATE '2020-08-26', 'train', 1, TRUE)
                ) AS t(customer_id, week_start, split, recency_days, bought_7d)
            """)
            got = customer_contributions(db, self.calendar["train"]).fetchall()
        self.assertEqual(got, [(2, 2, 1, 0, 1, 0), (0, 0, 0, 0, 2, 2)])

    def test_weekly_share_weights_item_counts(self):
        weeks = weekly_counts(self.rows)
        self.assertEqual([w["split"] for w in weeks], ["train"] * 4 + ["validation"] * 3)
        self.assertAlmostEqual(weeks[0]["share"], 7137 / 212783)
        self.assertAlmostEqual(weeks[2]["share"], 7299 / 181443)
        self.assertEqual(sum(w["repeats"] for w in weeks), 45996)
        self.assertEqual(sum(w["labels"] for w in weeks), 1295139)
        self.assertIsNone(pooled([])[0]["repeat_share"])

    def test_audit_rejects_unexpected_dates_duplicate_rows_and_invalid_counts(self):
        for change in ({"week_start": "2020-09-16"}, {"segment": "8-30"},
                       {"repeat_items": 99999999}, {"buyers": -1}):
            with self.subTest(change=change):
                rows = deepcopy(self.rows)
                rows[0].update(change)
                with self.assertRaises(ValueError):
                    segment_counts({"segments": rows}, self.calendar)

    def test_public_input_contains_only_aggregate_columns(self):
        fields = {"week_start", "split", "segment", "eligible", "buyers",
                  "distinct_items", "repeat_items"}
        self.assertTrue(all(set(row) == fields for row in self.rows))
        audit = {"segments": self.rows, "customer_weeks": 3780485, "item_labels": 1295139}
        self.assertEqual(segment_counts(audit, self.calendar), self.rows)

    def test_intervals_and_notebook_outputs(self):
        ci = self.summary["bootstrap"]
        groups = training_counts(self.rows)
        self.assertEqual(ci["draws"], 2000)
        for g in groups:
            low, high = ci["purchase_intervals"][g["segment"]]
            self.assertTrue(0 < low < g["purchase_rate"] < high < 1)
        gap = groups[0]["purchase_rate"] - groups[-1]["purchase_rate"]
        low, high = ci["recent_minus_longest"]
        self.assertTrue(low < gap < high)
        nb = json.loads((ROOT / "notebooks/01_customer_behavior.ipynb").read_text(encoding="utf-8"))
        outputs = [o for c in nb["cells"] for o in c.get("outputs", [])]
        self.assertFalse(any(o["output_type"] == "error" for o in outputs))
        self.assertEqual(sum("image/png" in o.get("data", {}) for o in outputs), 2)


if __name__ == "__main__":
    unittest.main()
