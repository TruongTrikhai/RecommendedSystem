import json
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from scripts.build_day05_notebook import build
from src.day05 import SQL, prepare
from src.protocol import load_config


class SegmentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "output"
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute("""
            CREATE TABLE records (
                week_start DATE, split VARCHAR, customer_id VARCHAR, recency_days INTEGER,
                last_purchase_date DATE, bought_7d BOOLEAN, items_7d INTEGER,
                repeat_items_7d INTEGER, new_items_7d INTEGER
            )
        """)
        cal = load_config()["calendar"]
        weeks = [(t, split) for split in ("train", "validation") for t in cal[split]]
        # (recency, number of items, number of repeats). Include every boundary.
        normal = [(1, 4, 1), (7, 1, 1), (8, 0, 0), (30, 0, 0), (31, 2, 0), (90, 0, 0)]
        sparse = [(7, 1, 0), (1, 0, 0), (5, 0, 0), (90, 1, 0)]
        refs = []
        for i, (start, split) in enumerate(weeks):
            data = sparse if i == 1 else normal
            self.db.executemany("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", [
                (start, split, f"customer-{j}", age, start - timedelta(days=age),
                 n > 0, n, r, n - r) for j, (age, n, r) in enumerate(data)
            ])
            eligible, buyers, items, repeat = (4, 2, 2, 0) if i == 1 else (6, 3, 7, 2)
            refs.append({
                "week_start": start.isoformat(), "split": split, "eligible": eligible,
                "buyers": buyers, "non_buyers": eligible - buyers,
                "distinct_items": items, "repeat_items": repeat, "new_items": items - repeat,
            })
        self.audit = {"weeks": refs, "rows_after": sum(w["eligible"] for w in refs),
                      "item_labels": sum(w["distinct_items"] for w in refs)}

    def run_report(self):
        self.db.table("records").write_parquet(str(self.root / "weekly_outcomes.parquet"))
        (self.root / "outcomes_audit.json").write_text(json.dumps(self.audit), encoding="utf-8")
        return prepare(self.root, self.output)

    def test_boundaries_and_denominators(self):
        report = self.run_report()
        self.assertEqual(len(report["segments"]), 21)
        first, middle, late = report["segments"][:3]
        self.assertEqual([r["eligible"] for r in (first, middle, late)], [2, 2, 2])
        self.assertEqual([r["buyers"] for r in (first, middle, late)], [2, 0, 1])
        self.assertEqual([r["distinct_items"] for r in (first, middle, late)], [5, 0, 2])
        self.assertEqual(first["purchase_rate"], 1)
        self.assertEqual(first["repeat_share"], 2 / 5)
        self.assertEqual(middle["purchase_rate"], 0)
        self.assertIsNone(middle["repeat_share"])
        self.assertEqual(late["purchase_rate"], 0.5)
        self.assertEqual(late["repeat_share"], 0)
        self.assertAlmostEqual(first["cohort_share"], 1 / 3)
        self.assertEqual((report["customer_weeks"], report["item_labels"]), (40, 44))

    def test_lag_in_percentage_points_and_empty_group(self):
        rows = self.run_report()["segments"]
        for r in rows[:3]:
            self.assertIsNone(r["eligible_change"])
            self.assertIsNone(r["purchase_change_pp"])
            self.assertIsNone(r["repeat_change_pp"])
        self.assertEqual(rows[3]["eligible_change"], 1)
        self.assertAlmostEqual(rows[3]["purchase_change_pp"], -200 / 3)
        self.assertAlmostEqual(rows[3]["repeat_change_pp"], -40)
        self.assertEqual(rows[4]["eligible"], 0)
        self.assertIsNone(rows[4]["purchase_rate"])
        self.assertIsNone(rows[4]["repeat_share"])
        self.assertIsNone(rows[7]["purchase_change_pp"])
        self.assertAlmostEqual(rows[6]["purchase_change_pp"], 200 / 3)

    def test_lag_does_not_bridge_a_calendar_gap(self):
        self.db.execute("""
            CREATE VIEW weekly_outcomes AS SELECT * FROM records
            WHERE week_start != DATE '2020-08-05'
        """)
        rows = self.db.sql(SQL.read_text(encoding="utf-8")).fetchall()
        self.assertEqual(rows[3][-3:], (None, None, None))

    def test_rejects_duplicate_customers(self):
        self.db.execute("INSERT INTO records SELECT * FROM records LIMIT 1")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_report()

    def test_rejects_invalid_recency_and_missing_outcomes(self):
        for value in ("recency_days = 91", "recency_days = NULL",
                      "last_purchase_date = week_start", "bought_7d = NULL",
                      "new_items_7d = -1"):
            with self.subTest(value=value):
                self.db.execute("BEGIN")
                self.db.execute(f"UPDATE records SET {value}")
                # Write a fresh file for each isolated input mutation.
                path = self.root / "weekly_outcomes.parquet"
                if path.exists():
                    path.unlink()
                with self.assertRaisesRegex(ValueError, "Invalid"):
                    self.run_report()
                self.db.execute("ROLLBACK")

    def test_rejects_holdout_snapshot(self):
        self.db.execute("""
            INSERT INTO records VALUES
            ('2020-09-16', 'holdout_history', 'private', 1, '2020-09-15', false, 0, 0, 0)
        """)
        with self.assertRaisesRegex(ValueError, "training and validation"):
            self.run_report()

    def test_day04_mismatch_stops_publication(self):
        self.audit["weeks"][1]["buyers"] += 1
        with self.assertRaisesRegex(ValueError, "buyers"):
            self.run_report()
        self.assertFalse(self.output.exists())

    def test_output_contains_only_aggregates_and_cannot_be_overwritten(self):
        self.run_report()
        parquet = self.db.read_parquet(str(self.output / "segments.parquet"))
        self.assertNotIn("customer_id", parquet.columns)
        self.assertNotIn("customer-", (self.output / "segments_audit.json").read_text())
        with self.assertRaises(FileExistsError):
            prepare(self.root, self.output)

    def test_private_gpu_notebook_only_attaches_day04(self):
        build("owner", self.output)
        meta = json.loads((self.output / "kernel-metadata.json").read_text())
        self.assertTrue(meta["is_private"])
        self.assertTrue(meta["enable_gpu"])
        self.assertFalse(meta["enable_internet"])
        self.assertEqual(meta["kernel_sources"], ["owner/hm-personalization-day-04"])
        self.assertEqual(meta["competition_sources"], [])
        cells = json.loads((self.output / meta["code_file"]).read_text())["cells"]
        self.assertIn("--verify-gpu", "".join(cells[-1]["source"]))


if __name__ == "__main__":
    unittest.main()
