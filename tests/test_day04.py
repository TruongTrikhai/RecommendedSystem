import json
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from scripts.build_day04_notebook import build
from src.day03 import build_weeks
from src.day04 import audit, build_outcomes, prepare
from src.metrics import evaluate_week
from src.protocol import load_config


class OutcomeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "results"
        calendar = load_config()["calendar"]
        self.start = calendar["train"][0]
        end = (calendar["holdout"] - self.start).days
        (self.root / "development").mkdir()
        (self.root / "sealed").mkdir()
        (self.root / "sealed" / "transactions.parquet").write_bytes(b"do not read")

        # All 100 qualify. Only u00 through u19 buy during the first week.
        events = [(f"u{i:02}", "0005", -1) for i in range(100)]
        events += [("u00", "base", day) for day in range(-90, 0)]
        events += [
            ("u00", "0001", -90), ("u00", "0002", -91),
            ("u01", "0003", -2), ("u01", "0003", -1),
            ("u00", "0001", 0), ("u00", "0001", 0), ("u00", "0001", 6),
            ("u00", "0003", 0), ("u01", "0003", 6),
            ("outside", "0001", 0), ("u00", "0003", 7),
            ("u99", "0009", 7), ("u99", "sealed", end),
        ]
        events += [("u00", "0002", day) for day in range(7)]
        events += [(f"u{i:02}", "0006", 0) for i in range(2, 20)]
        events += [("outside", "daily", day) for day in range(7, end)]
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE raw(customer_id VARCHAR, article_id VARCHAR, t_dat DATE)")
        self.db.executemany("INSERT INTO raw VALUES (?, ?, ?)", [
            (user, item, self.start + timedelta(days=delta)) for user, item, delta in events
        ])
        self.write_events()
        with duckdb.connect() as db:
            build_weeks(db, self.root, load_config()["calendar"])
            db.table("customer_week").write_parquet(str(self.root / "customer_week.parquet"))

    def write_events(self):
        file = self.root / "development" / "transactions.parquet"
        self.db.table("raw").write_parquet(str(file))

    def test_100_customers_and_two_denominators(self):
        _, before = build_outcomes(self.db, self.root, self.root)
        report = audit(self.db, before)
        w = report["weeks"][0]
        self.assertEqual((w["eligible"], w["buyers"], w["non_buyers"]), (100, 20, 80))
        self.assertEqual(w["outside_buyers"], 1)
        self.assertEqual(report["weeks"][1]["outside_buyers"], 0)
        self.assertEqual((w["distinct_items"], w["repeat_items"], w["new_items"]), (22, 2, 20))
        self.assertEqual(report["rows_after"], report["rows_before"])
        # Score one synthetic top-12 list per shopper. Only five match a purchase.
        hits = self.db.execute("""
            WITH predictions AS (
                SELECT week_start, customer_id,
                       CASE WHEN pos = 1 AND customer_id BETWEEN 'u02' AND 'u06'
                            THEN '0006' ELSE 'filler-' || pos::VARCHAR END AS article_id
                FROM cohort CROSS JOIN range(1, 13) AS ranks(pos)
                WHERE week_start = ?
            )
            SELECT count(DISTINCT customer_id)
            FROM predictions JOIN weekly_items USING (week_start, customer_id, article_id)
        """, [self.start]).fetchone()[0]
        self.assertEqual(hits, 5)
        self.assertEqual(hits / w["buyers"], 0.25)
        self.assertEqual(w["buyers"] / w["eligible"], 0.20)

    def test_weekly_items_feed_ranking_metrics_without_filtering_missed_labels(self):
        weeks, _ = build_outcomes(self.db, self.root, self.root)
        start, cutoff, _, _ = weeks[0]
        history = dict(self.db.execute("""
            SELECT customer_id, list(DISTINCT article_id) FROM transactions
            WHERE t_dat >= ? AND t_dat < ? GROUP BY customer_id
        """, [start, cutoff]).fetchall())
        labels = dict(self.db.execute("""
            SELECT customer_id, list(article_id) FROM weekly_items
            WHERE week_start = ? GROUP BY customer_id
        """, [cutoff]).fetchall())
        rankings = {user: ["0001", "0003"] for user in history}
        metrics, scores = evaluate_week(history, labels, rankings, display_k=12, candidate_k=200)
        self.assertEqual((metrics["eligible"], metrics["buyers"]), (100, 20))
        # u00 bought 0001, 0002 and 0003. The last pre-week 0002 is 91 days old.
        # u01 matched rank 2. The remaining 18 buyers all purchased unseen 0006.
        self.assertAlmostEqual(scores["u00"].ap, 2 / 3)
        self.assertAlmostEqual(metrics["MAP@12"], (2 / 3 + 1 / 2) / 20)
        self.assertAlmostEqual(metrics["Recall@200"], (2 / 3 + 1) / 20)
        self.assertEqual(metrics["HitRate@12"], 2 / 20)
        self.assertEqual(metrics["coverage"], 2 / 4)

    def test_repeat_is_customer_specific_and_uses_only_previous_90_days(self):
        build_outcomes(self.db, self.root, self.root)
        rows = self.db.execute("""
            SELECT customer_id, article_id, is_repeat, purchase_rows
            FROM weekly_items WHERE week_start = ? AND customer_id IN ('u00', 'u01')
            ORDER BY customer_id, article_id
        """, [self.start]).fetchall()
        self.assertEqual(rows, [
            ("u00", "0001", True, 3), ("u00", "0002", False, 7),
            ("u00", "0003", False, 1), ("u01", "0003", True, 1),
        ])
        self.assertEqual(self.db.execute("""
            SELECT is_repeat FROM weekly_items WHERE week_start = ?
            AND customer_id = 'u00' AND article_id = '0003'
        """, [self.start + timedelta(days=7)]).fetchall(), [(True,)])

    def test_zero_filled_nonbuyer_and_exclusive_label_end(self):
        build_outcomes(self.db, self.root, self.root)
        rows = self.db.execute("""
            SELECT bought_7d, items_7d, repeat_items_7d, new_items_7d
            FROM weekly_outcomes WHERE customer_id = 'u99' ORDER BY week_start LIMIT 2
        """).fetchall()
        self.assertEqual(rows, [(False, 0, 0, 0), (True, 1, 0, 1)])

    def test_zero_buyer_week_keeps_every_eligible_customer(self):
        self.db.execute("DELETE FROM raw WHERE t_dat BETWEEN ? AND ?",
                        [self.start, self.start + timedelta(days=6)])
        self.db.executemany("INSERT INTO raw VALUES ('first-time', 'X', ?)", [
            (self.start + timedelta(days=day),) for day in range(7)
        ])
        self.write_events()
        _, before = build_outcomes(self.db, self.root, self.root)
        w = audit(self.db, before)["weeks"][0]
        self.assertEqual((w["buyers"], w["non_buyers"], w["distinct_items"]), (0, 100, 0))
        self.assertEqual(w["outside_buyers"], 1)

    def test_outputs_exclude_holdout_and_preserve_labels(self):
        report = prepare(self.root, self.root, self.output)
        self.assertEqual(len(report["weeks"]), 7)
        self.assertEqual(report["weeks"][-1]["week_start"], "2020-09-09")
        self.assertNotIn("u00", (self.output / "outcomes_audit.json").read_text())
        for table in ("weekly_items", "weekly_outcomes"):
            rows = self.db.read_parquet(str(self.output / f"{table}.parquet"))
            self.assertEqual(rows.filter("week_start >= DATE '2020-09-16'").fetchall(), [])
        with self.assertRaises(FileExistsError):
            prepare(self.root, self.root, self.output)

    def test_duplicate_snapshot_fails_before_join(self):
        file = self.root / "customer_week.parquet"
        self.db.read_parquet(str(file)).create("snap")
        self.db.execute("INSERT INTO snap SELECT * FROM snap WHERE split = 'train' LIMIT 1")
        self.db.table("snap").write_parquet(str(file))
        with self.assertRaisesRegex(ValueError, "duplicate customer-week"):
            prepare(self.root, self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_incomplete_labels_do_not_turn_into_false_nonbuyers(self):
        self.db.execute("DELETE FROM raw WHERE t_dat = DATE '2020-09-15'")
        self.write_events()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            prepare(self.root, self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_private_notebook_attaches_only_the_two_upstream_sources(self):
        build("owner", self.output)
        metadata = json.loads((self.output / "kernel-metadata.json").read_text())
        self.assertTrue(metadata["is_private"])
        self.assertTrue(metadata["enable_gpu"])
        self.assertFalse(metadata["enable_internet"])
        self.assertEqual(metadata["kernel_sources"], [
            "owner/hm-personalization-day-02", "owner/hm-personalization-day-03",
        ])
        self.assertEqual(metadata["competition_sources"], [])
        cells = json.loads((self.output / metadata["code_file"]).read_text())["cells"]
        self.assertIn("--verify-gpu", "".join(cells[-1]["source"]))


if __name__ == "__main__":
    unittest.main()
