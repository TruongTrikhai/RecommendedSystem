import json
import unittest
from datetime import timedelta
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import duckdb

from scripts.build_day08_notebook import FILES, build
from src.baselines import build_lists, repeat_first
from src.day03 import build_weeks
from src.day04 import build_outcomes
from src.day08 import band, prepare, score_week
from src.protocol import load_config


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.start = self.config["calendar"]["validation"][0]
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE development(customer_id VARCHAR, article_id VARCHAR, t_dat DATE)")

    def events(self, rows):
        self.db.executemany("INSERT INTO development VALUES (?, ?, ?)", [
            (user, item, self.start + timedelta(days=offset)) for user, item, offset in rows
        ])

    def test_unique_buyers_boundaries_and_deterministic_ties(self):
        self.events([
            ("A", "01", -3), ("A", "01", -2), ("A", "01", -2),
            ("A", "02", -2), ("B", "02", -7), ("C", "03", -7),
            ("A", "10", -8), ("A", "96", -90), ("A", "98", -91),
            ("future", "99", 0), ("old", "99", -91),
        ])
        history, recency, lists = build_lists(self.db, self.start, self.config)
        self.assertEqual(recency, {"A": 2, "B": 7, "C": 7})
        self.assertEqual(history["A"], ["01", "02", "10", "96"])
        for user in history:
            self.assertEqual(lists["B0"][user], ["02", "01", "03"])
        self.assertEqual(lists["B1"]["A"], ["01", "02", "10", "96", "03"])
        self.assertEqual(lists["B1"]["C"], ["03", "02", "01"])

    def test_mutating_outcome_week_cannot_change_either_ranking(self):
        self.events([("A", "01", -1), ("B", "02", -20), ("A", "03", 0)])
        before = build_lists(self.db, self.start, self.config)
        self.db.execute("UPDATE development SET article_id = '02' WHERE t_dat >= ?", [self.start])
        self.events([("B", "02", 1), ("C", "02", 6), ("D", "04", 7)])
        self.assertEqual(before, build_lists(self.db, self.start, self.config))
        _, _, later = build_lists(self.db, self.start + timedelta(days=7), self.config)
        self.assertEqual(later["B0"]["A"], ["02"])
        self.assertNotIn("D", later["B1"])

    def test_budget_and_overlap(self):
        popular = [f"{i:03}" for i in range(200)]
        previous = ["999", "001", "000"]
        result = repeat_first(previous, popular, 200)
        self.assertEqual(result[:4], [*previous, "002"])
        self.assertEqual(len(result), len(set(result)))
        self.assertEqual(len(result), 200)
        self.assertEqual(repeat_first(popular + ["999"], popular, 200), popular)

    def synthetic_week(self):
        self.events([("A", "02", -1), ("B", "01", -7), ("C", "01", -7),
                     ("D", "03", -8), ("E", "04", -31)])
        self.db.execute("""
            CREATE TABLE weekly_items AS SELECT ? AS week_start, * FROM (VALUES
                ('A', '01'), ('C', '99'), ('D', '03'), ('E', '04')
            ) AS t(customer_id, article_id)
        """, [self.start])
        self.db.execute("""
            CREATE TABLE weekly_outcomes AS SELECT ? AS week_start, 'validation' AS split,
                *, items_7d > 0 AS bought_7d FROM (VALUES
                    ('A', 1, 1), ('B', 7, 0), ('C', 7, 1), ('D', 8, 1), ('E', 31, 1)
                ) AS t(customer_id, recency_days, items_7d)
        """, [self.start])

    def test_paired_week_and_segment_scores(self):
        self.synthetic_week()
        week = score_week(self.db, self.start, self.config)
        total = week["overall"]
        self.assertEqual((total["eligible"], total["buyers"]), (5, 4))
        self.assertEqual(total["B0"]["MAP@12"], 1 / 4)
        self.assertEqual(total["B1"]["MAP@12"], (1 / 2 + 0 + 1 + 1) / 4)
        self.assertEqual(total["delta"]["HitRate@12"], 2 / 4)
        self.assertEqual(total["delta"]["Recall@200"], 2 / 4)
        recent = week["segments"]["1-7"]
        self.assertEqual((recent["eligible"], recent["buyers"]), (3, 2))
        self.assertEqual(recent["delta"]["MAP@12"], -1 / 4)
        self.assertEqual(week["segments"]["8-30"]["delta"]["MAP@12"], 1)
        self.config["ranking"]["display_k"] = 1
        top = score_week(self.db, self.start, self.config)["overall"]
        self.assertEqual((top["gained_hits"], top["lost_hits"]), (2, 1))

    def test_bad_label_and_cohort_inputs_stop_the_run(self):
        self.synthetic_week()
        self.db.execute("INSERT INTO weekly_items SELECT * FROM weekly_items LIMIT 1")
        with self.assertRaisesRegex(ValueError, "labels"):
            score_week(self.db, self.start, self.config)
        self.db.execute("UPDATE weekly_outcomes SET recency_days = 12")
        with self.assertRaisesRegex(ValueError, "recency"):
            score_week(self.db, self.start, self.config)

    def test_only_validation_dates_and_expected_recency_bands(self):
        cal = self.config["calendar"]
        for t in [*cal["train"], cal["holdout"]]:
            with self.assertRaisesRegex(ValueError, "validation"):
                score_week(self.db, t, self.config)
        self.assertEqual([band(d) for d in (1, 7, 8, 30, 31, 90)],
                         ["1-7", "1-7", "8-30", "8-30", "31-90", "31-90"])
        for d in (0, 91):
            with self.assertRaises(ValueError):
                band(d)

    def test_three_week_pipeline_uses_equal_week_weights_and_exports_no_ids(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "development").mkdir()
            (root / "sealed").mkdir()
            (root / "sealed/transactions.parquet").write_bytes(b"never read this partition")
            cal = self.config["calendar"]
            first = (cal["train"][0] - self.start).days - cal["history_days"]
            self.events([("steady", "01", day)
                         for day in range(first, (cal["holdout"] - self.start).days)])
            self.events([("once", "02", -90), ("once", "99", 0), ("once", "99", 0)])
            self.db.table("development").write_parquet(str(root / "development/transactions.parquet"))
            with duckdb.connect() as db:
                build_weeks(db, root, self.config["calendar"])
                db.table("customer_week").write_parquet(str(root / "customer_week.parquet"))
            with duckdb.connect() as db:
                build_outcomes(db, root, root)
                for table in ("weekly_items", "weekly_outcomes"):
                    db.table(table).write_parquet(str(root / f"{table}.parquet"))
            report = prepare(root, root, root / "out")
            weeks = report["weeks"]
            self.assertEqual([w["week_start"] for w in weeks],
                             [t.isoformat() for t in self.config["calendar"]["validation"]])
            self.assertEqual([w["overall"]["buyers"] for w in weeks], [2, 1, 1])
            self.assertEqual([w["item_labels"] for w in weeks], [2, 1, 1])
            self.assertAlmostEqual(report["weekly_mean"]["B0"]["MAP@12"], (0.5 + 1 + 1) / 3)
            self.assertIsNone(weeks[0]["segments"]["8-30"]["delta"]["MAP@12"])
            text = (root / "out/validation.json").read_text(encoding="utf-8")
            self.assertEqual(json.loads(text), report)
            for token in ("steady", "once", "customer_id", "article_id", "2020-09-16"):
                self.assertNotIn(token, text)

    def test_one_shopper_history_can_cross_a_fetch_batch(self):
        self.events([("A", f"{i:05}", -1) for i in range(8190, 8195)])
        self.db.execute("""
            INSERT INTO development
            SELECT 'A', lpad(i::VARCHAR, 5, '0'), ?::DATE - 2 FROM range(8190) AS t(i)
        """, [self.start])
        history, recency, lists = build_lists(self.db, self.start, self.config)
        self.assertEqual(recency["A"], 1)
        self.assertEqual(len(history["A"]), 8195)
        self.assertEqual(history["A"][-1], "08189")
        self.assertEqual(lists["B1"]["A"], history["A"][:200])

    def test_private_gpu_notebook_bundles_the_scorer(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            build("owner", path)
            metadata = json.loads((path / "kernel-metadata.json").read_text())
            self.assertTrue(metadata["is_private"] and metadata["enable_gpu"])
            self.assertFalse(metadata["enable_internet"])
            self.assertEqual(metadata["kernel_sources"], [
                "owner/hm-personalization-day-02", "owner/hm-personalization-day-04",
            ])
            self.assertIn("src/metrics.py", FILES)
            cells = json.loads((path / metadata["code_file"]).read_text())["cells"]
            self.assertIn("verify_gpu=True", "".join(cells[-1]["source"]))


class PublishedValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reports = Path(__file__).resolve().parents[1] / "reports"
        cls.report = json.loads((reports / "day-08/validation.json").read_text(encoding="utf-8"))
        counts = json.loads((reports / "day-06/behavior_summary.json").read_text(encoding="utf-8"))
        cls.cohorts = {(r["week_start"], r["segment"]): r for r in counts["counts"]
                       if r["split"] == "validation"}

    def test_cohorts_and_scored_buyers_match_the_independent_segment_audit(self):
        weeks = self.report["weeks"]
        self.assertEqual([w["week_start"] for w in weeks],
                         [d.isoformat() for d in load_config()["calendar"]["validation"]])
        for week in weeks:
            groups = week["segments"]
            self.assertEqual(set(groups), {"1-7", "8-30", "31-90"})
            items = 0
            for name, group in groups.items():
                expected = self.cohorts[week["week_start"], name]
                self.assertEqual(group["eligible"], expected["eligible"])
                self.assertEqual(group["buyers"], expected["buyers"])
                items += expected["distinct_items"]
            self.assertEqual(week["item_labels"], items)
            overall = week["overall"]
            for key in ("eligible", "buyers", "gained_hits", "lost_hits"):
                self.assertEqual(overall[key], sum(g[key] for g in groups.values()))
            for method in ("B0", "B1"):
                self.assertEqual(week["gpu_check"][method]["verified_buyers"], overall["buyers"])
                self.assertEqual(overall[method]["buyers"], overall["buyers"])
                self.assertEqual(overall[method]["shown_slots"], 12 * overall["buyers"])
            self.assertEqual(overall["B0"]["catalog_size"], overall["B1"]["catalog_size"])

    def test_deltas_paired_hit_counts_and_equal_week_means(self):
        weeks = self.report["weeks"]
        for week in weeks:
            groups = list(week["segments"].values())
            total = week["overall"]
            for row in [total, *groups]:
                for key in ("MAP@12", "HitRate@12", "Recall@200"):
                    self.assertAlmostEqual(row["delta"][key], row["B1"][key] - row["B0"][key])
                self.assertAlmostEqual(row["delta"]["HitRate@12"] * row["buyers"],
                                       row["gained_hits"] - row["lost_hits"])
            for method in ("B0", "B1"):
                for key in total["delta"]:
                    weighted = sum(g[method][key] * g["buyers"] for g in groups) / total["buyers"]
                    self.assertAlmostEqual(weighted, total[method][key])
        for method, scores in self.report["weekly_mean"].items():
            for key, value in scores.items():
                self.assertAlmostEqual(value, fmean(w["overall"][method][key] for w in weeks))


if __name__ == "__main__":
    unittest.main()
