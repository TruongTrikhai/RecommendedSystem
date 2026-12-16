import json
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb

from scripts.build_day10_notebook import build
from src import reference_week as ref
from src.copurchase import merge_candidates
from src.day10 import audit, prepare
from src.protocol import load_config


class IndependentWeekTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.t = self.config["calendar"]["validation"][-1]
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE development(customer_id VARCHAR, t_dat DATE, article_id VARCHAR)")
        self.events([
            ("alice", -90, "seed"), ("old", -91, "y"), ("bob", -1, "pop"),
            ("carol", -2, "pop"), ("helper1", -8, "seed"), ("helper1", -8, "y"),
            ("helper1", -8, "y"), ("helper2", -31, "seed"), ("helper2", -31, "y"),
            ("alice", 0, "y"), ("alice", 6, "y"), ("alice", 0, "new"),
            ("bob", 6, "pop"), ("old", 0, "pop"), ("outside", 2, "seed"),
            ("carol", 7, "closed"),
        ])
        self.db.execute("""
            CREATE TABLE weekly_items AS SELECT ? AS week_start, * FROM (VALUES
                ('alice', 'y'), ('alice', 'new'), ('bob', 'pop')
            ) AS t(customer_id, article_id)
        """, [self.t])
        self.db.execute("""
            CREATE TABLE weekly_outcomes AS SELECT ? AS week_start, 'validation' AS split,
                *, items_7d > 0 AS bought_7d FROM (VALUES
                    ('alice', 90, 2), ('bob', 1, 1), ('carol', 2, 0),
                    ('helper1', 8, 0), ('helper2', 31, 0)
                ) AS t(customer_id, recency_days, items_7d)
        """, [self.t])

    def events(self, rows):
        self.db.executemany("INSERT INTO development VALUES (?, ?, ?)", [
            (user, self.t + timedelta(days=day), item) for user, day, item in rows
        ])

    def test_macro_recall_and_pooled_item_share_have_different_denominators(self):
        report = audit(self.db, self.t, self.config)
        self.assertEqual(report["eligible"], 5)
        self.assertEqual(report["purchase_rate"], 2 / 5)
        self.assertEqual(report["outside_buyers"], 2)
        self.assertEqual(report["labels_outside_catalog"], 1)
        self.assertEqual(report["rankings_checked"], 15)
        self.assertEqual(report["scores_checked"], 6)
        self.assertEqual(report["directed_links"], 2)
        total = report["overall"]
        self.assertEqual(total["items"], {"labels": 3, "both": 1, "only_B1": 0,
                                          "only_B2": 1, "neither": 1, "net_items": 1})
        self.assertEqual(total["B1"]["Recall@200"], 1 / 2)
        self.assertEqual(total["B2"]["Recall@200"], (1 / 2 + 1) / 2)
        self.assertEqual(total["pooled_B2"], 2 / 3)
        self.assertAlmostEqual(total["B2"]["MAP@12"], (1 / 6 + 1) / 2)
        self.assertIsNone(report["segments"]["8-30"]["pooled_B2"])

    def test_appending_label_week_pairs_cannot_change_previous_neighbors(self):
        before = audit(self.db, self.t, self.config)
        self.events([(user, day, item) for user, day in (("new1", 0), ("new2", 6))
                     for item in ("seed", "future")])
        after = audit(self.db, self.t, self.config)
        self.assertEqual(after.pop("outside_buyers"), before.pop("outside_buyers") + 2)
        self.assertEqual(before, after)

    def test_wrong_label_with_correct_count_fails(self):
        self.db.execute("UPDATE weekly_items SET article_id = 'pop' WHERE article_id = 'new'")
        with self.assertRaisesRegex(ValueError, "purchase labels"):
            audit(self.db, self.t, self.config)

    def test_wrong_pair_support_fails_even_if_neighbor_order_matches(self):
        wrong = {"seed": [("y", 3)], "y": [("seed", 3)]}
        with patch("src.day10.build_neighbors", return_value=wrong):
            with self.assertRaisesRegex(ValueError, "support"):
                audit(self.db, self.t, self.config)

    def test_nonbuyer_ranking_corruption_is_detected(self):
        def changed(previous, *args):
            result = merge_candidates(previous, *args)
            return result[::-1] if "y" in previous else result

        with patch("src.day10.merge_candidates", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "B2 ranking"):
                audit(self.db, self.t, self.config)

    def test_bad_per_buyer_score_is_detected(self):
        with patch("src.metrics._ap", return_value=0.0):
            with self.assertRaisesRegex(ValueError, "buyer score"):
                audit(self.db, self.t, self.config)

    def test_holdout_is_rejected_before_reading_any_events(self):
        with patch("src.day10.raw_events", side_effect=AssertionError("unexpected read")):
            with self.assertRaisesRegex(ValueError, "validation"):
                audit(self.db, self.config["calendar"]["holdout"], self.config)

    def test_reference_deduplicates_and_sorts_each_basket(self):
        rows = [("u", self.t - timedelta(days=d), a)
                for d, a in [(1, "02"), (1, "01"), (1, "01"), (7, "01"), (7, "02"), (8, "00")]]
        history, ages, popular, links = ref.rebuild_history(rows, self.t, self.config)
        self.assertEqual(history["u"], ["01", "02", "00"])
        self.assertEqual(ages["u"], 1)
        self.assertEqual(popular, ["01", "02"])
        self.assertEqual(links, {"01": [("02", 2)], "02": [("01", 2)]})
        with self.assertRaises(ValueError):
            ref.rebuild_history(rows[::-1], self.t, self.config)

    def test_only_named_development_file_is_read_and_no_ids_leave_the_audit(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "development").mkdir()
            (root / "sealed").mkdir()
            (root / "sealed/transactions.parquet").write_bytes(b"not a readable partition")
            self.db.table("development").write_parquet(str(root / "development/transactions.parquet"))
            for table in ("weekly_items", "weekly_outcomes"):
                self.db.table(table).write_parquet(str(root / f"{table}.parquet"))
            result = prepare(root, root, root / "out")
            text = (root / "out/week_audit.json").read_text(encoding="utf-8")
            self.assertEqual(json.loads(text), result)
            for token in ("alice", "bob", "helper1", "seed", "article_id", "customer_id"):
                self.assertNotIn(token, text)

    def test_gpu_notebook_has_only_required_private_inputs(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            build("owner", path)
            meta = json.loads((path / "kernel-metadata.json").read_text())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(meta["kernel_sources"], [
                "owner/hm-personalization-day-02", "owner/hm-personalization-day-04"
            ])
            notebook = json.loads((path / meta["code_file"]).read_text())
            code = "".join(notebook["cells"][-1]["source"])
            compile(code, "<audit notebook>", "exec")
            self.assertIn("from src.day10 import prepare", code)
            self.assertIn("verify_gpu=True", code)


class PublishedAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reports = Path(__file__).resolve().parents[1] / "reports"

        def read(name):
            return json.loads((reports / name).read_text(encoding="utf-8"))

        cls.result = read("day-10/week_audit.json")
        cls.previous = [read(name)["weeks"][-1] for name in
                        ("day-08/validation.json", "day-09/copurchases.json")]
        cls.bands = {r["segment"]: r for r in read("day-06/behavior_summary.json")["counts"]
                     if r["week_start"] == cls.result["week_start"]}

    def test_counts_and_temporal_boundaries_match_the_published_cohort(self):
        r = self.result
        cal = load_config()["calendar"]
        t = cal["validation"][-1]
        self.assertEqual(r["week_start"], t.isoformat())
        self.assertEqual(r["history_start"], (t - timedelta(days=90)).isoformat())
        self.assertEqual(r["end_exclusive"], cal["holdout"].isoformat())
        self.assertEqual(r["eligible"], sum(x["eligible"] for x in self.bands.values()))
        self.assertEqual(r["rankings_checked"], 3 * r["eligible"])
        self.assertEqual(r["scores_checked"], 3 * r["overall"]["buyers"])
        self.assertEqual(r["gpu_check"]["buyers"], r["overall"]["buyers"])
        self.assertEqual(r["gpu_check"]["labels"], r["overall"]["items"]["labels"])
        for name, counts in self.bands.items():
            self.assertEqual(r["segments"][name]["buyers"], counts["buyers"])
            self.assertEqual(r["segments"][name]["items"]["labels"], counts["distinct_items"])

    def test_week_and_recency_metrics_reconcile_with_days_8_and_9(self):
        r = self.result
        for week, methods in zip(self.previous, (("B0", "B1"), ("B1", "B2")), strict=True):
            self.assertEqual(week["week_start"], r["week_start"])
            for key in ("purchase_rate", "catalog_size", "eligible"):
                self.assertEqual(r[key], week["overall"]["B1"][key])
            for segment in ("overall", "1-7", "8-30", "31-90"):
                expected = week["overall"] if segment == "overall" else week["segments"][segment]
                actual = r["overall"] if segment == "overall" else r["segments"][segment]
                self.assertEqual(actual["buyers"], expected["buyers"])
                for method in methods:
                    for key in ("MAP@12", "HitRate@12", "Recall@200"):
                        self.assertAlmostEqual(actual[method][key], expected[method][key], delta=1e-12)
                if "B2" in methods:
                    for key in ("both", "only_B1", "only_B2", "neither", "labels", "net_items"):
                        self.assertEqual(actual["items"][key], expected["items"][key])
        for key in ("source_items", "directed_links"):
            self.assertEqual(r[key], self.previous[-1][key])

    def test_item_denominators_and_buyer_weighting_reconcile(self):
        total = self.result["overall"]
        groups = list(self.result["segments"].values())
        for row in [total, *groups]:
            counts = row["items"]
            self.assertEqual(sum(counts[k] for k in ("both", "only_B1", "only_B2", "neither")),
                             counts["labels"])
            for method in ("B1", "B2"):
                found = counts["both"] + counts[f"only_{method}"]
                self.assertAlmostEqual(row[f"pooled_{method}"], found / counts["labels"])
        for key, count in total["items"].items():
            self.assertEqual(count, sum(g["items"][key] for g in groups))
        for method in ("B0", "B1", "B2"):
            recovered = sum(g[method]["Recall@200"] * g["buyers"] for g in groups)
            self.assertAlmostEqual(total[method]["Recall@200"], recovered / total["buyers"])
        self.assertLessEqual(self.result["labels_outside_catalog"], total["items"]["neither"])


if __name__ == "__main__":
    unittest.main()
