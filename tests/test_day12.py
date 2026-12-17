"""Synthetic round trips and leakage checks for the private B2 partitions."""

import json
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb
import numpy as np

from scripts.build_day12_notebook import FILES, build
from src import day03, day04, day12
from src.candidate_features import FEATURES, build_week, feature_batch
from src.protocol import load_config


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.t = self.config["calendar"]["validation"][0]
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute("""
            CREATE TABLE development(customer_id VARCHAR, article_id VARCHAR,
                                     t_dat DATE, price DOUBLE)
        """)
        self.events([
            ("a", "old", -91, 999), ("a", "001", -90, 10), ("a", "001", -5, 20),
            ("a", "001", -5, 20), ("a", "002", -1, 30),
            ("b", "001", -10, 15), ("b", "003", -10, 10),
            ("c", "001", -20, 15), ("c", "003", -20, 10),
            ("d", "004", -7, 8), ("d", "004", -7, 8), ("d", "005", -8, 3),
            ("e", "004", -1, 12), ("a", "future", 0, 800),
        ])

    def events(self, rows):
        self.db.executemany("INSERT INTO development VALUES (?, ?, ?, ?)", [
            (u, item, self.t + timedelta(days=offset), price) for u, item, offset, price in rows
        ])

    def test_source_ranks_count_purchase_days_and_protect_leading_zeros(self):
        week = build_week(self.db, self.t, ["a"], self.config)
        batch = feature_batch(week, ["a"])
        self.assertEqual(week.rankings["a"], ["002", "001", "004", "003"])
        self.assertEqual(list(batch["article_id"]), week.rankings["a"])
        self.assertEqual(set(batch), {"customer_id", "article_id", "b2_rank", *FEATURES})
        self.assertEqual(len(FEATURES), len(set(FEATURES)))
        for name, expected in {
            "b2_rank": [1, 2, 3, 4], "repeat_rank": [1, 2, 0, 0],
            "popular_rank": [3, 2, 1, 0], "copurchase_rank": [0, 0, 0, 1],
            "pair_days_90d": [1, 2, 0, 0], "pair_recency_days": [1, 5, 0, 0],
            "buyer_days_90d": [3] * 4, "buyer_recency_days": [1] * 4,
            "buyers_7d": [1, 1, 2, 0], "buyers_90d": [1, 3, 2, 2],
            "item_recency_days": [1, 5, 1, 10],
        }.items():
            self.assertEqual(batch[name].tolist(), expected, name)
        # Four raw transactions on three dates cost 20 on average. Article 001
        # averages 16 across all five transactions, including two other shoppers.
        np.testing.assert_allclose(batch["price_gap"], [10, 4, 20 - 28 / 3, 10], rtol=1e-6)

    def test_future_events_and_new_shoppers_leave_eligibility_features_and_order_unchanged(self):
        def snapshot():
            week = build_week(self.db, self.t, ["a", "d"], self.config)
            return week, feature_batch(week, ["a", "d"])

        original, before = snapshot()
        self.events([("a", "003", 0, 9999), ("new", "005", 0, 100),
                     ("b", "005", 1, 0), ("b", "001", 1, 900),
                     ("c", "005", 6, 0), ("c", "001", 6, 900)])
        changed, after = snapshot()
        self.assertEqual(original.history, changed.history)
        self.assertEqual(original.recency, changed.recency)
        self.assertEqual(original.rankings, changed.rankings)
        self.assertEqual(before.keys(), after.keys())
        for key, values in before.items():
            np.testing.assert_array_equal(values, after[key], err_msg=key)

    def test_subset_and_batch_size_cannot_change_a_buyers_features(self):
        subset = build_week(self.db, self.t, ["a"], self.config)
        together = build_week(self.db, self.t, ["a", "d"], self.config)
        expected = feature_batch(subset, ["a"])
        actual = feature_batch(together, ["d", "a"])
        for name in expected:
            np.testing.assert_array_equal(expected[name], actual[name][actual["customer_id"] == "a"])

    def test_long_history_does_not_write_a_201st_candidate(self):
        self.events([("long", f"{i:04d}", -3, 1) for i in range(205)])
        week = build_week(self.db, self.t, ["long"], self.config)
        data = feature_batch(week, ["long"])
        self.assertEqual(data["article_id"].tolist(), [f"{i:04d}" for i in range(200)])
        self.assertEqual(data["repeat_rank"].tolist(), list(range(1, 201)))
        self.assertEqual(data["buyer_days_90d"].tolist(), [1] * 200)

    def test_source_ranks_are_independent_when_an_item_has_two_sources(self):
        self.events([("other", "003", -1, 9)])
        week = build_week(self.db, self.t, ["a"], self.config)
        data = feature_batch(week, ["a"])
        self.assertEqual(data["article_id"].tolist().count("003"), 1)
        i = data["article_id"].tolist().index("003")
        self.assertEqual(data["popular_rank"][i], 4)
        self.assertEqual(data["copurchase_rank"][i], 1)

    def test_duplicate_customer_or_article_and_ineligible_buyer_are_rejected(self):
        for users in (["a", "a"], [], ["unknown"]):
            with self.subTest(users=users), self.assertRaises(ValueError):
                build_week(self.db, self.t, users, self.config)
        with patch("src.candidate_features.merge_candidates", return_value=["001", "001"]):
            with self.assertRaisesRegex(ValueError, "duplicate candidate"):
                build_week(self.db, self.t, ["a"], self.config)

    def test_calendar_and_batch_guards_precede_data_access(self):
        cal = self.config["calendar"]
        for split, start in (("validation", cal["holdout"]), ("train", self.t),
                             ("validation", cal["train"][0]), ("holdout", cal["holdout"])):
            with self.assertRaisesRegex(ValueError, "development"):
                day12.write_week(None, None, start, split, self.config)
        for key, bad in (("buyers_per_batch", 0), ("pool", "C3")):
            cfg = load_config()
            cfg["candidate_week"][key] = bad
            with self.assertRaisesRegex(ValueError, "B2"):
                day12.write_week(None, None, self.t, "validation", cfg)


class PartitionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = load_config()
        self.cfg["candidate_week"]["buyers_per_batch"] = 1
        cal = self.cfg["calendar"]
        self.first = cal["train"][0]
        self.last = cal["validation"][-1]
        start = self.first - timedelta(days=91)
        self.rows = [
            ("daily", "0001", start + timedelta(days=i), 1.0)
            for i in range((cal["holdout"] - start).days)
        ] + [
            ("too-old", "0002", start, 8.0), ("boundary", "0003", start + timedelta(days=1), 9.0),
            ("second", "0002", self.first - timedelta(days=1), 2.0),
            ("second", "0002", self.first, 2.0),
            ("second", "missing-item", self.last, 70.0),
            ("silent", "0004", self.last - timedelta(days=1), 4.0),
        ]

    def pipeline(self, name):
        root = self.root / name
        (root / "development").mkdir(parents=True)
        (root / "sealed").mkdir()
        (root / "sealed" / "transactions.parquet").write_bytes(b"reserved")
        with duckdb.connect() as db:
            db.execute("""CREATE TABLE raw(
                customer_id VARCHAR, article_id VARCHAR, t_dat DATE, price DOUBLE
            )""")
            db.executemany("INSERT INTO raw VALUES (?, ?, ?, ?)", self.rows)
            db.table("raw").write_parquet(str(root / "development/transactions.parquet"))
        day03.prepare(root, root / "snapshots")
        day04.prepare(root, root / "snapshots", root / "outcomes")
        with patch("src.day12.load_config", return_value=self.cfg):
            report = day12.prepare(root, root / "outcomes", root / "result")
        return root / "result", report

    def test_all_partitions_preserve_keys_groups_and_zero_hit_buyers(self):
        dest, report = self.pipeline("original")
        self.assertEqual(report, json.loads((dest / "candidate_audit.json").read_text()))
        self.assertEqual(len(report["weeks"]), 7)
        self.assertEqual(report["weeks"][-1]["zero_hit_groups"], 1)
        self.assertEqual(report["weeks"][-1]["purchase_labels"], 2)
        self.assertEqual(report["weeks"][-1]["positive_rows"], 1)
        self.assertEqual(report["weeks"][-1]["B2"]["Recall@200"], .5)
        files = sorted(dest.rglob("*.parquet"))
        self.assertEqual(len(files), report["totals"]["buyers"])
        with duckdb.connect() as db:
            db.read_parquet([str(f) for f in files]).create_view("saved")
            n, keys, latest = db.execute("""
                SELECT count(*), count(DISTINCT (customer_id, week_start, article_id)),
                       max(week_start) FROM saved
            """).fetchone()
            self.assertEqual((n, latest), (keys, self.last))
            self.assertEqual(n, report["totals"]["rows"])
            self.assertEqual(db.execute("""
                SELECT DISTINCT customer_id FROM saved ORDER BY 1
            """).fetchall(), [("daily",), ("second",)])
        with self.assertRaises(FileExistsError):
            day12.prepare(None, None, dest)

    def test_label_mutation_changes_only_target_in_the_last_partition(self):
        before, _ = self.pipeline("before")
        self.rows += [("second", "0004", self.last + timedelta(days=6), 9000.0)] * 2
        after, _ = self.pipeline("after")
        with duckdb.connect() as db:
            def last(folder):
                parts = folder / "candidate_week" / "validation" / self.last.isoformat()
                return db.read_parquet(str(parts / "*.parquet")).order("customer_id, b2_rank")

            a, b = last(before), last(after)
            self.assertEqual(a.project("* EXCLUDE (target)").fetchall(),
                             b.project("* EXCLUDE (target)").fetchall())
            self.assertEqual(a.aggregate("sum(target)").fetchone()[0] + 1,
                             b.aggregate("sum(target)").fetchone()[0])

    def test_failure_does_not_publish_an_incomplete_run(self):
        with patch("src.day12.write_batch", side_effect=ValueError("write failed")):
            with self.assertRaisesRegex(ValueError, "write failed"):
                self.pipeline("broken")
        self.assertFalse((self.root / "broken/result").exists())

    def test_readback_detects_corruption_before_the_next_batch(self):
        path = self.root / "part.parquet"
        data = {"article_id": np.array(["001", "002"], dtype=object),
                "target": np.array([0, 1], dtype=np.uint8)}
        with duckdb.connect() as db:
            original = db.read_parquet

            class CorruptReader:
                register = db.register
                unregister = db.unregister
                sql = db.sql

                def read_parquet(self, file):
                    return original(file).project("week_start, article_id, 1 - target AS target")

            with self.assertRaisesRegex(ValueError, "changed target"):
                day12.write_batch(CorruptReader(), path, self.first, data)

    def test_kaggle_uses_private_day_2_and_4_inputs_and_requires_gpu(self):
        build("owner", self.root)
        meta = json.loads((self.root / "kernel-metadata.json").read_text())
        self.assertTrue(meta["is_private"] and meta["enable_gpu"])
        self.assertFalse(meta["enable_internet"])
        self.assertEqual(meta["kernel_sources"], [
            "owner/hm-personalization-day-02", "owner/hm-personalization-day-04",
        ])
        self.assertIn("sql/07_candidate_features.sql", FILES)
        self.assertIn("src/candidate_features.py", FILES)
        cells = json.loads((self.root / meta["code_file"]).read_text())["cells"]
        self.assertIn("from src.day12 import prepare", "".join(cells[-1]["source"]))
        self.assertIn("verify_gpu=True", "".join(cells[-1]["source"]))


class PublishedCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def read(path):
            return json.loads((Path(__file__).resolve().parents[1] / "reports" / path)
                              .read_text(encoding="utf-8"))

        cls.audit = read("day-12/candidate_audit.json")
        cls.retrieval = read("day-11/retrieval.json")
        cls.counts = read("day-06/behavior_summary.json")["counts"]
        cls.config = load_config()

    def test_schema_dates_and_selected_pool(self):
        audit = self.audit
        self.assertEqual(audit["features"], list(FEATURES))
        self.assertFalse({"customer_id", "article_id", "week_start", "b2_rank", "target"}
                         .intersection(FEATURES))
        self.assertEqual(audit["settings"], self.config["candidate_week"])
        self.assertEqual(audit["settings"]["pool"], self.retrieval["selected_pool"])
        self.assertEqual([(w["split"], w["week_start"]) for w in audit["weeks"]], [
            (split, t.isoformat()) for split in ("train", "validation")
            for t in self.config["calendar"][split]
        ])
        for field in ("customer_id", "article_id", "2020-09-16"):
            self.assertNotIn(field, json.dumps(audit))

    def test_batches_cover_all_buyers_including_unmatched_groups(self):
        batch = self.audit["settings"]["buyers_per_batch"]
        k = self.config["ranking"]["candidate_k"]
        for w in self.audit["weeks"]:
            counts = [r for r in self.counts if r["week_start"] == w["week_start"]]
            self.assertEqual(w["buyers"], sum(r["buyers"] for r in counts))
            self.assertEqual(w["B2"]["eligible"], sum(r["eligible"] for r in counts))
            self.assertEqual(w["purchase_labels"], sum(r["distinct_items"] for r in counts))
            self.assertEqual(w["candidate_range"], [k, k])
            self.assertEqual(w["rows"], w["buyers"] * k)
            self.assertEqual(w["parts"], (w["buyers"] + batch - 1) // batch)
            self.assertEqual(w["buyers"], w["B2"]["buyers"])
            self.assertEqual(w["buyers"], w["gpu_check"]["verified_buyers"])
            self.assertGreater(w["zero_hit_groups"], 0)
            self.assertEqual(w["buyers"], w["mixed_groups"] + w["zero_hit_groups"]
                             + w["all_positive_groups"])
            self.assertGreaterEqual(w["positive_rows"], w["mixed_groups"])
            self.assertLessEqual(w["positive_rows"], w["purchase_labels"])
            self.assertGreater(w["bytes"], 0)
        for key, total in self.audit["totals"].items():
            self.assertEqual(total, sum(w[key] for w in self.audit["weeks"]))

    def test_validation_reproduces_day11_b2_counts_and_all_metrics(self):
        weeks = [w for w in self.audit["weeks"] if w["split"] == "validation"]
        for current, prior in zip(weeks, self.retrieval["weeks"], strict=True):
            self.assertEqual(current["week_start"], prior["week_start"])
            self.assertEqual(current["B2"], prior["overall"]["B2"])
            items = prior["overall"]["items"]
            self.assertEqual(current["positive_rows"], items["kept"] + items["lost"])
