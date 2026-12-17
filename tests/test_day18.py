"""Check validation cutoffs, label perturbations and exact archived model inputs."""

import json
import unittest
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb
import lightgbm as lgb

from scripts.build_day18_notebook import build
from src import day16, day17, day18
from src.protocol import load_config
from tests.ranking_fixture import ValidationFixture


class BoundaryTests(unittest.TestCase):
    def test_both_half_open_windows_and_all_recency_boundaries(self):
        config = load_config()
        t = config["calendar"]["validation"][0]
        # The daily shopper covers all dates. All repeated purchases count once.
        rows = [("daily", "a", t + timedelta(days=i)) for i in range(-90, 7)]
        for age in (1, 7, 8, 30, 31, 90, 91):
            rows.extend([(str(age), "b", t - timedelta(days=age)),
                         (str(age), "b", t), (str(age), "b", t)])
        rows.extend([("cold", "c", t), ("idle", "c", t - timedelta(days=1)),
                     ("90", "late", t + timedelta(days=6)),
                     ("90", "excluded", t + timedelta(days=7))])
        with TemporaryDirectory() as tmp, duckdb.connect() as db:
            root = Path(tmp)
            (root / "development").mkdir()
            (root / "sealed").mkdir()
            (root / "sealed/transactions.parquet").write_bytes(b"never read")
            db.execute("CREATE TABLE raw(customer_id VARCHAR, article_id VARCHAR, t_dat DATE)")
            db.executemany("INSERT INTO raw VALUES (?, ?, ?)", rows)
            db.sql("SELECT *, 1.0 AS price FROM raw").write_parquet(
                str(root / "development/transactions.parquet"))
            db.execute("DROP TABLE raw")
            recency, labels, row = day18.isolate(db, root, t, config)
            self.assertEqual(db.execute("SHOW TABLES").fetchall(), [("development",)])
            self.assertEqual((row["eligible"], row["buyers"], row["all_buyers"]), (8, 7, 9))
            self.assertEqual(row["purchase_labels"], 8)
            self.assertEqual(labels["90"], {"b", "late"})
            self.assertNotIn("91", recency)
            self.assertNotIn("idle", labels)
            self.assertNotIn("cold", labels)
            history = {u: ["a" if u == "daily" else "b"] for u in recency}
            groups = day18.group_counts(recency, labels, history)
            self.assertEqual([groups[g]["buyers"] for g in ("1-7", "8-30", "31-90")], [3, 2, 2])
            self.assertEqual(groups["31-90"]["repeat_items"], 2)

    def test_nonvalidation_cutoffs_are_rejected_before_reading(self):
        config = load_config()
        cal = config["calendar"]
        for t in [*cal["train"], cal["holdout"]]:
            with self.assertRaisesRegex(ValueError, "validation cutoff"):
                day18.isolate(None, None, t, config)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            day18.audit_week(None, None, None, cal["validation"][0],
                             {"week_start": cal["holdout"].isoformat()}, None, config, {})

    def test_private_builder_attaches_only_three_sources_and_requires_gpu(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            build("owner", dest)
            meta = json.loads((dest / "kernel-metadata.json").read_bytes())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"] or meta["competition_sources"]
                             or meta["dataset_sources"])
            self.assertEqual(meta["kernel_sources"], [f"owner/hm-personalization-day-{n}"
                                                      for n in ("02", "12", "14")])
            code = (dest / meta["code_file"]).read_text(encoding="utf-8")
            self.assertIn("verify_gpu=True", code)


class IsolatedReplayTests(ValidationFixture, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.lock = day16.verify()
        cls.ranker = lgb.Booster(model_file=str(cls.day14 / "L3.txt"))
        cls.day12 = cls.base / "candidates"
        manifest = json.loads((cls.day12 / "candidate_audit.json").read_bytes())
        cls.meta = [w for w in manifest["weeks"] if w["split"] == "validation"]

    def replay(self, db, source, cutoff, meta):
        return day18.audit_week(db, source, self.day12, cutoff, meta, self.ranker,
                                self.config, self.lock)

    def test_all_three_isolated_weeks_match_live_day17_pipeline(self):
        cal = self.config["calendar"]
        with duckdb.connect() as db, duckdb.connect() as baseline:
            day17.validation_tables(baseline, self.base, cal)
            for t, meta in zip(cal["validation"], self.meta, strict=True):
                old = day17.score_week(baseline, t, self.ranker, self.config, self.lock)
                fresh = self.replay(db, self.base, t, meta)
                self.assertEqual(fresh["overall"], old["overall"])
                self.assertEqual(fresh["H_minus_B0"], json.loads(json.dumps(old["H_minus_B0"])))
                self.assertEqual(fresh["zero_match_buyers"], 1)
                self.assertEqual(fresh["candidate_rows"], meta["rows"])
                self.assertEqual(fresh["labels_outside_pool"],
                                 meta["purchase_labels"] - meta["positive_rows"])

    def test_label_edits_change_truth_but_still_match_saved_features_and_full_orders(self):
        t = self.last
        changed = self.root / "changed"
        (changed / "development").mkdir(parents=True)
        with duckdb.connect() as db:
            db.read_parquet(str(self.base / "development/transactions.parquet")).create_view("raw")
            db.sql("""
                SELECT * FROM raw
                UNION ALL SELECT 'daily', 'new-label', ?::DATE, 9999.0
                UNION ALL SELECT 'cold', 'new-label', ?::DATE, 9999.0
            """, params=[t, t]).write_parquet(str(changed / "development/transactions.parquet"))
            before = self.replay(db, self.base, t, self.meta[-1])
            after = self.replay(db, changed, t, self.meta[-1])
        for key in ("eligible", "buyers", "candidate_rows"):
            self.assertEqual(before[key], after[key])
        for key in ("purchase_labels", "labels_outside_catalog", "outside_buyers"):
            self.assertEqual(after[key], before[key] + 1)
        self.assertLess(after["overall"]["H"]["Recall@200"], before["overall"]["H"]["Recall@200"])

    def test_detects_single_feature_drift_and_permuted_candidates(self):
        meta = self.meta[-1]
        with duckdb.connect() as db:
            saved = list(day18.batches(db, self.day12, meta, self.config, split="validation"))
            for key, message in (("features", "input cells"), ("articles", "candidate keys")):
                batches = deepcopy(saved)
                if key == "features":
                    batches[0].features[0, 0] += 1
                else:
                    batches[0].articles[:2] = batches[0].articles[1::-1].copy()
                with (self.subTest(key=key), patch("src.day18.batches", return_value=batches),
                      self.assertRaisesRegex(ValueError, message)):
                    self.replay(db, self.base, self.last, meta)


class PublicAuditTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((day16.ROOT / "reports/day-18/audit.json").read_bytes())

    def test_totals_match_previous_reports_and_holdout_stays_closed(self):
        totals = day18.verify_report(self.report)
        # All buyers, including those outside eligibility, from the Day 4 outcomes report.
        self.assertEqual([r["all_buyers"] for r in self.report["weeks"]], [80253, 75822, 72019])
        self.assertEqual(totals["eligible"], 1612895)
        self.assertEqual(totals["buyers"], 168996)
        self.assertEqual(totals["zero_match_buyers"], 99284)
        self.assertEqual(totals["candidate_rows"], 168996 * 200)
        self.assertEqual(totals["purchase_labels"], 534379)
        self.assertEqual(self.report["sort_device"], "Tesla T4")
        with self.assertRaisesRegex(PermissionError, "catalog_coverage"):
            day16.verify(require_test_ready=True)

    def test_detects_calendar_denominator_and_interval_drift(self):
        for keys, bad in [
            (("last_history_date",), "2020-08-26"),
            (("label_end_exclusive",), "2020-09-17"),
            (("groups", "1-7", "eligible"), 0),
            (("zero_match_buyers",), 0),
            (("labels_outside_pool",), 0),
            (("H_minus_B0", "map_delta_ci", 1), 0.023),
            (("overall", "H", "coverage"), 1.0),
        ]:
            report = deepcopy(self.report)
            row = report["weeks"][0]
            for key in keys[:-1]:
                row = row[key]
            row[keys[-1]] = bad
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                day18.verify_report(report)

    def test_denominator_example_averages_weeks_and_changes_no_hit_counts(self):
        def week(buyers, missed, hits):
            return {"zero_match_buyers": missed,
                    "overall": {"L": {"buyers": buyers, "HitRate@12": hits / buyers}}}

        actual, biased = day18.denominator_check([week(10, 6, 2), week(20, 10, 4)])
        self.assertAlmostEqual(actual, .2)
        self.assertAlmostEqual(biased, .45)
        with self.assertRaises(ValueError):
            day18.denominator_check([week(10, 9, 2)])
        actual, biased = day18.denominator_check(self.report["weeks"])
        self.assertAlmostEqual(actual, 0.12598977077)
        self.assertAlmostEqual(biased, 0.30565062505)
