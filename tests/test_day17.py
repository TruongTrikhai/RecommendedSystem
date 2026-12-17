"""Regression checks for the SQL-to-report validation replay."""

import json
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb

from scripts.build_day17_notebook import FILES, build
from src import day16, day17, validation_report
from src.model_identity import model_digest
from tests.ranking_fixture import ValidationFixture


class ValidationOnlyTests(unittest.TestCase):
    def test_identical_score_sets_give_all_six_zeros(self):
        inference = day16.verify()["inference"]
        self.assertEqual(day17.identical_scores(inference), {
            "map_delta": 0, "map_delta_ci": (0, 0), "hit_delta": 0, "hit_delta_ci": (0, 0),
        })
        for field in ("map_delta", "hit_delta_ci"):
            changed = day17.identical_scores(inference)
            changed[field] = 1e-14 if field == "map_delta" else (-1e-14, 0)
            with patch("src.day17.paired_intervals", return_value=changed):
                with self.assertRaisesRegex(ValueError, "exact zero"):
                    day17.identical_scores(inference)

    def test_no_split_override_or_nonvalidation_week(self):
        config = day17.load_config()
        cal = config["calendar"]
        for t in [*cal["train"], cal["holdout"]]:
            with self.assertRaisesRegex(ValueError, "validation weeks"):
                day17.score_week(None, t, None, config, None)
        cal["validation"].append(cal["holdout"])
        with self.assertRaisesRegex(ValueError, "before the holdout"):
            day17.validation_tables(None, None, cal)
        argv = ["day17", "--day02", "a", "--day14", "b", "--split", "test"]
        with patch("sys.argv", argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            day17.main()

    def test_wrong_model_rejected_before_transactions_and_no_overwrite(self):
        with TemporaryDirectory() as tmp, patch("src.day17.development_transactions") as read:
            root = Path(tmp)
            (root / "L3.txt").write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "checksum"):
                day17.prepare(root, root, root / "out")
            self.assertFalse((root / "out").exists())
            with self.assertRaises(FileExistsError):
                day17.prepare(root, root, root)
            read.assert_not_called()

    def test_private_gpu_notebook_bundles_original_text_for_lock_verification(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            build("owner", dest)
            meta = json.loads((dest / "kernel-metadata.json").read_bytes())
            self.assertTrue(meta["enable_gpu"] and meta["is_private"])
            self.assertFalse(meta["enable_internet"] or meta["dataset_sources"]
                             or meta["competition_sources"])
            self.assertEqual(meta["kernel_sources"], ["owner/hm-personalization-day-02",
                                                      "owner/hm-personalization-day-14"])
            cells = json.loads((dest / meta["code_file"]).read_bytes())["cells"]
            code = "".join("".join(c["source"]) for c in cells)
            self.assertIn("verify_gpu=True", code)
            self.assertIn('upstream("02", "development/transactions.parquet")', code)
            self.assertIn('upstream("14", "L3.txt")', code)
            self.assertTrue(set(day16.INPUTS) <= set(FILES))
            for filename in ("frozen.json", *day16.INPUTS):
                source = (day16.ROOT / filename).read_text(encoding="utf-8")
                self.assertIn(f"file.write_text({source!r}, encoding='utf-8')", code)


class ReplayTests(ValidationFixture, unittest.TestCase):
    def test_private_pipeline_matches_an_independent_partitioned_run(self):
        # Use a tiny trained model, the fixture's routing, and its Day 15 reference.
        # The real public lock and private weight check are exercised separately.
        root = self.root / "public"
        reference = root / day16.EVIDENCE["replay"]
        reference.parent.mkdir(parents=True)
        reference.write_text(json.dumps(self.result), encoding="utf-8")
        copyfile(day16.ROOT / "frozen.json", root / "frozen.json")
        lock = day16.verify()
        lock["policy"] = self.result["policy"]
        lock["ranker"].update(rounds=6, sha256=model_digest(self.day14 / "L3.txt"))
        output = self.root / "validation"
        with (patch("src.day17.ROOT", root),
              patch("src.day17.day16.verify", return_value=lock) as verify,
              patch("src.day17.load_config", return_value=self.config)):
            report = day17.prepare(self.base, self.day14, output)
        verify.assert_called_once_with(model_path=self.day14 / "L3.txt")
        saved = json.loads((output / "validation.json").read_bytes())
        self.assertEqual(saved, json.loads(json.dumps(report)))
        self.assertEqual(saved["split"], "validation")
        self.assertEqual([w["week_start"] for w in saved["weeks"]],
                         [t.isoformat() for t in self.config["calendar"]["validation"]])
        for row, old in zip(saved["weeks"], self.result["weeks"], strict=True):
            self.assertEqual(row["unmatched_scored_zero"], 1)
            self.assertEqual(row["overall"]["H"]["buyers"], 4)
            self.assertEqual(row["overall"]["H"], old["overall"]["H"])
            self.assertEqual(row["H_minus_B0"]["hit_delta_ci"], [0, 0])
        self.assertAlmostEqual(saved["weeks"][0]["H_minus_B0"]["map_delta"], 0.25)
        for private in ("buyer-0-45", "daily", "customer_id", "article_id"):
            self.assertNotIn(private, json.dumps(report))

    def test_missing_development_day_fails_and_future_rows_cannot_change_cohort(self):
        start = self.config["calendar"]["holdout"]
        with duckdb.connect() as db:
            db.execute("CREATE TABLE events(customer_id VARCHAR, article_id VARCHAR, "
                       "t_dat DATE, price DOUBLE)")
            db.executemany("INSERT INTO events VALUES (?, ?, ?, ?)",
                           self.rows + [("daily", "future", start, 1.)])
            for name, clause in (("future", "true"), ("missing", "t_dat <> ?::DATE")):
                root = self.root / name
                (root / "development").mkdir(parents=True)
                (root / "sealed").mkdir()
                (root / "sealed/transactions.parquet").write_bytes(b"must not open")
                params = [] if name == "future" else [self.last]
                db.sql("SELECT * FROM events WHERE " + clause, params=params).write_parquet(
                    str(root / "development/transactions.parquet"))
        with duckdb.connect() as db:
            day17.validation_tables(db, self.root / "future", self.config["calendar"])
            self.assertEqual(db.execute("SELECT DISTINCT split FROM weekly_outcomes").fetchall(),
                             [("validation",)])
            self.assertLess(db.execute("SELECT max(t_dat) FROM development").fetchone()[0], start)
            self.assertEqual(db.execute("SELECT count(*) FROM weekly_items "
                                        "WHERE article_id='future'").fetchone()[0], 0)
        with duckdb.connect() as db, self.assertRaisesRegex(ValueError, "Incomplete validation"):
            day17.validation_tables(db, self.root / "missing", self.config["calendar"])

    def test_replay_rejects_a_changed_denominator_or_segment(self):
        original = self.result["weeks"][0]
        for key in ("overall", "segments"):
            row = deepcopy(original)
            if key == "overall":
                row["overall"]["H"]["buyers"] -= 1
            else:
                row["segments"]["31-90"]["H"]["MAP@12"] += 0.01
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "differs from Day 15"):
                day17.compare_week(row, original)


class PublishedReportTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((validation_report.REPORT / "validation.json").read_bytes())

    def test_exact_report_from_public_aggregates(self):
        saved = (validation_report.REPORT / "replay.md").read_text(encoding="utf-8")
        self.assertEqual(validation_report.render(self.report), saved)
        weeks = self.report["weeks"]
        self.assertEqual(sum(w["overall"]["H"]["buyers"] for w in weeks), 168996)
        self.assertEqual(sum(w["unmatched_scored_zero"] for w in weeks), 99284)
        self.assertFalse(self.report["policy_check"]["validation_passed"])

    def test_control_and_interval_drift_are_detected(self):
        for keys, value in [
            (("identical_scores", "map_delta_ci"), [0, 1e-14]),
            (("weeks", 0, "H_minus_B0", "hit_delta_ci"), [0.1, -0.1]),
            (("weeks", 1, "H_minus_B0", "map_delta"), 0),
            (("weeks", 2, "gpu_check", "H", "verified_buyers"), 1),
            (("inference", "seed"), 41),
            (("split",), "holdout"),
        ]:
            data = row = deepcopy(self.report)
            for k in keys[:-1]:
                row = row[k]
            row[keys[-1]] = value
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                validation_report.validate(data)

    def test_rerun_allows_timing_changes_and_rejects_different_bounds(self):
        rerun = deepcopy(self.report)
        rerun["total_seconds"] += 10
        validation_report.check_rerun(rerun, self.report)
        rerun["weeks"][0]["H_minus_B0"]["map_delta_ci"][1] += 0.0001
        with self.assertRaisesRegex(ValueError, "intervals changed"):
            validation_report.check_rerun(rerun, self.report)
