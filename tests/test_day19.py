"""Check the amendment, single-attempt controls and scoring with synthetic data only."""

import json
import unittest
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb
import lightgbm as lgb

from scripts.build_day19_notebook import build
from src import coverage_probe as probe
from src import day16, day17, day19
from src.model_identity import model_digest
from tests.ranking_fixture import ValidationFixture


class GateTests(unittest.TestCase):
    def test_a_published_result_blocks_any_new_attempt(self):
        with TemporaryDirectory() as tmp, patch("src.day19.REPORT", Path(tmp)):
            (Path(tmp) / "metrics.json").write_text("{}")
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                day19.available()

    def test_modified_revision_is_rejected(self):
        with TemporaryDirectory() as tmp, patch("src.day19.REVISION", Path(tmp) / "changed"):
            lock = day19.amendment()
            lock["policy"]["max_protected"] = 4
            day19.REVISION.write_text(json.dumps(lock, indent=2) + "\n")
            with self.assertRaisesRegex(ValueError, "R2 decision"):
                day19.verify_revision()

    def test_invalid_amendment_blocks_every_private_read_and_write(self):
        with (TemporaryDirectory() as tmp,
              patch("src.day19.REVISION", Path(tmp) / "invalid.json"),
              patch("src.day19.REPORT", Path(tmp)),
              patch("src.day19.lgb.Booster") as model,
              patch("src.day19.duckdb.connect") as connect,
              patch("src.day16.model_digest") as digest):
            with patch("src.day19.amendment", return_value={}):
                with self.assertRaises(FileNotFoundError):
                    day19.prepare(Path(tmp), Path(tmp), Path(tmp) / "never")
            model.assert_not_called()
            connect.assert_not_called()
            digest.assert_not_called()
            self.assertFalse((Path(tmp) / "never").exists())

    def test_blocked_report_distinguishes_missing_estimates_from_zero(self):
        actual = json.loads((day19.REPORT / "original_gate.json").read_bytes())
        self.assertEqual(actual, day19.blocked_record())
        self.assertEqual((actual["status"], actual["evaluations"]), ("blocked", 0))
        self.assertEqual(actual["validation"]["blockers"], ["catalog_coverage"])
        self.assertEqual(actual["decision"], "investigate")
        for field in ("buyers", "overall", "segments", "H_minus_B0", "L_minus_B2"):
            self.assertIsNone(actual[field])

    def test_notebook_does_not_package_test_runner(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            build("owner", dest)
            metadata = json.loads((dest / "kernel-metadata.json").read_bytes())
            self.assertTrue(metadata["is_private"] and metadata["enable_gpu"])
            self.assertFalse(metadata["enable_internet"] or metadata["competition_sources"]
                             or metadata["dataset_sources"])
            self.assertEqual(metadata["kernel_sources"], ["owner/hm-personalization-day-02",
                                                          "owner/hm-personalization-day-14"])
            code = (dest / metadata["code_file"]).read_text(encoding="utf-8")
            self.assertIn("from src.coverage_probe import prepare", code)
            self.assertIn("verify_gpu=True", code)
            self.assertNotIn("def run_test(", code)
            self.assertNotIn("private_scores", code)

    def test_no_train_or_test_replay(self):
        config = day19.load_config()
        cal = config["calendar"]
        for t in [*cal["train"], cal["holdout"]]:
            with self.assertRaisesRegex(ValueError, "validation week"):
                probe.replay_week(None, t, None, config, None, {"week_start": t.isoformat()})


class RepeatTests(unittest.TestCase):
    def test_history_order_breaks_popularity_ties_and_preserves_full_pool(self):
        ranking = list("abcdefgh")
        history = list("hgfec")
        buyers = dict(h=3, g=3, f=9, e=6, c=1)
        # Only the four most recent past items qualify. A tie favors h, then g.
        self.assertEqual(probe.protect_repeats(ranking, history, buyers, 1, 4), list("abchdefg"))
        self.assertEqual(probe.protect_repeats(ranking, history, buyers, 2, 4), list("abghcdef"))
        self.assertEqual(probe.protect_repeats(ranking, history, buyers, 4, 4), list("efghabcd"))
        self.assertEqual(ranking, list("abcdefgh"))

    def test_short_lists_and_items_already_shown_need_no_replacement(self):
        for ranked, history in [(["x"], ["x"]), (list("xabc"), ["x"]), (list("xabc"), [])]:
            self.assertEqual(probe.protect_repeats(ranked, history, {"x": 1}, 2, 2), ranked)
        with self.assertRaises(ValueError):
            probe.protect_repeats(["a", "a"], [], {}, 1, 2)
        with self.assertRaises(ValueError):
            probe.protect_repeats(["a"], ["b"], {"b": 1}, 1, 2)

    def test_added_catalog_articles_do_not_count_duplicate_displays_twice(self):
        from src.metrics import BuyerScore

        miss, hit = BuyerScore(0, 0, False), BuyerScore(1, 1, True)
        result = probe.changes({"a": ["x"], "b": ["y"]}, {"a": ["z"], "b": ["z"]},
                               [(hit, miss), (miss, hit)], 1)
        self.assertEqual(result, {"changed_buyers": 2, "promoted_slots": 2, "catalog_added": 1,
                                  "catalog_lost": 2, "gained_hits": 1, "lost_hits": 1})


class SyntheticScoringTests(ValidationFixture, unittest.TestCase):
    def test_validation_replay_leaves_frozen_results_unchanged(self):
        lock = day16.verify()
        model = lgb.Booster(model_file=str(self.day14 / "L3.txt"))
        with duckdb.connect() as db:
            day17.validation_tables(db, self.base, self.config["calendar"])
            rows = []
            for t in self.config["calendar"]["validation"]:
                ref = day17.score_week(db, t, model, self.config, lock)
                row = probe.replay_week(db, t, model, self.config, lock, ref)
                rows.append(row)
                for method in day17.METHODS:
                    self.assertEqual(row["overall"][method], ref["overall"][method])
                for name in probe.PROBES:
                    self.assertEqual(row["overall"][name]["Recall@200"],
                                     ref["overall"]["H"]["Recall@200"])
        before = deepcopy(rows)
        probe.summarize(rows, self.config)
        self.assertEqual(rows, before)
        self.assertEqual(lock, day16.verify())

    def fixture(self, name, *, incomplete=False):
        source = self.root / name
        for folder in ("development", "sealed"):
            (source / folder).mkdir(parents=True)
        t = self.config["calendar"]["holdout"]
        history = self.rows + [("middle", "0001", t - timedelta(days=15), 1.),
                               ("old-buyer", "0001", t - timedelta(days=90), 1.)]
        target = [("daily", "0001", t + timedelta(days=i), 1.)
                  for i in range(6 if incomplete else 7)]
        target.extend([("middle", "0001", t, 1.), ("old-buyer", "new-only", t, 1.),
                       ("new-buyer", "new-only", t, 1.), ("daily", "0001", t, 1.)])
        with duckdb.connect() as db:
            db.execute("CREATE TABLE events(customer_id VARCHAR, article_id VARCHAR, "
                       "t_dat DATE, price DOUBLE)")
            db.executemany("INSERT INTO events VALUES (?, ?, ?, ?)", history + target)
            for folder, comparison in (("development", "<"), ("sealed", ">=")):
                db.sql(f"SELECT * FROM events WHERE t_dat {comparison} ?", params=[t]).write_parquet(
                    str(source / folder / "transactions.parquet"))
        return source

    def synthetic_permissions(self):
        # Only the test double is eligible. No file from the public lock is edited.
        fixture = day19.verify_revision()
        fixture["ranker"].update(rounds=6, sha256=model_digest(self.day14 / "L3.txt"))
        return patch("src.day19.available", return_value=fixture)

    def test_one_attempt_private_scores_and_public_aggregates(self):
        source = self.fixture("synthetic")
        private = source / "run"
        with (self.synthetic_permissions() as verify,
              patch("src.day19.load_config", return_value=self.config)):
            result = day19.prepare(source, self.day14, private)
            verify.assert_called_once_with()
            with self.assertRaises(FileExistsError):
                day19.prepare(source, self.day14, private)
        self.assertEqual((result["evaluations"], result["buyers"]), (1, 3))
        self.assertEqual(result["policy"], "R2")
        self.assertEqual(result["outside_buyers"], 1)
        self.assertEqual(result["L_minus_B2"]["Recall@200"], 0)
        self.assertIn("hit_delta_ci", result["H_minus_B0"])
        public = (private / "metrics.json").read_text(encoding="utf-8")
        for value in ("customer_id", "old-buyer", "new-only", "daily"):
            self.assertNotIn(value, public)
        with duckdb.connect() as db:
            evidence = db.read_parquet(str(private / "review.parquet"))
            self.assertEqual(evidence.count("*").fetchone()[0], 3)
            scores = db.read_parquet(str(private / "scores.parquet"))
            self.assertEqual(scores.count("*").fetchone()[0], 3)
            self.assertEqual(scores.filter("customer_id='old-buyer'").project(
                "H_ap, H_hit, H_recall").fetchone(), (0, False, 0))
            self.assertEqual(scores.filter("customer_id='new-buyer'").count("*").fetchone()[0], 0)

    def test_incomplete_week_fails_closed_and_cannot_be_retried_in_place(self):
        source = self.fixture("incomplete", incomplete=True)
        private = source / "run"
        with (self.synthetic_permissions(),
              patch("src.day19.load_config", return_value=self.config)):
            with self.assertRaisesRegex(ValueError, "Invalid reserved week"):
                day19.prepare(source, self.day14, private)
            with self.assertRaises(FileExistsError):
                day19.prepare(source, self.day14, private)
        self.assertEqual(list(private.iterdir()), [])


class PublicProbeTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((day19.REPORT / "coverage.json").read_bytes())

    def test_original_gate_preserved_and_r2_passes_same_thresholds(self):
        day19.verify_probe(self.report)
        decision = day19.blocked_record()
        frozen = self.report["summary"]["H"]["checks"]
        self.assertFalse(frozen["validation_passed"])
        self.assertEqual(frozen["coverage_ratio"], decision["validation"]["coverage_ratio"])
        self.assertEqual(self.report["slot_budgets"], [1, 2, 4])
        self.assertEqual(sum(w["overall"]["H"]["buyers"] for w in self.report["weeks"]), 168996)
        self.assertEqual(decision["evaluations"], 0)
        revision = day19.verify_revision()
        old = day16.verify()
        self.assertEqual(revision["passing_probes"], ["R2", "R4"])
        self.assertEqual(revision["policy"]["max_protected"], 2)
        self.assertEqual(revision["test"]["status"], "eligible")
        self.assertEqual(old["test"]["status"], "blocked")
        for key in ("decision", "ranker", "calendar", "inference"):
            self.assertEqual(old[key], revision[key])
        for key in ("customer_id", "article_id", "private_scores"):
            self.assertNotIn(key, json.dumps(self.report))

    def test_reject_changed_data_and_any_relabeling_as_test(self):
        for keys, value in [
            (("split",), "test"),
            (("exploratory",), False),
            (("weeks", 0, "week_start"), "2020-09-16"),
            (("weeks", 0, "overall", "H", "coverage"), .99),
            (("weeks", 1, "overall", "R1", "Recall@200"), 0),
            (("weeks", 1, "changes_vs_H", "R2", "catalog_added"), -1),
            (("weeks", 2, "gpu_check", "R4", "verified_buyers"), 0),
            (("summary", "H", "checks", "validation_passed"), True),
        ]:
            report = row = deepcopy(self.report)
            for key in keys[:-1]:
                row = row[key]
            row[keys[-1]] = value
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                day19.verify_probe(report)
