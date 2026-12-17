"""Reproduce the pre-Test decision and catch drift without any H&M rows."""

import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.build_day16_notebook import build
from src import day16, model_identity
from tests.ranking_fixture import TrainedRankerFixture


class DecisionTests(unittest.TestCase):
    def test_published_comparison_and_paired_sampling(self):
        lock = day16.verify()
        self.assertEqual(lock["policy"]["routes"], {"1-7": "L", "8-30": "L", "31-90": "L"})
        self.assertEqual(lock["ranker"]["trial"], "L3")
        self.assertEqual(lock["ranker"]["parameters"]["lambdarank_truncation_level"], 200)
        self.assertFalse(lock["ranker"]["refit_before_test"])
        test = lock["test"]
        self.assertEqual(test["primary"]["direction"], "H_minus_B0")
        self.assertEqual(test["secondary"]["baseline"], "B2")
        self.assertFalse(test["secondary"]["can_change_selection"])
        self.assertEqual((test["start"], test["end_exclusive"]), ("2020-09-16", "2020-09-23"))
        self.assertTrue(test["include_zero_matches"])
        self.assertFalse(test["subsample"])
        sample = lock["inference"]
        self.assertEqual((sample["paired_resamples"], sample["seed"]), (2000, 42))
        self.assertEqual((sample["confidence_level"], sample["unit"]), (0.95, "buyer"))
        self.assertTrue(sample["with_replacement"] and sample["common_draws_across_methods_and_metrics"])

    def test_coverage_blocks_test_before_reading_a_model(self):
        lock = day16.verify()
        val = lock["validation"]
        self.assertEqual(val["map_wins_vs_B0"], 3)
        self.assertEqual(val["blockers"], ["catalog_coverage"])
        self.assertEqual(lock["test"]["status"], "blocked")
        self.assertAlmostEqual(val["coverage_ratio"], 0.63458836)
        self.assertAlmostEqual(val["required_H_coverage"], 0.95 * val["coverage"]["B1"])
        with self.assertRaisesRegex(PermissionError, "catalog_coverage"):
            day16.verify(require_test_ready=True, model_path=Path("absent.txt"))

    def test_notebook_attaches_only_feature_and_model_outputs(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            build("owner", dest)
            meta = json.loads((dest / "kernel-metadata.json").read_bytes())
            self.assertEqual(meta["kernel_sources"], ["owner/hm-personalization-day-12",
                                                      "owner/hm-personalization-day-14"])
            self.assertFalse(meta["dataset_sources"] or meta["competition_sources"])
            self.assertTrue(meta["enable_gpu"] and meta["is_private"])
            self.assertFalse(meta["enable_internet"])
            code = (dest / meta["code_file"]).read_text(encoding="utf-8")
            self.assertIn("verify_gpu=True", code)
            self.assertIn("torch.cuda.is_available()", code)


class LockTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in day16.INPUTS:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(day16.ROOT / name, target)
        self.saved = self.root / "frozen.json"

    def test_create_from_public_inputs_only_and_never_replace(self):
        day16.create(self.root)
        self.assertEqual(day16.verify(self.root), day16.verify())
        original = self.saved.read_bytes()
        with self.assertRaises(FileExistsError):
            day16.create(self.root)
        self.assertEqual(self.saved.read_bytes(), original)

    def test_editing_status_or_route_invalidates_decision(self):
        day16.create(self.root)
        original = self.saved.read_text(encoding="utf-8")
        for before, after in (('"blocked"', '"eligible"'), ('"31-90": "L"', '"31-90": "B0"')):
            with self.subTest(change=after), self.assertRaises(ValueError):
                self.saved.write_text(original.replace(before, after), encoding="utf-8")
                day16.verify(self.root, require_test_ready=True)

    def test_code_or_seed_drift_fails_but_checkout_line_endings_do_not(self):
        day16.create(self.root)
        for name, old, new in (("config.toml", "seed = 42", "seed = 43"),
                               ("src/metrics.py", "Random(", "OtherRandom(")):
            path = self.root / name
            original = path.read_text(encoding="utf-8")
            path.write_text(original, encoding="utf-8", newline="\r\n")
            day16.verify(self.root)
            path.write_text(original.replace(old, new, 1), encoding="utf-8")
            with self.subTest(path=name), self.assertRaises(ValueError):
                day16.verify(self.root)
            path.write_text(original, encoding="utf-8")

    def test_evidence_must_agree_before_creating_a_lock(self):
        for source, keys in (("identity", ("weeks", 1, "repeat_slots")),
                             ("replay", ("weeks", 0, "overall", "H", "coverage")),
                             ("comparison", ("training", "groups"))):
            path = self.root / day16.EVIDENCE[source]
            original = path.read_bytes()
            data = row = json.loads(original)
            for key in keys[:-1]:
                row = row[key]
            row[keys[-1]] = 0
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.subTest(source=source), self.assertRaises(ValueError):
                day16.create(self.root)
            self.assertFalse(self.saved.exists())
            path.write_bytes(original)

    def test_model_hash_is_byte_exact(self):
        path = self.root / day16.EVIDENCE["identity"]
        identity = json.loads(path.read_bytes())
        model = self.root / "example.txt"
        model.write_bytes(b"synthetic\n")
        identity.update(sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                        bytes=model.stat().st_size)
        path.write_text(json.dumps(identity), encoding="utf-8")
        day16.create(self.root)
        day16.verify(self.root, model_path=model)
        model.write_bytes(b"synthetic\r\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            day16.verify(self.root, model_path=model)


class IdentityTests(TrainedRankerFixture, unittest.TestCase):
    def test_replay_only_validation_and_reject_changed_display_counts(self):
        # Put the tiny fixture model in the layout of the Day 14 winner.
        trial = deepcopy(self.report)
        trial.update(selection={"ranker": "L3"},
                     training={"trials": {"L3": {"source": "day14/L3.txt", "trees": 6}}})
        model = self.model / "L3.txt"
        copyfile(self.model / "ranker.txt", model)
        path = self.model / "validation_comparison.json"
        path.write_text(json.dumps(trial), encoding="utf-8")
        candidates = self.base / "candidates"
        with patch("src.model_identity.load_config", return_value=self.config):
            result = model_identity.prepare(candidates, self.model, self.root / "result")
            self.assertEqual(result["sha256"], hashlib.sha256(model.read_bytes()).hexdigest())
            self.assertEqual([w["week_start"] for w in result["weeks"]],
                             [d.isoformat() for d in self.config["calendar"]["validation"]])
            trial["weeks"][0]["overall"]["L"]["distinct_shown"] += 1
            path.write_text(json.dumps(trial), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Display counts"):
                model_identity.prepare(candidates, self.model, self.root / "invalid")
            self.assertFalse((self.root / "invalid").exists())
