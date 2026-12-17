"""Exercise group construction, fixed-model leakage guards and the B2 comparison."""

import json
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import duckdb
import lightgbm as lgb
import numpy as np

from scripts.build_day13_notebook import build
from src import day03, day04, day12, day13, ranker
from src.candidate_features import FEATURES
from src.protocol import load_config


class RankingTests(unittest.TestCase):
    def setUp(self):
        # One mixed group, one all-positive group and one all-negative group.
        self.batch = ranker.Batch(
            np.array(["u", "v", "w"]), np.array([0, 3, 4]), np.array([3, 1, 2]),
            np.array(["001", "002", "003", "004", "002", "005"]),
            np.zeros((6, len(FEATURES)), dtype=np.float32),
            np.array([0, 1, 0, 1, 0, 0], dtype=np.uint8),
        )

    def test_only_training_drops_constant_labels_and_keeps_every_negative_in_a_mixed_group(self):
        keep, positives = ranker.mixed_groups(self.batch)
        np.testing.assert_array_equal(positives, [1, 1, 0])
        np.testing.assert_array_equal(np.repeat(keep, self.batch.sizes), [1, 1, 1, 0, 0, 0])
        self.batch.target[0] = 2
        with self.assertRaisesRegex(ValueError, "binary"):
            ranker.mixed_groups(self.batch)

    def test_short_lists_stable_ties_and_no_dropped_validation_groups(self):
        model = Mock()
        model.predict.return_value = np.array([-1., 0., 0., -100., -9., -2.])
        before, after = ranker.rerank(self.batch, model, 1)
        self.assertEqual(before["u"], ["001", "002", "003"])
        self.assertEqual(after, {"u": ["002", "003", "001"], "v": ["004"], "w": ["005", "002"]})
        self.batch.target = None
        self.assertEqual((before, after), ranker.rerank(self.batch, model, 1))
        self.assertIs(model.predict.call_args.args[0], self.batch.features)

    def test_incomplete_or_infinite_scores_fail_closed(self):
        for bad in [np.zeros(5), np.zeros((6, 1)), np.array([np.nan] * 6), np.ones(6) * np.inf]:
            model = Mock()
            model.predict.return_value = bad
            with self.assertRaisesRegex(ValueError, "finite score"):
                ranker.rerank(self.batch, model, 1)

    def test_only_unavailable_gpu_backend_can_trigger_cpu_fit(self):
        args = (self.batch.features, self.batch.target, self.batch.sizes, load_config()["ranker"])
        failed = lgb.basic.LightGBMError("No OpenCL device found")
        with patch("src.ranker.lgb.train", side_effect=[failed, "cpu-model"]):
            model, params, reason = ranker.fit(*args, gpu=True)
        self.assertEqual((model, params["device_type"]), ("cpu-model", "cpu"))
        self.assertIn("OpenCL", reason)
        with patch("src.ranker.lgb.train", side_effect=lgb.basic.LightGBMError("Invalid groups")):
            with self.assertRaisesRegex(lgb.basic.LightGBMError, "Invalid groups"):
                ranker.fit(*args, gpu=True)

    def test_cross_split_and_holdout_partitions_are_rejected_before_io(self):
        cfg = load_config()
        for day, split in ((cfg["calendar"]["holdout"], "validation"),
                           (cfg["calendar"]["validation"][0], "train"),
                           (cfg["calendar"]["train"][0], "validation")):
            meta = {"week_start": day.isoformat(), "split": split}
            with self.assertRaisesRegex(ValueError, "split or date"):
                list(ranker.batches(None, None, meta, cfg, split=split))
        with self.assertRaisesRegex(ValueError, "each training week"):
            ranker.training_data(None, None, [], cfg)

    def test_notebook_requires_private_inputs_and_cuda(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder)
            build("owner", dest)
            meta = json.loads((dest / "kernel-metadata.json").read_text())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(meta["kernel_sources"], [
                f"owner/hm-personalization-day-{day}" for day in ("02", "04", "12")
            ])
            cells = json.loads((dest / meta["code_file"]).read_text())["cells"]
            self.assertIn('upstream("12", "candidate_audit.json")', str(cells))
            self.assertIn("verify_gpu=True", "".join(cells[-1]["source"]))
            self.assertIn("torch.cuda.is_available()", "".join(cells[1]["source"]))


class RerankingPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.config = load_config()
        cls.config["candidate_week"]["buyers_per_batch"] = 1
        cls.config["ranker"].update(min_data_in_leaf=1, rounds=6)
        cal = cls.config["calendar"]
        first, cls.last = cal["train"][0], cal["validation"][-1]
        start = first - timedelta(days=91)
        cls.rows = [
            ("daily", "0001", start + timedelta(days=i), 1.)
            for i in range((cal["holdout"] - start).days)
        ] + [
            ("old", "old", start, 1.), ("boundary", "edge", start + timedelta(days=1), 1.),
            ("miss", "0002", first - timedelta(days=1), 2.),
        ]
        for i, t in enumerate(cal["train"] + cal["validation"]):
            cls.rows.extend([("miss", f"new-{i}", t, 3.), ("daily", f"other-{i}", t, 5.)])
        cls.base = cls.pipeline("base", cls.rows)
        cls.model = cls.root / "fitted"
        with patch("src.day13.load_config", return_value=cls.config):
            cls.report = day13.prepare(cls.base, cls.base / "outcomes", cls.base / "candidates",
                                       cls.model)

    @classmethod
    def pipeline(cls, name, rows):
        root = cls.root / name
        (root / "development").mkdir(parents=True)
        with duckdb.connect() as db:
            db.execute("""CREATE TABLE raw(
                customer_id VARCHAR, article_id VARCHAR, t_dat DATE, price DOUBLE
            )""")
            db.executemany("INSERT INTO raw VALUES (?, ?, ?, ?)", rows)
            db.table("raw").write_parquet(str(root / "development/transactions.parquet"))
        day03.prepare(root, root / "snapshots")
        day04.prepare(root, root / "snapshots", root / "outcomes")
        with patch("src.day12.load_config", return_value=cls.config):
            day12.prepare(root, root / "outcomes", root / "candidates")
        return root

    def test_same_buyer_in_four_weeks_contributes_four_distinct_groups(self):
        fit = self.report["training"]
        self.assertEqual(fit["groups"], 4)
        self.assertEqual(fit["positive_rows"], 4)
        self.assertEqual([w["all_negative"] for w in fit["weeks"]], [1] * 4)
        self.assertEqual(fit["parameters"]["objective"], "lambdarank")
        self.assertEqual(fit["trees"], 6)
        self.assertEqual(self.report, json.loads((self.model / "ranker_audit.json").read_text()))
        model = lgb.Booster(model_file=str(self.model / "ranker.txt"))
        self.assertEqual(model.feature_name(), list(FEATURES))
        excluded = {"week_start", "customer_id", "article_id", "target", "b2_rank"}
        self.assertFalse(set(FEATURES) & excluded)
        with self.assertRaises(FileExistsError):
            day13.prepare(None, None, None, self.model)

    def test_out_of_pool_purchases_and_missed_buyers_stay_in_the_denominator(self):
        for w in self.report["weeks"]:
            self.assertEqual(w["same_pool_buyers"], 2)
            self.assertEqual(w["unmatched_scored_zero"], 1)
            for name in ("B2", "L"):
                metrics = w["overall"][name]
                # One buyer finds one of two items. The second buyer misses everything.
                self.assertEqual(metrics["Recall@200"], .25)
                self.assertEqual(metrics["HitRate@12"], .5)
                self.assertEqual(metrics["buyers"], 2)

    def test_new_label_week_transactions_cannot_change_fixed_model_predictions(self):
        mutated = self.pipeline("mutated", self.rows + [
            ("miss", "0002", self.last + timedelta(days=6), 9000.),
            ("new", "0001", self.last, 8000.),
        ])
        model = lgb.Booster(model_file=str(self.model / "ranker.txt"))

        def score(root):
            path = root / "candidates"
            meta = day13.check_manifest(path, self.config)["validation"][-1]
            with duckdb.connect() as db:
                result = []
                for batch in ranker.batches(db, path, meta, self.config, split="validation"):
                    self.assertIsNone(batch.target)
                    result.append((ranker.rerank(batch, model, 1), batch.features))
                return meta["positive_rows"], result

        old, before = score(self.base)
        new, after = score(mutated)
        self.assertEqual(new, old + 1)
        for (r1, x1), (r2, x2) in zip(before, after, strict=True):
            self.assertEqual(r1, r2)
            np.testing.assert_array_equal(x1, x2)

    def test_corrupted_or_repeated_group_is_rejected(self):
        original = self.base / "candidates"
        meta = day13.check_manifest(original, self.config)["train"][0]
        folder = Path("candidate_week") / "train" / meta["week_start"]
        path = original / folder / "part-0000.parquet"
        copy = self.root / "broken"
        (copy / folder).mkdir(parents=True)

        def read():
            return list(ranker.batches(db, copy, meta, self.config, split="train"))

        with duckdb.connect() as db:
            with self.assertRaisesRegex(ValueError, "partitions"):
                read()
            for i in (0, 1):
                (copy / folder / f"part-{i:04d}.parquet").write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, "overlap"):
                read()
            for expr, msg in [
                ("1 AS b2_rank", "consecutive"), ("'same' AS article_id", "Duplicate"),
                ("DATE '2001-01-01' AS week_start", "prediction week"),
            ]:
                broken = copy / "corrupt.parquet"
                db.read_parquet(str(path)).project(f"* REPLACE ({expr})").write_parquet(str(broken))
                with self.assertRaisesRegex(ValueError, msg):
                    first = self.config["calendar"]["train"][0]
                    ranker.read_batch(db, broken, first, 200, training=True)


class PublishedRankerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "reports"
        cls.cfg = load_config()
        cls.manifest = day13.check_manifest(root / "day-12", cls.cfg)
        cls.report = json.loads((root / "day-13/ranker_audit.json").read_text(encoding="utf-8"))

    def test_model_uses_the_selected_pool_and_all_mixed_training_groups(self):
        fit = self.report["training"]
        self.assertEqual(self.report["pool"], self.cfg["candidate_week"]["pool"])
        self.assertEqual(self.report["features"], list(FEATURES))
        self.assertEqual(fit["parameters"]["objective"], "lambdarank")
        self.assertEqual(fit["parameters"]["label_gain"], [0, 1])
        for name, value in self.cfg["ranker"].items():
            if name == "rounds":
                self.assertEqual(fit["requested_rounds"], value)
                self.assertEqual(fit["trees"], value)
            else:
                self.assertEqual(fit["parameters"][name], value)
        k = self.cfg["ranking"]["candidate_k"]
        for w, prior in zip(fit["weeks"], self.manifest["train"], strict=True):
            self.assertEqual(w["week_start"], prior["week_start"])
            self.assertEqual(w["groups"], prior["mixed_groups"])
            self.assertEqual(w["all_negative"], prior["zero_hit_groups"])
            self.assertEqual(w["all_positive"], prior["all_positive_groups"])
            self.assertEqual(w["rows"], prior["mixed_groups"] * k)
            self.assertEqual(w["positive_rows"], prior["positive_rows"] - w["all_positive"] * k)
        for key in ("groups", "rows", "positive_rows"):
            self.assertEqual(fit[key], sum(w[key] for w in fit["weeks"]))

    def test_same_validation_buyers_same_pool_and_full_denominators(self):
        for w, prior in zip(self.report["weeks"], self.manifest["validation"], strict=True):
            self.assertEqual(w["week_start"], prior["week_start"])
            self.assertEqual(w["overall"]["B2"], prior["B2"])
            self.assertEqual(w["unmatched_scored_zero"], prior["zero_hit_groups"])
            self.assertEqual(w["same_pool_buyers"], prior["buyers"])
            for name in ("L", "B2"):
                self.assertEqual(w["gpu_check"][name]["verified_buyers"], prior["buyers"])
                self.assertEqual(w["overall"][name]["buyers"], prior["buyers"])
            for key in ("eligible", "catalog_size", "shown_slots", "Recall@200"):
                self.assertEqual(w["overall"]["L"][key], prior["B2"][key])
            for key in ("buyers", "gained_hits", "lost_hits"):
                self.assertEqual(w["overall"][key], sum(g[key] for g in w["segments"].values()))
            for row in [w["overall"], *w["segments"].values()]:
                self.assertEqual(row["delta"]["Recall@200"], 0.)
                self.assertAlmostEqual(row["delta"]["HitRate@12"] * row["buyers"],
                                       row["gained_hits"] - row["lost_hits"])

    def test_equal_week_means_and_public_aggregates(self):
        means = self.report["weekly_mean"]
        for key, change in means["delta"].items():
            for name in ("B2", "L"):
                values = [w["overall"][name][key] for w in self.report["weeks"]]
                self.assertAlmostEqual(means[name][key], sum(values) / len(values))
            self.assertAlmostEqual(change, means["L"][key] - means["B2"][key])
        for field in ("customer_id", "article_id", self.cfg["calendar"]["holdout"].isoformat()):
            self.assertNotIn(field, json.dumps(self.report))
