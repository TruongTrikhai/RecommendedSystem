"""Selection, replay and cohort checks for the bounded validation search."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb
import lightgbm as lgb

from scripts.build_day14_notebook import FILES, build
from src import day14
from src.protocol import check_hybrid, fallback_groups, load_config
from tests.ranking_fixture import TrainedRankerFixture


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def test_first_model_counts_toward_budget_and_only_truncation_varies(self):
        settings = day14.trial_settings(self.cfg)
        self.assertEqual(list(settings), ["L1", "L2", "L3"])
        self.assertEqual(settings["L1"], self.cfg["ranker"])
        for params, level in zip(settings.values(), [15, 3, 200], strict=True):
            self.assertEqual(params, dict(self.cfg["ranker"], lambdarank_truncation_level=level))
        for levels in ([15], [3, 3], [3, 6, 7], [201], [0], [1.5], [True]):
            with self.subTest(levels=levels), self.assertRaisesRegex(ValueError, "three distinct"):
                self.cfg["ranker_search"]["additional_truncation_levels"] = levels
                day14.trial_settings(self.cfg)

    def weeks(self):
        # L1 wins a pooled buyer average. L2 wins the equal-week average.
        rows = []
        for i, t in enumerate(self.cfg["calendar"]["validation"]):
            scores = {"B0": 0.1, "B1": 0.2, "B2": 0.2, "L1": [0.9, 0., 0.][i],
                      "L2": 0.31, "L3": 0.30999999}
            metrics = {
                name: {"MAP@12": ap, "HitRate@12": 1., "Recall@200": 1.,
                       "coverage": .7, "repeat_share": .5, "buyers": [500, 10, 10][i]}
                for name, ap in scores.items()
            }
            rows.append({"week_start": t.isoformat(), "overall": metrics})
        return rows

    def test_equal_weight_unrounded_global_choice_not_a_different_winner_each_week(self):
        summary = day14.summarize(self.weeks(), self.cfg)
        self.assertEqual(summary["selection"]["ranker"], "L2")
        self.assertEqual(summary["selection"]["leading_challenger"], "L")
        self.assertAlmostEqual(summary["trial_means"]["L1"]["MAP@12"], .3)
        self.assertAlmostEqual(summary["weekly_mean"]["L"]["MAP@12"], .31)

    def test_exact_ties_use_trial_order_and_simpler_challenger(self):
        weeks = self.weeks()
        for w in weeks:
            for r in w["overall"].values():
                r["MAP@12"] = .5
        choice = day14.summarize(weeks, self.cfg)["selection"]
        self.assertEqual((choice["ranker"], choice["leading_challenger"]), ("L1", "B1"))

    def test_missing_duplicate_out_of_order_or_nonfinite_scores_fail(self):
        rows = self.weeks()
        for bad in (rows[1:], rows[::-1], [rows[0], rows[0], rows[2]]):
            with self.assertRaisesRegex(ValueError, "each validation week"):
                day14.summarize(bad, self.cfg)
        rows[1]["overall"]["L3"]["MAP@12"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid weekly score"):
            day14.summarize(rows, self.cfg)

    def test_holdout_guard_runs_before_history_or_partition_reads(self):
        meta = {"split": "validation", "week_start": self.cfg["calendar"]["holdout"].isoformat()}
        with self.assertRaisesRegex(ValueError, "validation week"):
            day14.score_week(None, None, meta, None, self.cfg)

    def test_notebook_bundles_sql_and_requests_only_private_development_inputs(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp)
            build("owner", dest)
            meta = json.loads((dest / "kernel-metadata.json").read_text())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(meta["kernel_sources"], [
                f"owner/hm-personalization-day-{day}" for day in ("02", "04", "12", "13")
            ])
            self.assertIn("sql/04_copurchases.sql", FILES)
            cells = json.loads((dest / meta["code_file"]).read_text())["cells"]
            self.assertIn('upstream("13", "ranker.txt")', str(cells))
            self.assertIn("verify_gpu=True", "".join(cells[-1]["source"]))


class ValidationPipelineTests(TrainedRankerFixture, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.candidates = cls.base / "candidates"
        cls.dest = cls.root / "comparison"
        with patch("src.day14.load_config", return_value=cls.config), patch(
            "src.day14.fit_saved", wraps=day14.fit_saved
        ) as train:
            cls.run_report = day14.prepare(cls.base, cls.base / "outcomes", cls.candidates,
                                           cls.model, cls.dest)
            cls.fit_count = train.call_count

    def test_reuse_l1_and_fit_exactly_two_new_models(self):
        result = self.run_report
        self.assertEqual(self.fit_count, 2)
        self.assertEqual({f.name for f in self.dest.iterdir()},
                         {"L2.txt", "L3.txt", "validation_comparison.json"})
        saved = (self.dest / "validation_comparison.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(saved), result)
        self.assertEqual(result["training"]["weeks"], self.report["training"]["weeks"])
        for week, old in zip(result["weeks"], self.report["weeks"], strict=True):
            self.assertEqual(week["trials"]["L1"], old["overall"]["L"])
        with self.assertRaises(FileExistsError):
            day14.prepare(None, None, None, None, self.dest)

    def test_every_trial_reranks_same_pool_and_scores_all_buyers(self):
        winner = self.run_report["selection"]["ranker"]
        for week in self.run_report["weeks"]:
            self.assertEqual(set(week["overall"]), {"B0", "B1", "B2", "L"})
            self.assertEqual(week["trials"][winner], week["overall"]["L"])
            self.assertEqual(week["unmatched_scored_zero"], 1)
            for row in (*week["trials"].values(), *week["overall"].values()):
                self.assertEqual(row["buyers"], 2)
            for row in week["trials"].values():
                self.assertEqual(row["Recall@200"], .25)
                self.assertEqual(row["HitRate@12"], .5)
            for seg in week["segments"].values():
                self.assertEqual(seg["L"], seg[winner])

    def test_rebuilt_order_must_match_even_if_the_item_set_stays_the_same(self):
        meta = day14.check_manifest(self.candidates, self.config)["validation"][-1]
        model = lgb.Booster(model_file=str(self.model / "ranker.txt"))
        merge = day14.merge_candidates
        with duckdb.connect() as db:
            day14.development_transactions(db, self.base).create_view("development")
            with patch("src.day14.merge_candidates", side_effect=lambda *a: merge(*a)[::-1]):
                with self.assertRaisesRegex(ValueError, "Rebuilt B2 order"):
                    day14.score_week(db, self.candidates, meta, {"L1": model}, self.config)

    def test_changed_day13_configuration_fails_before_training_and_publishing(self):
        config = deepcopy(self.config)
        config["ranker"]["learning_rate"] *= 2
        dest = self.root / "inconsistent"
        with patch("src.day14.load_config", return_value=config), patch("src.day14.fit_saved") as fit:
            with self.assertRaisesRegex(ValueError, "configuration"):
                day14.prepare(self.base, self.base / "outcomes", self.candidates, self.model, dest)
            fit.assert_not_called()
        self.assertFalse(dest.exists())


class PublishedComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def read(path):
            root = Path(__file__).resolve().parents[1] / "reports"
            return json.loads((root / path).read_text(encoding="utf-8"))

        cls.cfg = load_config()
        cls.rules = read("day-08/validation.json")["weeks"]
        cls.candidates = read("day-12/candidate_audit.json")
        cls.first = read("day-13/ranker_audit.json")
        cls.result = read("day-14/validation_comparison.json")

    def test_every_benchmark_and_reused_model_reproduce_previous_results(self):
        validation = [w for w in self.candidates["weeks"] if w["split"] == "validation"]
        for w, rules, pool, old in zip(self.result["weeks"], self.rules, validation,
                                       self.first["weeks"], strict=True):
            for prev in (rules, pool, old):
                self.assertEqual(w["week_start"], prev["week_start"])
            for name in ("B0", "B1"):
                self.assertEqual(w["overall"][name], rules["overall"][name])
            self.assertEqual(w["overall"]["B2"], pool["B2"])
            self.assertEqual(w["trials"]["L1"], old["overall"]["L"])
            self.assertEqual(w["unmatched_scored_zero"], pool["zero_hit_groups"])
            self.assertEqual(w["overall"]["B0"]["buyers"], pool["buyers"])
            for group, row in w["segments"].items():
                self.assertEqual(row["buyers"], rules["segments"][group]["buyers"])
                self.assertEqual(row["L1"], old["segments"][group]["L"])
                self.assertEqual(row["L"], row[self.result["selection"]["ranker"]])

    def test_all_trials_use_identical_training_groups_and_record_parameters_and_times(self):
        original = self.first["training"]
        train = self.result["training"]
        for key in ("weeks", "groups", "rows", "positive_rows"):
            self.assertEqual(train[key], original[key])
        self.assertEqual(self.result["features"], self.candidates["features"])
        self.assertEqual(self.result["pool"], self.candidates["settings"]["pool"])
        self.assertEqual(train["trials"]["L1"]["fit_seconds"], original["fit_seconds"])
        self.assertEqual(train["trials"]["L1"]["parameters"], original["parameters"])
        self.assertEqual(self.result["lightgbm"], self.first["lightgbm"])
        for name, settings in day14.trial_settings(self.cfg).items():
            info = train["trials"][name]
            self.assertGreater(info["fit_seconds"], 0)
            self.assertEqual(info["trees"], settings["rounds"])
            self.assertIsNone(info["gpu_fallback"])
            self.assertEqual(info["parameters"]["device_type"], "gpu")
            for key, value in settings.items():
                if key != "rounds":
                    self.assertEqual(info["parameters"][key], value)
        self.assertGreater(self.result["total_seconds"],
                           sum(w["total_seconds"] for w in self.result["weeks"]))

    def test_all_six_scores_are_verified_and_recall_matches_per_segment(self):
        for w in self.result["weeks"]:
            rules = w["overall"]
            n = rules["B2"]["buyers"]
            names = {"B0", "B1", "B2", "L1", "L2", "L3"}
            self.assertEqual(set(w["gpu_check"]), names)
            for name in names:
                self.assertEqual(w["gpu_check"][name]["verified_buyers"], n)
                self.assertGreaterEqual(w["build_seconds"][name], 0)
                self.assertGreater(w["score_and_verify_seconds"][name], 0)
            for trial, row in w["trials"].items():
                delta = row["HitRate@12"] - rules["B2"]["HitRate@12"]
                pair = w["paired_vs_B2"][trial]
                self.assertAlmostEqual(n * delta, pair["gained_hits"] - pair["lost_hits"])
                for key in ("buyers", "eligible", "catalog_size", "shown_slots", "Recall@200"):
                    self.assertEqual(row[key], rules["B2"][key])
                for segment in w["segments"].values():
                    self.assertEqual(segment[trial]["Recall@200"], segment["B2"]["Recall@200"])

    def test_validation_leader_clears_hit_floor_but_misses_catalog_floor(self):
        weeks = deepcopy(self.result["weeks"])
        leader = self.result["selection"]["leading_challenger"]
        self.assertEqual(leader, "L")
        self.assertEqual(fallback_groups(weeks, leader, self.cfg), ())
        for w in weeks:
            for row in (w["overall"], *w["segments"].values()):
                row["H"] = row[leader]
        check = check_hybrid(weeks, self.cfg)
        means = self.result["weekly_mean"]
        ratio = means[leader]["coverage"] / means["B1"]["coverage"]
        self.assertAlmostEqual(check["coverage_ratio"], ratio)
        self.assertLess(ratio, self.cfg["decision"]["min_coverage_ratio_vs_b1"])
        self.assertFalse(check["validation_passed"])

    def test_recompute_means_and_selection_from_each_week(self):
        result = self.result
        weeks = result["weeks"]
        trials = day14.trial_settings(self.cfg)
        self.assertEqual(result["selection"]["trial_tie_order"], list(trials))
        for name, means in (result["trial_means"] | result["weekly_mean"]).items():
            section = "trials" if name in trials else "overall"
            for key, value in means.items():
                values = [w[section][name][key] for w in weeks]
                self.assertAlmostEqual(value, sum(values) / len(values))
        best = max(trials, key=lambda n: result["trial_means"][n]["MAP@12"])
        self.assertEqual(result["selection"]["ranker"], best)
        for w in weeks:
            self.assertEqual(w["overall"]["L"], w["trials"][best])
        leader = max(("B1", "B2", "L"), key=lambda n: result["weekly_mean"][n]["MAP@12"])
        self.assertEqual(result["selection"]["leading_challenger"], leader)
        for field in ("customer_id", "article_id", self.cfg["calendar"]["holdout"].isoformat()):
            self.assertNotIn(field, json.dumps(result))
