"""Hand calculations and end-to-end checks for the repeat-feature refit."""

import json
import unittest
from copy import deepcopy
from datetime import timedelta
from math import fsum
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import numpy as np

from scripts.build_day15_notebook import FILES, build
from src import day14, day15
from src.candidate_features import FEATURES
from src.decomposition import CONTRASTS, coverage_change, decompose, segment_scores
from src.metrics import evaluate_week
from src.protocol import BANDS, TOLERANCE, check_hybrid, load_config
from src.ranker import project_features
from tests.ranking_fixture import TrainedRankerFixture


KEYS = ("MAP@12", "HitRate@12", "Recall@200")


class FeatureTests(unittest.TestCase):
    def test_projection_ignores_all_three_columns_and_preserves_order(self):
        keep = day15.reduced_features(load_config())
        self.assertEqual(len(keep), 8)
        x = np.arange(22).reshape(2, 11)
        expected = x[:, [1, 2, 3, 4, 7, 8, 9, 10]]
        np.testing.assert_array_equal(project_features(x, keep), expected)
        x[:, [0, 5, 6]] = -999
        np.testing.assert_array_equal(project_features(x, keep), expected)
        self.assertIs(project_features(x, FEATURES), x)

    def test_invalid_schema_or_wrong_feature_group_fails(self):
        cfg = load_config()
        cfg["ablation"]["remove"][0] = "buyer_recency_days"
        with self.assertRaisesRegex(ValueError, "direct repeat"):
            day15.reduced_features(cfg)
        x = np.zeros((1, 11))
        for names in ([], ["target"], ["repeat_rank"] * 2):
            with self.assertRaisesRegex(ValueError, "projection"):
                project_features(x, names)
        with self.assertRaisesRegex(ValueError, "projection"):
            project_features(x[:, :8], FEATURES)

    def test_gpu_notebook_attaches_the_saved_models_and_bundles_analysis(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            build("owner", root)
            meta = json.loads((root / "kernel-metadata.json").read_text())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(meta["kernel_sources"], [
                f"owner/hm-personalization-day-{day}" for day in ("02", "04", "12", "13", "14")
            ])
            self.assertIn("src/decomposition.py", FILES)
            book = json.loads((root / meta["code_file"]).read_text())
            self.assertIn('upstream("14", "validation_comparison.json")', str(book))
            self.assertIn("verify_gpu=True", "".join(book["cells"][-1]["source"]))


class DecompositionTests(unittest.TestCase):
    def test_shared_and_moved_products_count_once_in_union(self):
        new = {"1-7": {"added"}, "8-30": {"added", "always"}, "31-90": {"moved"}}
        old = {"1-7": {"moved"}, "8-30": {"always"}, "31-90": {"lost", "gone"}}
        shares, added, lost = coverage_change(new, old, 10)
        self.assertEqual((added, lost), (1, 2))
        self.assertEqual(shares, {"1-7": .05, "8-30": .05, "31-90": -.2})
        self.assertAlmostEqual(fsum(shares.values()), -.1)

    def example(self):
        history = {"u": ["p"], "v": ["a"], "w": ["b"], "x": ["z"]}
        recency = {"u": 7, "v": 8, "w": 30, "x": 31}
        labels = {user: ["p"] for user in history}
        old = dict.fromkeys(history, ["a", "b", "p"])
        new = {"u": ["p", "a", "b"], "v": ["a", "p", "b"],
               "w": ["b", "a", "p"], "x": ["b", "a", "p"]}
        lists = {"B0": dict.fromkeys(history, ["a"]), "B1": old, "B2": old,
                 "L": new, "Reduced": old, "H": new}
        overall, scores = {}, {}
        for name, predictions in lists.items():
            overall[name], scores[name] = evaluate_week(
                history, labels, predictions, display_k=2, candidate_k=3
            )
        keys = ("MAP@2", "HitRate@2", "Recall@3")
        groups, shown = segment_scores(history, recency, lists, scores, overall, 2, keys)
        return groups, shown, overall, keys

    def test_weight_by_buyers_in_each_week_and_slots_for_repeats(self):
        groups, shown, overall, keys = self.example()
        self.assertEqual([groups[g]["buyers"] for g in BANDS], [1, 2, 1])
        parts = decompose(groups, shown, overall, keys)
        delta = parts["L_minus_Reduced"]
        self.assertEqual(delta["delta"]["MAP@2"], .375)
        self.assertEqual(delta["contributions"]["1-7"]["MAP@2"], .25)
        self.assertEqual(delta["contributions"]["8-30"]["MAP@2"], .125)
        self.assertEqual(delta["contributions"]["8-30"]["HitRate@2"], .25)
        self.assertEqual(delta["delta"]["Recall@3"], 0)
        # H repeats p, a and b across eight slots. B0 repeats a once in four slots.
        self.assertEqual(parts["H_minus_B0"]["delta"]["repeat_share"], 3 / 8 - 1 / 4)
        self.assertEqual(parts["H_minus_B1"]["delta"]["coverage"], .25)

    def test_inconsistent_denominators_and_nonadditive_results_fail(self):
        groups, shown, overall, keys = self.example()
        overall["L"]["buyers"] += 1
        with self.assertRaisesRegex(ValueError, "denominator"):
            decompose(groups, shown, overall, keys)
        overall["L"]["buyers"] -= 1
        groups["1-7"]["L"]["MAP@2"] = 0.
        with self.assertRaisesRegex(ValueError, "contributions"):
            decompose(groups, shown, overall, keys)


class ValidationFixture(TrainedRankerFixture):
    """Make each recency band observable in every validation week."""
    @classmethod
    def pipeline(cls, name, rows):
        rows = list(rows)
        for i, day in enumerate(cls.config["calendar"]["validation"]):
            for age in (10, 45):
                u = f"buyer-{i}-{age}"
                rows.extend([(u, "0002", day - timedelta(days=age), 2.), (u, "0002", day, 2.)])
        return super().pipeline(name, rows)

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.day14 = cls.root / "comparison"
        cls.inputs = (cls.base, cls.base / "outcomes", cls.base / "candidates", cls.model)
        with patch("src.day14.load_config", return_value=cls.config):
            cls.prior = day14.prepare(*cls.inputs, cls.day14)
        cls.output = cls.root / "ablation"
        with patch("src.day15.load_config", return_value=cls.config):
            cls.result = day15.prepare(*cls.inputs, cls.day14, cls.output)


class RefitTests(ValidationFixture, unittest.TestCase):
    def test_refit_matches_training_population_and_settings(self):
        trial = self.prior["selection"]["ranker"]
        train, original = self.result["training"], self.prior["training"]
        for field in ("weeks", "groups", "rows", "positive_rows"):
            self.assertEqual(train[field], original[field])
        self.assertEqual(train["parameters"], original["trials"][trial]["parameters"])
        model = lgb.Booster(model_file=str(self.output / "reduced.txt"))
        self.assertEqual(model.feature_name(), list(day15.reduced_features(self.config)))
        self.assertEqual(json.loads((self.output / "ablation.json").read_text()), self.result)
        with self.assertRaises(FileExistsError):
            day15.prepare(*self.inputs, self.day14, self.output)

    def test_policy_is_independent_of_diagnostic_scores(self):
        route = day15.policy_from_validation(self.prior, self.config)
        self.assertEqual(route["challenger"], self.prior["selection"]["leading_challenger"])
        self.assertNotIn("Reduced", route["routes"].values())
        for w in self.result["weeks"]:
            self.assertEqual(w["unmatched_scored_zero"], 1)
            self.assertEqual(w["overall"]["H"], w["overall"][route["challenger"]])
            for model in ("L", "Reduced"):
                self.assertEqual(w["overall"][model]["Recall@200"], w["overall"]["B2"]["Recall@200"])
                self.assertEqual(w["overall"][model]["buyers"], 4)

    def test_single_fallback_route_is_fixed_across_weeks(self):
        prior = deepcopy(self.prior)
        leader = prior["selection"]["leading_challenger"]
        for w in prior["weeks"]:
            w["segments"]["31-90"][leader]["HitRate@12"] = 0.
            w["segments"]["31-90"]["B0"]["HitRate@12"] = .01
        choice = day15.policy_from_validation(prior, self.config)
        self.assertEqual(choice["routes"], {"1-7": leader, "8-30": leader, "31-90": "B0"})

    def test_tampered_selection_and_holdout_are_rejected(self):
        prior = deepcopy(self.prior)
        prior["selection"]["ranker"] = "Reduced"
        with self.assertRaisesRegex(ValueError, "selection"):
            day15.policy_from_validation(prior, self.config)
        meta = {"split": "validation", "week_start": self.config["calendar"]["holdout"].isoformat()}
        with self.assertRaisesRegex(ValueError, "validation week"):
            day15.score_week(None, None, meta, None, None, None, self.config)


class PublishedAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "reports"
        cls.prior = json.loads((root / "day-14/validation_comparison.json").read_bytes())
        cls.result = json.loads((root / "day-15/ablation.json").read_bytes())
        cls.config = load_config()

    def test_identical_training_groups_and_single_feature_change(self):
        original, train = self.prior["training"], self.result["training"]
        trial = self.prior["selection"]["ranker"]
        for key in ("groups", "rows", "positive_rows", "weeks"):
            self.assertEqual(train[key], original[key])
        self.assertEqual(train["parameters"], original["trials"][trial]["parameters"])
        self.assertEqual(train["trees"], original["trials"][trial]["trees"])
        self.assertEqual(train["parameters"]["device_type"], "gpu")
        self.assertEqual(train["retained"], list(day15.reduced_features(self.config)))
        self.assertEqual(train["removed"], self.config["ablation"]["remove"])
        self.assertEqual(self.result["lightgbm"], self.prior["lightgbm"])

    def test_reproduces_all_original_methods_and_unmatched_buyers(self):
        for w, old in zip(self.result["weeks"], self.prior["weeks"], strict=True):
            self.assertEqual(w["week_start"], old["week_start"])
            self.assertEqual(w["unmatched_scored_zero"], old["unmatched_scored_zero"])
            for name, row in old["overall"].items():
                self.assertEqual(w["overall"][name], row)
            n = old["overall"]["B2"]["buyers"]
            self.assertEqual(sum(v["buyers"] for v in w["segments"].values()), n)
            for name, row in w["overall"].items():
                self.assertEqual(row["buyers"], n)
                self.assertEqual(w["gpu_check"][name]["verified_buyers"], n)
            for row in [w["overall"], *w["segments"].values()]:
                for name in ("L", "Reduced"):
                    self.assertEqual(row[name]["Recall@200"], row["B2"]["Recall@200"])

    def test_recompute_changes_from_unrounded_segment_and_week_scores(self):
        for w in self.result["weeks"]:
            for new, old in CONTRASTS:
                comparison = w["contrasts"][f"{new}_minus_{old}"]
                a, b = w["overall"][new], w["overall"][old]
                parts = comparison["contributions"]
                self.assertLessEqual(comparison["max_abs_error"], TOLERANCE)
                self.assertEqual(comparison["articles_added"] - comparison["articles_lost"],
                                 a["distinct_shown"] - b["distinct_shown"])
                for name, change in comparison["delta"].items():
                    self.assertAlmostEqual(change, a[name] - b[name], delta=TOLERANCE)
                    total = fsum(parts[g][name] for g in BANDS)
                    self.assertAlmostEqual(total, change, delta=TOLERANCE)
                for g, row in w["segments"].items():
                    for key in KEYS:
                        expected = row["buyers"] * (row[new][key] - row[old][key]) / a["buyers"]
                        self.assertAlmostEqual(expected, parts[g][key], delta=TOLERANCE)
        for name, means in self.result["weekly_mean"].items():
            for key, value in means.items():
                self.assertEqual(value, fmean(w["overall"][name][key] for w in self.result["weeks"]))

    def test_policy_and_coverage_decision_follow_prior_validation(self):
        policy = self.result["policy"]
        for key, value in day15.policy_from_validation(self.prior, self.config).items():
            self.assertEqual(policy[key], value)
        for key, value in check_hybrid(self.result["weeks"], self.config).items():
            self.assertEqual(policy[key], value)
        for week in self.result["weeks"]:
            for g, method in policy["routes"].items():
                self.assertEqual(week["segments"][g]["H"], week["segments"][g][method])
        means = self.result["weekly_mean"]
        self.assertAlmostEqual(policy["coverage_ratio"], means["H"]["coverage"] / means["B1"]["coverage"])
        self.assertLess(policy["coverage_ratio"], policy["min_coverage_ratio"])
        self.assertFalse(policy["validation_passed"])
        for field in ("customer_id", "article_id", self.config["calendar"]["holdout"].isoformat()):
            self.assertNotIn(field, json.dumps(self.result))
