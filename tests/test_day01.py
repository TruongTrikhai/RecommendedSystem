import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from src.day01 import average_precision, worked_example
from src.protocol import CONFIG, load_config, recommendation, select_challenger, window


class StudyCalendarTests(unittest.TestCase):
    def test_holdout_boundaries(self):
        calendar = load_config()["calendar"]
        self.assertEqual(
            window(calendar["holdout"], calendar),
            (date(2020, 6, 18), date(2020, 9, 16), date(2020, 9, 23)),
        )
        self.assertEqual(window(calendar["validation"][-1], calendar)[2], calendar["holdout"])

    def test_overlapping_labels_are_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.toml"
            path.write_text(
                CONFIG.read_text(encoding="utf-8").replace("2020-09-16", "2020-09-15"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "disjoint"):
                load_config(path)


class HandCalculationTests(unittest.TestCase):
    def test_different_denominators_and_ranking(self):
        scores = worked_example(12)
        self.assertAlmostEqual(scores["observed purchase rate"], 3 / 5)
        self.assertAlmostEqual(scores["B0 HitRate@12"], 2 / 3)
        self.assertAlmostEqual(scores["personalized HitRate@12"], 2 / 3)
        self.assertAlmostEqual(scores["B0 MAP@12"], 1 / 6)
        self.assertAlmostEqual(scores["personalized MAP@12"], 4 / 9)

    def test_missing_item_still_counts_in_denominator(self):
        self.assertEqual(average_precision({"02", "13"}, ["01", "02"], 12), 0.25)
        self.assertEqual(average_precision({"99"}, [], 12), 0)

    def test_cutoff_and_more_than_twelve_purchases(self):
        ranked = [str(i) for i in range(13)]
        self.assertEqual(average_precision(set(ranked), ranked, 12), 1)
        self.assertEqual(average_precision({"12"}, ranked, 12), 0)

    def test_nonbuyer_and_duplicate_predictions(self):
        with self.assertRaises(ValueError):
            average_precision(set(), ["01"], 12)
        with self.assertRaises(ValueError):
            average_precision({"01"}, ["01", "01"], 12)


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.scores = {
            "B0": [0.09, 0.10, 0.12],
            "B1": [0.11, 0.12, 0.12],
            "B2": [0.11, 0.12, 0.12],
            "L": [0.11, 0.10, 0.11],
        }

    def decide(self, **changes):
        example = {
            "wins": 2,
            "map_delta_ci": (0.001, 0.003),
            "hit_rate": 0.195,
            "b0_hit_rate": 0.20,
            "coverage": 0.38,
            "b1_coverage": 0.40,
        }
        return recommendation(self.config, **(example | changes))

    def test_prefer_simpler_model_and_count_strict_wins(self):
        self.assertEqual(select_challenger(self.scores, self.config), ("B1", 2))

    def test_cannot_use_an_extra_holdout_score_for_selection(self):
        self.scores["L"].append(1)
        with self.assertRaises(ValueError):
            select_challenger(self.scores, self.config)

    def test_allowed_drops_are_inclusive(self):
        self.assertEqual(self.decide(), "propose A/B")

    def test_each_condition_is_required(self):
        for change in (
            {"hit_rate": 0.1949},
            {"coverage": 0.3799},
            {"wins": 1},
            {"map_delta_ci": (0, 0.005)},
            {"b1_coverage": 0},
        ):
            with self.subTest(change=change):
                self.assertEqual(self.decide(**change), "investigate")

    def test_negative_interval_retains_baseline(self):
        self.assertEqual(self.decide(map_delta_ci=(-0.005, -0.001)), "keep B0")

    def test_reject_invalid_evidence(self):
        with self.assertRaises(ValueError):
            self.decide(map_delta_ci=(0.1, -0.1))
        with self.assertRaises(ValueError):
            self.decide(hit_rate=float("nan"))
