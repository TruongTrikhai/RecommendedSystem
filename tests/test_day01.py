import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from src.day01 import average_precision, worked_example
from src.protocol import (BANDS, CONFIG, check_hybrid, fallback_groups, load_config,
                          recommendation, select_candidates, select_challenger, window)


class StudyCalendarTests(unittest.TestCase):
    def test_four_train_weeks_and_cutoff(self):
        calendar = load_config()["calendar"]
        self.assertEqual(calendar["train"], [date(2020, 7, 29), date(2020, 8, 5),
                                             date(2020, 8, 12), date(2020, 8, 19)])
        self.assertEqual(window(calendar["train"][-1], calendar)[2], calendar["validation"][0])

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
            "hit_delta_ci": (0.01, 0.02),
            "group_hit_deltas": dict.fromkeys(BANDS, -0.005),
            "validation_passed": True,
        }
        return recommendation(self.config, **(example | changes))

    def test_prefer_simpler_model(self):
        self.assertEqual(select_challenger(self.scores, self.config), "B1")

    def test_cannot_use_an_extra_holdout_score_for_selection(self):
        self.scores["L"].append(1)
        with self.assertRaises(ValueError):
            select_challenger(self.scores, self.config)

    def test_allowed_drops_are_inclusive(self):
        self.assertEqual(self.decide(), "propose A/B")

    def test_each_condition_is_required(self):
        for change in (
            {"hit_delta_ci": (0.00999, 0.02)},
            {"hit_delta_ci": (-0.002, 0.002)},
            {"group_hit_deltas": {"1-7": 0.08, "8-30": 0, "31-90": -0.0051}},
            {"wins": 1},
            {"map_delta_ci": (0, 0.005)},
            {"validation_passed": False},
        ):
            with self.subTest(change=change):
                self.assertEqual(self.decide(**change), "investigate")

    def test_negative_interval_retains_baseline(self):
        self.assertEqual(self.decide(map_delta_ci=(-0.005, -0.001)), "keep B0")
        self.assertEqual(self.decide(hit_delta_ci=(-0.005, -0.001)), "keep B0")
        self.assertEqual(self.decide(hit_delta_ci=(-0.005, 0)), "investigate")

    def test_reject_invalid_evidence(self):
        with self.assertRaises(ValueError):
            self.decide(map_delta_ci=(0.1, -0.1))
        with self.assertRaises(ValueError):
            self.decide(hit_delta_ci=(float("nan"), 0.1))
        with self.assertRaises(ValueError):
            self.decide(group_hit_deltas={"1-7": 0})

    def weeks(self):
        return [{"week_start": d.isoformat(), "overall": {
            "B0": {"MAP@12": .02, "HitRate@12": .1},
            "B1": {"coverage": .4}, "H": {"coverage": .38, "HitRate@12": .095, "MAP@12": .03},
            "B2": {"Recall@200": .2}, "C3": {"Recall@200": .21},
        }, "segments": {g: {"B2": {"HitRate@12": .095}, "B0": {"HitRate@12": .1},
                            "H": {"HitRate@12": .095}}
                        for g in BANDS}} for d in self.config["calendar"]["validation"]]

    def test_group_floor_uses_mean_delta_vs_b0(self):
        weeks = self.weeks()
        self.assertEqual(fallback_groups(weeks, "B2", self.config), ())
        weeks[0]["segments"]["31-90"]["B2"]["HitRate@12"] = .094
        self.assertEqual(fallback_groups(weeks, "B2", self.config), ("31-90",))
        weeks[1]["segments"]["31-90"]["B2"]["HitRate@12"] = .096
        self.assertEqual(fallback_groups(weeks, "B2", self.config), ())
        weeks[2]["week_start"] = "2020-09-16"
        with self.assertRaises(ValueError):
            fallback_groups(weeks, "B2", self.config)

    def test_wins_and_guardrails_apply_to_the_hybrid(self):
        weeks = self.weeks()
        weeks[0]["overall"]["H"]["MAP@12"] = .02
        result = check_hybrid(weeks, self.config)
        self.assertEqual(result["wins"], 2)
        self.assertTrue(result["validation_passed"])
        weeks[1]["segments"]["31-90"]["H"]["HitRate@12"] = .094
        self.assertFalse(check_hybrid(weeks, self.config)["validation_passed"])
        for field, value in (("coverage", .379), ("HitRate@12", .094)):
            weeks = self.weeks()
            weeks[0]["overall"]["H"][field] = value
            self.assertFalse(check_hybrid(weeks, self.config)["validation_passed"])

    def test_retrieval_requires_both_gain_and_two_strict_wins(self):
        weeks = self.weeks()
        self.assertEqual(select_candidates(weeks, self.config), "C3")
        weeks[0]["overall"]["C3"]["Recall@200"] = .20
        self.assertEqual(select_candidates(weeks, self.config), "B2")
        weeks[1]["overall"]["C3"]["Recall@200"] = .20
        weeks[2]["overall"]["C3"]["Recall@200"] = .30
        self.assertEqual(select_candidates(weeks, self.config), "B2")
