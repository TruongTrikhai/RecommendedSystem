"""Hand calculations with synthetic IDs only."""

import unittest
from fractions import Fraction
from itertools import combinations, permutations, product

from src.day07 import example
from src.metrics import BuyerScore, average_precision, evaluate_week, paired_intervals
from src.protocol import load_config


RANKING = load_config()["ranking"]
CUTOFFS = {name: RANKING[name] for name in ("display_k", "candidate_k")}


class PairedIntervalTests(unittest.TestCase):
    def test_same_scores_have_zero_effect_even_in_reverse_order(self):
        scores = {"a": BuyerScore(1, 1, True), "b": BuyerScore(0, 0, False)}
        other = dict(reversed(list(scores.items())))
        result = paired_intervals(scores, other, load_config()["inference"])
        for metric in ("map", "hit"):
            self.assertEqual(result[metric + "_delta"], 0)
            self.assertEqual(result[metric + "_delta_ci"], (0, 0))

    def test_bootstrap_pairs_by_id_and_preserves_joint_differences(self):
        settings = load_config()["inference"]
        miss, hit = BuyerScore(0, 0, False), BuyerScore(.5, 1, True)
        base, h = {"a": miss, "b": miss}, {"b": hit, "a": miss}
        result = paired_intervals(h, base, settings)
        self.assertEqual(result["hit_delta"], .5)
        self.assertEqual(result["map_delta"], .25)
        self.assertEqual(result["map_delta_ci"], (0, .5))
        self.assertEqual(result["hit_delta_ci"], (0, 1))
        self.assertEqual(result, paired_intervals(h, base, settings))
        with self.assertRaises(ValueError):
            paired_intervals({"a": hit}, base, settings)


class BuyerMetricTests(unittest.TestCase):
    def test_duplicate_purchase_counts_once_and_precision_uses_hit_ranks(self):
        # Hits at positions 1 and 3. Two distinct labels, despite three rows.
        self.assertAlmostEqual(average_precision(["02", "02", "13"], ["02", "01", "13"], 12),
                               (1 + 2 / 3) / 2)

    def test_more_than_twelve_purchases_caps_only_the_ap_denominator(self):
        items = [f"{n:03}" for n in range(15)]
        _, scores = evaluate_week({"A": items}, {"A": items}, {"A": items[:12]}, **CUTOFFS)
        self.assertEqual(scores["A"], BuyerScore(1, 12 / 15, True))

    def test_rank_boundaries(self):
        items = [f"{n:03}" for n in range(1, 202)]
        for rank, expected in (
            (12, BuyerScore(1 / 12, 1, True)),
            (13, BuyerScore(0, 1, False)),
            (200, BuyerScore(0, 1, False)),
            (201, BuyerScore(0, 0, False)),
        ):
            with self.subTest(rank=rank):
                _, scores = evaluate_week({"A": items}, {"A": [items[rank - 1]]},
                                          {"A": items}, **CUTOFFS)
                self.assertEqual(scores["A"], expected)

    def test_label_outside_catalog_stays_in_both_denominators(self):
        metrics, scores = evaluate_week(
            {"A": ["01"]}, {"A": ["01", "99", "99"]}, {"A": ["01"]}, **CUTOFFS
        )
        self.assertEqual(scores["A"], BuyerScore(1 / 2, 1 / 2, True))
        self.assertEqual(metrics["catalog_size"], 1)
        self.assertEqual(metrics["coverage"], 1)

    def test_empty_and_missing_predictions_keep_buyers_in_the_mean(self):
        history = {c: ["01", "02"] for c in "ABCD"}
        labels = {c: ["01"] for c in history}
        metrics, scores = evaluate_week(
            history, labels, {"A": ["01"], "B": [], "C": ["02"]}, **CUTOFFS
        )
        for user in "BCD":
            self.assertEqual(scores[user], BuyerScore(0, 0, False))
        for metric in ("MAP@12", "Recall@200", "HitRate@12"):
            self.assertEqual(metrics[metric], 1 / 4)

    def test_duplicate_predictions_rejected_even_below_the_display_cutoff(self):
        shown = [str(n) for n in range(12)]
        for ranked in (["1", "1"], [*shown, "1"]):
            with self.subTest(ranked=ranked), self.assertRaisesRegex(ValueError, "Deduplicate"):
                evaluate_week({"A": shown}, {"A": ["1"]}, {"A": ranked}, **CUTOFFS)

    def test_future_item_cannot_be_recommended(self):
        with self.assertRaisesRegex(ValueError, "historical catalog"):
            evaluate_week({"A": ["01"]}, {"A": ["99"]}, {"A": ["99"]}, **CUTOFFS)


class WeeklyMetricTests(unittest.TestCase):
    def test_all_short_rankings_against_exact_fractions(self):
        # 65 rankings, 31 nonempty purchase sets (including 99), four cutoff pairs.
        catalog = ("01", "02", "03", "04")
        rankings = [r for n in range(5) for r in permutations(catalog, n)]
        labels = [p for n in range(1, 6) for p in combinations((*catalog, "99"), n)]
        cutoffs = [(1, 2), (2, 3), (3, 4), (12, 200)]
        for ranked, truth, (k, cap) in product(rankings, labels, cutoffs):
            display = ranked[:k]
            # Calculate precision directly from each prefix, independently of the running sum.
            positions = [display.index(item) + 1 for item in truth if item in display]
            total = sum((Fraction(len(set(display[:p]).intersection(truth)), p)
                         for p in positions), Fraction(0))
            expected_ap = total / min(k, len(truth))
            expected_recall = Fraction(sum(t in ranked[:cap] for t in truth), len(truth))
            metrics, _ = evaluate_week({"A": catalog}, {"A": truth}, {"A": ranked},
                                       display_k=k, candidate_k=cap)
            case = (ranked, truth, k, cap)
            self.assertAlmostEqual(metrics[f"MAP@{k}"], float(expected_ap), msg=case)
            self.assertAlmostEqual(metrics[f"Recall@{cap}"], float(expected_recall), msg=case)
            self.assertEqual(metrics[f"HitRate@{k}"], bool(positions), msg=case)
            self.assertEqual(metrics["coverage"], len(display) / len(catalog), msg=case)

    def test_reordering_helps_ap_without_changing_candidate_recall_or_hit_rate(self):
        result = example()
        original, first = result["Original"]
        reordered, second = result["Reordered"]
        self.assertAlmostEqual(original["MAP@12"], 5 / 18)
        self.assertAlmostEqual(reordered["MAP@12"], 7 / 18)
        self.assertAlmostEqual(first["A"].ap, 1 / 3)
        self.assertAlmostEqual(second["A"].ap, 2 / 3)
        self.assertEqual({u: s.recall for u, s in first.items()},
                         {u: s.recall for u, s in second.items()})
        for metrics in (original, reordered):
            self.assertEqual(metrics["purchase_rate"], 3 / 4)
            self.assertEqual(metrics["HitRate@12"], 2 / 3)
            # Mean of (2/3, 1, 0) across buyers. Pooling all labels would give 3/5.
            self.assertAlmostEqual(metrics["Recall@200"], 5 / 9)
            self.assertEqual(metrics["repeat_share"], 3 / 36)
        self.assertEqual(original["coverage"], 12 / 14)
        self.assertEqual(reordered["coverage"], 13 / 14)

    def test_only_history_defines_eligibility_and_only_buyers_contribute_slots(self):
        history = {"A": ["01"], "B": ["02"], "C": ["03"]}
        purchases = {"A": ["01"], "B": ["03"], "C": [], "new": ["03"]}
        rankings = {"A": ["01", "02"], "B": ["01"], "C": ["03"], "new": ["03"]}
        metrics, scores = evaluate_week(history, purchases, rankings, **CUTOFFS)
        self.assertEqual(set(scores), {"A", "B"})
        self.assertEqual(metrics["purchase_rate"], 2 / 3)
        self.assertEqual(metrics["HitRate@12"], 1 / 2)
        self.assertEqual(metrics["coverage"], 2 / 3)
        self.assertEqual(metrics["repeat_share"], 1 / 3)
        self.assertEqual((metrics["repeat_slots"], metrics["shown_slots"]), (1, 3))

    def test_purchase_rate_and_hit_rate_have_different_populations(self):
        history = {f"u{n}": ["01", "02"] for n in range(100)}
        labels = {f"u{n}": ["01"] for n in range(20)}
        rankings = {f"u{n}": ["01" if n < 5 else "02"] for n in range(100)}
        metrics, scores = evaluate_week(history, labels, rankings, **CUTOFFS)
        self.assertEqual(len(scores), 20)
        self.assertEqual(metrics["purchase_rate"], 20 / 100)
        self.assertEqual(metrics["HitRate@12"], 5 / 20)

    def test_undefined_rates_are_distinct_from_zero(self):
        for history, purchases, purchase_rate in (({}, {}, None), ({"A": ["01"]}, {}, 0)):
            metrics, scores = evaluate_week(history, purchases, {}, **CUTOFFS)
            self.assertEqual(scores, {})
            self.assertEqual(metrics["purchase_rate"], purchase_rate)
            for name in ("MAP@12", "HitRate@12", "Recall@200", "coverage", "repeat_share"):
                self.assertIsNone(metrics[name])
        metrics, _ = evaluate_week({"A": ["01"]}, {"A": ["01"]}, {}, **CUTOFFS)
        self.assertEqual(metrics["coverage"], 0)
        self.assertIsNone(metrics["repeat_share"])

    def test_cutoffs_are_configurable(self):
        data = {"A": ["01", "02", "03"]}
        metrics, _ = evaluate_week(data, data, data, display_k=1, candidate_k=2)
        self.assertEqual(metrics["MAP@1"], 1)
        self.assertEqual(metrics["Recall@2"], 2 / 3)
        self.assertEqual(metrics["distinct_shown"], 1)
        for display, candidates in ((0, 200), (12, 11)):
            with self.assertRaises(ValueError):
                evaluate_week(data, data, data, display_k=display, candidate_k=candidates)

    def test_reject_empty_histories_and_ambiguous_article_ids(self):
        for history in ({"A": []}, {"A": [1]}, {"A": [""]}, {"A": "01"}):
            with self.subTest(history=history), self.assertRaises(ValueError):
                evaluate_week(history, {}, {}, **CUTOFFS)
        for ranked in ("01", {"01"}, [1]):
            with self.subTest(ranked=ranked), self.assertRaises(ValueError):
                evaluate_week({"A": ["01"]}, {"A": ["01"]}, {"A": ranked}, **CUTOFFS)
            with self.assertRaises(ValueError):
                average_precision(["01"], ranked, 12)


if __name__ == "__main__":
    unittest.main()
