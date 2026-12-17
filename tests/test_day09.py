import json
import unittest
from collections import Counter, defaultdict
from datetime import timedelta
from itertools import permutations
from pathlib import Path
from random import Random
from statistics import fmean
from tempfile import TemporaryDirectory

import duckdb

from scripts.build_day09_notebook import FILES, build
from src.baselines import build_lists
from src.copurchase import build_neighbors, merge_candidates, related_items
from src.day08 import hybrid_rankings
from src.day09 import retrieval_counts, score_week
from src.metrics import evaluate_week
from src.protocol import check_hybrid, fallback_groups, load_config


class CoPurchaseTests(unittest.TestCase):
    def test_hybrid_coverage_uses_the_union_shown_to_buyers(self):
        history = {"a": ["x"], "b": ["y"], "c": ["z"], "d": ["w"]}
        labels = {"a": ["x"], "b": ["y"], "c": ["z"]}
        recency = {"a": 7, "b": 30, "c": 31, "d": 90}
        baseline = dict.fromkeys(history, ["x"])
        lists = hybrid_rankings(labels, recency, baseline, history, ("31-90",))
        self.assertEqual(lists, {"a": ["x"], "b": ["y"], "c": ["x"]})
        metrics, _ = evaluate_week(history, labels, lists, display_k=12, candidate_k=200)
        self.assertEqual(metrics["distinct_shown"], 2)
        self.assertEqual(metrics["coverage"], 2 / 4)
        self.assertAlmostEqual(metrics["HitRate@12"], 2 / 3)

    def setUp(self):
        self.config = load_config()
        self.t = self.config["calendar"]["validation"][0]
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE development(customer_id VARCHAR, article_id VARCHAR, t_dat DATE)")

    def events(self, rows):
        self.db.executemany("INSERT INTO development VALUES (?, ?, ?)", [
            (user, item, self.t + timedelta(days=offset)) for user, item, offset in rows
        ])

    def test_same_shopper_same_day_one_vote_per_pair(self):
        self.events([
            ("a", "01", -90), ("a", "02", -90), ("a", "02", -90),
            ("a", "01", -1), ("a", "02", -1), ("a", "03", -2),
            ("b", "03", -1), ("a", "04", -91), ("a", "01", -91),
            ("c", "01", -2), ("c", "05", -2), ("c", "05", -2),
        ])
        self.assertEqual(build_neighbors(self.db, self.t, self.config),
                         {"01": [("02", 2)], "02": [("01", 2)]})
        self.config["copurchase"]["min_baskets"] = 1
        links = build_neighbors(self.db, self.t, self.config)
        self.assertEqual(links["01"], [("02", 2), ("05", 1)])
        self.assertNotIn("03", links)
        self.assertNotIn("04", links)

    def test_partitioned_query_matches_independent_python_basket_counts(self):
        rng = Random(42)
        rows = [(str(rng.randrange(8)), f"{rng.randrange(14):02}", -rng.randint(1, 6))
                for _ in range(320)]
        self.events(rows)
        baskets = defaultdict(set)
        for user, item, day in rows:
            baskets[user, day].add(item)
        counts = defaultdict(Counter)
        for items in baskets.values():
            for source, target in permutations(items, 2):
                counts[source][target] += 1
        self.config["copurchase"]["neighbors_per_item"] = 3
        expected = {}
        for source, pairs in counts.items():
            links = [(k, n) for k, n in pairs.items() if n >= 2]
            if links:
                expected[source] = sorted(links, key=lambda x: (-x[1], x[0]))[:3]
        for parts in (1, 8):
            with self.subTest(parts=parts):
                self.assertEqual(build_neighbors(self.db, self.t, self.config, parts=parts), expected)

    def test_label_week_changes_cannot_reorder_candidates(self):
        self.events([("a", "x", -3), ("a", "y", -3), ("b", "x", -1), ("b", "y", -1)])

        def candidates():
            links = build_neighbors(self.db, self.t, self.config)
            history, _, lists = build_lists(self.db, self.t, self.config)
            return links, {u: merge_candidates(past, lists["B1"][u], links, 5, 200)
                           for u, past in history.items()}

        before = candidates()
        self.events([(user, item, day) for user, day in (("a", 0), ("c", 6)) for item in ("x", "z")])
        self.assertEqual(before, candidates())
        later = build_neighbors(self.db, self.t + timedelta(days=7), self.config)
        self.assertIn(("z", 2), later["x"])

    def test_alternating_sources_keep_seeds_and_remove_overlaps(self):
        previous = ["01", "02", "09"]
        links = {"01": [("02", 5), ("06", 4)], "02": [("07", 3), ("03", 2)],
                 "09": [("10", 4)]}
        self.assertEqual(list(related_items(previous, links, 2)), ["02", "07", "06", "03"])
        b1 = previous + ["03", "04", "05", "06", "07", "08"]
        self.assertEqual(merge_candidates(previous, b1, links, 2, 8),
                         ["01", "02", "09", "03", "07", "04", "06", "05"])
        self.assertEqual(merge_candidates(previous, b1, {}, 2, 200), b1)
        self.assertEqual(merge_candidates(previous, b1, links, 2, 2), previous[:2])
        self.assertEqual(merge_candidates(previous, previous, links, 2, 200),
                         previous + ["07", "06", "03"])

    def test_one_correct_item_replaces_another_at_rank_200(self):
        self.events([("target", "seed", -8)] +
                    [(u, i, -20) for u in ("a", "b") for i in ("seed", "new")] +
                    [(f"u{i}", f"p{i:03}", -1) for i in range(200)])
        self.db.execute("""
            CREATE TABLE weekly_items AS SELECT ? AS week_start, 'target' AS customer_id,
                unnest(['seed', 'new', 'p198', 'unseen']) AS article_id
        """, [self.t])
        self.db.execute("""
            CREATE TABLE weekly_outcomes AS
            SELECT ? AS week_start, 'validation' AS split, customer_id,
                   ?::DATE - max(t_dat) AS recency_days, customer_id = 'target' AS bought_7d,
                   CASE WHEN customer_id = 'target' THEN 4 ELSE 0 END AS items_7d
            FROM development GROUP BY customer_id
        """, [self.t, self.t])
        week = score_week(self.db, self.t, self.config)
        self.assertEqual(week["candidate_range"], {"B1": [200, 200], "B2": [200, 200]})
        total = week["overall"]
        self.assertEqual(total["items"], {
            "labels": 4, "both": 1, "only_B1": 1, "only_B2": 1,
            "neither": 1, "net_items": 0, "new_candidates": 1,
        })
        self.assertEqual(total["items"], week["segments"]["8-30"]["items"])
        self.assertIsNone(week["segments"]["1-7"]["delta"]["Recall@200"])
        self.assertEqual(total["B1"]["Recall@200"], 0.5)
        self.assertEqual(total["delta"]["Recall@200"], 0)
        self.assertAlmostEqual(total["B2"]["MAP@12"], (1 + 2 / 3) / 4)

    def test_item_turnover_counts_purchased_pairs_not_buyers_or_rows(self):
        labels = {"a": ["x", "x", "y", "z"], "b": ["x"]}
        lists = {"B1": {"a": ["z"], "b": ["x"]}, "B2": {"a": ["x", "y"], "b": []}}
        counts = retrieval_counts(list(labels), labels, lists)
        self.assertEqual((counts["labels"], counts["only_B1"], counts["only_B2"]), (4, 2, 2))

    def test_date_guard_precedes_table_access(self):
        calendar = self.config["calendar"]
        for cutoff in [*calendar["train"], calendar["holdout"]]:
            with self.assertRaisesRegex(ValueError, "validation"):
                score_week(self.db, cutoff, self.config)

    def test_private_notebook_executes_day09_with_cuda_and_bundled_sql(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            build("owner", dest)
            meta = json.loads((dest / "kernel-metadata.json").read_text())
            self.assertEqual(meta["code_file"], "day09.ipynb")
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(meta["kernel_sources"], [
                "owner/hm-personalization-day-02", "owner/hm-personalization-day-04",
            ])
            cells = json.loads((dest / meta["code_file"]).read_text())["cells"]
            self.assertIn("sql/04_copurchases.sql", FILES)
            self.assertIn("from src.day09 import prepare", "".join(cells[-1]["source"]))
            self.assertIn("verify_gpu=True", "".join(cells[-1]["source"]))


class PublishedRetrievalTests(unittest.TestCase):
    def test_replay_checks_the_actual_group_policy_and_top_lists(self):
        weeks, config = self.report["weeks"], load_config()
        replay = self.report["exploratory_replay"]
        for model in ("B1", "B2"):
            self.assertEqual(fallback_groups(weeks, model, config), ("31-90",))
        self.assertEqual(replay["fallback"], ["31-90"])
        self.assertEqual(replay["challenger"], "B2")
        self.assertEqual({**replay, **check_hybrid(weeks, config)}, replay)
        for old, week in zip(self.day08["weeks"], weeks, strict=True):
            total = week["overall"]
            self.assertEqual(total["B0"], old["overall"]["B0"])
            self.assertEqual(week["gpu_check"]["H"]["verified_buyers"], total["buyers"])
            self.assertEqual(total["H"]["catalog_size"], total["B1"]["catalog_size"])
            self.assertEqual(total["H"]["coverage"],
                             total["H"]["distinct_shown"] / total["H"]["catalog_size"])
            for name, group in week["segments"].items():
                expected = "B0" if name in replay["fallback"] else "B2"
                self.assertEqual(group["H"], group[expected])
            for metric in ("MAP@12", "HitRate@12", "Recall@200"):
                self.assertAlmostEqual(total["H"][metric], sum(
                    g["buyers"] * g["H"][metric] for g in week["segments"].values()
                ) / total["buyers"])

    @classmethod
    def setUpClass(cls):
        reports = Path(__file__).resolve().parents[1] / "reports"
        cls.day08 = json.loads((reports / "day-08/validation.json").read_text(encoding="utf-8"))
        cls.report = json.loads((reports / "day-09/copurchases.json").read_text(encoding="utf-8"))

    def test_identical_reference_and_candidate_budget(self):
        self.assertEqual(self.report["rule"], load_config()["copurchase"])
        for old, new in zip(self.day08["weeks"], self.report["weeks"], strict=True):
            self.assertEqual(old["week_start"], new["week_start"])
            self.assertEqual(new["overall"]["B1"], old["overall"]["B1"])
            self.assertEqual(new["overall"]["items"]["labels"], old["item_labels"])
            self.assertEqual(new["candidate_range"], {"B1": [200, 200], "B2": [200, 200]})
            self.assertLessEqual(new["directed_links"],
                                 new["source_items"] * self.report["rule"]["neighbors_per_item"])
            for name in ("B1", "B2"):
                self.assertEqual(new["gpu_check"][name]["verified_buyers"], old["overall"]["buyers"])
                self.assertEqual(new["overall"][name]["catalog_size"],
                                 old["overall"]["B1"]["catalog_size"])
            for name, group in new["segments"].items():
                self.assertEqual(group["buyers"], old["segments"][name]["buyers"])
                self.assertEqual(group["B1"], old["segments"][name]["B1"])

    def test_disjoint_item_outcomes_and_weighted_segment_scores(self):
        for week in self.report["weeks"]:
            total = week["overall"]
            groups = list(week["segments"].values())
            for key, value in total["items"].items():
                self.assertEqual(value, sum(g["items"][key] for g in groups))
            for row in [total, *groups]:
                items = row["items"]
                for key in ("both", "only_B1", "only_B2", "neither"):
                    self.assertGreaterEqual(items[key], 0)
                self.assertEqual(items["labels"], sum(items[k] for k in
                                                     ("both", "only_B1", "only_B2", "neither")))
                self.assertEqual(items["net_items"], items["only_B2"] - items["only_B1"])
                self.assertGreaterEqual(items["new_candidates"], max(items["only_B1"], items["only_B2"]))
                self.assertAlmostEqual(row["delta"]["HitRate@12"] * row["buyers"],
                                       row["gained_hits"] - row["lost_hits"])
                for key in ("MAP@12", "HitRate@12", "Recall@200"):
                    self.assertAlmostEqual(row["delta"][key], row["B2"][key] - row["B1"][key])
            for key in total["delta"]:
                self.assertAlmostEqual(total["B2"][key], sum(
                    g["B2"][key] * g["buyers"] for g in groups
                ) / total["buyers"])
        for name, metrics in self.report["weekly_mean"].items():
            for key, value in metrics.items():
                self.assertAlmostEqual(value, fmean(
                    w["overall"][name][key] for w in self.report["weeks"]
                ))


if __name__ == "__main__":
    unittest.main()
