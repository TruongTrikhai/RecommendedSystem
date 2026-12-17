import json
import unittest
from datetime import timedelta
from pathlib import Path
from random import Random
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb

from scripts.build_day11_notebook import FILES, build
from src.day11 import score_week, tune, turnover, weekly_inputs
from src.expanded import (additions, build_pools, expand, prepare_age_bands,
                          source_tables, variant_stream)
from src.protocol import load_config, select_candidates


ROOT = Path(__file__).resolve().parents[1]


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.cutoff = self.config["calendar"]["validation"][0]
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute("""
            CREATE TABLE development(customer_id VARCHAR, article_id VARCHAR, t_dat DATE);
            CREATE TABLE customers(customer_id VARCHAR, age VARCHAR);
            CREATE TABLE articles(article_id VARCHAR, product_code VARCHAR);
            INSERT INTO customers VALUES ('buyer', '24.0'), ('peer', '20'),
                ('other', '25'), ('missing', NULL), ('second', '21');
            INSERT INTO articles VALUES ('01', 'A'), ('02', 'A'), ('03', 'A'),
                ('old', 'A'), ('future', 'A'), ('04', 'B'), ('05', 'B'), ('06', 'B');
        """)
        self.events([("buyer", "01", -21), ("other", "02", -90), ("other", "old", -91),
                     ("peer", "03", -7), ("peer", "03", -7), ("peer", "03", -1),
                     ("peer", "04", -4), ("second", "04", -5), ("second", "06", -8),
                     ("other", "05", -2), ("missing", "06", -1), ("buyer", "future", 0)])
        prepare_age_bands(self.db)

    def events(self, rows):
        self.db.executemany("INSERT INTO development VALUES (?, ?, ?)", [
            (user, item, self.cutoff + timedelta(days=day)) for user, item, day in rows
        ])

    def test_distinct_buyers_age_boundaries_and_static_missing_age(self):
        _, popular = source_tables(self.db, self.cutoff, self.config)
        self.assertEqual(popular, {"under-25": ["04", "03"], "25-34": ["05"]})
        self.assertIsNone(self.db.execute(
            "SELECT age_band FROM age_bands WHERE customer_id = 'missing'"
        ).fetchone()[0])

    def test_variant_window_includes_day_90_but_excludes_day_91_and_future(self):
        siblings, _ = source_tables(self.db, self.cutoff, self.config)
        self.assertEqual(list(variant_stream(["01"], siblings, 5)), ["03", "02"])
        self.assertFalse({"old", "future"}.intersection(siblings))

    def test_future_purchases_cannot_change_sources_or_rankings_for_fixed_users(self):
        def snapshot():
            return (source_tables(self.db, self.cutoff, self.config),
                    build_pools(self.db, self.cutoff, self.config, {"buyer": "under-25"},
                                self.config["retrieval"]["quotas"]))

        before = snapshot()
        self.events([("buyer", "02", 0), ("peer", "future", 1), ("second", "future", 1),
                     ("buyer", "03", 6), ("other", "04", 7)])
        self.assertEqual(snapshot(), before)

    def test_scoring_keeps_missing_age_and_out_of_catalog_purchases(self):
        self.db.execute("""
            CREATE TABLE weekly_outcomes AS
            SELECT ?::DATE AS week_start, 'validation' AS split, customer_id,
                   ?::DATE - max(t_dat) AS recency_days,
                   customer_id IN ('buyer', 'missing') AS bought_7d,
                   CASE WHEN customer_id = 'buyer' THEN 2
                        WHEN customer_id = 'missing' THEN 1 ELSE 0 END AS items_7d
            FROM development WHERE t_dat < ? GROUP BY customer_id
        """, [self.cutoff] * 3)
        self.db.execute("""
            CREATE TABLE weekly_items AS
            SELECT ?::DATE AS week_start, * FROM (VALUES
                ('buyer', '02'), ('buyer', 'future'), ('missing', 'outside')
            ) AS t(customer_id, article_id)
        """, [self.cutoff])
        week = score_week(self.db, self.cutoff, self.config, {"variants": 5, "age": 10})
        total = week["overall"]
        self.assertEqual(week["buyers_without_age"], 1)
        self.assertEqual((total["buyers"], total["items"]["labels"]), (2, 3))
        self.assertEqual(total["B2"]["Recall@200"], 0)
        self.assertEqual(total["C3"]["Recall@200"], .25)
        self.assertEqual(total["items"]["gained"], {"variants": 1, "age": 0})

    def test_refuse_holdout_or_mixed_splits_before_querying_tables(self):
        cal = self.config["calendar"]
        for split, cutoff in (("train", self.cutoff), ("validation", cal["train"][0]),
                              ("holdout", cal["holdout"]), ("validation", cal["holdout"])):
            with self.subTest(split=split, cutoff=cutoff), self.assertRaises(ValueError):
                weekly_inputs(None, cutoff, split, self.config, [])


class QuotaTests(unittest.TestCase):
    def test_turnover_matches_set_differences_across_short_and_full_lists(self):
        rng = Random(42)
        catalog = [str(i) for i in range(40)]
        for _ in range(100):
            k = rng.randint(4, 20)
            b2 = rng.sample(catalog, rng.randint(1, k))
            protected = rng.randint(0, len(b2))
            quota = {"variants": k // 3, "age": k // 2}
            extra = additions(b2, rng.choices(catalog, k=20), rng.choices(catalog, k=20),
                              quota, protected, k)
            c3 = expand(b2, extra, k)
            self.assertEqual(c3[:protected], b2[:protected])
            self.assertLessEqual(len(c3), k)
            self.assertEqual(len(c3), len(set(c3)))
            self.assertTrue(len(c3) >= len(b2))
            self.assertEqual(set(extra), set(c3) - set(b2))
            truth = set(rng.sample(catalog, 9)) | {"outside"}
            counts = turnover(["a"], {"a": truth}, {"a": b2}, {"a": extra}, k)
            self.assertEqual(counts["lost"], len(truth.intersection(b2).difference(c3)))
            self.assertEqual(counts["neither"], len(truth.difference(b2, c3)))
            self.assertEqual(counts["net"], len(truth.intersection(c3)) - len(truth.intersection(b2)))
            for source in quota:
                self.assertLessEqual(counts["added_slots"][source], quota[source])
                self.assertEqual(counts["gained"][source], sum(
                    extra[item] == source for item in truth.intersection(c3).difference(b2)
                ))

    def test_overlap_gets_one_credit_and_unused_slots_revert_to_b2(self):
        b2 = ["a", "b", "c", "d", "e"]
        extra = additions(b2, ["b", "x", "x"], ["x", "y", "d"],
                          {"variants": 2, "age": 1}, 1, 5)
        self.assertEqual(extra, {"x": "variants", "y": "age"})
        self.assertEqual(expand(b2, extra, 5), ["a", "b", "c", "x", "y"])
        counts = turnover(["u"], {"u": ["a", "e", "x", "x", "y", "z"]},
                          {"u": b2}, {"u": extra}, 5)
        self.assertEqual(counts["gained"], {"variants": 1, "age": 1})
        self.assertEqual((counts["kept"], counts["lost"], counts["neither"], counts["net"]),
                         (1, 1, 1, 1))

    def test_repeat_prefix_is_protected_and_missing_age_leaves_b2_slots(self):
        b2 = ["a", "b", "c"]
        for protected, expected in ((2, ["a", "b", "x"]), (3, b2)):
            extra = additions(b2, ["x", "y"], [], {"variants": 2, "age": 1}, protected, 3)
            self.assertEqual(expand(b2, extra, 3), expected)
        self.assertEqual(additions(b2, [], [], {"variants": 1, "age": 2}, 1, 3), {})

    def test_choose_on_train_only_tie_order_and_equal_week_weights(self):
        cfg = load_config()
        train = cfg["calendar"]["train"]
        calls = []

        def fixture(db, cutoff, split, config, quotas):
            calls.append((cutoff, split))
            labels = {i: ["x"] for i in range(10 if cutoff == train[0] else 1)}
            a = {u: {"x": "variants"} if cutoff != train[0] else {} for u in labels}
            b = {u: {"x": "age"} if cutoff == train[0] else {} for u in labels}
            return None, None, dict.fromkeys(labels, []), [a, b, a], labels, 0

        with patch("src.day11.weekly_inputs", side_effect=fixture):
            result = tune(None, cfg)
        self.assertEqual(calls, [(t, "train") for t in train])
        self.assertEqual(result["mean_recalls"], [.75, .25, .75])
        self.assertEqual(result["quota"], cfg["retrieval"]["quotas"][0])

    def test_invalid_quotas_cannot_start_an_experiment(self):
        cfg = load_config()
        for pair in ((201, 0), (-1, 5), (5, 2.5)):
            cfg["retrieval"]["quotas"] = [{"variants": pair[0], "age": pair[1]}]
            with self.assertRaises(ValueError):
                tune(None, cfg)

    def test_private_gpu_notebook_bundles_sql_and_only_required_upstreams(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            build("owner", dest)
            meta = json.loads((dest / "kernel-metadata.json").read_text())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(meta["kernel_sources"], [
                "owner/hm-personalization-day-02", "owner/hm-personalization-day-04",
            ])
            self.assertIn("sql/05_age_popularity.sql", FILES)
            self.assertIn("sql/06_product_variants.sql", FILES)
            cells = json.loads((dest / meta["code_file"]).read_text())["cells"]
            self.assertIn("from src.day11 import prepare", "".join(cells[-1]["source"]))
            self.assertIn("verify_gpu=True", "".join(cells[-1]["source"]))


class PublishedRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def read(path):
            return json.loads((ROOT / "reports" / path).read_text(encoding="utf-8"))

        cls.data = read("day-11/retrieval.json")
        cls.previous = read("day-09/copurchases.json")
        cls.counts = read("day-06/behavior_summary.json")["counts"]
        cls.config = load_config()

    def test_quotas_reproduce_from_four_training_weeks(self):
        train = self.data["training"]
        self.assertEqual(train["grid"], self.config["retrieval"]["quotas"])
        self.assertEqual([w["week_start"] for w in train["weeks"]],
                         [t.isoformat() for t in self.config["calendar"]["train"]])
        for week in train["weeks"]:
            self.assertEqual(week["buyers"], sum(r["buyers"] for r in self.counts
                                                 if r["week_start"] == week["week_start"]))
            self.assertEqual(len(week["recalls"]), len(train["grid"]))
            self.assertTrue(all(0 <= r <= 1 for r in week["recalls"]))
        expected = [fmean(col) for col in zip(*(w["recalls"] for w in train["weeks"]),
                                               strict=True)]
        self.assertEqual(train["mean_recalls"], expected)
        self.assertEqual(train["quota"], train["grid"][expected.index(max(expected))])

    def test_b2_and_gpu_checks_match_on_the_same_population(self):
        for w, old in zip(self.data["weeks"], self.previous["weeks"], strict=True):
            self.assertEqual(w["week_start"], old["week_start"])
            self.assertEqual(w["overall"]["B2"], old["overall"]["B2"])
            self.assertEqual(w["candidate_range"], {"B2": [200, 200], "C3": [200, 200]})
            self.assertEqual(w["overall"]["items"]["labels"], old["overall"]["items"]["labels"])
            self.assertTrue(0 <= w["buyers_without_age"] <= w["overall"]["buyers"])
            for method in ("B2", "C3"):
                self.assertEqual(w["gpu_check"][method]["verified_buyers"], w["overall"]["buyers"])
            for field in ("catalog_size", "eligible", "buyers"):
                self.assertEqual(w["overall"]["C3"][field], w["overall"]["B2"][field])
            for group, result in w["segments"].items():
                self.assertEqual(result["B2"], old["segments"][group]["B2"])
                self.assertEqual(result["buyers"], old["segments"][group]["buyers"])
            for method in ("B2", "C3"):
                self.assertAlmostEqual(w["overall"][method]["Recall@200"], sum(
                    r["buyers"] * r[method]["Recall@200"] for r in w["segments"].values()
                ) / w["overall"]["buyers"])

    def test_item_gains_are_disjoint_and_reconcile_to_day_9(self):
        quota = self.data["training"]["quota"]
        for w, old in zip(self.data["weeks"], self.previous["weeks"], strict=True):
            for now, before in [(w["overall"], old["overall"]), *[
                (group, old["segments"][name]) for name, group in w["segments"].items()
            ]]:
                items, prior = now["items"], before["items"]
                added = sum(items["gained"].values())
                self.assertEqual(items["labels"], prior["labels"])
                self.assertEqual(items["kept"] + items["lost"], prior["both"] + prior["only_B2"])
                self.assertEqual(added + items["neither"], prior["neither"] + prior["only_B1"])
                self.assertEqual(items["net"], added - items["lost"])
                self.assertGreaterEqual(items["neither"], 0)
                for source in quota:
                    slots = items["added_slots"][source]
                    self.assertLessEqual(slots, quota[source] * now["buyers"])
                    self.assertLessEqual(items["gained"][source], slots)
            for key in ("gained", "added_slots"):
                for source in quota:
                    self.assertEqual(w["overall"]["items"][key][source], sum(
                        g["items"][key][source] for g in w["segments"].values()
                    ))

    def test_reproduce_pool_choice_from_unrounded_weekly_recalls(self):
        weeks = self.data["weeks"]
        self.assertEqual(self.data["selected_pool"], select_candidates(weeks, self.config))
        differences = []
        for w in weeks:
            row = w["overall"]
            delta = row["C3"]["Recall@200"] - row["B2"]["Recall@200"]
            self.assertAlmostEqual(row["delta"]["Recall@200"], delta)
            differences.append(delta)
        self.assertEqual(self.data["wins"], sum(d > 0 for d in differences))
        self.assertAlmostEqual(self.data["weekly_mean"]["delta"]["Recall@200"],
                               fmean(differences))
