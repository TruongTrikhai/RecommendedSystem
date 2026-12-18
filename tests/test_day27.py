"""Check the public CPU demo against synthetic purchases and the SQL cohorts."""

import json
import re
import unittest
from collections import Counter
from statistics import fmean

from src import demo
from src.protocol import load_config


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.calendar = cls.config["calendar"]
        cls.report = demo.run()
        cls.weeks = cls.report["validation"]
        cls.output = demo.table(cls.report)

    def test_generator_is_repeatable_and_stops_before_test(self):
        seed = self.config["inference"]["seed"]
        events = list(demo.purchases(self.calendar, seed))
        self.assertEqual(events, list(demo.purchases(self.calendar, seed)))
        self.assertEqual(len(events), self.report["purchases"])
        self.assertLess(max(day for _, _, day, _ in events), self.calendar["holdout"])
        self.assertEqual(list(self.weeks), [d.isoformat() for d in self.calendar["validation"]])
        with self.assertRaisesRegex(ValueError, "validation"):
            demo.score_week(None, self.calendar["holdout"], None, self.config, {})

    def test_sql_denominators_match_independent_basket_counts(self):
        rows = list(demo.purchases(self.calendar, self.config["inference"]["seed"]))
        cutoffs = self.calendar["train"] + self.calendar["validation"]
        self.assertEqual(len(cutoffs), len(self.report["cohorts"]))
        for day, cohort in zip(cutoffs, self.report["cohorts"], strict=True):
            history = {u for u, _, d, _ in rows if 1 <= (day - d).days <= 90}
            bought = {u for u, _, d, _ in rows if 0 <= (d - day).days < 7}
            self.assertEqual(cohort["week_start"], day.isoformat())
            self.assertEqual(cohort["eligible"], len(history))
            self.assertEqual(cohort["buyers"], len(history & bought))
            self.assertGreater(cohort["non_buyers"], 0)
            if day in self.calendar["validation"]:
                for metrics in self.weeks[day.isoformat()].values():
                    self.assertEqual(metrics["buyers"], len(history & bought))
                    self.assertEqual(metrics["eligible"], len(history))

    def test_training_filters_only_training_groups_and_ranking_preserves_recall(self):
        counts = Counter()
        for row in self.report["cohorts"]:
            counts[row["split"]] += row["buyers"]
        self.assertTrue(0 < self.report["train_groups"] < counts["train"])
        self.assertEqual(self.report["train_rows"], 200 * self.report["train_groups"])
        for week in self.weeks.values():
            self.assertEqual(tuple(week), ("B0", "B1", "B2", "L3", "R2"))
            self.assertEqual(week["B2"]["Recall@200"], week["L3"]["Recall@200"])
            self.assertEqual(week["B2"]["Recall@200"], week["R2"]["Recall@200"])
            for metrics in week.values():
                self.assertEqual(metrics["shown_slots"], 12 * metrics["buyers"])
                self.assertLess(metrics["Recall@200"], 1)
                self.assertTrue(0 <= metrics["MAP@12"] <= metrics["HitRate@12"] <= 1)
        self.assertTrue(any(w["L3"]["MAP@12"] != w["B2"]["MAP@12"] for w in self.weeks.values()))

    def test_output_labels_synthetic_results_and_averages_weeks_equally(self):
        self.assertIn("SYNTHETIC DATA ONLY", self.output)
        self.assertIn("1,098 buyer-weeks", self.output)
        self.assertNotIn("shopper-", self.output)
        for name in demo.METHODS:
            line, = [s for s in self.output.splitlines() if s.startswith(name + " ")]
            expected = [fmean(w[name][m] for w in self.weeks.values()) for m in demo.METRICS]
            self.assertEqual(line.split(), [
                name, f"{expected[0]:.5f}", *(f"{v:.2%}" for v in expected[1:])
            ])

    def test_notebook_uses_shared_checks_and_links_to_the_demo(self):
        path = demo.ROOT / "notebooks/01_customer_behavior.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] == "code":
                compile(source, cell["id"], "exec")
            else:
                for link in re.findall(r"\]\(([^)]+)\)", source):
                    target, _, anchor = link.partition("#")
                    file = (path.parent / target).resolve()
                    self.assertTrue(file.is_relative_to(demo.ROOT) and file.is_file())
                    if anchor:
                        self.assertIn("## " + anchor.replace("-", " "),
                                      file.read_text(encoding="utf-8").lower())
        loader, = [c for c in notebook["cells"] if c["id"] == "load"]
        self.assertIn("validate_counts(", "".join(loader["source"]))
