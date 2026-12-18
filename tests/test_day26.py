"""Cross-check product recommendations against the saved aggregates and local sources."""

import json
import re
import unittest

from src.day24 import ROOT, load


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


class ProductReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readme = read("README.md")
        cls.study = read("reports/offline.md")
        cls.dashboard = load()
        cls.test_methods = json.loads(read("reports/day-19/metrics.json"))["overall"]

    def test_validation_row_uses_the_amended_policy(self):
        report = json.loads(read("reports/day-19/coverage.json"))
        summary = report["summary"]["R2"]
        scores = summary["mean"]
        cells = [line for line in self.readme.splitlines() if line.startswith("| R2 · ") and line.count("|") == 6]
        self.assertEqual(len(cells), 1)
        self.assertEqual([v.strip() for v in cells[0].split("|")[2:-1]], [
            f"{scores['MAP@12']:.5f}", f"{scores['HitRate@12']:.2%}",
            f"{scores['Recall@200']:.2%}", f"{scores['coverage']:.2%}",
        ])
        self.assertIn(f"{summary['checks']['coverage_ratio']:.2%} of B1", self.readme)

    def test_alternatives_use_one_shared_buyer_denominator(self):
        n = self.dashboard.test.buyers
        for label, name in (("B0", "B0"), ("B1", "B1"), ("B2", "B2"), ("L3", "L")):
            method = self.test_methods[name]
            self.assertEqual(n, method["buyers"])
            hits = round(n * method["HitRate@12"])
            gain = 1000 * (self.dashboard.test.r2_hits - hits) / n
            line, = [s for s in self.study.splitlines() if s.startswith(f"| {label} ·")]
            self.assertTrue(line.endswith(f"| {hits:,} | {gain:+.1f} |"), line)

    def test_catalog_tradeoff_uses_distinct_products(self):
        chosen, learned = self.test_methods["H"], self.test_methods["L"]
        loss = round(learned["HitRate@12"] * learned["buyers"]) - self.dashboard.test.r2_hits
        extra = chosen["distinct_shown"] - learned["distinct_shown"]
        self.assertIn(f"{loss:,} fewer buyers", self.readme)
        self.assertIn(f"{extra:,} more distinct items", self.readme)
        self.assertIn(f"from {learned['distinct_shown']:,} to {chosen['distinct_shown']:,}", self.study)

    def test_report_links_and_chart_paths_resolve(self):
        documents = [ROOT / "README.md", *sorted((ROOT / "reports").rglob("*.md"))]
        for doc in documents:
            for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
                if "://" in link:
                    continue
                with self.subTest(document=doc.name, link=link):
                    path, _, anchor = link.partition("#")
                    target = (doc.parent / path).resolve() if path else doc
                    self.assertTrue(target.is_relative_to(ROOT) and target.is_file())
                    if anchor:
                        headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                        ids = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings]
                        self.assertIn(anchor, ids)
