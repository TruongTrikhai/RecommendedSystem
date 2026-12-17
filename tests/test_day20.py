"""Exercise the saved-output review without the Kaggle inputs or a GPU."""

import json
import tempfile
import unittest
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import duckdb
import numpy as np

from scripts.build_day20_notebook import build
from src import day20, error_report
from src.protocol import BANDS


def example(i):
    # Four outcomes in rotation, including an R2 hit that L missed.
    source = (*day20.SOURCES, "hit")[i % 4]
    row = {"customer_id": f"private-{i:04}", "recency_group": BANDS[i % 3],
           "purchased": "jacket scarf"}
    for method in day20.METHODS:
        match = ((method == "B0" and i % 2 == 0)
                 or (method == "B2" and source == "below_display")
                 or (method == "L" and source == "displaced")
                 or (method == "H" and source == "hit"))
        row[method] = "a b c d e f g h i j k " + ("scarf" if match else "z")
        row[method + "_hit"] = match
        row[method + "_ap"] = 1 / 24 if match else 0.0
        in_pool = source != "outside_pool" if method in ("B2", "L", "H") else match
        row[method + "_recall"] = 0.5 if in_pool else 0.0
    return row


def save_tables(folder, rows, reviews):
    lists = {"purchased", *day20.METHODS}
    with duckdb.connect() as db:
        for name, items in (("scores", rows), ("review", reviews)):
            data = {k: np.asarray([r[k] for r in items]) for k in items[0]
                    if k == "customer_id" or (k in lists) == (name == "review")}
            db.register(name, data)
            db.table(name).write_parquet(str(folder / f"{name}.parquet"))


def reference(rows):
    def scores(group):
        return {m: {metric: fmean(r[m + field] for r in group)
                    for metric, field in (("MAP@12", "_ap"), ("HitRate@12", "_hit"),
                                          ("Recall@200", "_recall"))}
                for m in day20.METHODS}

    segments = {}
    for band in BANDS:
        group = [r for r in rows if r["recency_group"] == band]
        segments[band] = {"buyers": len(group), **scores(group)}
    return {"split": "test", "status": "scored", "evaluations": 1, "policy": "R2",
            "buyers": len(rows), "overall": scores(rows), "segments": segments}


class SavedReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.rows = [example(i) for i in range(48)]

    def test_labels_use_retrieval_and_the_unprotected_list(self):
        outside, below, lost, gained = map(day20.review_row, self.rows[:4])
        self.assertEqual([r.outcome for r in (outside, below, lost, gained)],
                         ["outside_pool", "below_display", "displaced", "hit"])
        self.assertTrue(outside.hits["B0"])
        self.assertEqual(below.ranks["B2"], [12])
        self.assertEqual(lost.ranks["L"], [12])
        self.assertEqual(gained.replacements, 1)
        self.assertEqual(gained.retrieved, 1)

    def test_invalid_evidence_fails(self):
        for overrides in [{"recency_group": "unknown"}, {"purchased": "a a"},
                          {"L": "a " * 12}, {"H_hit": True}, {"L_recall": 0.0},
                          {"B0_recall": 0.3}, {"L_ap": 0.0},
                          {"H": "b a c d e f g h i j k z"}]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                day20.review_row({**example(2), **overrides})

    def test_duplicate_and_unmatched_keys_fail(self):
        for key in (self.rows[1]["customer_id"], "missing"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                reviews = [dict(self.rows[0], customer_id=key), *self.rows[1:]]
                save_tables(Path(tmp), self.rows, reviews)
                with self.assertRaises(ValueError):
                    day20.read_saved(Path(tmp))

    def test_case_selection_independent_of_file_order(self):
        rows = list(map(day20.review_row, self.rows))
        cases = day20.select_cases(rows)
        self.assertEqual(cases, day20.select_cases(rows[::-1]))
        self.assertEqual(len({r.buyer for r in cases}), 30)
        self.assertNotIn("hit", {r.outcome for r in cases})
        with self.assertRaises(ValueError):
            day20.select_cases(rows[:36])

    def test_reject_wrong_reference_even_if_overall_matches(self):
        ref = reference(self.rows)
        ref["segments"][BANDS[0]]["L"]["MAP@12"] += .001
        with self.assertRaisesRegex(ValueError, "score means"):
            day20.check_saved(list(map(day20.review_row, self.rows)), ref)

    def test_end_to_end_keeps_case_notes_separate(self):
        save_tables(self.folder, self.rows, self.rows[::-1])
        metrics = self.folder / "metrics.json"
        metrics.write_text(json.dumps(reference(self.rows)), encoding="utf-8")
        out = self.folder / "output"
        with patch.object(day20, "METRICS", metrics):
            report = day20.prepare(self.folder, out)
            with self.assertRaises(FileExistsError):
                day20.prepare(self.folder, out)
        self.assertEqual(report["overall"]["r2_hit"], 12)
        self.assertEqual(report["overall"]["vs_L"]["lost"], 12)
        notes = (out / "case_review.md").read_text(encoding="utf-8")
        public = (out / "errors.json").read_text(encoding="utf-8")
        self.assertEqual(notes.count("## Case "), 30)
        self.assertIn("L 12", notes)
        self.assertEqual(json.loads(public), report)
        for token in ("private-", "scarf", "jacket", "customer_id"):
            self.assertNotIn(token, public + notes)

    def test_gpu_notebook_only_mounts_saved_output(self):
        build("owner", self.folder)
        meta = json.loads((self.folder / "kernel-metadata.json").read_bytes())
        self.assertEqual(meta["kernel_sources"], ["owner/hm-personalization-day-19-test"])
        self.assertFalse(meta["competition_sources"] or meta["dataset_sources"] or meta["enable_internet"])
        self.assertTrue(meta["is_private"] and meta["enable_gpu"])
        notebook = json.loads((self.folder / meta["code_file"]).read_bytes())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "notebook", "exec")
        code = "".join(notebook["cells"][-1]["source"])
        self.assertIn("prepare(day19_test,", code)
        self.assertIn("verify_gpu=True", code)
        self.assertNotIn("src/day19.py", json.dumps(notebook))


class PublicBreakdownTests(unittest.TestCase):
    def test_public_totals_reconcile_with_reserved_week(self):
        report = json.loads(day20.REPORT.read_bytes())
        totals = error_report.verify(report)
        self.assertEqual(totals["buyers"] - totals["r2_hit"], 43631)
        self.assertEqual(totals["vs_B0"]["gained"] - totals["vs_B0"]["lost"], 3558)
        self.assertEqual([totals["misses"][s]["buyers"] for s in day20.SOURCES],
                         [29028, 14267, 336])

    def test_reject_tampering_and_unexpected_fields(self):
        for path, value in [("source_sha256", ""), ("gpu_check.cells", 23),
                            ("groups.31-90.vs_B0.lost", 615), ("sample.outside_pool.buyers", 9),
                            ("sample.outside_pool.b2_hit", 1), ("sample.displaced.l_hit", 9),
                            ("overall.misses.below_display.multi_item", 0),
                            ("sample.displaced.customer_id", "private"), ("private_notes", [])]:
            with self.subTest(path=path):
                report = json.loads(day20.REPORT.read_bytes())
                row = report
                *keys, key = path.split(".")
                for name in keys:
                    row = row[name]
                row[key] = value
                with self.assertRaises(ValueError):
                    error_report.verify(report)
