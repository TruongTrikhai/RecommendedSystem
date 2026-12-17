import csv
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from scripts.build_day02_notebook import build
from src.day02 import development_transactions, prepare
from src.protocol import load_config, window


class PreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.raw = Path(temporary.name) / "raw"
        self.raw.mkdir()
        self.output = self.raw.parent / "prepared"
        self.write("customers", [["customer_id", "age"], ["A", 30], ["B", None]])
        self.write("articles", [
            ["article_id", "detail_desc"],
            ["0001234567", "Shirt, blue"],
            ["0000000042", "Coat"],
        ])
        calendar = load_config()["calendar"]
        start = window(calendar["train"][0], calendar)[0]
        self.rows = [
            ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"],
            [start.isoformat(), "A", "0001234567", 0.01, 1],
            ["2020-09-15", "B", "0000000042", 0.02, 2],
            ["2020-09-15", "B", "0000000042", 0.02, 2],
            ["2020-09-15", "B", "0000000042", 0.02, 1],
        ]
        self.rows.extend(
            [f"2020-09-{day}", "A", "0001234567", 0.01, 1] for day in range(16, 23)
        )

    def write(self, name, rows):
        with (self.raw / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows(rows)

    def run_ingestion(self):
        self.write("transactions_train", self.rows)
        return prepare(self.raw, self.output)

    def test_round_trip_and_duplicate_policy(self):
        report = self.run_ingestion()
        self.assertEqual(json.loads((self.output / "quality.json").read_text()), report)
        self.assertEqual(report["development"]["rows"], 4)
        self.assertEqual(report["development"]["repeated_rows_retained"], 1)
        self.assertEqual(report["reference"]["customers"]["missing"]["age"], 1)
        self.assertEqual(report["reference"]["articles"]["missing"]["article_id"], 0)
        self.assertEqual(report["development"]["unmatched_rows"], {"customer_id": 0, "article_id": 0})
        with duckdb.connect() as db:
            dev = development_transactions(db, self.output)
            dev_rows = dev.order("t_dat").fetchall()
            self.assertEqual(dev_rows[0][2], "0001234567")
            self.assertEqual(dev_rows[-1][0], date(2020, 9, 15))
            articles = db.read_parquet(str(self.output / "reference" / "articles.parquet"))
            self.assertIn(("0001234567", "Shirt, blue"), articles.fetchall())
            holdout = db.read_parquet(str(self.output / "sealed" / "transactions.parquet"))
            dates = sorted(row[0] for row in holdout.fetchall())
            self.assertEqual(dates, [date(2020, 9, day) for day in range(16, 23)])
            self.assertEqual(len(dev_rows) + len(dates), len(self.rows) - 1)

    def test_development_works_when_holdout_is_inaccessible(self):
        self.run_ingestion()
        (self.output / "sealed" / "transactions.parquet").write_bytes(b"unreadable fixture")
        with duckdb.connect() as db:
            self.assertEqual(len(development_transactions(db, self.output).fetchall()), 4)

    def test_future_purchase_changes_leave_report_and_development_unchanged(self):
        original = self.run_ingestion()
        with duckdb.connect() as db:
            rows = development_transactions(db, self.output).fetchall()
            self.output = self.raw.parent / "different"
            self.rows.append(["2020-09-16", "B", "0000000042", 0.9, 2])
            self.assertEqual(self.run_ingestion(), original)
            self.assertCountEqual(development_transactions(db, self.output).fetchall(), rows)

    def test_rejects_unmatched_keys_and_discards_partial_outputs(self):
        for col in (1, 2):
            with self.subTest(col=col):
                original = self.rows[1][col]
                self.rows[1][col] = "unknown"
                with self.assertRaisesRegex(ValueError, "Unmatched"):
                    self.run_ingestion()
                self.assertFalse(self.output.exists())
                self.rows[1][col] = original

    def test_rejects_duplicate_dimension_keys(self):
        self.write("customers", [["customer_id", "age"], ["A", 30], ["A", 31]])
        with self.assertRaisesRegex(ValueError, "unique"):
            self.run_ingestion()

    def test_rejects_missing_fields_and_bad_channels(self):
        self.rows[1][3] = ""
        with self.assertRaisesRegex(ValueError, "Missing transaction"):
            self.run_ingestion()
        self.rows[1][3:] = [0.5, 9]
        with self.assertRaisesRegex(ValueError, "sales channels"):
            self.run_ingestion()

    def test_rejects_incomplete_holdout(self):
        self.rows.pop(-2)
        with self.assertRaisesRegex(ValueError, "boundaries"):
            self.run_ingestion()

    def test_rejects_data_after_holdout(self):
        self.rows.append(["2020-09-23", "B", "0000000042", 0.05, 1])
        with self.assertRaisesRegex(ValueError, "study window"):
            self.run_ingestion()

    def test_refuses_to_replace_an_existing_run(self):
        self.run_ingestion()
        path = self.output / "quality.json"
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_ingestion()
        self.assertEqual(before, path.read_bytes())

    def test_notebook_is_private_and_contains_only_project_sources(self):
        dest = self.raw.parent / "notebook"
        build("owner", dest)
        metadata = json.loads((dest / "kernel-metadata.json").read_text())
        self.assertTrue(metadata["is_private"])
        self.assertTrue(metadata["enable_gpu"])
        self.assertFalse(metadata["enable_internet"])
        notebook = json.loads((dest / metadata["code_file"]).read_text())
        files = [cell["source"][0].strip() for cell in notebook["cells"]
                 if cell["source"][0].startswith("%%writefile")]
        self.assertEqual(files, [
            "%%writefile config.toml",
            "%%writefile src/__init__.py",
            "%%writefile src/protocol.py",
            "%%writefile src/day02.py",
        ])


if __name__ == "__main__":
    unittest.main()
