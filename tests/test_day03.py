import json
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from scripts.build_day03_notebook import build
from src.day03 import audit_weeks, build_weeks, prepare
from src.protocol import load_config


class CustomerWeekTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dev = self.root / "development" / "transactions.parquet"
        self.dev.parent.mkdir()
        self.output = self.root / "out"
        self.calendar = load_config()["calendar"]
        self.start = self.calendar["train"][0]
        end = (self.calendar["holdout"] - self.start).days
        self.events = [
            ("exact", -90), ("exact", -90), ("outside", -91), ("today", 0),
            ("repeat", -7), ("repeat", -7), ("repeat", -1), ("repeat", 0),
            ("new", 7), ("future", end),
        ]
        # A daily shopper ensures complete date coverage through September 15.
        self.events += [("daily", day) for day in range(-90, end)]
        self.write_source(self.events)

    def write_source(self, events):
        with duckdb.connect() as db:
            db.execute("CREATE TABLE raw (customer_id VARCHAR, t_dat DATE)")
            db.executemany(
                "INSERT INTO raw VALUES (?, ?)",
                [(customer, self.start + timedelta(days=offset)) for customer, offset in events],
            )
            db.table("raw").write_parquet(str(self.dev))

    def test_each_sql_row_matches_an_independent_calendar(self):
        report = prepare(self.root, self.output)
        with duckdb.connect() as db:
            rows = db.read_parquet(str(self.output / "customer_week.parquet")).fetchall()
        expected = []
        for i, split in enumerate(["train"] * 4 + ["validation"] * 3 + ["holdout_history"]):
            cutoff = self.start + timedelta(days=i * 7)
            for customer in {name for name, _ in self.events}:
                ages = {i * 7 - day for name, day in self.events
                        if name == customer and 1 <= i * 7 - day <= 90}
                if ages:
                    last = cutoff - timedelta(days=min(ages))
                    expected.append((cutoff, split, customer, len(ages), last, min(ages)))
        self.assertCountEqual(rows, expected)
        self.assertEqual(len(rows), len({(row[0], row[2]) for row in rows}))
        self.assertEqual(report["customer_weeks"], len(rows))
        self.assertEqual(report["distinct_customers"], len({row[2] for row in rows}))
        self.assertEqual([item["sql_rows"] for item in report["boundary_checks"]], [1, 0])
        self.assertNotIn('"customer_id"', (self.output / "weekly_audit.json").read_text())
        self.assertIsNone(report["gpu_check"])

    def test_same_day_and_future_purchases_do_not_change_snapshot(self):
        def first_week():
            with duckdb.connect() as db:
                build_weeks(db, self.root, self.calendar)
                return db.execute(
                    "SELECT * FROM customer_week WHERE week_start = ? ORDER BY customer_id",
                    [self.start],
                ).fetchall()

        before = first_week()
        self.write_source(self.events + [("exact", 0), ("outside", 1), ("unknown", 4)])
        self.assertEqual(first_week(), before)

    def test_reserved_data_is_never_read(self):
        sealed = self.root / "sealed"
        sealed.mkdir()
        (sealed / "transactions.parquet").write_bytes(b"do not open")
        with duckdb.connect() as db:
            build_weeks(db, self.root, self.calendar)
            self.assertEqual(db.execute("SELECT max(t_dat) FROM transactions").fetchone()[0],
                             date(2020, 9, 15))
            self.assertEqual(db.execute(
                "SELECT count(*) FROM customer_week WHERE customer_id = 'future'"
            ).fetchone()[0], 0)

    def test_duplicate_key_fails_audit(self):
        with duckdb.connect() as db:
            starts = build_weeks(db, self.root, self.calendar)
            db.execute("INSERT INTO customer_week SELECT * FROM customer_week LIMIT 1")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                audit_weeks(db, starts, 90)

    def test_partial_history_is_not_published(self):
        self.write_source([(name, day) for name, day in self.events if day != -15])
        with self.assertRaisesRegex(ValueError, "missing calendar dates"):
            prepare(self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_existing_output_is_preserved(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            prepare(self.root, self.output)

    def test_private_notebook_requires_cuda_and_day_two(self):
        build("owner", self.output)
        metadata = json.loads((self.output / "kernel-metadata.json").read_text())
        self.assertTrue(metadata["is_private"])
        self.assertTrue(metadata["enable_gpu"])
        self.assertFalse(metadata["enable_internet"])
        self.assertEqual(metadata["kernel_sources"], ["owner/hm-personalization-day-02"])
        self.assertEqual(metadata["competition_sources"], [])
        notebook = json.loads((self.output / metadata["code_file"]).read_text())
        source = ["".join(cell["source"]) for cell in notebook["cells"]]
        self.assertIn("--verify-gpu", source[-1])
        self.assertTrue(any(s.startswith("%%writefile sql/01_customer_week.sql") for s in source))


if __name__ == "__main__":
    unittest.main()
