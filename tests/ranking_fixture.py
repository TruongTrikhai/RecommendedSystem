"""Shared temporal example with one matched and one missed buyer every week."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb

from src import day03, day04, day12, day13, day14, day15
from src.protocol import load_config


class TrainedRankerFixture:
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.config = load_config()
        cls.config["candidate_week"]["buyers_per_batch"] = 1
        cls.config["ranker"].update(min_data_in_leaf=1, rounds=6)
        cal = cls.config["calendar"]
        first, cls.last = cal["train"][0], cal["validation"][-1]
        start = first - timedelta(days=91)
        cls.rows = [
            ("daily", "0001", start + timedelta(days=i), 1.)
            for i in range((cal["holdout"] - start).days)
        ] + [
            ("old", "old", start, 1.), ("boundary", "edge", start + timedelta(days=1), 1.),
            ("miss", "0002", first - timedelta(days=1), 2.),
        ]
        for i, t in enumerate(cal["train"] + cal["validation"]):
            cls.rows.extend([("miss", f"new-{i}", t, 3.), ("daily", f"other-{i}", t, 5.)])
        cls.base = cls.pipeline("base", cls.rows)
        cls.model = cls.root / "fitted"
        with patch("src.day13.load_config", return_value=cls.config):
            cls.report = day13.prepare(cls.base, cls.base / "outcomes", cls.base / "candidates",
                                       cls.model)

    @classmethod
    def pipeline(cls, name, rows):
        root = cls.root / name
        (root / "development").mkdir(parents=True)
        with duckdb.connect() as db:
            db.execute("""CREATE TABLE raw(
                customer_id VARCHAR, article_id VARCHAR, t_dat DATE, price DOUBLE
            )""")
            db.executemany("INSERT INTO raw VALUES (?, ?, ?, ?)", rows)
            db.table("raw").write_parquet(str(root / "development/transactions.parquet"))
        day03.prepare(root, root / "snapshots")
        day04.prepare(root, root / "snapshots", root / "outcomes")
        with patch("src.day12.load_config", return_value=cls.config):
            day12.prepare(root, root / "outcomes", root / "candidates")
        return root


class ValidationFixture(TrainedRankerFixture):
    """Make each recency band observable in every validation week."""
    @classmethod
    def pipeline(cls, name, rows):
        rows = list(rows)
        for i, day in enumerate(cls.config["calendar"]["validation"]):
            for age in (10, 45):
                u = f"buyer-{i}-{age}"
                rows.extend([(u, "0002", day - timedelta(days=age), 2.), (u, "0002", day, 2.)])
        return super().pipeline(name, rows)

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.day14 = cls.root / "comparison"
        cls.inputs = (cls.base, cls.base / "outcomes", cls.base / "candidates", cls.model)
        with patch("src.day14.load_config", return_value=cls.config):
            cls.prior = day14.prepare(*cls.inputs, cls.day14)
        cls.output = cls.root / "ablation"
        with patch("src.day15.load_config", return_value=cls.config):
            cls.result = day15.prepare(*cls.inputs, cls.day14, cls.output)
