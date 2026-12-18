"""Run a small CPU recommendation study from synthetic purchases to validation scores."""

import argparse
import json
from contextlib import redirect_stdout
from datetime import timedelta
from io import StringIO
from pathlib import Path
from random import Random
from statistics import fmean
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

from . import day03, day04, day05, day12, day17, ranker
from .candidate_features import build_week
from .coverage_probe import protect_repeats
from .day08 import checked_labels
from .day14 import trial_settings
from .metrics import evaluate_week
from .protocol import load_config


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("B0", "B1", "B2", "L3", "R2")
METRICS = ("MAP@12", "HitRate@12", "Recall@200", "coverage")


def purchases(calendar, seed):
    """Mix favorites, bestsellers, discovery and same-day pairs in a fictional shop."""
    rng = Random(seed)
    first = calendar["train"][0]
    start = first - timedelta(days=calendar["history_days"])
    # Exercise both edges of the eligibility check. Neither shopper returns.
    yield "edge", "item-000", start, 10
    yield "expired", "item-000", start - timedelta(days=1), 10
    for offset in range((calendar["holdout"] - start).days):
        day = start + timedelta(days=offset)
        for customer in rng.sample(range(1400), 60):
            favorite = customer % 400
            draw = rng.random()
            if draw < 0.30:
                item = favorite
            elif draw < 0.45:
                item = rng.randrange(12)
            else:
                item = rng.randrange(400)
            yield f"shopper-{customer}", f"item-{item:03}", day, 10 + item % 20
            if rng.random() < 0.30:
                # Adjacent even/odd products form a matching set.
                partner = item ^ 1
                yield f"shopper-{customer}", f"item-{partner:03}", day, 10 + partner % 20

    # One eligible buyer always chooses a product that debuts on prediction day.
    yield "explorer", "item-001", first - timedelta(days=1), 11
    for day in calendar["train"] + calendar["validation"]:
        yield "explorer", f"launch-{day}", day, 15


def write_purchases(root, config):
    rows = purchases(config["calendar"], config["inference"]["seed"])
    users, items, dates, prices = zip(*rows, strict=True)
    folder = root / "development"
    folder.mkdir()
    with duckdb.connect() as db:
        db.register("purchases", {
            "customer_id": np.asarray(users, dtype=object),
            "article_id": np.asarray(items, dtype=object),
            "t_dat": np.asarray(dates, dtype="datetime64[us]"),
            "price": np.asarray(prices, dtype=float),
        })
        transactions = db.sql("""
            SELECT customer_id, article_id, t_dat::DATE AS t_dat, price FROM purchases
        """)
        transactions.write_parquet(str(folder / "transactions.parquet"))
    return len(users)


def train(db, root, config, trial):
    weeks = [day12.write_week(db, root, day, "train", config)
             for day in config["calendar"]["train"]]
    # Keep the weekly training logs out of the comparison table.
    with redirect_stdout(StringIO()):
        x, y, groups, _ = ranker.training_data(db, root, weeks, config)
    model, _, _ = ranker.fit(x, y, groups, trial_settings(config)[trial])
    return model, len(groups), len(y)


def score_week(db, day, model, config, policy):
    """Build all five rankings before reading the articles bought that week."""
    if day not in config["calendar"]["validation"]:
        raise ValueError("Expected a validation week")
    users = [u for u, in db.execute("""
        SELECT customer_id FROM weekly_outcomes
        WHERE split = 'validation' AND week_start = ? AND bought_7d
        ORDER BY customer_id
    """, [day]).fetchall()]
    week = build_week(db, day, users, config)
    lists = day17.rank(week, users, model, config, policy["base_routes"], verify_gpu=False)
    top, pool = config["ranking"]["display_k"], config["ranking"]["candidate_k"]
    popularity = {a: int(week.items["buyers_90d"][i]) for a, i in week.item_index.items()}
    lists["L3"] = lists.pop("L")
    base = lists.pop("H")
    lists["R2"] = {
        u: protect_repeats(base[u], week.history[u], popularity, policy["max_protected"], top)
        for u in users
    }

    labels = checked_labels(db, day, week.recency)
    results = {}
    for method in METHODS:
        if lists[method].keys() != labels.keys():
            raise ValueError("All methods must score every eligible buyer")
        results[method], _ = evaluate_week(
            week.history, labels, lists[method], display_k=top, candidate_k=pool
        )
    return results


def run():
    """Use the public R2 settings, fresh synthetic weights and disposable files."""
    config = load_config()
    revision = json.loads((ROOT / "frozen-r2.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="recsys-demo-") as tmp:
        root = Path(tmp)
        count = write_purchases(root, config)
        day03.prepare(root, root / "snapshots")
        outcomes = day04.prepare(root, root / "snapshots", root / "labels")
        day05.prepare(root / "labels", root / "segments")
        with duckdb.connect(config={"threads": 2}) as db:
            day12.load_sources(db, root, root / "labels")
            model, groups, rows = train(db, root, config, revision["ranker"]["trial"])
            weeks = {
                day.isoformat(): score_week(db, day, model, config, revision["policy"])
                for day in config["calendar"]["validation"]
            }
    return {"purchases": count, "train_groups": groups, "train_rows": rows,
            "cohorts": outcomes["weeks"], "validation": weeks}


def table(report):
    weeks = report["validation"]
    cohorts = report["cohorts"]
    eligible = sum(w["eligible"] for w in cohorts if w["split"] == "validation")
    buyers = sum(w["buyers"] for w in cohorts if w["split"] == "validation")
    lines = [
        "SYNTHETIC DATA ONLY | DuckDB + LightGBM on CPU",
        f"{report['purchases']:,} purchase rows | {len(cohorts) - len(weeks)} training weeks | "
        f"{report['train_groups']:,} mixed groups | {report['train_rows']:,} training rows",
        f"{len(weeks)} validation weeks | {eligible:,} eligible customer-weeks | "
        f"{buyers:,} buyer-weeks scored",
        "",
        "Method      MAP@12    HitRate@12    Recall@200    Coverage",
        "-" * 58,
    ]
    for method in METHODS:
        ap, hit, recall, coverage = (
            fmean(w[method][key] for w in weeks.values()) for key in METRICS
        )
        lines.append(f"{method:<6}{ap:12.5f}{hit:14.2%}{recall:14.2%}{coverage:12.2%}")
    lines.extend([
        "",
        "Each week has equal weight. Buyers with no candidate match score zero.",
        "B2, L3 and R2 share candidates. Reordering can change the top 12",
        "while Recall@200 stays the same.",
    ])
    return "\n".join(lines)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(table(run()))


if __name__ == "__main__":
    main()
