"""Attach seven-day purchase labels to the development snapshots."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .day02 import development_transactions
from .protocol import load_config, window


SQL = Path(__file__).resolve().parents[1] / "sql" / "02_weekly_outcomes.sql"


def build_outcomes(db, day02, day03):
    calendar = load_config()["calendar"]
    weeks = [
        (*window(start, calendar), split)
        for split in ("train", "validation")
        for start in calendar[split]
    ]
    if weeks[-1][2] > calendar["holdout"]:
        raise ValueError("A label window crosses the holdout boundary")
    db.execute("""
        CREATE TEMP TABLE study_weeks (
            history_start DATE, week_start DATE PRIMARY KEY, label_end DATE, split VARCHAR
        )
    """)
    db.executemany("INSERT INTO study_weeks VALUES (?, ?, ?, ?)", weeks)
    db.read_parquet(str(day03 / "customer_week.parquet")).create_view("snapshots")
    db.execute("""
        CREATE TEMP TABLE cohort AS
        SELECT c.* FROM snapshots AS c
        JOIN study_weeks AS w USING (week_start, split)
    """)
    before = db.execute("""
        SELECT week_start, count(*), count(DISTINCT customer_id)
        FROM cohort GROUP BY week_start ORDER BY week_start
    """).fetchall()
    if [row[0] for row in before] != [w[1] for w in weeks] or any(n != u for _, n, u in before):
        raise ValueError("Missing week, null customer or duplicate customer-week in Day 3 input")

    development_transactions(db, day02).create_view("development")
    first, end = weeks[0][0], weeks[-1][2]
    db.execute("""
        CREATE TEMP TABLE transactions AS
        SELECT customer_id, article_id, t_dat
        FROM development WHERE t_dat >= ? AND t_dat < ?
    """, [first, end])
    observed, missing = db.execute("""
        SELECT count(DISTINCT t_dat), count(*) - count(article_id)
        FROM transactions
    """).fetchone()
    if observed != (end - first).days or missing:
        raise ValueError("Incomplete development dates or missing article IDs")
    db.execute(SQL.read_text(encoding="utf-8"))
    return weeks, before


def audit(db, before):
    results = db.execute("""
        SELECT week_start, split, count(*), count(DISTINCT customer_id),
               count(*) FILTER (WHERE bought_7d), sum(items_7d),
               sum(repeat_items_7d), sum(new_items_7d),
               count(*) FILTER (WHERE bought_7d != (items_7d > 0)
                   OR items_7d != repeat_items_7d + new_items_7d)
        FROM weekly_outcomes GROUP BY week_start, split ORDER BY week_start
    """).fetchall()
    if [(r[0], r[2], r[3]) for r in results] != before:
        raise ValueError("The label join changed the customer-week counts")
    missing = db.execute("""
        SELECT count(*) FROM cohort ANTI JOIN weekly_outcomes USING (week_start, customer_id)
    """).fetchone()[0]
    if missing:
        raise ValueError("The label join lost eligible customers")
    items, unique_items, raw_rows = db.execute("""
        SELECT count(*), count(DISTINCT (week_start, customer_id, article_id)),
               coalesce(sum(purchase_rows), 0)
        FROM weekly_items
    """).fetchone()
    if items != unique_items or items != sum(row[5] for row in results):
        raise ValueError("Duplicate or missing item labels")
    # The share outside the cohort uses all buyers in the week as denominator.
    # Keep this separate from the cohort-only labels and ranking metrics.
    all_buyers = dict(db.execute("""
        SELECT w.week_start, count(DISTINCT t.customer_id)
        FROM study_weeks AS w LEFT JOIN transactions AS t
          ON t.t_dat >= w.week_start AND t.t_dat < w.label_end
        GROUP BY w.week_start
    """).fetchall())
    weeks = []
    for start, split, n, _, buyers, total, repeat, new, invalid in results:
        if invalid or buyers > all_buyers[start]:
            raise ValueError(f"Inconsistent purchase flags or item totals for {start}")
        weeks.append({
            "week_start": start.isoformat(), "split": split, "eligible": n,
            "buyers": buyers, "non_buyers": n - buyers, "distinct_items": total,
            "outside_buyers": all_buyers[start] - buyers,
            "repeat_items": repeat, "new_items": new,
        })
    return {
        "duckdb": duckdb.__version__, "weeks": weeks,
        "rows_before": sum(row[1] for row in before),
        "rows_after": sum(row[2] for row in results),
        "eligible_purchase_rows": raw_rows, "item_labels": items,
        "gpu_check": None,
    }


def prepare(day02: Path, day03: Path, output: Path, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".labels-") as tmp:
        dest = Path(tmp) / "ready"
        dest.mkdir()
        with duckdb.connect(config={
            "threads": 2, "memory_limit": "4GB", "temp_directory": str(Path(tmp) / "spill"),
        }) as db:
            weeks, before = build_outcomes(db, day02, day03)
            report = audit(db, before)
            if verify_gpu:
                from .gpu_outcomes import verify_outcomes

                report["gpu_check"] = verify_outcomes(db, weeks)
            for table in ("weekly_outcomes", "weekly_items"):
                db.table(table).write_parquet(str(dest / f"{table}.parquet"), compression="zstd")
        (dest / "outcomes_audit.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        dest.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day02", type=Path, required=True)
    parser.add_argument("--day03", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-gpu", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.day02, args.day03, args.output, verify_gpu=args.verify_gpu), indent=2))
