"""Build and audit weekly customer features from the Day 2 development partition."""

import argparse
import json
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .day02 import development_transactions
from .protocol import load_config


SQL = Path(__file__).resolve().parents[1] / "sql" / "01_customer_week.sql"


def build_weeks(db, source, calendar):
    """Load a date and customer projection only. The extra day supports the edge audit."""
    starts = calendar["train"] + calendar["validation"] + [calendar["holdout"]]
    splits = (
        ["train"] * len(calendar["train"])
        + ["validation"] * len(calendar["validation"])
        + ["holdout_history"]
    )
    days = calendar["history_days"]
    first = starts[0] - timedelta(days=days + 1)
    development_transactions(db, source).create_view("development")
    db.execute(
        """CREATE TEMP TABLE transactions AS
           SELECT customer_id, t_dat FROM development WHERE t_dat >= ? AND t_dat < ?""",
        [first, starts[-1]],
    )
    db.execute(
        "CREATE TEMP TABLE customer_week AS " + SQL.read_text(encoding="utf-8"),
        {"week_starts": starts, "splits": splits, "history_days": days},
    )
    return starts


def boundary_check(db, week, days):
    """Compare two actual histories against SQL without exporting identifiers."""
    cases = []
    for age in (days, days + 1):
        target = week - timedelta(days=age)
        result = db.execute(
            """SELECT min(customer_id) FROM (
                   SELECT customer_id FROM transactions WHERE t_dat < ?
                   GROUP BY customer_id HAVING max(t_dat) = ?
               )""",
            [week, target],
        ).fetchone()[0]
        if result is None:
            raise ValueError(f"No customer available for the {age}-day boundary audit")
        dates = db.execute(
            "SELECT t_dat FROM transactions WHERE customer_id = ? AND t_dat < ?",
            [result, week],
        ).fetchall()
        offsets = {(week - row[0]).days for row in dates}
        eligible = [offset for offset in offsets if 1 <= offset <= days]
        expected = [(len(eligible), min(eligible))] if eligible else []
        actual = db.execute(
            """SELECT purchase_days, recency_days FROM customer_week
               WHERE week_start = ? AND customer_id = ?""",
            [week, result],
        ).fetchall()
        if actual != expected:
            raise ValueError(f"Incorrect membership at {age} days")
        cases.append({
            "week_start": week.isoformat(),
            "last_purchase": target.isoformat(),
            "days_since_purchase": age,
            "eligible_days": len(eligible),
            "sql_rows": len(actual),
        })
    return cases


def audit_weeks(db, starts, days):
    weeks = db.execute(
        """SELECT week_start, split, count(*), count(DISTINCT customer_id),
                  count(*) FILTER (WHERE purchase_days = 1),
                  min(recency_days), max(recency_days),
                  count(*) FILTER (WHERE purchase_days NOT BETWEEN 1 AND ?
                     OR recency_days NOT BETWEEN 1 AND ?
                     OR recency_days != week_start - last_purchase_date
                     OR purchase_days + recency_days > ? + 1)
           FROM customer_week GROUP BY week_start, split ORDER BY week_start""",
        [days, days, days],
    ).fetchall()
    if [row[0] for row in weeks] != starts:
        raise ValueError("Unexpected or empty prediction week")
    summary = []
    for start, split, n, unique, once, low, high, invalid in weeks:
        if n != unique or invalid:
            raise ValueError(f"Duplicate key or invalid history for {start}")
        summary.append({
            "week_start": start.isoformat(), "split": split, "eligible": n,
            "single_purchase_day": once, "min_recency": low, "max_recency": high,
        })
    return summary


def prepare(source: Path, output: Path, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    calendar = load_config()["calendar"]
    days = calendar["history_days"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".weekly-") as tmp:
        dest = Path(tmp) / "ready"
        dest.mkdir()
        with duckdb.connect(config={
            "threads": 2, "memory_limit": "4GB", "temp_directory": str(Path(tmp) / "spill"),
        }) as db:
            starts = build_weeks(db, source, calendar)
            expected_days = (starts[-1] - starts[0]).days + days
            observed = db.execute(
                "SELECT count(DISTINCT t_dat) FROM transactions WHERE t_dat >= ?",
                [starts[0] - timedelta(days=days)],
            ).fetchone()[0]
            if observed != expected_days:
                raise ValueError("The development history is missing calendar dates")
            weeks = audit_weeks(db, starts, days)
            summary = {
                "duckdb": duckdb.__version__,
                "history_days": days,
                "weeks": weeks,
                "customer_weeks": sum(row["eligible"] for row in weeks),
                "distinct_customers": db.execute(
                    "SELECT count(DISTINCT customer_id) FROM customer_week"
                ).fetchone()[0],
                "boundary_checks": boundary_check(db, starts[0], days),
                "gpu_check": None,
            }
            if verify_gpu:
                from .gpu_check import verify_customer_weeks

                summary["gpu_check"] = verify_customer_weeks(db, starts, days)
            db.table("customer_week").write_parquet(
                str(dest / "customer_week.parquet"), compression="zstd"
            )
        (dest / "weekly_audit.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        dest.rename(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Day 2 hm_day02 directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-gpu", action="store_true", help="Require the CUDA cross-check")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, verify_gpu=args.verify_gpu), indent=2))
