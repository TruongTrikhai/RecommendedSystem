"""Summarize the five development weeks by pre-prediction purchase recency."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .protocol import load_config


SQL = Path(__file__).resolve().parents[1] / "sql" / "03_segments.sql"
SEGMENTS = ("1-7", "8-30", "31-90")
COUNTS = ("eligible", "buyers", "non_buyers", "distinct_items", "repeat_items", "new_items")


def check_source(db, calendar):
    """Reject unexpected dates, duplicate customers or inconsistent outcomes."""
    expected = [(t, split) for split in ("train", "validation") for t in calendar[split]]
    if calendar["history_days"] != 90 or calendar["horizon_days"] != 7:
        raise ValueError("This study requires 90 days of history and seven days of labels")
    observed = db.execute("""
        SELECT week_start, split, count(*), count(DISTINCT customer_id),
               count(*) FILTER (WHERE (
                   recency_days BETWEEN 1 AND 90
                   AND week_start - last_purchase_date = recency_days
                   AND bought_7d = (items_7d > 0)
                   AND items_7d = repeat_items_7d + new_items_7d
                   AND repeat_items_7d >= 0 AND new_items_7d >= 0
               ) IS NOT TRUE)
        FROM weekly_outcomes GROUP BY week_start, split ORDER BY week_start
    """).fetchall()
    if [(row[0], row[1]) for row in observed] != expected:
        raise ValueError("Expected only configured training and validation snapshots")
    for start, _, n, unique, invalid in observed:
        if unique != n or invalid:
            raise ValueError(f"Invalid or duplicate customer-week for {start}")
    return expected


def reconcile(rows, weeks, day04):
    """Match all segment numerators and denominators to the upstream audit."""
    expected = [(start.isoformat(), split) for start, split in weeks]
    if [(w["week_start"], w["split"]) for w in day04["weeks"]] != expected:
        raise ValueError("Day 4 audit has different dates or splits")
    if len(rows) != len(weeks) * len(SEGMENTS):
        raise ValueError("Unexpected segment table size")
    for reference in day04["weeks"]:
        start = reference["week_start"]
        group = [r for r in rows if r["week_start"] == start and r["split"] == reference["split"]]
        if tuple(r["segment"] for r in group) != SEGMENTS:
            raise ValueError(f"Missing or duplicate segment for {start}")
        for key in COUNTS:
            if sum(row[key] for row in group) != reference[key]:
                raise ValueError(f"Day 4 mismatch in {key} for {start}")
    if (sum(row["eligible"] for row in rows) != day04["rows_after"]
            or sum(row["distinct_items"] for row in rows) != day04["item_labels"]):
        raise ValueError("Day 4 overall totals differ")


def prepare(day04: Path, output: Path, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    reference = json.loads((day04 / "outcomes_audit.json").read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".segments-") as tmp:
        dest = Path(tmp) / "ready"
        dest.mkdir()
        with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
            db.read_parquet(str(day04 / "weekly_outcomes.parquet")).create_view("weekly_outcomes")
            weeks = check_source(db, load_config()["calendar"])
            result = db.sql(SQL.read_text(encoding="utf-8"))
            result.write_parquet(str(dest / "segments.parquet"), compression="zstd")
            # Validate the serialized output, not just the in-memory relation.
            saved = db.read_parquet(str(dest / "segments.parquet"))
            rows = [dict(zip(saved.columns, row, strict=True)) for row in saved.fetchall()]
            for row in rows:
                row["week_start"] = row["week_start"].isoformat()
            reconcile(rows, weeks, reference)
            gpu = None
            if verify_gpu:
                from .gpu_segments import verify_segments

                gpu = verify_segments(db, rows, weeks)
            report = {
                "duckdb": duckdb.__version__, "weeks_reconciled": len(weeks),
                "customer_weeks": sum(r["eligible"] for r in rows),
                "item_labels": sum(r["distinct_items"] for r in rows),
                "gpu_check": gpu, "segments": rows,
            }
        (dest / "segments_audit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        dest.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day04", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify-gpu", action="store_true")
    args = parser.parse_args()
    result = prepare(args.day04, args.output, verify_gpu=args.verify_gpu)
    print(json.dumps({k: v for k, v in result.items() if k != "segments"}, indent=2))
