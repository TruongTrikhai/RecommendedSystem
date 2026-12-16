"""Prepare the H&M CSVs and audit the development data, without scoring the holdout."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .protocol import load_config, window


COMPETITION = "h-and-m-personalized-fashion-recommendations"
DIMENSIONS = {"customers": "customer_id", "articles": "article_id"}


def _csv(db, path):
    # Sniffing numeric IDs would discard the leading zero before a later cast.
    return db.read_csv(str(path), header=True, all_varchar=True)


def _profile(db, table):
    """Missing counts include empty text fields. Only column names are exported."""
    columns = db.table(table).columns
    counts = []
    for col in columns:
        quoted = '"' + col.replace('"', '""') + '"'
        counts.append(f"count(*) - count(nullif(trim({quoted}::varchar), ''))")
    values = db.execute(f"SELECT count(*), {', '.join(counts)} FROM {table}").fetchone()
    return {"rows": values[0], "missing": dict(zip(columns, values[1:], strict=True))}


def _references(db, source, dest):
    profiles = {}
    for table, key in DIMENSIONS.items():
        file = dest / f"{table}.parquet"
        _csv(db, source / f"{table}.csv").write_parquet(str(file), compression="zstd")
        db.read_parquet(str(file)).create_view(table)
        stats = _profile(db, table)
        distinct = db.execute(f"SELECT count(DISTINCT {key}) FROM {table}").fetchone()[0]
        if not distinct or stats["missing"][key] or distinct != stats["rows"]:
            raise ValueError(f"{table}.{key} must be nonempty, present and unique")
        profiles[table] = stats
    return profiles


def _split(db, source, dest, scratch, calendar):
    earliest = window(calendar["train"][0], calendar)[0]
    _, cutoff, end = window(calendar["holdout"], calendar)
    # Parse the CSV once. Keep the temporary combined file outside the final output.
    raw = scratch / "all.parquet"
    _csv(db, source / "transactions_train.csv").project(
        "CAST(t_dat AS DATE) AS t_dat, customer_id, article_id, "
        "CAST(price AS DOUBLE) AS price, CAST(sales_channel_id AS UTINYINT) AS sales_channel_id"
    ).write_parquet(str(raw), compression="zstd")
    db.read_parquet(str(raw)).create_view("incoming")
    first, last, n, dated = db.execute(
        "SELECT min(t_dat), max(t_dat), count(*), count(t_dat) FROM incoming"
    ).fetchone()
    if not n or dated != n or first > earliest or last != end - timedelta(days=1):
        raise ValueError("Missing dates or input does not cover the configured study window")
    dev = dest / "development" / "transactions.parquet"
    sealed = dest / "sealed" / "transactions.parquet"
    db.table("incoming").filter(f"t_dat < DATE '{cutoff}'").write_parquet(
        str(dev), compression="zstd"
    )
    db.table("incoming").filter(f"t_dat >= DATE '{cutoff}' AND t_dat < DATE '{end}'").write_parquet(
        str(sealed), compression="zstd"
    )
    # Check only dates and row conservation on the sealed side.
    db.read_parquet(str(dev)).create_view("development")
    db.read_parquet(str(sealed)).project("t_dat").create_view("sealed_dates")
    dev_rows, dev_last = db.execute("SELECT count(*), max(t_dat) FROM development").fetchone()
    sealed_rows, low, high, days = db.execute(
        "SELECT count(*), min(t_dat), max(t_dat), count(DISTINCT t_dat) FROM sealed_dates"
    ).fetchone()
    if (
        dev_rows + sealed_rows != n
        or dev_last != cutoff - timedelta(days=1)
        or low != cutoff
        or high != end - timedelta(days=1)
        or days != calendar["horizon_days"]
    ):
        raise ValueError("Partition boundaries or row conservation check failed")
    return {"start": cutoff.isoformat(), "end_exclusive": end.isoformat(), "checks_passed": True}


def _repeated_rows(db, first, last):
    # A duplicate group cannot span months because its key includes the date.
    # Monthly batches bound memory when grouping the full transaction history.
    start = first.replace(day=1)
    repeated = 0
    while start <= last:
        stop = (start + timedelta(days=32)).replace(day=1)
        repeated += db.execute(
            """
            SELECT coalesce(sum(n - 1), 0) FROM (
                SELECT count(*) AS n FROM development
                WHERE t_dat >= ? AND t_dat < ?
                GROUP BY t_dat, customer_id, article_id, price, sales_channel_id
                HAVING count(*) > 1
            )
            """,
            [start, stop],
        ).fetchone()[0]
        start = stop
    return repeated


def _audit(db):
    stats = _profile(db, "development")
    if any(stats["missing"].values()):
        raise ValueError(f"Missing transaction fields in development: {stats['missing']}")
    first, last, days, buyers, products, invalid = db.execute(
        """
        SELECT min(t_dat), max(t_dat), count(DISTINCT t_dat),
               count(DISTINCT customer_id), count(DISTINCT article_id),
               count(*) FILTER (WHERE NOT isfinite(price) OR price < 0
                                 OR sales_channel_id NOT IN (1, 2))
        FROM development
        """
    ).fetchone()
    if invalid:
        raise ValueError(f"{invalid} invalid prices or sales channels")
    orphans = {}
    for table, key in DIMENSIONS.items():
        orphans[key] = db.execute(
            f"SELECT count(*) FROM development ANTI JOIN {table} USING ({key})"
        ).fetchone()[0]
    if any(orphans.values()):
        raise ValueError(f"Unmatched transaction keys: {orphans}")
    stats.update(
        start=first.isoformat(),
        last=last.isoformat(),
        missing_calendar_days=(last - first).days + 1 - days,
        distinct_customers=buyers,
        distinct_articles=products,
        unmatched_rows=orphans,
        repeated_rows_retained=_repeated_rows(db, first, last),
    )
    return stats


def prepare(source: Path, output: Path) -> dict:
    """Publish a fresh directory only if all files and checks succeed."""
    calendar = load_config()["calendar"]
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    for stem in ("transactions_train", *DIMENSIONS):
        file = source / f"{stem}.csv"
        if not file.is_file():
            raise FileNotFoundError(file)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".ingest-") as tmp:
        scratch = Path(tmp)
        dest = scratch / "ready"
        for name in ("development", "sealed", "reference"):
            (dest / name).mkdir(parents=True)
        with duckdb.connect(config={
            "threads": 2,
            "memory_limit": "3GB",
            "temp_directory": str(scratch / "spill"),
        }) as db:
            refs = _references(db, source, dest / "reference")
            boundaries = _split(db, source, dest, scratch, calendar)
            report = {
                "duckdb": duckdb.__version__,
                "reference": refs,
                "development": _audit(db),
                "holdout_window": boundaries,
            }
        (dest / "quality.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        dest.rename(output)
    return report


def development_transactions(db, output: Path):
    """Open only the designated development file. Never glob across partitions."""
    cutoff = load_config()["calendar"]["holdout"]
    path = output / "development" / "transactions.parquet"
    return db.read_parquet(str(path)).filter(f"t_dat < DATE '{cutoff}'")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
