"""Write private, ordered B2 candidate partitions and an aggregate integrity report."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np

from .candidate_features import FEATURES, build_week, feature_batch
from .day02 import development_transactions
from .day08 import checked_labels
from .metrics import evaluate_week
from .protocol import load_config, window


def write_batch(db, path, cutoff, data):
    """Require the serialized week, ordered keys, feature values and targets to match."""
    db.register("candidate_batch", data)
    try:
        db.sql("SELECT ?::DATE AS week_start, * FROM candidate_batch",
               params=[cutoff]).write_parquet(str(path), compression="zstd")
    finally:
        db.unregister("candidate_batch")
    saved = db.read_parquet(str(path)).fetchnumpy()
    if not np.all(saved.pop("week_start") == np.datetime64(cutoff)):
        raise ValueError("Incorrect date in saved partition")
    for name, expected in data.items():
        if not np.array_equal(saved[name], expected):
            raise ValueError(f"Parquet round trip changed {name}")


def write_week(db, root, cutoff, split, config, *, verify_gpu=False):
    started = perf_counter()
    cal = config["calendar"]
    if (split not in ("train", "validation") or cutoff not in cal[split]
            or window(cutoff, cal)[2] > cal["holdout"]):
        raise ValueError("Only configured development weeks can be materialized")
    settings = config["candidate_week"]
    limit = settings["buyers_per_batch"]
    if settings["pool"] != "B2" or type(limit) is not int or limit < 1:
        raise ValueError("Expected the selected B2 pool and a positive batch size")
    # The offline buyer list restricts materialization only. Never restrict source history.
    users = [r[0] for r in db.execute("""
        SELECT customer_id FROM weekly_outcomes
        WHERE week_start = ? AND split = ? AND bought_7d ORDER BY customer_id
    """, [cutoff, split]).fetchall()]
    week = build_week(db, cutoff, users, config)
    labels = checked_labels(db, cutoff, week.recency, split=split)
    if labels.keys() != week.rankings.keys():
        raise ValueError("Candidate and label cohorts differ")
    truth = {u: set(items) for u, items in labels.items()}
    k = config["ranking"]["candidate_k"]
    top = config["ranking"]["display_k"]
    metrics, scores = evaluate_week(week.history, labels, week.rankings,
                                    display_k=top, candidate_k=k)
    dest = root / "candidate_week" / split / cutoff.isoformat()
    dest.mkdir(parents=True, exist_ok=False)
    rows = positives = repeated = parts = size = 0
    for offset in range(0, len(users), limit):
        batch = users[offset:offset + limit]
        data = feature_batch(week, batch)
        # Attach article labels only after features and the complete B2 order are fixed.
        data["target"] = np.fromiter(
            (a in truth[u] for u in batch for a in week.rankings[u]),
            dtype=np.uint8, count=len(data["b2_rank"]),
        )
        path = dest / f"part-{parts:04d}.parquet"
        write_batch(db, path, cutoff, data)
        rows += len(data["target"])
        positives += int(data["target"].sum())
        repeated += int(np.count_nonzero(data["repeat_rank"]))
        parts += 1
        size += path.stat().st_size
        del data
    lengths = [len(week.rankings[u]) for u in users]
    counts = [len(truth[u].intersection(week.rankings[u])) for u in users]
    if rows != sum(lengths) or positives != sum(counts):
        raise ValueError("Candidate totals do not match the B2 lists and Day 4 labels")
    mixed = sum(0 < n < length for n, length in zip(counts, lengths, strict=True))
    check = None
    if verify_gpu:
        from .gpu_metrics import verify_scores

        check = verify_scores(labels, week.rankings, scores, top, k)
    return {
        "week_start": cutoff.isoformat(), "split": split, "buyers": len(users),
        "parts": parts, "bytes": size, "rows": rows, "positive_rows": positives,
        "repeat_rows": repeated, "purchase_labels": sum(map(len, truth.values())),
        "candidate_range": [min(lengths), max(lengths)],
        "zero_hit_groups": counts.count(0), "mixed_groups": mixed,
        "all_positive_groups": len(users) - mixed - counts.count(0),
        "B2": metrics, "gpu_check": check, "seconds": round(perf_counter() - started, 2),
    }


def load_sources(db, day02: Path, day04: Path):
    """Expose pre-cutoff purchases and the two development label tables to DuckDB."""
    development_transactions(db, day02).create_view("development")
    for table in ("weekly_items", "weekly_outcomes"):
        db.read_parquet(str(day04 / f"{table}.parquet")).create_view(table)


def prepare(day02: Path, day04: Path, output: Path, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    config = load_config()
    output.parent.mkdir(parents=True, exist_ok=True)
    weeks = []
    with TemporaryDirectory(dir=output.parent, prefix=".candidates-") as tmp:
        stage = Path(tmp) / "ready"
        with duckdb.connect(config={"threads": 2, "memory_limit": "4GB",
                                    "temp_directory": str(Path(tmp) / "spill")}) as db:
            load_sources(db, day02, day04)
            for split in ("train", "validation"):
                for cutoff in config["calendar"][split]:
                    summary = write_week(db, stage, cutoff, split, config, verify_gpu=verify_gpu)
                    weeks.append(summary)
                    print(cutoff, summary["rows"], summary["positive_rows"],
                          summary["seconds"], flush=True)
        report = {
            "duckdb": duckdb.__version__, "numpy": np.__version__,
            "settings": config["candidate_week"], "features": list(FEATURES),
            "weeks": weeks,
            "totals": {key: sum(w[key] for w in weeks) for key in (
                "buyers", "parts", "bytes", "rows", "purchase_labels", "positive_rows",
                "repeat_rows", "mixed_groups", "zero_hit_groups", "all_positive_groups",
            )},
        }
        (stage / "candidate_audit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    return report
