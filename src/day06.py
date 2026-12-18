"""Prepare aggregate plotting data and customer-level intervals for the training weeks."""

import json
from datetime import date
from pathlib import Path

import duckdb

from .protocol import BANDS, load_config


COUNTS = ("eligible", "buyers", "distinct_items", "repeat_items")


def validate_counts(records, calendar):
    """Validate and order one public row per development week and recency band."""
    expected = [
        (week.isoformat(), split, band)
        for split in ("train", "validation")
        for week in calendar[split]
        for band in BANDS
    ]
    lookup = {(r["week_start"], r["split"], r["segment"]): r for r in records}
    if len(lookup) != len(records) or set(lookup) != set(expected):
        raise ValueError("Expected one row per development week and recency group")
    rows = []
    for key in expected:
        r = lookup[key]
        n, b, labels, repeat = (r[name] for name in COUNTS)
        if not (0 <= b <= n and labels >= b and 0 <= repeat <= labels
                and (b == 0) == (labels == 0)):
            raise ValueError("Invalid segment counts")
        rows.append({name: r[name] for name in ("week_start", "split", "segment", *COUNTS)})
    return rows


def segment_counts(audit, calendar):
    """Reconcile the public counts with the upstream Day 5 totals."""
    rows = validate_counts(audit["segments"], calendar)
    if (sum(r["eligible"] for r in rows) != audit["customer_weeks"]
            or sum(r["distinct_items"] for r in rows) != audit["item_labels"]):
        raise ValueError("Counts do not match the Day 5 audit")
    return rows


def pooled(rows):
    """Calculate ratios of sums separately for each band."""
    result = []
    for band in BANDS:
        group = [r for r in rows if r["segment"] == band]
        counts = {k: sum(r[k] for r in group) for k in COUNTS}
        n, labels = counts["eligible"], counts["distinct_items"]
        result.append({
            "segment": band, **counts,
            "purchase_rate": counts["buyers"] / n if n else None,
            "repeat_share": counts["repeat_items"] / labels if labels else None,
        })
    return result


def training_counts(rows):
    return pooled([r for r in rows if r["split"] == "train"])


def weekly_counts(rows):
    weeks = []
    for start in sorted({r["week_start"] for r in rows}):
        group = [r for r in rows if r["week_start"] == start]
        if len({r["split"] for r in group}) != 1:
            raise ValueError("A week cannot span multiple splits")
        labels = sum(r["distinct_items"] for r in group)
        repeats = sum(r["repeat_items"] for r in group)
        weeks.append({
            "start": date.fromisoformat(start), "split": group[0]["split"],
            "labels": labels, "repeats": repeats,
            "share": repeats / labels if labels else None, "groups": pooled(group),
        })
    return weeks


def customer_contributions(db, dates):
    """Each row represents one customer, including every training week they qualify for."""
    return db.execute("""
        SELECT
            count(*) FILTER (WHERE recency_days BETWEEN 1 AND 7) AS n0,
            count(*) FILTER (WHERE recency_days BETWEEN 1 AND 7 AND bought_7d) AS b0,
            count(*) FILTER (WHERE recency_days BETWEEN 8 AND 30) AS n1,
            count(*) FILTER (WHERE recency_days BETWEEN 8 AND 30 AND bought_7d) AS b1,
            count(*) FILTER (WHERE recency_days BETWEEN 31 AND 90) AS n2,
            count(*) FILTER (WHERE recency_days BETWEEN 31 AND 90 AND bought_7d) AS b2
        FROM outcomes
        WHERE split = 'train' AND week_start IN (SELECT unnest(?::DATE[]))
        GROUP BY customer_id
        ORDER BY customer_id
    """, [dates])


def bootstrap(columns, training, settings):
    """Resample customers jointly across all bands and weeks, on GPU in small batches."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Enable the Kaggle GPU accelerator for the customer bootstrap")
    device = torch.device("cuda", torch.cuda.current_device())
    values = torch.stack([
        torch.as_tensor(columns[f"{prefix}{i}"], dtype=torch.int32, device=device)
        for i in range(3) for prefix in ("n", "b")
    ], dim=1)
    expected = [r[k] for r in training for k in ("eligible", "buyers")]
    if values.sum(0).tolist() != expected:
        raise ValueError("Training counts from Days 4 and 5 disagree")
    n = len(values)
    generator = torch.Generator(device=device).manual_seed(settings["seed"])
    draws = settings["paired_resamples"]
    batches = []
    for start in range(0, draws, 16):
        sample = torch.randint(n, (min(16, draws - start), n), device=device, generator=generator)
        totals = values[sample].sum(dim=1).double()
        batches.append(totals[:, 1::2] / totals[:, ::2])
    rates = torch.cat(batches)
    if not torch.isfinite(rates).all():
        raise ValueError("Empty recency group in bootstrap sample")
    # Use each draw's own difference to retain covariance between the two groups.
    stats = torch.cat((rates, rates[:, :1] - rates[:, 2:3]), dim=1)
    alpha = (1 - settings["confidence_level"]) / 2
    q = torch.tensor([alpha, 1 - alpha], device=device, dtype=torch.float64)
    limits = torch.quantile(stats, q, dim=0).T.tolist()
    return {
        "distinct_customers": n, "draws": draws, "seed": settings["seed"],
        "confidence_level": settings["confidence_level"],
        "purchase_intervals": dict(zip(BANDS, limits[:3], strict=True)),
        "recent_minus_longest": limits[3],
        "device": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
    }


def prepare(day04: Path, day05: Path, output: Path):
    config = load_config()
    audit = json.loads((day05 / "segments_audit.json").read_text(encoding="utf-8"))
    rows = segment_counts(audit, config["calendar"])
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
        db.read_parquet(str(day04 / "weekly_outcomes.parquet")).create_view("outcomes")
        data = customer_contributions(db, config["calendar"]["train"]).fetchnumpy()
    intervals = bootstrap(data, training_counts(rows), config["inference"])
    summary = {"counts": rows, "bootstrap": intervals}
    output.mkdir(parents=True, exist_ok=False)
    (output / "behavior_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary
