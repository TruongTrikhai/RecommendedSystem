"""Audit the final validation week against independently reconstructed purchases."""

import json
from datetime import timedelta
from math import isclose
from time import perf_counter

import duckdb

from . import reference_week as ref
from .baselines import build_lists
from .copurchase import build_neighbors, merge_candidates
from .day08 import checked_labels
from .metrics import evaluate_week
from .protocol import load_config


def raw_events(db, first, end):
    """DuckDB only selects and orders rows for the independent implementation."""
    rows = db.execute("""
        SELECT customer_id, t_dat, article_id FROM development
        WHERE t_dat >= ? AND t_dat < ? ORDER BY customer_id, t_dat DESC
    """, [first, end])
    while batch := rows.fetchmany(8192):
        yield from batch


def verify_turnover_gpu(labels, lists, turnover):
    """Assign every purchased label to one of four paired outcomes on CUDA."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("This audit requires a GPU on Kaggle")
    device = torch.device("cuda", torch.cuda.current_device())
    users = list(labels)
    ids = {item: i for i, item in enumerate({x for v in labels.values() for x in v}, 1)}
    for start in range(0, len(users), 1024):
        batch = users[start:start + 1024]
        pairs = [(i, ids[item]) for i, u in enumerate(batch) for item in labels[u]]
        owner, targets = torch.tensor(pairs, dtype=torch.int64, device=device).T
        codes = torch.zeros_like(owner)
        for bit, method in enumerate(("B1", "B2")):
            ranks = lists[method]
            width = max(len(ranks[u]) for u in batch)
            candidates = torch.tensor([
                [ids.get(x, 0) for x in ranks[u]] + [0] * (width - len(ranks[u]))
                for u in batch
            ], dtype=torch.int32, device=device)
            codes += (1 << bit) * (candidates[owner] == targets[:, None]).any(dim=1)
        counts = torch.bincount(4 * owner + codes, minlength=4 * len(batch)).reshape(-1, 4)
        expected = torch.tensor([[turnover[u][j] for j in range(4)] for u in batch],
                                dtype=torch.int64, device=device)
        if not torch.equal(counts, expected):
            raise ValueError("GPU item counts differ from the reference")
    return {"device": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
            "peak_tensor_bytes": torch.cuda.max_memory_allocated(device),
            "buyers": len(users), "labels": sum(map(len, labels.values()))}


def audit(db, cutoff, config, *, verify_gpu=False):
    calendar, ranking = config["calendar"], config["ranking"]
    start = cutoff - timedelta(days=calendar["history_days"])
    end = cutoff + timedelta(days=calendar["horizon_days"])
    if cutoff not in calendar["validation"] or end > calendar["holdout"]:
        raise ValueError("Only complete validation weeks are allowed")
    display, pool = ranking["display_k"], ranking["candidate_k"]
    seeds = config["copurchase"]["recent_seeds"]
    past, ages, best, links = ref.rebuild_history(raw_events(db, start, cutoff), cutoff, config)
    if links != build_neighbors(db, cutoff, config):
        raise ValueError("Co-purchase support or neighbor order differs")
    history, recency, lists = build_lists(db, cutoff, config)
    if history != past or ages != recency:
        raise ValueError("Eligibility, recency or purchase history differs")
    del history, recency
    # Check the complete ordered lists, including nonbuyers, before reading labels.
    lists["B2"] = {}
    for user, items in past.items():
        b1, b2 = ref.rank(items, best, links, config)
        if lists["B0"][user] != best or lists["B1"][user] != b1:
            raise ValueError("B0 or B1 ranking differs")
        actual = merge_candidates(items, b1, links, seeds, pool)
        if actual != b2 or len(actual) > pool:
            raise ValueError("B2 ranking or candidate budget differs")
        lists["B2"][user] = actual

    truth, outsiders = ref.rebuild_labels(raw_events(db, cutoff, end), past, cutoff, end)
    recorded = checked_labels(db, cutoff, ages)
    if not truth or truth.keys() != recorded.keys() or any(
        items != set(recorded[user]) for user, items in truth.items()
    ):
        raise ValueError("Missing or incorrect purchase labels")
    scores = {}
    for method, predictions in lists.items():
        _, actual = evaluate_week(past, truth, predictions, display_k=display, candidate_k=pool)
        if actual.keys() != truth.keys():
            raise ValueError("Scored population differs")
        scores[method] = {}
        for user, items in truth.items():
            expected = ref.score(items, predictions[user], display)
            row = actual[user]
            if not all(isclose(a, b, rel_tol=0, abs_tol=1e-12)
                       for a, b in zip(expected, (row.ap, row.recall, row.hit), strict=True)):
                raise ValueError(f"{method} buyer score differs")
            scores[method][user] = expected
    turnover = {u: ref.changes(items, lists["B1"][u], lists["B2"][u])
                for u, items in truth.items()}
    gpu = verify_turnover_gpu(truth, lists, turnover) if verify_gpu else None
    groups = {}
    for low, high in ((1, 7), (8, 30), (31, 90)):
        buyers = [u for u in truth if low <= ages[u] <= high]
        groups[f"{low}-{high}"] = ref.summarize(buyers, scores, turnover, display, pool)
    catalog = {item for items in past.values() for item in items}
    return {
        "week_start": cutoff.isoformat(), "history_start": start.isoformat(),
        "end_exclusive": end.isoformat(), "eligible": len(past),
        "outside_buyers": outsiders, "purchase_rate": len(truth) / len(past),
        "catalog_size": len(catalog), "labels_outside_catalog": sum(
            len(items - catalog) for items in truth.values()
        ),
        "source_items": len(links), "directed_links": sum(map(len, links.values())),
        "rankings_checked": len(past) * len(lists), "scores_checked": len(truth) * len(lists),
        "overall": ref.summarize(list(truth), scores, turnover, display, pool),
        "segments": groups, "gpu_check": gpu,
    }


def prepare(day02, day04, output, *, verify_gpu=False):
    started = perf_counter()
    config = load_config()
    calendar = config["calendar"]
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
        path = day02 / "development" / "transactions.parquet"
        db.read_parquet(str(path)).filter(
            f"t_dat < DATE '{calendar['holdout']}'"
        ).create_view("development")
        for table in ("weekly_items", "weekly_outcomes"):
            db.read_parquet(str(day04 / f"{table}.parquet")).create_view(table)
        result = audit(db, calendar["validation"][-1], config, verify_gpu=verify_gpu)
    if verify_gpu:
        import resource  # Kaggle runs on Linux and reports peak RSS in KiB.

        result["runtime"] = {
            "duckdb": duckdb.__version__, "duckdb_memory_limit": "4GB",
            "elapsed_seconds": round(perf_counter() - started, 2),
            "peak_process_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
    output.mkdir(parents=True, exist_ok=False)
    (output / "week_audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result
