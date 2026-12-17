"""Compare B0 and B1 on the three validation weeks, exporting only aggregates."""

import json
from statistics import fmean

import duckdb

from .baselines import build_lists
from .day02 import development_transactions
from .metrics import evaluate_week
from .protocol import BANDS, load_config, window


def band(days):
    if not 1 <= days <= 90:
        raise ValueError("Customer outside the 90-day cohort")
    return "1-7" if days <= 7 else "8-30" if days <= 30 else "31-90"


def hybrid_rankings(users, recency, baseline, challenger, fallback):
    """Route a fixed scoring cohort using pre-cutoff recency only."""
    if not set(fallback) <= set(BANDS):
        raise ValueError("Unknown fallback group")
    return {u: baseline[u] if band(recency[u]) in fallback else challenger[u]
            for u in users}


def checked_labels(db, cutoff, recency, *, split="validation"):
    """Check the full history cohort and every buyer's distinct item count against Day 4."""
    labels = dict(db.execute("""
        SELECT customer_id, list(article_id)
        FROM weekly_items WHERE week_start = ? GROUP BY customer_id
    """, [cutoff]).fetchall())
    rows = db.execute("""
        SELECT customer_id, recency_days, items_7d, bought_7d
        FROM weekly_outcomes WHERE split = ? AND week_start = ?
    """, [split, cutoff])
    seen = set()
    while batch := rows.fetchmany(8192):
        for user, days, n, bought in batch:
            if user in seen or user not in recency or recency[user] != days:
                raise ValueError("Cohort or recency differs from Day 4")
            seen.add(user)
            items = labels.get(user, ())
            if bought != bool(items) or n != len(items) or len(set(items)) != n:
                raise ValueError("Missing or duplicated purchase labels")
    if seen != recency.keys() or not labels.keys() <= seen:
        raise ValueError("Missing or extra customers in Day 4 outputs")
    return labels


def comparison(users, scores, keys, *, baseline="B0", challenger="B1"):
    results = {}
    for name, records in scores.items():
        rows = [records[u] for u in users]
        results[name] = {
            key: fmean(getattr(s, attr) for s in rows) if rows else None
            for key, attr in zip(keys, ("ap", "hit", "recall"), strict=True)
        }
    results["delta"] = {
        key: results[challenger][key] - results[baseline][key] if users else None for key in keys
    }
    results["buyers"] = len(users)
    old, new = scores[baseline], scores[challenger]
    results["gained_hits"] = sum(new[u].hit and not old[u].hit for u in users)
    results["lost_hits"] = sum(old[u].hit and not new[u].hit for u in users)
    return results


def score_week(db, cutoff, config, *, verify_gpu=False):
    cal, ranking = config["calendar"], config["ranking"]
    if cutoff not in cal["validation"] or window(cutoff, cal)[2] > cal["holdout"]:
        raise ValueError("Only validation weeks can be scored here")
    k, pool = ranking["display_k"], ranking["candidate_k"]
    keys = (f"MAP@{k}", f"HitRate@{k}", f"Recall@{pool}")
    history, recency, lists = build_lists(db, cutoff, config)
    labels = checked_labels(db, cutoff, recency)
    scores, summaries, checks = {}, {}, {}
    for name, rankings in lists.items():
        summary, records = evaluate_week(
            history, labels, rankings, display_k=k, candidate_k=pool
        )
        if records.keys() != labels.keys():
            raise ValueError("Every method must score exactly the same buyers")
        scores[name] = records
        summaries[name] = summary
        if verify_gpu:
            from .gpu_metrics import verify_scores

            checks[name] = verify_scores(labels, rankings, records, k, pool)
    groups = {}
    for segment in BANDS:
        users = [u for u in labels if band(recency[u]) == segment]
        groups[segment] = comparison(users, scores, keys)
        groups[segment]["eligible"] = sum(band(d) == segment for d in recency.values())
    overall = comparison(list(labels), scores, keys)
    overall["eligible"] = len(history)
    for name, summary in summaries.items():
        overall[name] = summary
    return {
        "week_start": cutoff.isoformat(), "overall": overall, "segments": groups,
        "gpu_check": checks, "item_labels": sum(map(len, labels.values())),
    }


def prepare(day02, day04, output, *, verify_gpu=False):
    config = load_config()
    calendar = config["calendar"]
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
        development_transactions(db, day02).create_view("development")
        for table in ("weekly_items", "weekly_outcomes"):
            db.read_parquet(str(day04 / f"{table}.parquet")).create_view(table)
        weeks = []
        for cutoff in calendar["validation"]:
            week = score_week(db, cutoff, config, verify_gpu=verify_gpu)
            weeks.append(week)
            print(cutoff, week["overall"]["buyers"], week["overall"]["delta"], flush=True)
    if any(not week["overall"]["buyers"] for week in weeks):
        raise ValueError("Cannot average validation weeks without buyers")
    keys = weeks[0]["overall"]["delta"].keys()
    means = {
        name: {key: fmean(w["overall"][name][key] for w in weeks) for key in keys}
        for name in ("B0", "B1", "delta")
    }
    report = {"duckdb": duckdb.__version__, "weeks": weeks, "weekly_mean": means}
    output.mkdir(parents=True, exist_ok=False)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
