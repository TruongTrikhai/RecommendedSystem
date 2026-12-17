"""Evaluate the effect of adding co-purchases at a fixed candidate budget."""

import json
from statistics import fmean

import duckdb

from .baselines import build_lists
from .copurchase import build_neighbors, merge_candidates
from .day02 import development_transactions
from .day08 import BANDS, band, checked_labels, comparison, hybrid_rankings
from .metrics import evaluate_week
from .protocol import check_hybrid, fallback_groups, load_config, window


# Exploratory replay of the previously observed B2 versus B0 group differences.
# This scenario is checked against all three weeks below. L has not been selected.
REPLAY_FALLBACK = ("31-90",)


def retrieval_counts(users, labels, lists):
    """Count distinct purchased items gained and lost within each buyer-week."""
    total = kept = gained = lost = replacements = 0
    for u in users:
        truth = set(labels[u])
        before, after = set(lists["B1"][u]), set(lists["B2"][u])
        total += len(truth)
        kept += len(truth & before & after)
        gained += len((truth & after) - before)
        lost += len((truth & before) - after)
        replacements += len(after - before)
    return {
        "labels": total, "both": kept, "only_B1": lost, "only_B2": gained,
        "neither": total - kept - lost - gained, "net_items": gained - lost,
        "new_candidates": replacements,
    }


def score_week(db, cutoff, config, *, verify_gpu=False):
    calendar, ranking = config["calendar"], config["ranking"]
    if cutoff not in calendar["validation"] or window(cutoff, calendar)[2] > calendar["holdout"]:
        raise ValueError("Only validation weeks can be scored here")
    k, pool = ranking["display_k"], ranking["candidate_k"]
    keys = (f"MAP@{k}", f"HitRate@{k}", f"Recall@{pool}")
    neighbors = build_neighbors(db, cutoff, config)
    history, recency, lists = build_lists(db, cutoff, config)
    b0 = lists.pop("B0")
    seeds = config["copurchase"]["recent_seeds"]
    lists["B2"] = {
        u: merge_candidates(items, lists["B1"][u], neighbors, seeds, pool)
        for u, items in history.items()
    }
    sizes = {}
    for name, rankings in lists.items():
        lengths = [len(items) for items in rankings.values()]
        sizes[name] = [min(lengths, default=0), max(lengths, default=0)]
        if sizes[name][1] > pool:
            raise ValueError("Candidate budget exceeded")
    labels = checked_labels(db, cutoff, recency)
    replay = hybrid_rankings(labels, recency, b0, lists["B2"], REPLAY_FALLBACK)
    scores, summaries, checks = {}, {}, {}
    for method, candidates in {**lists, "B0": b0, "H": replay}.items():
        summary, records = evaluate_week(
            history, labels, candidates, display_k=k, candidate_k=pool
        )
        if records.keys() != labels.keys():
            raise ValueError("Every eligible buyer must have a score")
        summaries[method], scores[method] = summary, records
        if verify_gpu:
            from .gpu_metrics import verify_scores

            checks[method] = verify_scores(labels, candidates, records, k, pool)

    def compare(users):
        row = comparison(users, scores, keys, baseline="B1", challenger="B2")
        row["items"] = retrieval_counts(users, labels, lists)
        return row

    overall = compare(list(labels))
    overall.update(summaries)
    groups = {
        name: compare([u for u in labels if band(recency[u]) == name]) for name in BANDS
    }
    return {
        "week_start": cutoff.isoformat(), "overall": overall, "segments": groups,
        "candidate_range": sizes,
        "source_items": len(neighbors), "directed_links": sum(map(len, neighbors.values())),
        "gpu_check": checks,
    }


def prepare(day02, day04, output, *, verify_gpu=False):
    config = load_config()
    weeks = []
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
        development_transactions(db, day02).create_view("development")
        for table in ("weekly_items", "weekly_outcomes"):
            db.read_parquet(str(day04 / f"{table}.parquet")).create_view(table)
        for cutoff in config["calendar"]["validation"]:
            week = score_week(db, cutoff, config, verify_gpu=verify_gpu)
            if not week["overall"]["buyers"]:
                raise ValueError("Cannot average an empty validation week")
            weeks.append(week)
            print(cutoff, week["overall"]["items"], week["overall"]["delta"], flush=True)
    means = {
        name: {key: fmean(w["overall"][name][key] for w in weeks)
               for key in weeks[0]["overall"]["delta"]}
        for name in ("B1", "B2", "delta")
    }
    if fallback_groups(weeks, "B2", config) != REPLAY_FALLBACK:
        raise ValueError("The replay no longer matches the validation fallback groups")
    replay = {"challenger": "B2", "fallback": list(REPLAY_FALLBACK),
              **check_hybrid(weeks, config)}
    report = {"duckdb": duckdb.__version__, "rule": config["copurchase"],
              "weeks": weeks, "weekly_mean": means, "exploratory_replay": replay}
    output.mkdir(parents=True, exist_ok=False)
    (output / "copurchases.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
