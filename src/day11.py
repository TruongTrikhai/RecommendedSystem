"""Choose C3 quotas on Train, then compare the frozen retrieval rule with B2."""

import json
from statistics import fmean

import duckdb

from .day02 import development_transactions
from .day08 import band, checked_labels, comparison
from .expanded import build_pools, expand, prepare_age_bands
from .metrics import evaluate_week
from .protocol import BANDS, load_config, select_candidates, window


def weekly_inputs(db, cutoff, split, config, quotas):
    cal = config["calendar"]
    if (split not in ("train", "validation") or cutoff not in cal[split]
            or window(cutoff, cal)[2] > cal["holdout"]):
        raise ValueError("Expected a configured development week in the correct split")
    # Only buyer IDs are needed to restrict offline work. Do not restrict the
    # population used for popularity, co-purchases, variants or the catalog.
    rows = db.execute("""
        SELECT customer_id, age_band FROM weekly_outcomes
        LEFT JOIN age_bands USING (customer_id)
        WHERE week_start = ? AND split = ? AND bought_7d
    """, [cutoff, split]).fetchall()
    users = dict(rows)
    if not users or len(users) != len(rows):
        raise ValueError("Empty or duplicated buyer cohort")
    history, recency, b2, trials = build_pools(db, cutoff, config, users, quotas)
    labels = checked_labels(db, cutoff, recency, split=split)
    if users.keys() != labels.keys():
        raise ValueError("Candidate and label cohorts differ")
    return history, recency, b2, trials, labels, sum(g is None for g in users.values())


def tune(db, config):
    """Compare only the configured grid on the four Train weeks, using equal weights."""
    quotas = config["retrieval"]["quotas"]
    k = config["ranking"]["candidate_k"]
    if not quotas or any(set(q) != {"variants", "age"} or sum(q.values()) > k
                         or any(type(n) is not int or n < 0 for n in q.values())
                         for q in quotas):
        raise ValueError("Invalid C3 source quotas")
    weeks = []
    for cutoff in config["calendar"]["train"]:
        _, _, b2, trials, labels, _ = weekly_inputs(db, cutoff, "train", config, quotas)
        truth = {u: set(items) for u, items in labels.items()}
        recalls = [
            fmean(len(items.intersection(expand(b2[u], trial[u], k))) / len(items)
                  for u, items in truth.items())
            for trial in trials
        ]
        weeks.append({"week_start": cutoff.isoformat(), "buyers": len(labels),
                      "recalls": recalls})
        print("Train", weeks[-1], flush=True)
    means = [fmean(w["recalls"][i] for w in weeks) for i in range(len(quotas))]
    winner = max(range(len(quotas)), key=means.__getitem__)
    return {"grid": quotas, "weeks": weeks, "mean_recalls": means, "quota": quotas[winner]}


def turnover(users, labels, b2, extra, k):
    """Count purchases once per buyer and article. Credit only items absent from B2."""
    gained = {"variants": 0, "age": 0}
    slots = {"variants": 0, "age": 0}
    total = kept = lost = 0
    for user in users:
        items = set(labels[user])
        additions = extra[user]
        start = k - len(additions)
        total += len(items)
        kept += len(items.intersection(b2[user][:start]))
        lost += len(items.intersection(b2[user][start:]))
        for item, source in additions.items():
            slots[source] += 1
            gained[source] += item in items
    new = sum(gained.values())
    return {"labels": total, "kept": kept, "gained": gained, "lost": lost,
            "neither": total - kept - new - lost, "net": new - lost, "added_slots": slots}


def score_week(db, cutoff, config, quota, *, verify_gpu=False):
    history, recency, b2, (extra,), labels, missing = weekly_inputs(
        db, cutoff, "validation", config, [quota]
    )
    k, top = config["ranking"]["candidate_k"], config["ranking"]["display_k"]
    c3 = {u: expand(b2[u], extra[u], k) for u in b2}
    keys = (f"MAP@{top}", f"HitRate@{top}", f"Recall@{k}")
    scores, summaries, sizes, checks = {}, {}, {}, {}
    for method, lists in (("B2", b2), ("C3", c3)):
        lengths = list(map(len, lists.values()))
        sizes[method] = [min(lengths), max(lengths)]
        if max(lengths) > k:
            raise ValueError("Candidate budget exceeded")
        summaries[method], scores[method] = evaluate_week(
            history, labels, lists, display_k=top, candidate_k=k
        )
        if scores[method].keys() != labels.keys():
            raise ValueError("Missing buyer scores")
        if verify_gpu:
            from .gpu_metrics import verify_scores

            checks[method] = verify_scores(labels, lists, scores[method], top, k)

    def compare(users):
        result = comparison(users, scores, keys, baseline="B2", challenger="C3")
        result["items"] = turnover(users, labels, b2, extra, k)
        return result

    overall = compare(list(labels))
    overall.update(summaries)
    groups = {g: compare([u for u in labels if band(recency[u]) == g]) for g in BANDS}
    return {"week_start": cutoff.isoformat(), "overall": overall, "segments": groups,
            "buyers_without_age": missing, "candidate_range": sizes, "gpu_check": checks}


def prepare(day02, day04, output, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    config = load_config()
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
        development_transactions(db, day02).create_view("development")
        for table in ("customers", "articles"):
            db.read_parquet(str(day02 / "reference" / f"{table}.parquet")).create_view(table)
        for table in ("weekly_items", "weekly_outcomes"):
            db.read_parquet(str(day04 / f"{table}.parquet")).create_view(table)
        prepare_age_bands(db)
        training = tune(db, config)
        print("Fixed quota", training["quota"], flush=True)
        weeks = []
        for cutoff in config["calendar"]["validation"]:
            week = score_week(db, cutoff, config, training["quota"], verify_gpu=verify_gpu)
            weeks.append(week)
            print("Validation", cutoff, week["overall"]["delta"], flush=True)
    key = f"Recall@{config['ranking']['candidate_k']}"
    report = {
        "duckdb": duckdb.__version__, "training": training, "weeks": weeks,
        "weekly_mean": {m: {key: fmean(w["overall"][m][key] for w in weeks)}
                        for m in ("B2", "C3", "delta")},
        "wins": sum(w["overall"]["delta"][key] > 0 for w in weeks),
        "selected_pool": select_candidates(weeks, config),
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "retrieval.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
