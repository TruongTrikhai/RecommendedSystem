"""Audit the validation replay using isolated histories and independently counted buyers."""

import argparse
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path
from statistics import fmean
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np

from . import day16, day17, validation_report
from .candidate_features import FEATURES, build_week, feature_batch
from .day02 import development_transactions
from .day08 import band
from .metrics import evaluate_week, paired_intervals
from .protocol import BANDS, load_config, window
from .ranker import batches, rerank


COUNTS = "reports/day-06/behavior_summary.json"
REPLAY = "reports/day-17/validation.json"


def isolate(db, source, cutoff, config):
    """Materialize one history. Remove the source view before computing any features."""
    cal = config["calendar"]
    first, _, end = window(cutoff, cal)
    if cutoff not in cal["validation"] or end > cal["holdout"]:
        raise ValueError("A validation cutoff is required")
    development_transactions(db, source).create_view("events")
    db.execute("""
        CREATE OR REPLACE TEMP TABLE development AS
        SELECT customer_id, article_id, t_dat, price FROM events WHERE t_dat >= ? AND t_dat < ?
    """, [first, cutoff])
    # Use distinct raw buyer-item pairs, independently of the Day 17 cohort and label joins.
    purchases = dict(db.execute("""
        SELECT customer_id, list(DISTINCT article_id) FROM events WHERE t_dat >= ? AND t_dat < ?
        GROUP BY customer_id
    """, [cutoff, end]).fetchall())
    days = db.execute("SELECT count(DISTINCT t_dat) FROM events WHERE t_dat >= ? AND t_dat < ?",
                      [cutoff, end]).fetchone()[0]
    db.execute("DROP VIEW events")
    first_day, last_day, seen = db.execute("""
        SELECT min(t_dat), max(t_dat), count(DISTINCT t_dat) FROM development
    """).fetchone()
    if (days != cal["horizon_days"] or seen != cal["history_days"]
            or first_day != first or last_day >= cutoff):
        raise ValueError("Incomplete or overlapping windows")
    recency = dict(db.execute("""
        SELECT customer_id, ?::DATE - max(t_dat) FROM development GROUP BY customer_id
    """, [cutoff]).fetchall())
    labels = {u: set(items) for u, items in purchases.items() if u in recency}
    if not labels:
        raise ValueError("No eligible validation buyers")
    return recency, labels, {
        "week_start": cutoff.isoformat(), "history_start": first_day.isoformat(),
        "last_history_date": last_day.isoformat(), "label_end_exclusive": end.isoformat(),
        "eligible": len(recency), "all_buyers": len(purchases), "buyers": len(labels),
        "outside_buyers": len(purchases) - len(labels),
        "purchase_labels": sum(map(len, labels.values())),
    }


def group_counts(recency, labels, history):
    eligible = Counter(band(days) for days in recency.values())
    groups = {g: dict(eligible=eligible[g], buyers=0, distinct_items=0, repeat_items=0)
              for g in BANDS}
    for u, items in labels.items():
        row = groups[band(recency[u])]
        row["buyers"] += 1
        row["distinct_items"] += len(items)
        row["repeat_items"] += len(items.intersection(history[u]))
    return groups


def check_candidates(db, day12, meta, week, lists, model, config):
    """Compare every model input and both complete orders against archived partitions."""
    seen = set()
    rows = 0
    differences = Counter()
    for saved in batches(db, day12, meta, config, split="validation"):
        if saved.target is not None or not set(saved.users) <= week.rankings.keys():
            raise ValueError("Unexpected labels or buyer in saved validation features")
        data = feature_batch(week, saved.users)
        if (not np.array_equal(data["article_id"], saved.articles)
                or not np.array_equal(np.flatnonzero(data["b2_rank"] == 1), saved.starts)):
            raise ValueError("B2 candidate keys or positions changed")
        for i, name in enumerate(FEATURES):
            changed = np.count_nonzero(data[name].astype(np.float32) != saved.features[:, i])
            if changed:
                differences[name] += int(changed)
        # The archived path uses a CPU sort. The fresh Kaggle path uses CUDA.
        _, ordered = rerank(saved, model, config["ranker"]["num_threads"])
        if any(lists["L"][u] != ordered[u] for u in saved.users):
            raise ValueError("L3 order differs from the archived feature replay")
        rows += len(saved.articles)
        seen.update(saved.users)
    if seen != week.rankings.keys():
        raise ValueError("Saved validation cohort differs")
    if differences:
        raise ValueError(f"Changed model input cells by feature: {dict(differences)}")
    return rows


def audit_week(db, day02, day12, cutoff, meta, model, config, lock, *, verify_gpu=False):
    if meta["week_start"] != cutoff.isoformat() or meta["split"] != "validation":
        raise ValueError("Mismatched validation partition")
    recency, labels, row = isolate(db, day02, cutoff, config)
    users = sorted(labels)
    week = build_week(db, cutoff, users, config)
    if recency != week.recency or week.rankings.keys() != labels.keys():
        raise ValueError("Rebuilt eligibility, recency or scoring cohort differs")
    row["groups"] = group_counts(recency, labels, week.history)
    lists = day17.rank(week, users, model, config, lock["policy"]["routes"], verify_gpu=verify_gpu)
    row["candidate_rows"] = check_candidates(db, day12, meta, week, lists, model, config)
    row["labels_outside_catalog"] = sum(a not in week.item_index
                                        for items in labels.values() for a in items)
    row["labels_outside_pool"] = sum(len(labels[u].difference(week.rankings[u])) for u in users)
    misses = {u for u in users if labels[u].isdisjoint(week.rankings[u])}
    row["zero_match_buyers"] = len(misses)
    top, pool = config["ranking"]["display_k"], config["ranking"]["candidate_k"]
    scores, overall = {}, {}
    for method in day17.METHODS:
        metrics, records = evaluate_week(week.history, labels, lists[method],
                                         display_k=top, candidate_k=pool)
        if records.keys() != labels.keys():
            raise ValueError("A method dropped buyers")
        if method in ("B2", "L") and any(
                records[u].ap or records[u].hit or records[u].recall for u in misses):
            raise ValueError("A missed buyer received credit")
        overall[method] = metrics
        if method in ("H", "B0"):
            scores[method] = records
    row["overall"] = overall
    paired = paired_intervals(scores["H"], scores["B0"], lock["inference"])
    row["H_minus_B0"] = {k: list(v) if k.endswith("_ci") else v for k, v in paired.items()}
    return row


def reconcile(weeks, reference, candidates, counts):
    validation_report.check_rerun({"weeks": weeks}, reference)
    for row, old, meta in zip(weeks, reference["weeks"], candidates, strict=True):
        t = row["week_start"]
        groups = {r["segment"]: {k: r[k] for k in ("eligible", "buyers", "distinct_items",
                                                    "repeat_items")}
                  for r in counts if r["week_start"] == t and r["split"] == "validation"}
        if (row["groups"] != groups or row["eligible"] != old["overall"]["H"]["eligible"]
                or row["buyers"] != old["overall"]["H"]["buyers"]
                or row["all_buyers"] != row["buyers"] + row["outside_buyers"]):
            raise ValueError("Cohort or recency counts differ from Days 6 and 17")
        if (t != meta["week_start"] or row["candidate_rows"] != meta["rows"]
                or row["purchase_labels"] != meta["purchase_labels"]
                or row["labels_outside_pool"] != meta["purchase_labels"] - meta["positive_rows"]
                or row["zero_match_buyers"] != meta["zero_hit_groups"]
                or row["zero_match_buyers"] != old["unmatched_scored_zero"]):
            raise ValueError("Candidate or missed-buyer denominator differs")
        if row["overall"] != old["overall"]:
            raise ValueError("A validation metric differs from Day 17")


def inputs():
    def read(path):
        return json.loads((day16.ROOT / path).read_bytes())

    replay = read(REPLAY)
    validation_report.validate(replay)
    candidates = read(day16.EVIDENCE["candidates"])["weeks"]
    return replay, [w for w in candidates if w["split"] == "validation"], read(COUNTS)["counts"]


def prepare(day02, day12, day14, output, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    start = perf_counter()
    path = day14 / "L3.txt"
    lock = day16.verify(model_path=path)
    config = load_config()
    reference, candidates, counts = inputs()
    model = lgb.Booster(model_file=str(path))
    if (model.feature_name() != list(FEATURES) or model.current_iteration() != lock["ranker"]["rounds"]
            or lgb.__version__ != lock["ranker"]["lightgbm"]):
        raise ValueError("Unexpected model schema, rounds or version")
    device = "cpu"
    if verify_gpu:
        import torch

        device = torch.cuda.get_device_name(0)
    weeks = []
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
        for cutoff, meta in zip(config["calendar"]["validation"], candidates, strict=True):
            row = audit_week(db, day02, day12, cutoff, meta, model, config, lock,
                             verify_gpu=verify_gpu)
            weeks.append(row)
            print(cutoff, row["candidate_rows"], row["zero_match_buyers"], flush=True)
    reconcile(weeks, reference, candidates, counts)
    report = {
        "split": "validation", "weeks": weeks, "feature_count": len(FEATURES),
        "model_sha256": lock["ranker"]["sha256"], "sort_device": device,
        "frozen_sha256": day16.text_digest(day16.ROOT / "frozen.json"),
        "duckdb": duckdb.__version__, "lightgbm": lgb.__version__,
        "total_seconds": round(perf_counter() - start, 2),
    }
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(payload, encoding="utf-8")
    return report


def verify_report(report):
    """Reconcile the public counts, weekly metrics and intervals using no private files."""
    reference, candidates, counts = inputs()
    if (report["split"] != "validation" or report["feature_count"] != len(FEATURES)
            or any(report[k] != reference[k] for k in ("frozen_sha256", "model_sha256", "lightgbm"))):
        raise ValueError("Unexpected audit split, features or model identity")
    weeks = report["weeks"]
    reconcile(weeks, reference, candidates, counts)
    cal = load_config()["calendar"]
    for cutoff, row in zip(cal["validation"], weeks, strict=True):
        first, _, end = window(cutoff, cal)
        if (row["history_start"] != first.isoformat()
                or row["last_history_date"] != (cutoff - timedelta(days=1)).isoformat()
                or row["label_end_exclusive"] != end.isoformat() or end > cal["holdout"]):
            raise ValueError("Unexpected history or outcome window")
        if (row["outside_buyers"] < 0 or not 0 <= row["labels_outside_catalog"]
                <= row["labels_outside_pool"] <= row["purchase_labels"]):
            raise ValueError("Inconsistent out-of-scope counts")
    prior = json.loads((day16.ROOT / "reports/day-10/week_audit.json").read_bytes())
    if any(weeks[-1][k] != prior[k] for k in ("week_start", "eligible", "outside_buyers",
                                               "labels_outside_catalog")):
        raise ValueError("Last validation week differs from the Day 10 audit")
    return {k: sum(row[k] for row in weeks) for k in (
        "eligible", "all_buyers", "buyers", "outside_buyers", "purchase_labels",
        "candidate_rows", "zero_match_buyers", "labels_outside_catalog", "labels_outside_pool",
    )}


def denominator_check(weeks):
    """Illustrate selection bias by dropping B2 misses while keeping all L3 hits."""
    correct, filtered = [], []
    for row in weeks:
        ranked = row["overall"]["L"]
        n = ranked["buyers"]
        retained = n - row["zero_match_buyers"]
        hits = round(ranked["HitRate@12"] * n)
        if not 0 < retained <= n or not 0 <= hits <= retained:
            raise ValueError("Inconsistent matched buyer count")
        correct.append(hits / n)
        filtered.append(hits / retained)
    return fmean(correct), fmean(filtered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Compare a Kaggle rerun with the public audit")
    args = parser.parse_args()
    saved = json.loads((day16.ROOT / "reports/day-18/audit.json").read_bytes())
    report = json.loads(args.input.read_bytes()) if args.input else saved
    totals = verify_report(report)
    if report["weeks"] != saved["weeks"]:
        raise ValueError("Weekly audit results changed")
    print("Validation audit passed |", totals)
    correct, filtered = denominator_check(report["weeks"])
    print(f"L3 HitRate@12 | all eligible buyers {correct:.2%} | excluding misses {filtered:.2%} (biased)")
    print("Test status |", day16.verify()["test"]["status"])


if __name__ == "__main__":
    main()
