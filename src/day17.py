"""Rebuild validation weeks from development transactions with the frozen ranker."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import fmean
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np

from . import day16
from .baselines import repeat_first
from .candidate_features import FEATURES, build_week, feature_batch
from .day02 import development_transactions
from .day08 import band, checked_labels
from .decomposition import segment_scores
from .metrics import BuyerScore, evaluate_week, paired_intervals
from .protocol import BANDS, TOLERANCE, check_hybrid, load_config, window
from .ranker import Batch, rerank


ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql"
METHODS = ("B0", "B1", "B2", "L", "H")
KEYS = ("MAP@12", "HitRate@12", "Recall@200")


def identical_scores(inference):
    """Pair by buyer ID even when the second mapping arrives in reverse order."""
    scores = {"a": BuyerScore(1, 1, True), "b": BuyerScore(0, 0, False),
              "c": BuyerScore(0.25, 0.5, True), "d": BuyerScore(0, 1, False)}
    other = dict(reversed(list(scores.items())))
    result = paired_intervals(scores, other, inference)
    for metric in ("map", "hit"):
        if result[metric + "_delta"] != 0 or tuple(result[metric + "_delta_ci"]) != (0, 0):
            raise ValueError("Identical scores must give exact zero deltas and bounds")
    return result


def validation_tables(db, day02, calendar):
    """Use only validation cutoffs in the original cohort and outcome queries."""
    starts = calendar["validation"]
    periods = [window(t, calendar) for t in starts]
    if not periods or any(end > calendar["holdout"] for _, _, end in periods):
        raise ValueError("Expected label windows entirely before the holdout")
    development_transactions(db, day02).create_view("development")
    first, end = periods[0][0], periods[-1][2]
    db.execute("""
        CREATE TEMP TABLE transactions AS
        SELECT customer_id, article_id, t_dat
        FROM development WHERE t_dat >= ? AND t_dat < ?
    """, [first, end])
    days = db.execute("SELECT count(DISTINCT t_dat) FROM transactions").fetchone()[0]
    if days != (end - first).days:
        raise ValueError("Incomplete validation history or outcome dates")
    db.execute("CREATE TEMP TABLE cohort AS " + (SQL / "01_customer_week.sql").read_text("utf-8"),
               {"week_starts": starts, "splits": ["validation"] * len(starts),
                "history_days": calendar["history_days"]})
    db.execute("CREATE TEMP TABLE study_weeks (history_start DATE, week_start DATE PRIMARY KEY, "
               "label_end DATE)")
    db.executemany("INSERT INTO study_weeks VALUES (?, ?, ?)", periods)
    db.execute((SQL / "02_weekly_outcomes.sql").read_text("utf-8"))
    db.execute("DROP TABLE cohort")
    db.execute("DROP TABLE transactions")


def rank(week, users, model, config, routes, *, verify_gpu):
    """Feed complete buyer lists directly to the ranker without a target column."""
    size = config["candidate_week"]["buyers_per_batch"]
    k = config["ranking"]["candidate_k"]
    learned = {}
    for start in range(0, len(users), size):
        part = users[start:start + size]
        data = feature_batch(week, part)
        starts = np.flatnonzero(data["b2_rank"] == 1)
        batch = Batch(np.asarray(part), starts, np.diff(np.r_[starts, len(data["b2_rank"])]),
                      data["article_id"], np.column_stack([data[k] for k in FEATURES]).astype(
                          np.float32), None)
        original, ordered = rerank(batch, model, config["ranker"]["num_threads"], gpu=verify_gpu)
        if any(original[u] != week.rankings[u] for u in part):
            raise ValueError("Feature rows changed B2 candidate order")
        learned.update(ordered)
    lists = {
        "B0": dict.fromkeys(users, week.popular),
        "B1": {u: repeat_first(week.history[u], week.popular, k) for u in users},
        "B2": week.rankings, "L": learned,
    }
    lists["H"] = {u: lists[routes[band(week.recency[u])]][u] for u in users}
    return lists


def score_week(db, cutoff, model, config, lock, *, verify_gpu=False):
    cal = config["calendar"]
    if cutoff not in cal["validation"] or window(cutoff, cal)[2] > cal["holdout"]:
        raise ValueError("Only configured validation weeks may be replayed")
    users = [row[0] for row in db.execute("""
        SELECT customer_id FROM weekly_outcomes
        WHERE week_start = ? AND split = 'validation' AND bought_7d ORDER BY customer_id
    """, [cutoff]).fetchall()]
    week = build_week(db, cutoff, users, config)
    lists = rank(week, users, model, config, lock["policy"]["routes"], verify_gpu=verify_gpu)
    labels = checked_labels(db, cutoff, week.recency)
    top, pool = config["ranking"]["display_k"], config["ranking"]["candidate_k"]
    scores, overall, checks = {}, {}, {}
    for name in METHODS:
        if lists[name].keys() != labels.keys():
            raise ValueError("Mismatched validation buyers")
        summary, rows = evaluate_week(week.history, labels, lists[name],
                                      display_k=top, candidate_k=pool)
        scores[name], overall[name] = rows, summary
        if verify_gpu:
            from .gpu_metrics import verify_scores

            checks[name] = verify_scores(labels, lists[name], rows, top, pool)
    if any(scores["L"][u].recall != scores["B2"][u].recall for u in users):
        raise ValueError("Reranking changed recall")
    segments, _ = segment_scores(week.history, week.recency, lists, scores, overall, top, KEYS)
    paired = paired_intervals(scores["H"], scores["B0"], lock["inference"])
    return {
        "week_start": cutoff.isoformat(), "overall": overall, "segments": segments,
        "unmatched_scored_zero": sum(row.recall == 0 for row in scores["B2"].values()),
        "H_minus_B0": paired, "gpu_check": checks,
    }


def compare_week(week, reference):
    """Require the same weekly and group results, including the buyers missed by B2."""
    if (week["week_start"] != reference["week_start"]
            or week["unmatched_scored_zero"] != reference["unmatched_scored_zero"]
            or any(week["overall"][m] != reference["overall"][m] for m in METHODS)):
        raise ValueError("Weekly replay differs from Day 15")
    for g in BANDS:
        if any(week["segments"][g][m] != reference["segments"][g][m] for m in (*METHODS, "buyers")):
            raise ValueError("Recency replay differs from Day 15")
    paired = week["H_minus_B0"]
    for metric, key in zip(("map", "hit"), KEYS[:2], strict=True):
        expected = week["overall"]["H"][key] - week["overall"]["B0"][key]
        lower, upper = paired[metric + "_delta_ci"]
        if (not isclose(paired[metric + "_delta"], expected, rel_tol=0, abs_tol=TOLERANCE)
                or not -1 <= lower <= upper <= 1):
            raise ValueError("Invalid paired validation result")


def prepare(day02, day14, output, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    start = perf_counter()
    path = day14 / "L3.txt"
    lock = day16.verify(model_path=path)
    config = load_config()
    info = lock["ranker"]
    model = lgb.Booster(model_file=str(path))
    if (info["weights"] != "hm_day14/L3.txt" or info["lightgbm"] != lgb.__version__
            or model.feature_name() != info["features"] or model.current_iteration() != info["rounds"]):
        raise ValueError("Expected the frozen L3 model and feature schema")
    control = identical_scores(lock["inference"])
    reference = json.loads((ROOT / day16.EVIDENCE["replay"]).read_bytes())
    weeks = []
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
        validation_tables(db, day02, config["calendar"])
        for cutoff, old in zip(config["calendar"]["validation"], reference["weeks"], strict=True):
            week = score_week(db, cutoff, model, config, lock, verify_gpu=verify_gpu)
            compare_week(week, old)
            weeks.append(week)
            print(cutoff, week["overall"]["H"]["buyers"], week["H_minus_B0"], flush=True)
    keys = (*KEYS, "coverage", "repeat_share")
    report = {
        "split": "validation", "frozen_sha256": day16.text_digest(ROOT / "frozen.json"),
        "model_sha256": info["sha256"], "duckdb": duckdb.__version__, "lightgbm": lgb.__version__,
        "inference": lock["inference"], "identical_scores": control, "weeks": weeks,
        "weekly_mean": {m: {k: fmean(w["overall"][m][k] for w in weeks) for k in keys}
                        for m in METHODS},
        "policy_check": check_hybrid(weeks, config),
        "total_seconds": round(perf_counter() - start, 2),
    }
    payload = json.dumps(report, allow_nan=False, indent=2) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    (output / "validation.json").write_text(payload, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day02", type=Path, required=True, help="Private hm_day02 directory")
    parser.add_argument("--day14", type=Path, required=True, help="Private hm_day14 directory")
    parser.add_argument("--output", type=Path, default=Path("artifacts/day17/hm_day17"))
    args = parser.parse_args()
    prepare(args.day02, args.day14, args.output)


if __name__ == "__main__":
    main()
