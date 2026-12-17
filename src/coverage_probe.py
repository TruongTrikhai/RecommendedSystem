"""A validation-only sensitivity analysis of catalog coverage after Day 16."""

import json
from statistics import fmean
from time import perf_counter

import duckdb
import lightgbm as lgb

from . import day16, day17, validation_report
from .candidate_features import build_week
from .day08 import checked_labels
from .decomposition import segment_scores
from .metrics import evaluate_week
from .protocol import BANDS, check_hybrid, load_config, window


BUDGETS = (1, 2, 4)
PROBES = tuple(f"R{n}" for n in BUDGETS)
REFERENCE = "reports/day-17/validation.json"


def protect_repeats(ranked, history, popularity, budget, top):
    """Keep the least widely purchased items among the buyer's latest distinct articles."""
    if not 0 <= budget <= top or len(set(ranked)) != len(ranked):
        raise ValueError("Invalid slot budget or duplicate ranking")
    # Stable tie break uses the history order (most recent day, then article ID).
    protected = set(sorted(history[:top], key=popularity.__getitem__)[:budget])
    if not protected.issubset(ranked):
        raise ValueError("Historical item missing from B2")
    if protected.issubset(ranked[:top]):
        return ranked
    # Fill remaining slots by the original score. Preserve relative order in each part.
    keep = set(protected)
    for item in ranked:
        if len(keep) == top:
            break
        keep.add(item)
    return [a for a in ranked if a in keep] + [a for a in ranked if a not in keep]


def summarize(weeks, config):
    """Apply the same numerical checks without promoting any variant to the frozen policy."""
    result = {}
    for name in ("H", *PROBES):
        rows = [{
            "week_start": w["week_start"],
            "overall": {**w["overall"], "H": w["overall"][name]},
            "segments": {g: {**s, "H": s[name]} for g, s in w["segments"].items()},
        } for w in weeks]
        means = {k: fmean(w["overall"][name][k] for w in weeks)
                 for k in (*day17.KEYS, "coverage", "repeat_share")}
        by_group = {g: fmean(w["segments"][g][name]["HitRate@12"]
                             - w["segments"][g]["B0"]["HitRate@12"] for w in weeks)
                    for g in BANDS}
        result[name] = {"mean": means, "group_hit_delta_vs_B0": by_group,
                        "checks": check_hybrid(rows, config)}
    return result


def changes(original, current, scores, top):
    old, new = set(), set()
    promoted = changed = 0
    for u, order in current.items():
        before, after = set(original[u][:top]), set(order[:top])
        promoted += len(after - before)
        changed += before != after
        old.update(before)
        new.update(after)
    return {
        "changed_buyers": changed, "promoted_slots": promoted,
        "catalog_added": len(new - old), "catalog_lost": len(old - new),
        "gained_hits": sum(new_score.hit and not old_score.hit for old_score, new_score in scores),
        "lost_hits": sum(old_score.hit and not new_score.hit for old_score, new_score in scores),
    }


def replay_week(db, cutoff, model, config, lock, reference, *, verify_gpu=False):
    cal = config["calendar"]
    if (cutoff not in cal["validation"] or window(cutoff, cal)[2] > cal["holdout"]
            or reference["week_start"] != cutoff.isoformat()):
        raise ValueError("Expected the matching validation week")
    users = [r[0] for r in db.execute("""
        SELECT customer_id FROM weekly_outcomes
        WHERE split = 'validation' AND week_start = ? AND bought_7d ORDER BY customer_id
    """, [cutoff]).fetchall()]
    week = build_week(db, cutoff, users, config)
    lists = day17.rank(week, users, model, config, lock["policy"]["routes"], verify_gpu=verify_gpu)
    top, pool = config["ranking"]["display_k"], config["ranking"]["candidate_k"]
    popularity = {a: int(week.items["buyers_90d"][idx]) for a, idx in week.item_index.items()}
    # All variants are fixed before reading which articles the buyers purchased.
    for name, budget in zip(PROBES, BUDGETS, strict=True):
        lists[name] = {u: protect_repeats(lists["H"][u], week.history[u], popularity, budget, top)
                       for u in users}

    labels = checked_labels(db, cutoff, week.recency)
    scores, overall, gpu = {}, {}, {}
    for name, ranking in lists.items():
        if ranking.keys() != labels.keys():
            raise ValueError("Scoring cohort changed")
        overall[name], scores[name] = evaluate_week(week.history, labels, ranking, display_k=top,
                                                    candidate_k=pool)
        if name in day17.METHODS and overall[name] != reference["overall"][name]:
            raise ValueError("Frozen method differs from Day 17")
        if name in PROBES:
            if any(scores[name][u].recall != scores["H"][u].recall for u in users):
                raise ValueError("A probe changed candidate recall")
            if verify_gpu:
                from .gpu_metrics import verify_scores

                gpu[name] = verify_scores(labels, ranking, scores[name], top, pool)
    segments, _ = segment_scores(week.history, week.recency, lists, scores, overall, top, day17.KEYS)
    turnover = {}
    for name in PROBES:
        pairs = [(scores["H"][u], scores[name][u]) for u in users]
        turnover[name] = changes(lists["H"], lists[name], pairs, top)
    return {"week_start": cutoff.isoformat(), "overall": overall, "segments": segments,
            "changes_vs_H": turnover, "gpu_check": gpu}


def prepare(day02, day14, output, *, verify_gpu=False):
    """Run only when the original comparison is blocked by validation coverage."""
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    start = perf_counter()
    path = day14 / "L3.txt"
    lock = day16.verify(model_path=path)
    if (lock["test"]["status"] != "blocked" or lock["validation"]["blockers"] != ["catalog_coverage"]
            or set(lock["policy"]["routes"].values()) != {"L"}):
        raise ValueError("Expected the coverage-blocked L3 policy")
    reference = json.loads((day16.ROOT / REFERENCE).read_bytes())
    validation_report.validate(reference)
    config = load_config()
    model = lgb.Booster(model_file=str(path))
    if (model.feature_name() != lock["ranker"]["features"]
            or model.current_iteration() != lock["ranker"]["rounds"]
            or lgb.__version__ != lock["ranker"]["lightgbm"]):
        raise ValueError("Expected the original L3 model")
    weeks = []
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
        day17.validation_tables(db, day02, config["calendar"])
        for cutoff, old in zip(config["calendar"]["validation"], reference["weeks"], strict=True):
            row = replay_week(db, cutoff, model, config, lock, old, verify_gpu=verify_gpu)
            weeks.append(row)
            print(cutoff, row["overall"]["H"]["buyers"], flush=True)
    report = {
        "split": "validation", "exploratory": True, "slot_budgets": list(BUDGETS),
        "frozen_sha256": reference["frozen_sha256"], "model_sha256": lock["ranker"]["sha256"],
        "weeks": weeks, "summary": summarize(weeks, config),
        "total_seconds": round(perf_counter() - start, 2),
    }
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    (output / "coverage.json").write_text(payload, encoding="utf-8")
    return report
