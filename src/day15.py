"""Refit without repeat features and evaluate the policy fixed by Day 14 validation."""

import json
from datetime import date
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np

from .candidate_features import FEATURES
from .day02 import development_transactions
from .day08 import checked_labels, hybrid_rankings
from .day13 import check_manifest, fit_saved
from .day14 import rankings_for_week, summarize, trial_settings
from .decomposition import decompose, segment_scores
from .metrics import evaluate_week
from .protocol import BANDS, check_hybrid, fallback_groups, load_config
from .ranker import training_data


def reduced_features(config):
    remove = config["ablation"]["remove"]
    if len(remove) != 3 or set(remove) != {"repeat_rank", "pair_days_90d", "pair_recency_days"}:
        raise ValueError("Expected the three direct repeat features")
    return tuple(name for name in FEATURES if name not in remove)


def policy_from_validation(prior, config):
    """Determine every route before fitting or inspecting the reduced model."""
    if prior["pool"] != "B2" or prior["features"] != list(FEATURES):
        raise ValueError("Unexpected Day 14 candidate pool or features")
    weeks = prior["weeks"]
    raw = [{"week_start": w["week_start"], "overall": w["overall"] | w["trials"]} for w in weeks]
    selection = summarize(raw, config)["selection"]
    if selection != prior["selection"] or any(
        w["overall"]["L"] != w["trials"][selection["ranker"]] for w in weeks
    ):
        raise ValueError("Cannot reproduce the Day 14 selection")
    leader = selection["leading_challenger"]
    fallback = fallback_groups(weeks, leader, config)
    return {
        "ranker": selection["ranker"], "challenger": leader, "fallback": list(fallback),
        "routes": {g: "B0" if g in fallback else leader for g in BANDS},
    }


def refit(db, day12, day13, day14, stage, weeks, prior, config, *, verify_gpu):
    name = prior["selection"]["ranker"]
    settings = trial_settings(config)[name]
    reference = prior["training"]["trials"][name]
    path = day13 / "ranker.txt" if name == "L1" else day14 / f"{name}.txt"
    model = lgb.Booster(model_file=str(path))
    if (lgb.__version__ != prior["lightgbm"] or model.feature_name() != list(FEATURES)
            or model.current_iteration() != reference["trees"]
            or settings["rounds"] != reference["requested_rounds"]
            or any(reference["parameters"][k] != v for k, v in settings.items() if k != "rounds")):
        raise ValueError("Day 14 ranker or training parameters differ")
    keep = reduced_features(config)
    start = perf_counter()
    x, y, group, stats = training_data(db, day12, weeks, config)
    population = dict(weeks=stats, rows=len(y), groups=len(group), positive_rows=int(y.sum()))
    if any(prior["training"][k] != value for k, value in population.items()):
        raise ValueError("Training groups differ from Day 14")
    population["load_seconds"] = round(perf_counter() - start, 2)
    reduced, info = fit_saved(x, y, group, settings, stage / "reduced.txt",
                              verify_gpu=verify_gpu, feature_names=keep)
    if info["parameters"] != reference["parameters"]:
        raise ValueError("Ablation must preserve the original learner settings")
    if verify_gpu and info["parameters"]["device_type"] != "gpu":
        raise RuntimeError("Kaggle refit requires GPU training")
    info.update(population, removed=config["ablation"]["remove"], retained=list(keep))
    return {"L": model, "Reduced": reduced}, info


def score_week(db, root, meta, models, reference, policy, config, *, verify_gpu=False):
    start = perf_counter()
    history, recency, lists, _ = rankings_for_week(
        db, root, meta, models, config, verify_gpu=verify_gpu
    )
    lists["H"] = hybrid_rankings(lists["B0"], recency, lists["B0"], lists[policy["challenger"]],
                                 policy["fallback"])
    labels = checked_labels(db, date.fromisoformat(meta["week_start"]), recency)
    if not labels or any(rankings.keys() != labels.keys() for rankings in lists.values()):
        raise ValueError("All methods must score the same buyers")
    top, pool = config["ranking"]["display_k"], config["ranking"]["candidate_k"]
    keys = (f"MAP@{top}", f"HitRate@{top}", f"Recall@{pool}")
    scores, overall, checks = {}, {}, {}
    for name, rankings in lists.items():
        summary, rows = evaluate_week(history, labels, rankings, display_k=top, candidate_k=pool)
        overall[name], scores[name] = summary, rows
        if verify_gpu:
            from .gpu_metrics import verify_scores

            checks[name] = verify_scores(labels, rankings, rows, top, pool)
    if reference["week_start"] != meta["week_start"] or any(
        overall[name] != reference["overall"][name] for name in ("B0", "B1", "B2", "L")
    ):
        raise ValueError("Original validation scores differ from Day 14")
    for u, base in scores["B2"].items():
        if any(scores[name][u].recall != base.recall for name in models):
            raise ValueError("Ranker changed a buyer's recall")
    missed = sum(s.recall == 0 for s in scores["B2"].values())
    if missed != meta["zero_hit_groups"]:
        raise ValueError("Unmatched buyer count differs")
    segments, shown = segment_scores(history, recency, lists, scores, overall, top, keys)
    for g, row in segments.items():
        if row["buyers"] != reference["segments"][g]["buyers"]:
            raise ValueError("Recency counts changed")
        for name in ("B0", "B1", "B2", "L"):
            if any(row[name][k] != reference["segments"][g][name][k] for k in keys):
                raise ValueError("Day 14 segment replay failed")
        if row["H"] != row[policy["routes"][g]]:
            raise ValueError("Unexpected routing for recency band")
    contrasts = decompose(segments, shown, overall, keys)
    return {
        "week_start": meta["week_start"], "overall": overall, "segments": segments,
        "contrasts": contrasts, "unmatched_scored_zero": missed, "gpu_check": checks,
        "seconds": round(perf_counter() - start, 2),
    }


def prepare(day02, day04, day12, day13, day14, output, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    start = perf_counter()
    config = load_config()
    manifest = check_manifest(day12, config)
    prior = json.loads((day14 / "validation_comparison.json").read_text(encoding="utf-8"))
    policy = policy_from_validation(prior, config)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        with duckdb.connect(config={"threads": 2, "memory_limit": "4GB",
                                    "temp_directory": str(Path(tmp) / "spill")}) as db:
            models, training = refit(db, day12, day13, day14, stage, manifest["train"],
                                     prior, config, verify_gpu=verify_gpu)
            development_transactions(db, day02).create_view("development")
            for table in ("weekly_items", "weekly_outcomes"):
                db.read_parquet(str(day04 / f"{table}.parquet")).create_view(table)
            weeks = []
            for meta, old in zip(manifest["validation"], prior["weeks"], strict=True):
                w = score_week(db, day12, meta, models, old, policy, config, verify_gpu=verify_gpu)
                weeks.append(w)
                print(w["week_start"], w["seconds"], flush=True)
        policy.update(check_hybrid(weeks, config))
        policy["min_coverage_ratio"] = config["decision"]["min_coverage_ratio_vs_b1"]
        policy["max_hit_rate_drop"] = config["decision"]["max_hit_rate_drop_vs_b0"]
        keys = weeks[0]["contrasts"]["L_minus_Reduced"]["delta"].keys()
        means = {name: {k: fmean(w["overall"][name][k] for w in weeks) for k in keys}
                 for name in weeks[0]["overall"]}
        report = {
            "lightgbm": lgb.__version__, "duckdb": duckdb.__version__, "numpy": np.__version__,
            "pool": prior["pool"], "policy": policy, "training": training, "weeks": weeks,
            "weekly_mean": means, "total_seconds": round(perf_counter() - start, 2),
        }
        (stage / "ablation.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    return report
