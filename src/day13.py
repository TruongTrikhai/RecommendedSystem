"""Fit LambdaRank on four training weeks, then compare against the frozen B2 order."""

import json
from datetime import date
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np

from .baselines import build_history
from .candidate_features import FEATURES
from .day02 import development_transactions
from .day08 import band, checked_labels, comparison
from .metrics import evaluate_week
from .protocol import BANDS, load_config
from .ranker import batches, fit, project_features, rerank, training_data


def check_manifest(root, config):
    audit = json.loads((root / "candidate_audit.json").read_text(encoding="utf-8"))
    if (audit["features"] != list(FEATURES) or audit["settings"] != config["candidate_week"]
            or config["candidate_week"]["pool"] != "B2"):
        raise ValueError("Expected the Day 12 B2 feature schema")
    expected = [(split, d.isoformat()) for split in ("train", "validation")
                for d in config["calendar"][split]]
    if [(w["split"], w["week_start"]) for w in audit["weeks"]] != expected:
        raise ValueError("Unexpected candidate calendar")
    return {split: [w for w in audit["weeks"] if w["split"] == split]
            for split in ("train", "validation")}


def fit_once(db, root, weeks, config, path, *, verify_gpu):
    start = perf_counter()
    x, y, group, stats = training_data(db, root, weeks, config)
    elapsed = perf_counter() - start
    model, training = fit_saved(x, y, group, config["ranker"], path, verify_gpu=verify_gpu)
    training.update(weeks=stats, groups=len(group), rows=len(y), positive_rows=int(y.sum()),
                    load_seconds=round(elapsed, 2))
    return model, training


def fit_saved(x, y, group, settings, path, *, verify_gpu, feature_names=FEATURES):
    """Fit and reload one model while allowing trials to share the same training arrays."""
    start = perf_counter()
    x = project_features(x, feature_names)
    model, params, fallback = fit(x, y, group, settings, gpu=verify_gpu,
                                  feature_names=feature_names)
    trained = perf_counter()
    if model.feature_name() != list(feature_names) or model.current_iteration() < 1:
        raise ValueError("Unexpected ranker schema or iteration count")
    model.save_model(str(path))
    restored = lgb.Booster(model_file=str(path))
    probe = x[:4096]
    threads = params["num_threads"]
    if not np.array_equal(model.predict(probe, num_threads=threads),
                          restored.predict(probe, num_threads=threads)):
        raise ValueError("Reloaded ranker disagrees with fitted ranker")
    training = {
        "parameters": params, "gpu_fallback": fallback,
        "requested_rounds": settings["rounds"], "trees": model.current_iteration(),
        "fit_seconds": round(trained - start, 2),
    }
    print("Fit", params["device_type"], training["trees"], training["fit_seconds"], flush=True)
    return restored, training


def score_week(db, root, meta, model, config, *, verify_gpu=False):
    start = perf_counter()
    rankings = {"B2": {}, "L": {}}
    for batch in batches(db, root, meta, config, split="validation"):
        original, learned = rerank(batch, model, config["ranker"]["num_threads"], gpu=verify_gpu)
        rankings["B2"].update(original)
        rankings["L"].update(learned)
    ranked = perf_counter()
    cutoff = date.fromisoformat(meta["week_start"])
    history, recency, _ = build_history(db, cutoff, config)
    # Recover full purchase denominators only after both orders are fixed.
    labels = checked_labels(db, cutoff, recency)
    if any(lists.keys() != labels.keys() for lists in rankings.values()):
        raise ValueError("Every eligible buyer must have both rankings")
    top, pool = config["ranking"]["display_k"], config["ranking"]["candidate_k"]
    keys = (f"MAP@{top}", f"HitRate@{top}", f"Recall@{pool}")
    scores, summaries, checks = {}, {}, {}
    for name, lists in rankings.items():
        summary, rows = evaluate_week(history, labels, lists, display_k=top, candidate_k=pool)
        summaries[name], scores[name] = summary, rows
        if verify_gpu:
            from .gpu_metrics import verify_scores

            checks[name] = verify_scores(labels, lists, rows, top, pool)
    if summaries["B2"] != meta["B2"]:
        raise ValueError("B2 does not reproduce the Day 12 scores")
    missed = 0
    for user in labels:
        old, new = scores["B2"][user], scores["L"][user]
        if old.recall != new.recall:
            raise ValueError("Recall changed for a buyer")
        if old.recall == 0:
            missed += 1
            if old.ap or old.hit or new.ap or new.hit:
                raise ValueError("A buyer without a match must score zero")
    if missed != meta["zero_hit_groups"]:
        raise ValueError("Missing buyers without a match")

    def compare(users):
        return comparison(users, scores, keys, baseline="B2", challenger="L")

    overall = compare(list(labels))
    overall.update(summaries)
    segments = {group: compare([u for u in labels if band(recency[u]) == group])
                for group in BANDS}
    return {
        "week_start": meta["week_start"], "overall": overall, "segments": segments,
        "unmatched_scored_zero": missed, "same_pool_buyers": len(labels),
        "gpu_check": checks, "rerank_seconds": round(ranked - start, 2),
        "total_seconds": round(perf_counter() - start, 2),
    }


def prepare(day02, day04, day12, output, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    config = load_config()
    manifest = check_manifest(day12, config)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
            model, training = fit_once(db, day12, manifest["train"], config,
                                       stage / "ranker.txt", verify_gpu=verify_gpu)
            development_transactions(db, day02).create_view("development")
            for name in ("weekly_items", "weekly_outcomes"):
                db.read_parquet(str(day04 / f"{name}.parquet")).create_view(name)
            weeks = []
            for meta in manifest["validation"]:
                week = score_week(db, day12, meta, model, config, verify_gpu=verify_gpu)
                weeks.append(week)
                print(week["week_start"], week["overall"]["delta"], flush=True)
        keys = [*weeks[0]["overall"]["delta"], "coverage", "repeat_share"]
        means = {name: {key: fmean(w["overall"][name][key] for w in weeks) for key in keys}
                 for name in ("B2", "L")}
        means["delta"] = {key: means["L"][key] - means["B2"][key] for key in keys}
        report = {
            "lightgbm": lgb.__version__, "duckdb": duckdb.__version__, "numpy": np.__version__,
            "pool": "B2", "features": list(FEATURES), "training": training,
            "weeks": weeks, "weekly_mean": means,
        }
        (stage / "ranker_audit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    return report
