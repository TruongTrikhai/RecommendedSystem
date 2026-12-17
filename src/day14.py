"""Compare B0, B1, B2 and up to three fixed LambdaRank trials on validation only."""

import json
from datetime import date
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np

from .baselines import build_history, repeat_first
from .candidate_features import FEATURES
from .copurchase import build_neighbors, merge_candidates
from .day02 import development_transactions
from .day08 import band, checked_labels, comparison
from .day13 import check_manifest, fit_saved
from .metrics import evaluate_week
from .protocol import BANDS, load_config, select_challenger, window
from .ranker import batches, rerank, training_data


def trial_settings(config):
    base = config["ranker"]
    levels = [base["lambdarank_truncation_level"],
              *config["ranker_search"]["additional_truncation_levels"]]
    k = config["ranking"]["candidate_k"]
    if (len(levels) > 3 or any(type(n) is not int or not 1 <= n <= k for n in levels)
            or len(set(levels)) != len(levels)):
        raise ValueError("Expected at most three distinct truncation levels within the pool")
    return {f"L{i}": dict(base, lambdarank_truncation_level=n) for i, n in enumerate(levels, 1)}


def train_trials(db, day12, day13, weeks, settings, config, stage, *, verify_gpu):
    """Use the original L1 file. Load the four training weeks once for all new trials."""
    prior = json.loads((day13 / "ranker_audit.json").read_text(encoding="utf-8"))
    first = prior["training"]
    model = lgb.Booster(model_file=str(day13 / "ranker.txt"))
    if (prior["pool"] != "B2" or prior["features"] != list(FEATURES)
            or model.feature_name() != list(FEATURES) or model.current_iteration() != first["trees"]
            or prior["lightgbm"] != lgb.__version__):
        raise ValueError("Day 13 model or feature schema differs")
    start = perf_counter()
    x, y, group, stats = training_data(db, day12, weeks, config)
    train = dict(weeks=stats, groups=len(group), rows=len(y), positive_rows=int(y.sum()))
    if any(first[key] != value for key, value in train.items()):
        raise ValueError("Training population differs from Day 13")
    train["load_seconds"] = round(perf_counter() - start, 2)
    models, trials = {}, {}
    for name, params in settings.items():
        if name == "L1":
            info = {k: first[k] for k in ("parameters", "trees", "requested_rounds",
                                         "gpu_fallback", "fit_seconds")}
            info["source"] = "day13/ranker.txt"
        else:
            model, info = fit_saved(x, y, group, params, stage / f"{name}.txt",
                                    verify_gpu=verify_gpu)
            info["source"] = f"day14/{name}.txt"
        expected = {k: v for k, v in params.items() if k != "rounds"}
        actual = info["parameters"]
        if (info["requested_rounds"] != params["rounds"] or actual["objective"] != "lambdarank"
                or any(actual[k] != v for k, v in expected.items())):
            raise ValueError("Unexpected LambdaRank configuration")
        if verify_gpu and actual["device_type"] != "gpu":
            raise RuntimeError("All Kaggle trials require the GPU learner")
        models[name], trials[name] = model, info
    train["trials"] = trials
    return models, train, prior["weeks"]


def rankings_for_week(db, root, meta, models, config, *, verify_gpu):
    """Freeze the requested orders and reproduce the stored B2 lists from history."""
    cutoff = date.fromisoformat(meta["week_start"])
    cal = config["calendar"]
    if (meta["split"] != "validation" or cutoff not in cal["validation"]
            or window(cutoff, cal)[2] > cal["holdout"]):
        raise ValueError("Expected a validation week before holdout")
    start = perf_counter()
    history, recency, popular = build_history(db, cutoff, config)
    elapsed = {"history_and_popularity": perf_counter() - start}
    rankings = {name: {} for name in models}
    times = dict.fromkeys(models, 0.)
    saved = {}
    start = perf_counter()
    for batch in batches(db, root, meta, config, split="validation"):
        for index, (name, model) in enumerate(models.items()):
            before = perf_counter()
            original, learned = rerank(batch, model, config["ranker"]["num_threads"],
                                       gpu=verify_gpu, feature_names=model.feature_name())
            if index == 0:
                saved.update(original)
            rankings[name].update(learned)
            times[name] += perf_counter() - before
    elapsed["candidate_io_and_checks"] = perf_counter() - start - sum(times.values())
    elapsed.update(times)
    k = config["ranking"]["candidate_k"]
    start = perf_counter()
    rankings["B0"] = dict.fromkeys(saved, popular)
    elapsed["B0"] = perf_counter() - start
    start = perf_counter()
    rankings["B1"] = {u: repeat_first(history[u], popular, k) for u in saved}
    elapsed["B1"] = perf_counter() - start
    start = perf_counter()
    neighbors = build_neighbors(db, cutoff, config)
    seeds = config["copurchase"]["recent_seeds"]
    rankings["B2"] = {
        u: merge_candidates(history[u], rankings["B1"][u], neighbors, seeds, k) for u in saved
    }
    elapsed["B2"] = perf_counter() - start
    if rankings["B2"] != saved:
        raise ValueError("Rebuilt B2 order differs from stored candidates")
    return history, recency, rankings, {k: round(v, 3) for k, v in elapsed.items()}


def score_week(db, root, meta, models, config, *, verify_gpu=False):
    start = perf_counter()
    history, recency, rankings, times = rankings_for_week(
        db, root, meta, models, config, verify_gpu=verify_gpu
    )
    cutoff = date.fromisoformat(meta["week_start"])
    labels = checked_labels(db, cutoff, recency)
    if not labels or any(lists.keys() != labels.keys() for lists in rankings.values()):
        raise ValueError("All methods must score the complete buyer cohort")
    k, pool = config["ranking"]["display_k"], config["ranking"]["candidate_k"]
    keys = (f"MAP@{k}", f"HitRate@{k}", f"Recall@{pool}")
    scores, overall, checks, scoring = {}, {}, {}, {}
    for name, lists in rankings.items():
        before = perf_counter()
        overall[name], scores[name] = evaluate_week(
            history, labels, lists, display_k=k, candidate_k=pool
        )
        if verify_gpu:
            from .gpu_metrics import verify_scores

            checks[name] = verify_scores(labels, lists, scores[name], k, pool)
        scoring[name] = round(perf_counter() - before, 3)
    if overall["B2"] != meta["B2"]:
        raise ValueError("Day 12 B2 scores differ")
    missed = 0
    for user, base in scores["B2"].items():
        missed += base.recall == 0
        for name in models:
            new = scores[name][user]
            if new.recall != base.recall or (not base.recall and (new.ap or new.hit)):
                raise ValueError("Reranking changed recall or credited a missed buyer")
    if missed != meta["zero_hit_groups"]:
        raise ValueError("Missing buyers without hits")
    segments = {}
    for segment in BANDS:
        users = [u for u in labels if band(recency[u]) == segment]
        row = comparison(users, scores, keys, baseline="B2", challenger="L1")
        segments[segment] = {key: row[key] for key in ("buyers", *rankings)}
    paired = {}
    for name in models:
        paired[name] = {
            "gained_hits": sum(s.hit and not scores["B2"][u].hit for u, s in scores[name].items()),
            "lost_hits": sum(s.hit and not scores[name][u].hit for u, s in scores["B2"].items()),
        }
    return {
        "week_start": meta["week_start"], "overall": overall, "segments": segments,
        "paired_vs_B2": paired, "unmatched_scored_zero": missed, "gpu_check": checks,
        "build_seconds": times, "score_and_verify_seconds": scoring,
        "total_seconds": round(perf_counter() - start, 2),
    }


def summarize(weeks, config):
    """Select a single ranker for all validation weeks with equal week weights."""
    expected = [d.isoformat() for d in config["calendar"]["validation"]]
    if [w["week_start"] for w in weeks] != expected:
        raise ValueError("Expected each validation week exactly once")
    settings = trial_settings(config)
    top, pool = config["ranking"]["display_k"], config["ranking"]["candidate_k"]
    metric = f"MAP@{top}"
    keys = (metric, f"HitRate@{top}", f"Recall@{pool}", "coverage", "repeat_share")
    means = {}
    for name in ("B0", "B1", "B2", *settings):
        rows = [w["overall"][name] for w in weeks]
        if any(not 0 <= r[key] <= 1 for r in rows for key in keys):
            raise ValueError("Invalid weekly score")
        means[name] = {key: fmean(r[key] for r in rows) for key in keys}
    winner = max(settings, key=lambda name: means[name][metric])
    methods = {"B0": "B0", "B1": "B1", "B2": "B2", "L": winner}
    scores = {name: [w["overall"][key][metric] for w in weeks] for name, key in methods.items()}
    selection = {
        "metric": metric, "ranker": winner, "trial_tie_order": list(settings),
        "leading_challenger": select_challenger(scores, config),
    }
    return {
        "selection": selection, "trial_means": {name: means[name] for name in settings},
        "weekly_mean": {name: means[key] for name, key in methods.items()},
    }


def prepare(day02, day04, day12, day13, output, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    start = perf_counter()
    config = load_config()
    settings = trial_settings(config)
    manifest = check_manifest(day12, config)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        with duckdb.connect(config={"threads": 2, "memory_limit": "4GB",
                                    "temp_directory": str(Path(tmp) / "spill")}) as db:
            models, train, previous = train_trials(
                db, day12, day13, manifest["train"], settings, config, stage, verify_gpu=verify_gpu
            )
            development_transactions(db, day02).create_view("development")
            for name in ("weekly_items", "weekly_outcomes"):
                db.read_parquet(str(day04 / f"{name}.parquet")).create_view(name)
            weeks = []
            for meta, prior in zip(manifest["validation"], previous, strict=True):
                w = score_week(db, day12, meta, models, config, verify_gpu=verify_gpu)
                if (w["week_start"] != prior["week_start"]
                        or w["overall"]["L1"] != prior["overall"]["L"]):
                    raise ValueError("Day 13 replay failed")
                weeks.append(w)
                print(w["week_start"], w["total_seconds"], flush=True)
        summary = summarize(weeks, config)
        selected = summary["selection"]["ranker"]
        for w in weeks:
            w["trials"] = {name: w["overall"].pop(name) for name in settings}
            w["overall"]["L"] = w["trials"][selected]
            for row in w["segments"].values():
                row["L"] = row[selected]
        report = {
            "lightgbm": lgb.__version__, "duckdb": duckdb.__version__, "numpy": np.__version__,
            "pool": "B2", "features": list(FEATURES), "training": train, "weeks": weeks,
            **summary, "total_seconds": round(perf_counter() - start, 2),
        }
        (stage / "validation_comparison.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    return report
