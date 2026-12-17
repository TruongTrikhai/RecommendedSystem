"""Create once or verify the pre-Test decision from published development evidence."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import fmean

from .candidate_features import FEATURES
from .day14 import summarize, trial_settings
from .day15 import policy_from_validation
from .model_identity import model_digest
from .protocol import BANDS, TOLERANCE, check_hybrid, load_config, select_candidates, window


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = {
    "retrieval": "reports/day-11/retrieval.json",
    "candidates": "reports/day-12/candidate_audit.json",
    "comparison": "reports/day-14/validation_comparison.json",
    "replay": "reports/day-15/ablation.json",
    "identity": "reports/day-16/model_identity.json",
}
INPUTS = (
    "config.toml", "src/protocol.py", "src/metrics.py", "src/ranker.py",
    "src/baselines.py", "src/copurchase.py", "src/candidate_features.py",
    "sql/04_copurchases.sql", "sql/07_candidate_features.sql", *EVIDENCE.values(),
)


def text_digest(path):
    """Ignore checkout line endings when comparing Windows with Linux CI."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def selected_model(config, evidence):
    retrieval, candidates = evidence["retrieval"], evidence["candidates"]
    comparison, identity = evidence["comparison"], evidence["identity"]
    pool = select_candidates(retrieval["weeks"], config)
    if (pool != retrieval["selected_pool"] or pool != config["candidate_week"]["pool"]
            or pool != comparison["pool"] or candidates["settings"] != config["candidate_week"]
            or candidates["features"] != list(FEATURES)):
        raise ValueError("Candidate pool or feature schema changed")
    calendar = [(split, d.isoformat()) for split in ("train", "validation")
                for d in config["calendar"][split]]
    if [(w["split"], w["week_start"]) for w in candidates["weeks"]] != calendar:
        raise ValueError("Candidate weeks differ from the development calendar")

    raw = [{"week_start": w["week_start"], "overall": w["overall"] | w["trials"]}
           for w in comparison["weeks"]]
    summary = summarize(raw, config)
    if any(comparison[k] != v for k, v in summary.items()):
        raise ValueError("Cannot reproduce the equal-week selection")
    trial = summary["selection"]["ranker"]
    training = comparison["training"]
    train = [w for w in candidates["weeks"] if w["split"] == "train"]
    totals = {k: sum(w[k] for w in training["weeks"]) for k in ("groups", "rows", "positive_rows")}
    if (any(training[k] != v for k, v in totals.items()) or any(
            a["week_start"] != b["week_start"] or a["mixed_groups"] != b["groups"]
            for a, b in zip(train, training["weeks"], strict=True))):
        raise ValueError("Training groups differ from the candidate audit")
    info = training["trials"][trial]
    params = info["parameters"]
    settings = trial_settings(config)[trial]
    if (params["objective"] != "lambdarank" or settings["rounds"] != info["trees"]
            or any(params[k] != v for k, v in settings.items() if k != "rounds")):
        raise ValueError("Selected model settings changed")
    if (identity["trial"] != trial or identity["trees"] != info["trees"]
            or identity["file"] != "hm_" + info["source"]
            or identity["lightgbm"] != comparison["lightgbm"] or identity["bytes"] <= 0
            or not re.fullmatch("[0-9a-f]{64}", identity["sha256"])):
        raise ValueError("Model identity does not match the winner")
    for check, week in zip(identity["weeks"], comparison["weeks"], strict=True):
        counts = ("buyers", "shown_slots", "distinct_shown", "repeat_slots")
        if (check["week_start"] != week["week_start"]
                or any(check[k] != week["overall"]["L"][k] for k in counts)):
            raise ValueError("Saved model replay disagrees with Day 14")
    return {
        "trial": trial, "candidate_pool": pool, "weights": identity["file"],
        "sha256": identity["sha256"], "lightgbm": comparison["lightgbm"],
        "features": list(FEATURES), "parameters": params, "rounds": info["trees"],
        "training": totals,
        "group": "buyer_week", "fit_groups": "both_binary_labels",
        "ties": "original_B2_order", "refit_before_test": False,
    }


def validation_decision(config, comparison, replay):
    routes = policy_from_validation(comparison, config)
    weeks = replay["weeks"]
    for old, w in zip(comparison["weeks"], weeks, strict=True):
        if (old["week_start"] != w["week_start"]
                or any(w["overall"][k] != old["overall"][k] for k in ("B0", "B1", "B2", "L"))):
            raise ValueError("Day 14 and 15 disagree on weekly scores")
        for group, name in routes["routes"].items():
            row = w["segments"][group]
            prior = old["segments"][group]
            if (row["buyers"] != prior["buyers"] or row["H"] != row[name]
                    or any(row["H"][k] != v for k, v in prior[name].items())):
                raise ValueError("Policy replay differs from the selected route")
        methods = set(routes["routes"].values())
        if len(methods) == 1 and w["overall"]["H"] != w["overall"][next(iter(methods))]:
            raise ValueError("Single-policy totals must equal its source")

    check = check_hybrid(weeks, config)
    rule = config["decision"]
    expected = dict(**routes, **check, min_coverage_ratio=rule["min_coverage_ratio_vs_b1"],
                    max_hit_rate_drop=rule["max_hit_rate_drop_vs_b0"])
    if replay["policy"] != expected:
        raise ValueError("Policy or thresholds differ from Day 15")
    top = config["ranking"]["display_k"]
    hit = f"HitRate@{top}"
    deltas = {g: fmean(w["segments"][g]["H"][hit] - w["segments"][g]["B0"][hit]
                       for w in weeks) for g in BANDS}
    coverage = {name: fmean(w["overall"][name]["coverage"] for w in weeks)
                for name in ("H", "B1")}
    floor = coverage["B1"] * rule["min_coverage_ratio_vs_b1"]
    blockers = []
    if coverage["B1"] <= 0 or coverage["H"] + TOLERANCE < floor:
        blockers.append("catalog_coverage")
    if min(check["hit_delta"], *deltas.values()) + TOLERANCE < -rule["max_hit_rate_drop_vs_b0"]:
        blockers.append("hit_rate")
    if check["validation_passed"] != (not blockers):
        raise ValueError("Inconsistent validation decision")
    return routes, {
        "aggregation": "equal_week_mean",
        "weeks": [
            {"start": w["week_start"], "buyers": w["overall"]["H"]["buyers"],
             "map": {m: w["overall"][m][f"MAP@{top}"] for m in ("B0", "B1", "B2", "L", "H")}}
            for w in weeks
        ],
        "map_wins_vs_B0": check["wins"], "hit_delta_vs_B0": check["hit_delta"],
        "group_hit_deltas_vs_B0": deltas, "coverage": coverage,
        "required_H_coverage": floor, "coverage_ratio": check["coverage_ratio"],
        "validation_passed": check["validation_passed"], "blockers": blockers,
    }


def build(root=ROOT):
    config = load_config(root / "config.toml")
    evidence = {k: json.loads((root / path).read_bytes()) for k, path in EVIDENCE.items()}
    model = selected_model(config, evidence)
    comparison = evidence["comparison"]
    routes, validation = validation_decision(config, comparison, evidence["replay"])
    calendar = config["calendar"]
    ranking = config["ranking"]
    history, cutoff, end = window(calendar["holdout"], calendar)
    top = ranking["display_k"]
    inference = config["inference"]
    if ranking["baseline"] != "B0" or ranking["challengers"] != ["B1", "B2", "L"]:
        raise ValueError("Unexpected primary baseline or challenger tie order")
    if (type(inference["paired_resamples"]) is not int or inference["paired_resamples"] < 2
            or not 0 < inference["confidence_level"] < 1
            or type(inference["seed"]) is not int):
        raise ValueError("Invalid paired bootstrap settings")
    return {
        "schema_version": 1,
        "test": {
            "status": "eligible" if validation["validation_passed"] else "blocked",
            "max_evaluations": 1, "history_start": history.isoformat(),
            "start": cutoff.isoformat(), "end_exclusive": end.isoformat(),
            "primary": {"method": "H", "baseline": "B0", "direction": "H_minus_B0",
                        "metrics": [f"MAP@{top}", f"HitRate@{top}"],
                        "estimator": "mean_within_buyer_difference"},
            "secondary": {"method": "L", "baseline": model["candidate_pool"],
                          "can_change_selection": False},
            "scored_methods": ["B0", "B1", "B2", "L", "H"],
            "cohort": "all_eligible_buyers", "minimum_prior_purchase_days": 1,
            "minimum_purchases_in_horizon": 1, "recency_as_of": "before_week_start",
            "include_zero_matches": True, "include_out_of_pool_purchases": True,
            "relevance": "distinct_purchased_articles", "subsample": False,
            "refresh_pre_cutoff_history": True,
        },
        "inference": {
            **inference, "method": "paired_percentile_bootstrap", "unit": "buyer",
            "with_replacement": True, "draw_size": "number_of_eligible_buyers",
            "common_draws_across_methods_and_metrics": True,
            "paired_differences": [f"AP@{top}", f"Hit@{top}"],
            "order": "sorted_buyer_ids", "rng": "random.Random.choices",
            "quantile_interpolation": "linear", "tails": "two_sided",
        },
        "policy": routes, "ranker": model,
        "selection": {
            **comparison["selection"], "trial_settings": trial_settings(config),
            "trial_mean_map": {k: v[f"MAP@{top}"] for k, v in comparison["trial_means"].items()},
            "method_mean_map": {k: v[f"MAP@{top}"] for k, v in comparison["weekly_mean"].items()},
            "ablation_eligible": False,
        },
        "calendar": {k: [d.isoformat() for d in calendar[k]] for k in ("train", "validation")}
                    | {k: calendar[k] for k in ("history_days", "horizon_days")},
        "ranking": ranking, "copurchase": config["copurchase"],
        "candidate_week": config["candidate_week"], "retrieval": config["retrieval"],
        "validation": validation,
        "decision": {
            **config["decision"], "min_map_delta_ci_lower_exclusive": 0,
            "validation_coverage_ratio": "mean_weekly_H_over_mean_weekly_B1",
            "fallback_if_group_exceeds_hit_drop": "B0",
            "keep_baseline_if_either_ci_upper_below": 0,
            "otherwise": "investigate", "test_group_reference": "B0",
        },
        "input_sha256": {name: text_digest(root / name) for name in INPUTS},
    }


def render(root):
    return json.dumps(build(root), indent=2, allow_nan=False) + "\n"


def create(root=ROOT):
    """Never replace an existing decision, even when the inputs change."""
    content = render(root)
    with (root / "frozen.json").open("x", encoding="utf-8", newline="\n") as file:
        file.write(content)


def verify(root=ROOT, *, require_test_ready=False, model_path=None):
    """Recompute the lock before any downstream use. No transaction data is needed."""
    saved = (root / "frozen.json").read_text(encoding="utf-8")
    if saved != render(root):
        raise ValueError("Frozen decision or its inputs changed. Review the recorded evidence.")
    lock = json.loads(saved)
    if require_test_ready and lock["test"]["status"] != "eligible":
        reasons = ", ".join(lock["validation"]["blockers"])
        raise PermissionError(f"Test blocked by validation ({reasons}). Keep the holdout closed.")
    if model_path is not None and model_digest(model_path) != lock["ranker"]["sha256"]:
        raise ValueError("Private model checksum differs from frozen.json")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--create", action="store_true", help="Create frozen.json once")
    actions.add_argument("--require-test-ready", action="store_true",
                         help="Also require all pre-Test checks to pass")
    parser.add_argument("--model", type=Path, help="Verify a local private model file by SHA-256")
    args = parser.parse_args()
    if args.create and args.model:
        parser.error("Use --model with verification only")
    try:
        if args.create:
            create()
        lock = verify(require_test_ready=args.require_test_ready, model_path=args.model)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")
    print("Verified frozen.json |", lock["policy"]["routes"], "| Test", lock["test"]["status"])


if __name__ == "__main__":
    main()
