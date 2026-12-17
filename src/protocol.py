"""Calendar, validation rules and the decision protocol amended before Test."""

import tomllib
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean


CONFIG = Path(__file__).resolve().parents[1] / "config.toml"
BANDS = ("1-7", "8-30", "31-90")
TOLERANCE = 1e-12


def load_config(path: Path = CONFIG) -> dict:
    with path.open("rb") as file:
        config = tomllib.load(file)
    calendar = config["calendar"]
    ranking = config["ranking"]
    rule = config["decision"]
    retrieval = config["retrieval"]
    starts = calendar["train"] + calendar["validation"] + [calendar["holdout"]]
    if not calendar["train"] or not calendar["validation"]:
        raise ValueError("Training and validation both need prediction dates.")
    horizon = calendar["horizon_days"]
    if horizon <= 0 or any((b - a).days < horizon for a, b in zip(starts, starts[1:])):
        raise ValueError("Label windows must be ordered and disjoint.")
    if not 0 < ranking["popularity_days"] <= calendar["history_days"]:
        raise ValueError("Popularity must use only the available history.")
    if not 0 < ranking["display_k"] <= ranking["candidate_k"]:
        raise ValueError("The candidate budget must cover all display slots.")
    if any(not 1 <= section["min_validation_wins"] <= len(calendar["validation"])
           for section in (rule, retrieval)):
        raise ValueError("Validation win requirement is infeasible.")
    if not (
        0 <= rule["max_hit_rate_drop_vs_b0"] <= 1
        and 0 < rule["min_coverage_ratio_vs_b1"] <= 1
        and 0 < rule["min_hit_delta_ci_lower"] <= 1
        and 0 < retrieval["min_recall_gain"] <= 1
    ):
        raise ValueError("Invalid hit rate or coverage limit.")
    return config


def window(t: date, calendar: dict) -> tuple[date, date, date]:
    """Return three boundaries for [history_start, t) and [t, label_end)."""
    return (
        t - timedelta(days=calendar["history_days"]),
        t,
        t + timedelta(days=calendar["horizon_days"]),
    )


def select_challenger(scores: dict[str, list[float]], config: dict) -> str:
    """Select by mean validation MAP. Only the subsequent H wins count."""
    ranking = config["ranking"]
    baseline = ranking["baseline"]
    challengers = ranking["challengers"]
    weeks = len(config["calendar"]["validation"])
    for model in [baseline, *challengers]:
        values = scores.get(model, [])
        if len(values) != weeks or not all(0 <= value <= 1 for value in values):
            raise ValueError(f"Expected {weeks} weekly MAP scores for {model}.")
    return max(challengers, key=lambda model: fmean(scores[model]))


def _validation_rows(weeks, config):
    dates = [d.isoformat() for d in config["calendar"]["validation"]]
    if [w["week_start"] for w in weeks] != dates:
        raise ValueError("Provide exactly the configured validation weeks in order.")


def _delta(row, method, baseline, key):
    new, old = row[method][key], row[baseline][key]
    if any(x is None or not 0 <= x <= 1 for x in (new, old)):
        raise ValueError(f"Missing or invalid {key}.")
    return new - old


def select_candidates(weeks, config):
    """Compare equally budgeted retrieval sources after fixing quotas on train."""
    _validation_rows(weeks, config)
    key = f"Recall@{config['ranking']['candidate_k']}"
    deltas = [_delta(w["overall"], "C3", "B2", key) for w in weeks]
    rule = config["retrieval"]
    if (fmean(deltas) + TOLERANCE >= rule["min_recall_gain"]
            and sum(d > 0 for d in deltas) >= rule["min_validation_wins"]):
        return "C3"
    return "B2"


def fallback_groups(weeks, challenger, config):
    """Use the same fixed recency policy for every week after selection."""
    _validation_rows(weeks, config)
    if challenger not in config["ranking"]["challengers"]:
        raise ValueError("Unexpected challenger.")
    key = f"HitRate@{config['ranking']['display_k']}"
    floor = -config["decision"]["max_hit_rate_drop_vs_b0"]
    return tuple(
        group for group in BANDS
        if fmean(_delta(w["segments"][group], challenger, "B0", key)
                 for w in weeks) + TOLERANCE < floor
    )


def check_hybrid(weeks, config):
    """Check the actual mixed lists scored by evaluate_week, including their union coverage."""
    _validation_rows(weeks, config)
    rule = config["decision"]
    k = config["ranking"]["display_k"]
    rows = [w["overall"] for w in weeks]
    wins = sum(_delta(r, "H", "B0", f"MAP@{k}") > 0 for r in rows)
    hit = fmean(_delta(r, "H", "B0", f"HitRate@{k}") for r in rows)
    group_hits = [
        fmean(_delta(w["segments"][group], "H", "B0", f"HitRate@{k}") for w in weeks)
        for group in BANDS
    ]
    for r in rows:
        _delta(r, "H", "B1", "coverage")
    reference = fmean(r["B1"]["coverage"] for r in rows)
    coverage = fmean(r["H"]["coverage"] for r in rows)
    passed = (min(hit, *group_hits) + TOLERANCE >= -rule["max_hit_rate_drop_vs_b0"]
              and reference > 0
              and coverage + TOLERANCE >= rule["min_coverage_ratio_vs_b1"] * reference)
    return {
        "wins": wins, "hit_delta": hit, "validation_passed": passed,
        "coverage_ratio": coverage / reference if reference else None,
    }


def recommendation(
    config: dict,
    *,
    wins: int,
    map_delta_ci: tuple[float, float],
    hit_delta_ci: tuple[float, float],
    group_hit_deltas: dict[str, float],
    validation_passed: bool,
) -> str:
    """Interpret paired H minus B0 Test intervals using the frozen validation result."""
    low, high = map_delta_ci
    if not -1 <= low <= high <= 1 or not 0 <= wins <= len(config["calendar"]["validation"]):
        raise ValueError("Invalid interval or validation win count.")
    hit_low, hit_high = hit_delta_ci
    if not -1 <= hit_low <= hit_high <= 1 or set(group_hit_deltas) != set(BANDS):
        raise ValueError("Invalid Hit interval or missing recency group.")
    if not all(-1 <= d <= 1 for d in group_hit_deltas.values()):
        raise ValueError("Invalid group difference.")
    if high < 0 or hit_high < 0:
        return "keep B0"
    rule = config["decision"]
    if (
        validation_passed
        and low > 0
        and hit_low + TOLERANCE >= rule["min_hit_delta_ci_lower"]
        and wins >= rule["min_validation_wins"]
        and min(group_hit_deltas.values()) + TOLERANCE >= -rule["max_hit_rate_drop_vs_b0"]
    ):
        return "propose A/B"
    return "investigate"
