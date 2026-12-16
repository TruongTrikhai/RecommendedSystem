"""Calendar, model selection and the pre-specified product decision."""

import tomllib
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean


CONFIG = Path(__file__).resolve().parents[1] / "config.toml"


def load_config(path: Path = CONFIG) -> dict:
    with path.open("rb") as file:
        config = tomllib.load(file)
    calendar = config["calendar"]
    ranking = config["ranking"]
    rule = config["decision"]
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
    if not 1 <= rule["min_validation_wins"] <= len(calendar["validation"]):
        raise ValueError("Validation win requirement is infeasible.")
    if not (
        0 <= rule["max_hit_rate_drop_vs_b0"] <= 1
        and 0 < rule["min_coverage_ratio_vs_b1"] <= 1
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


def select_challenger(scores: dict[str, list[float]], config: dict) -> tuple[str, int]:
    """Use validation scores only. Count strict wins over B0 after selection."""
    ranking = config["ranking"]
    baseline = ranking["baseline"]
    challengers = ranking["challengers"]
    weeks = len(config["calendar"]["validation"])
    for model in [baseline, *challengers]:
        values = scores.get(model, [])
        if len(values) != weeks or not all(0 <= value <= 1 for value in values):
            raise ValueError(f"Expected {weeks} weekly MAP scores for {model}.")
    best = max(challengers, key=lambda model: fmean(scores[model]))
    wins = sum(x > y for x, y in zip(scores[best], scores[baseline], strict=True))
    return best, wins


def recommendation(
    config: dict,
    *,
    wins: int,
    map_delta_ci: tuple[float, float],
    hit_rate: float,
    b0_hit_rate: float,
    coverage: float,
    b1_coverage: float,
) -> str:
    """Interpret a paired MAP difference interval and holdout point estimates."""
    low, high = map_delta_ci
    if not -1 <= low <= high <= 1 or not 0 <= wins <= len(config["calendar"]["validation"]):
        raise ValueError("Invalid interval or validation win count.")
    if not all(0 <= value <= 1 for value in (hit_rate, b0_hit_rate, coverage, b1_coverage)):
        raise ValueError("Rates must be fractions between zero and one.")
    if high < 0:
        return "keep B0"
    rule = config["decision"]
    # Include exact boundaries despite floating point rounding.
    tolerance = 1e-12
    hit_floor = b0_hit_rate - rule["max_hit_rate_drop_vs_b0"]
    coverage_floor = b1_coverage * rule["min_coverage_ratio_vs_b1"]
    if (
        low > 0
        and wins >= rule["min_validation_wins"]
        and hit_rate + tolerance >= hit_floor
        and b1_coverage > 0
        and coverage + tolerance >= coverage_floor
    ):
        return "propose A/B"
    return "investigate"
