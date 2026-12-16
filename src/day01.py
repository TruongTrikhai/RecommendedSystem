"""Reproduce the hand calculation in the brief using only synthetic IDs."""

from statistics import fmean

from .protocol import load_config, window


def average_precision(purchases: set[str], ranked: list[str], k: int) -> float:
    """Score one buyer, retaining missed purchases in the denominator."""
    if not purchases or k <= 0:
        raise ValueError("AP requires a buyer and a positive cutoff.")
    shown = ranked[:k]
    if len(set(shown)) != len(shown):
        raise ValueError("Deduplicate the recommendation list before scoring.")
    hits = 0
    total = 0.0
    for position, item in enumerate(shown, 1):
        if item in purchases:
            hits += 1
            total += hits / position
    return total / min(k, len(purchases))


def worked_example(k: int) -> dict[str, float]:
    # Five eligible shoppers. D and E make no purchase during the label week.
    labels = {"A": ["02", "02", "13"], "B": ["04"], "C": ["99"], "D": [], "E": []}
    buyers = {user: set(items) for user, items in labels.items() if items}
    popular = [f"{n:02}" for n in range(1, 13)]
    personalized = {
        "A": ["02", "01", "13", *popular[2:11]],
        "B": ["01", "04", "02", "03", *popular[4:]],
        "C": popular,
    }
    results = {"observed purchase rate": len(buyers) / len(labels)}
    for name, predictions in (("B0", {}), ("personalized", personalized)):
        scores = [
            average_precision(items, predictions.get(user, popular), k)
            for user, items in buyers.items()
        ]
        results[f"{name} MAP@{k}"] = fmean(scores)
        results[f"{name} HitRate@{k}"] = fmean(score > 0 for score in scores)
    return results


def main() -> None:
    config = load_config()
    calendar = config["calendar"]
    print("Prediction windows (end dates excluded)")
    for split in ("train", "validation", "holdout"):
        dates = [calendar[split]] if split == "holdout" else calendar[split]
        for t in dates:
            start, cutoff, end = window(t, calendar)
            print(f"{split:10} history [{start}, {cutoff})   labels [{cutoff}, {end})")
    print("\nSynthetic example only | no H&M transactions loaded")
    for metric, value in worked_example(config["ranking"]["display_k"]).items():
        print(f"{metric:25} {value:.6f}")


if __name__ == "__main__":
    main()
