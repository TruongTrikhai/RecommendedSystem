"""Model-independent ranking metrics for one prediction week at a time."""

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from random import Random
from statistics import fmean


@dataclass(frozen=True, slots=True)
class BuyerScore:
    """Keep buyer-level scores for paired comparisons and recency breakdowns."""

    ap: float
    recall: float
    hit: bool


def paired_intervals(hybrid: Mapping[str, BuyerScore], baseline: Mapping[str, BuyerScore],
                     inference: dict) -> dict:
    """Bootstrap H minus B0 in a single week. Resample the same buyers for both metrics."""
    if not hybrid or hybrid.keys() != baseline.keys():
        raise ValueError("Expected the same nonempty buyer cohort on both sides.")
    pairs = [(hybrid[u].ap - baseline[u].ap, hybrid[u].hit - baseline[u].hit)
             for u in sorted(hybrid)]
    draws = inference["paired_resamples"]
    confidence = inference["confidence_level"]
    if draws < 2 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap settings.")
    rng = Random(inference["seed"])
    maps, hits = [], []
    for _ in range(draws):
        sample = rng.choices(pairs, k=len(pairs))
        maps.append(fmean(ap for ap, _ in sample))
        hits.append(fmean(hit for _, hit in sample))

    def interval(values):
        values.sort()
        alpha = (1 - confidence) / 2

        def percentile(q):
            pos = (draws - 1) * q
            left = int(pos)
            right = min(left + 1, draws - 1)
            return values[left] + (pos - left) * (values[right] - values[left])

        return percentile(alpha), percentile(1 - alpha)

    return {"map_delta": fmean(ap for ap, _ in pairs), "map_delta_ci": interval(maps),
            "hit_delta": fmean(hit for _, hit in pairs), "hit_delta_ci": interval(hits)}


def _items(values: Iterable[str]) -> set[str]:
    if isinstance(values, str):
        raise ValueError("Expected a collection of article IDs")
    items = set(values)
    if any(not isinstance(item, str) or not item for item in items):
        raise ValueError("Article IDs must be nonempty strings")
    return items


def _top(ranked: Sequence[str], k: int) -> Sequence[str]:
    if isinstance(ranked, str) or not isinstance(ranked, Sequence):
        raise ValueError("Predictions must be an ordered sequence of article IDs")
    top = ranked[:k]
    if len(_items(top)) != len(top):
        raise ValueError("Deduplicate the recommendation list before scoring.")
    return top


def _ap(labels: set[str], shown: Sequence[str], k: int) -> float:
    hits = 0
    total = 0.0
    for position, item in enumerate(shown, 1):
        if item in labels:
            hits += 1
            total += hits / position
    return total / min(k, len(labels))


def average_precision(purchases: Iterable[str], ranked: Sequence[str], k: int) -> float:
    """Score a single buyer using distinct purchases, including missed items."""
    labels = _items(purchases)
    if not labels or k <= 0:
        raise ValueError("AP requires a buyer and a positive cutoff.")
    return _ap(labels, _top(ranked, k), k)


def evaluate_week(
    history: Mapping[str, Collection[str]],
    purchases: Mapping[str, Collection[str]],
    rankings: Mapping[str, Sequence[str]],
    *,
    display_k: int,
    candidate_k: int,
) -> tuple[dict[str, int | float | None], dict[str, BuyerScore]]:
    """Return aggregate metrics and private scores keyed by eligible buyer.

    History fixes the eligible shoppers and catalog before the prediction date.
    Purchases may omit nonbuyers. An absent ranking is an empty prediction.
    Pass the full ordered candidate list, with displayed items first.
    """
    if not 0 < display_k <= candidate_k:
        raise ValueError("Expected 0 < display_k <= candidate_k")

    catalog = set()
    for items in history.values():
        if not items:
            raise ValueError("Eligible shoppers must have purchase history")
        catalog.update(_items(items))

    scores = {}
    displayed = set()
    slots = repeats = 0
    # Eligibility comes from history. Iterating over rankings would drop missed buyers.
    for customer, past in history.items():
        labels = _items(purchases.get(customer, ()))
        if not labels:
            continue
        candidates = _top(rankings.get(customer, ()), candidate_k)
        if not catalog.issuperset(candidates):
            raise ValueError("Recommendations must come from the historical catalog")
        shown = candidates[:display_k]
        ap = _ap(labels, shown, display_k)
        scores[customer] = BuyerScore(
            ap=ap,
            recall=len(labels.intersection(candidates)) / len(labels),
            hit=ap > 0,
        )
        displayed.update(shown)
        slots += len(shown)
        repeats += len(set(shown).intersection(past))

    buyers = len(scores)
    metrics = {
        "eligible": len(history),
        "buyers": buyers,
        "purchase_rate": buyers / len(history) if history else None,
        f"MAP@{display_k}": fmean(s.ap for s in scores.values()) if buyers else None,
        f"Recall@{candidate_k}": fmean(s.recall for s in scores.values()) if buyers else None,
        f"HitRate@{display_k}": fmean(s.hit for s in scores.values()) if buyers else None,
        "catalog_size": len(catalog),
        "distinct_shown": len(displayed),
        "coverage": len(displayed) / len(catalog) if buyers else None,
        "shown_slots": slots,
        "repeat_slots": repeats,
        "repeat_share": repeats / slots if slots else None,
    }
    return metrics, scores
