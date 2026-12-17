"""Additive, within-week changes by pre-cutoff purchase recency."""

from collections import Counter
from math import fsum
from statistics import fmean

from .day08 import band
from .protocol import BANDS, TOLERANCE


CONTRASTS = (("L", "Reduced"), ("L", "B2"), ("H", "B0"), ("H", "B1"))


def coverage_change(new, old, catalog_size):
    """Split each added or lost article equally among the bands that showed it."""
    def counts(by_band):
        return Counter(item for g in BANDS for item in by_band[g])

    after, before = counts(new), counts(old)
    added, lost = after.keys() - before.keys(), before.keys() - after.keys()
    shares = {}
    for g in BANDS:
        plus = fsum(1 / after[item] for item in new[g] & added)
        minus = fsum(1 / before[item] for item in old[g] & lost)
        shares[g] = (plus - minus) / catalog_size
    return shares, len(added), len(lost)


def segment_scores(history, recency, rankings, scores, overall, top, keys):
    """Keep the weekly catalog denominator for every group's distinct products."""
    reference = scores["B0"].keys()
    if not reference or any(rows.keys() != reference for rows in scores.values()):
        raise ValueError("Expected the same nonempty buyer cohort")
    groups = {g: [] for g in BANDS}
    for user in reference:
        groups[band(recency[user])].append(user)
    segments = {g: {"buyers": len(users)} for g, users in groups.items()}
    shown = {}
    for name, lists in rankings.items():
        by_band = shown[name] = {}
        for g, users in groups.items():
            seen = by_band[g] = set()
            repeats = slots = 0
            for user in users:
                items = lists[user][:top]
                seen.update(items)
                repeats += len(set(items).intersection(history[user]))
                slots += len(items)
            rows = [scores[name][user] for user in users]
            summary = {key: fmean(getattr(s, attr) for s in rows) if rows else None
                       for key, attr in zip(keys, ("ap", "hit", "recall"), strict=True)}
            summary.update(distinct_shown=len(seen), coverage=len(seen) / overall[name]["catalog_size"],
                           repeat_slots=repeats, shown_slots=slots,
                           repeat_share=repeats / slots if slots else None)
            segments[g][name] = summary
        if (len(set.union(*by_band.values())) != overall[name]["distinct_shown"]
                or any(sum(segments[g][name][k] for g in BANDS) != overall[name][k]
                       for k in ("shown_slots", "repeat_slots"))):
            raise ValueError("Display counts disagree with the weekly evaluation")
    return segments, shown


def decompose(segments, shown, overall, keys):
    """Group contributions sum to the weekly difference on the original metric scale."""
    result = {}
    for new, old in CONTRASTS:
        a, b = overall[new], overall[old]
        n = sum(row["buyers"] for row in segments.values())
        if not n or n != a["buyers"] or n != b["buyers"] or a["catalog_size"] != b["catalog_size"]:
            raise ValueError("Inconsistent buyer or catalog denominator")
        coverage, added, lost = coverage_change(shown[new], shown[old], a["catalog_size"])
        parts = {}
        for g in BANDS:
            row = segments[g]
            weight = row["buyers"] / n
            parts[g] = {k: weight * (row[new][k] - row[old][k]) if weight else 0. for k in keys}
            # The number of visible slots can vary for short lists.
            parts[g]["repeat_share"] = (row[new]["repeat_slots"] / a["shown_slots"]
                                        - row[old]["repeat_slots"] / b["shown_slots"])
            parts[g]["coverage"] = coverage[g]
        delta = {k: a[k] - b[k] for k in (*keys, "repeat_share", "coverage")}
        errors = {k: abs(fsum(parts[g][k] for g in BANDS) - v) for k, v in delta.items()}
        if max(errors.values()) > TOLERANCE:
            raise ValueError("Group contributions fail to reproduce the weekly change")
        result[f"{new}_minus_{old}"] = {
            "delta": delta, "contributions": parts, "max_abs_error": max(errors.values()),
            "articles_added": added, "articles_lost": lost,
        }
    return result
