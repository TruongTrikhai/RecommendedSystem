"""History-only sources and deterministic C3 rankings for a fixed cohort."""

from datetime import timedelta
from itertools import zip_longest
from pathlib import Path

from .baselines import build_history, repeat_first
from .copurchase import build_neighbors, merge_candidates
from .protocol import window


SQL = Path(__file__).resolve().parents[1] / "sql"


def prepare_age_bands(db):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE age_bands AS
        SELECT customer_id, CASE
            WHEN years IS NULL OR years <= 0 THEN NULL
            WHEN years < 25 THEN 'under-25'
            WHEN years < 35 THEN '25-34'
            WHEN years < 45 THEN '35-44'
            WHEN years < 55 THEN '45-54'
            ELSE '55+'
        END AS age_band
        FROM (SELECT customer_id, try_cast(age AS DOUBLE) AS years FROM customers)
    """)


def source_tables(db, cutoff, config):
    """Rank siblings and age-specific bestsellers from the full pre-cutoff population."""
    start, _, _ = window(cutoff, config["calendar"])
    recent = cutoff - timedelta(days=config["ranking"]["popularity_days"])
    # Look beyond the first 200 to replace overlaps with B2 and variants.
    depth = config["ranking"]["candidate_k"] + max(
        q["variants"] + q["age"] for q in config["retrieval"]["quotas"]
    )
    popular = {}
    for group, item, _ in db.execute(
        (SQL / "05_age_popularity.sql").read_text(encoding="utf-8"),
        {"recent": recent, "cutoff": cutoff, "depth": depth},
    ).fetchall():
        popular.setdefault(group, []).append(item)
    families = {}
    for code, item in db.execute(
        (SQL / "06_product_variants.sql").read_text(encoding="utf-8"),
        {"start": start, "recent": recent, "cutoff": cutoff},
    ).fetchall():
        families.setdefault(code, []).append(item)
    siblings = {item: family for family in families.values() if len(family) > 1
                for item in family}
    return siblings, popular


def variant_stream(previous, siblings, seeds):
    """Visit one sibling per recent purchase per round, skipping the seed itself."""
    queues = [siblings[item] for item in previous[:seeds] if item in siblings]
    for tier in zip_longest(*queues):
        for item in tier:
            if item is not None and item not in previous:
                yield item


def additions(b2, variants, age_items, quota, protected, k):
    """Reserve only genuinely new items. Variants get first credit for an overlap."""
    if len(b2) > k or not 0 <= protected <= len(b2):
        raise ValueError("Invalid baseline or protected purchase prefix")
    seen = set(b2)
    extra = {}
    for source, stream in (("variants", variants), ("age", age_items)):
        limit = min(quota[source], k - protected - len(extra))
        if limit <= 0:
            continue
        for item in stream:
            if item in seen:
                continue
            seen.add(item)
            extra[item] = source
            limit -= 1
            if not limit:
                break
    return extra


def expand(b2, extra, k):
    """Use unfilled source slots for B2, preserving its original order."""
    return b2[:k - len(extra)] + list(extra)


def build_pools(db, cutoff, config, users, quotas):
    """Build all lists before reading purchased article labels. Users map to age bands."""
    k = config["ranking"]["candidate_k"]
    seeds = config["copurchase"]["recent_seeds"]
    neighbors = build_neighbors(db, cutoff, config)
    siblings, popular = source_tables(db, cutoff, config)
    history, recency, bestsellers = build_history(db, cutoff, config)
    if not users.keys() <= history.keys():
        raise ValueError("Buyer outside history cohort")
    baseline = {}
    trials = [{} for _ in quotas]
    for user, group in users.items():
        previous = history[user]
        b1 = repeat_first(previous, bestsellers, k)
        b2 = merge_candidates(previous, b1, neighbors, seeds, k)
        baseline[user] = b2
        variants = tuple(variant_stream(previous, siblings, seeds))
        for quota, trial in zip(quotas, trials, strict=True):
            trial[user] = additions(b2, variants, popular.get(group, ()), quota,
                                    min(len(previous), k), k)
    return history, recency, baseline, trials
