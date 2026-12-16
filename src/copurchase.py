"""Rank same-day co-purchases using only the current historical window."""

from itertools import zip_longest
from pathlib import Path

from .protocol import window


SQL = Path(__file__).resolve().parents[1] / "sql" / "04_copurchases.sql"


def build_neighbors(db, cutoff, config, *, parts=8):
    """Return up to K (neighbor, basket count) pairs per source article."""
    start, _, _ = window(cutoff, config["calendar"])
    rule = config["copurchase"]
    if min(parts, rule["min_baskets"], rule["neighbors_per_item"], rule["recent_seeds"]) < 1:
        raise ValueError("Co-purchase limits must be positive")
    db.execute("""
        CREATE OR REPLACE TEMP TABLE basket_items AS
        SELECT dense_rank() OVER (ORDER BY customer_id, t_dat)::INTEGER AS basket_id,
               article_id
        FROM (
            SELECT DISTINCT customer_id, t_dat, article_id FROM development
            WHERE t_dat >= ? AND t_dat < ?
        )
    """, [start, cutoff])
    neighbors = {}
    query = SQL.read_text(encoding="utf-8")
    for part in range(parts):
        rows = db.execute(query, {
            "parts": parts, "part": part, "min_baskets": rule["min_baskets"],
            "neighbors_per_item": rule["neighbors_per_item"],
        })
        while batch := rows.fetchmany(8192):
            for source, other, support in batch:
                neighbors.setdefault(source, []).append((other, support))
    db.execute("DROP TABLE basket_items")
    return neighbors


def related_items(previous, neighbors, recent_seeds):
    """Visit the first neighbor of each recent item, then the second, and so on."""
    sources = [neighbors.get(item, ()) for item in previous[:recent_seeds]]
    for tier in zip_longest(*sources):
        for pair in tier:
            if pair is not None:
                yield pair[0]


def merge_candidates(previous, b1, neighbors, recent_seeds, k):
    """Keep B1's repeats, then alternate bestsellers and new co-purchases."""
    result = previous[:k]
    if len(result) == k:
        return result
    seen = set(result)
    popular = iter(b1[len(previous):])
    related = related_items(previous, neighbors, recent_seeds)
    # Check membership when each stream advances. An earlier pick from either
    # stream also removes that article from the other stream.
    for item in popular:
        if item in seen:
            continue
        result.append(item)
        seen.add(item)
        if len(result) == k:
            return result
        for other in related:
            if other not in seen:
                result.append(other)
                seen.add(other)
                break
        else:
            result.extend(x for x in popular if x not in seen)
            return result[:k]
        if len(result) == k:
            return result
    # A short bestseller list may run out first in a small catalog.
    for item in related:
        if item not in seen:
            result.append(item)
            seen.add(item)
            if len(result) == k:
                break
    return result
