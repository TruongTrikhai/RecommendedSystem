"""Build history-only features in buyer batches. All source ranks are one-based."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .baselines import build_history, repeat_first
from .copurchase import build_neighbors, merge_candidates, related_items
from .protocol import window


SQL = Path(__file__).resolve().parents[1] / "sql" / "07_candidate_features.sql"
FEATURES = (
    "repeat_rank", "popular_rank", "copurchase_rank",
    "buyer_days_90d", "buyer_recency_days", "pair_days_90d", "pair_recency_days",
    "buyers_7d", "buyers_90d", "item_recency_days", "price_gap",
)


@dataclass
class Week:
    history: dict
    recency: dict
    rankings: dict
    related: dict
    popular: list
    buyers: dict
    pairs: dict
    item_index: dict
    items: dict


def build_week(db, cutoff, users, config):
    """Freeze the B2 order and feature lookups for a fixed list of customer IDs."""
    if not users or len(set(users)) != len(users):
        raise ValueError("Expected unique buyers in a nonempty cohort")
    first, _, _ = window(cutoff, config["calendar"])
    ranking = config["ranking"]
    k = ranking["candidate_k"]
    seeds = config["copurchase"]["recent_seeds"]
    neighbors = build_neighbors(db, cutoff, config)
    history, recency, popular = build_history(db, cutoff, config)
    rankings, related = {}, {}
    for u in users:
        if u not in history:
            raise ValueError("Scoring customer has no pre-cutoff history")
        previous = history[u]
        b1 = repeat_first(previous, popular, k)
        ranked = merge_candidates(previous, b1, neighbors, seeds, k)
        if not 0 < len(ranked) <= k or len(set(ranked)) != len(ranked):
            raise ValueError("Invalid or duplicate candidate key")
        rankings[u] = ranked
        related[u] = list(dict.fromkeys(related_items(previous, neighbors, seeds)))
    db.execute("""
        CREATE OR REPLACE TEMP TABLE history_events AS
        SELECT customer_id, article_id, t_dat, price, ?::DATE - t_dat AS days_ago,
               t_dat >= ?::DATE - ?::INTEGER AS in_recent_window
        FROM development WHERE t_dat >= ? AND t_dat < ?
    """, [cutoff, cutoff, ranking["popularity_days"], first, cutoff])
    db.register("cohort", {"customer_id": np.asarray(users, dtype=object)})
    try:
        db.execute(SQL.read_text(encoding="utf-8"))
    finally:
        db.unregister("cohort")
    buyers = {u: (days, age, price) for u, days, age, price in
              db.execute("SELECT * FROM buyer_stats").fetchall()}
    pairs = {}
    result = db.execute("SELECT * FROM pair_stats")
    while batch := result.fetchmany(8192):
        for u, article, days, age in batch:
            pairs.setdefault(u, {})[article] = (days, age)
    items = db.execute("SELECT * FROM item_stats").fetchnumpy()
    index = {article: i for i, article in enumerate(items["article_id"])}
    items["popular_rank"] = np.zeros(len(index), dtype=np.uint16)
    for position, article in enumerate(popular, 1):
        items["popular_rank"][index[article]] = position
    return Week(history, recency, rankings, related, popular, buyers, pairs, index, items)


def feature_batch(week, users):
    """Flatten complete lists in customer/rank order. Missing source or pair = 0."""
    lengths = [len(week.rankings[u]) for u in users]
    n = sum(lengths)
    ids = np.empty(n, dtype=np.int32)
    data = {"customer_id": np.repeat(np.asarray(users, dtype=object), lengths)}
    for key in ("b2_rank", "repeat_rank", "copurchase_rank"):
        data[key] = np.zeros(n, dtype=np.uint16)
    for key in ("pair_days_90d", "pair_recency_days"):
        data[key] = np.zeros(n, dtype=np.uint8)
    start = 0
    for u, size in zip(users, lengths, strict=True):
        ranked = week.rankings[u]
        positions = {article: start + i for i, article in enumerate(ranked)}
        stop = start + size
        ids[start:stop] = [week.item_index[a] for a in ranked]
        data["b2_rank"][start:stop] = np.arange(1, size + 1)
        for rank, item in enumerate(week.history[u][:size], 1):
            pos = positions[item]
            days, age = week.pairs[u][item]
            data["repeat_rank"][pos] = rank
            data["pair_days_90d"][pos] = days
            data["pair_recency_days"][pos] = age
        for rank, item in enumerate(week.related[u], 1):
            if item in positions:
                data["copurchase_rank"][positions[item]] = rank
        start = stop
    items = week.items
    data["article_id"] = items["article_id"][ids]
    data["popular_rank"] = items["popular_rank"][ids]
    for key in ("buyers_7d", "buyers_90d"):
        data[key] = items[key][ids].astype(np.int32)
    data["item_recency_days"] = items["item_recency_days"][ids].astype(np.uint8)
    days, ages, prices = zip(*(week.buyers[u] for u in users))
    data["buyer_days_90d"] = np.repeat(np.asarray(days, dtype=np.uint8), lengths)
    data["buyer_recency_days"] = np.repeat(np.asarray(ages, dtype=np.uint8), lengths)
    data["price_gap"] = np.abs(items["mean_price"][ids] - np.repeat(prices, lengths)).astype(
        np.float32
    )
    if not np.isfinite(data["price_gap"]).all():
        raise ValueError("Invalid price gap")
    return data
