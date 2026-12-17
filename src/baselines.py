"""Build two deterministic rankings from pre-cutoff purchases only."""

from datetime import timedelta

from .protocol import window


def repeat_first(previous, popular, k):
    """Both inputs contain distinct items. History is most recent first."""
    if len(previous) >= k:
        return previous[:k]
    seen = set(previous)
    return (previous + [item for item in popular if item not in seen])[:k]


def build_history(db, cutoff, config):
    """Freeze the full cohort, ordered purchases and bestsellers before scoring."""
    start, _, _ = window(cutoff, config["calendar"])
    ranking = config["ranking"]
    k = ranking["candidate_k"]
    db.execute("""
        CREATE OR REPLACE TEMP TABLE prior AS
        SELECT customer_id, article_id, max(t_dat) AS last_day
        FROM development
        WHERE t_dat >= ? AND t_dat < ?
        GROUP BY customer_id, article_id
    """, [start, cutoff])
    # One row per shopper and article, so count(*) is a distinct buyer count.
    popular = [r[0] for r in db.execute("""
        SELECT article_id FROM prior
        WHERE last_day >= ?
        GROUP BY article_id
        ORDER BY count(*) DESC, article_id ASC
        LIMIT ?
    """, [cutoff - timedelta(days=ranking["popularity_days"]), k]).fetchall()]
    # A separate ordered list aggregate for every customer exhausted 4 GB on Kaggle.
    # Use one external sort, then assemble each history from consecutive rows.
    history, recency = {}, {}
    rows = db.execute("""
        SELECT customer_id, ?::DATE - last_day, article_id
        FROM prior ORDER BY customer_id, last_day DESC, article_id ASC
    """, [cutoff])
    while batch := rows.fetchmany(8192):
        for user, days, item in batch:
            if user not in history:
                history[user] = []
                recency[user] = days
            history[user].append(item)
    db.execute("DROP TABLE prior")
    return history, recency, popular


def build_lists(db, cutoff, config):
    """Freeze the cohort and both lists before looking up the week's labels."""
    history, recency, popular = build_history(db, cutoff, config)
    k = config["ranking"]["candidate_k"]
    return history, recency, {
        "B0": dict.fromkeys(history, popular),
        "B1": {u: repeat_first(items, popular, k) for u, items in history.items()},
    }
