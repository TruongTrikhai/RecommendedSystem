"""Independent Python reference. No imports from the ranking or evaluation pipeline."""

from collections import Counter, defaultdict, deque
from itertools import combinations, groupby
from operator import itemgetter
from statistics import fmean
from sys import intern


def rebuild_history(events, cutoff, config):
    """Read shopper/date-sorted raw rows, newest dates first within shopper."""
    previous, ages = {}, {}
    popular, pairs = Counter(), Counter()
    ranking, rule = config["ranking"], config["copurchase"]
    for user, rows in groupby(events, key=itemgetter(0)):
        if user in previous:
            raise ValueError("Noncontiguous customer history")
        recent, ordered = set(), {}
        last_age = 0
        for day, basket in groupby(rows, key=itemgetter(1)):
            age = (cutoff - day).days
            if not 1 <= age <= config["calendar"]["history_days"] or age < last_age:
                raise ValueError("Out-of-window or unsorted history")
            last_age = age
            ages.setdefault(user, age)
            items = sorted({intern(row[2]) for row in basket})
            pairs.update(combinations(items, 2))
            if age <= ranking["popularity_days"]:
                recent.update(items)
            ordered.update(dict.fromkeys(items))
        previous[user] = list(ordered)
        popular.update(recent)

    # Count each unordered pair once per basket and expand only supported pairs.
    supported = defaultdict(list)
    for (a, b), count in pairs.items():
        if count >= rule["min_baskets"]:
            supported[a].append((b, count))
            supported[b].append((a, count))
    del pairs
    for links in supported.values():
        links.sort(key=lambda item: (-item[1], item[0]))
        del links[rule["neighbors_per_item"]:]
    best = sorted(popular, key=lambda item: (-popular[item], item))[:ranking["candidate_k"]]
    return previous, ages, best, dict(supported)


def rebuild_labels(events, eligible, start, end):
    purchases = defaultdict(set)
    outsiders = set()
    for user, day, article in events:
        if not start <= day < end:
            raise ValueError("Out-of-window label")
        if user in eligible:
            purchases[user].add(article)
        else:
            outsiders.add(user)
    return dict(purchases), len(outsiders)


def rank(previous, best, links, config):
    """Alternate queues of bestsellers and related products after the repeats."""
    limit = config["ranking"]["candidate_k"]
    rule = config["copurchase"]
    b1 = list(dict.fromkeys(previous + best))[:limit]
    seeds = previous[:rule["recent_seeds"]]
    related = deque(
        links[seed][position][0]
        for position in range(rule["neighbors_per_item"]) for seed in seeds
        if position < len(links.get(seed, ()))
    )
    b2 = dict.fromkeys(previous[:limit])
    popular = deque(best)
    while len(b2) < limit and (popular or related):
        for queue in (popular, related):
            while queue and queue[0] in b2:
                queue.popleft()
            if queue and len(b2) < limit:
                b2[queue.popleft()] = None
    return b1, list(b2)


def score(truth, ranked, display_k):
    """All entries in ranked form the fixed candidate pool. Truth is a set."""
    if not truth or len(ranked) != len(set(ranked)):
        raise ValueError("Expected a buyer and a distinct candidate list")
    positions = sorted(ranked.index(item) + 1 for item in truth if item in ranked)
    visible = [p for p in positions if p <= display_k]
    ap = sum(n / p for n, p in enumerate(visible, 1)) / min(len(truth), display_k)
    return ap, len(positions) / len(truth), bool(visible)


def changes(truth, before, after):
    """Two bits per label distinguish lost, gained, retained and missed items."""
    return Counter((item in before) + 2 * (item in after) for item in truth)


def summarize(users, scores, turnover, display, pool):
    rows = {}
    for method, records in scores.items():
        rows[method] = {
            name: fmean(records[u][i] for u in users) if users else None
            for i, name in enumerate((f"MAP@{display}", f"Recall@{pool}", f"HitRate@{display}"))
        }
    missed, lost, gained, both = (sum(turnover[u][k] for u in users) for k in range(4))
    labels = missed + lost + gained + both
    return {
        "buyers": len(users), **rows,
        "items": {"labels": labels, "both": both, "only_B1": lost, "only_B2": gained,
                  "neither": missed, "net_items": gained - lost},
        "pooled_B1": (both + lost) / labels if labels else None,
        "pooled_B2": (both + gained) / labels if labels else None,
    }
