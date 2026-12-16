"""Show how changing the order of a fixed candidate set affects weekly metrics."""

from .metrics import evaluate_week
from .protocol import load_config


def example():
    """Four fictional shoppers. Only A's ranking changes between the two runs."""
    ranking = load_config()["ranking"]
    ordered = [f"{i:02}" for i in range(1, 14)]
    history = {"A": ["01"], "B": ["02"], "C": ["03"], "D": [*ordered[3:], "14"]}
    purchases = {"A": ["01", "01", "13", "99"], "B": ["02"], "C": ["14"]}
    original = {user: ordered for user in history}
    reordered = {**original, "A": ["01", "13", *ordered[1:-1]]}
    return {
        name: evaluate_week(
            history, purchases, lists,
            display_k=ranking["display_k"], candidate_k=ranking["candidate_k"],
        )
        for name, lists in (("Original", original), ("Reordered", reordered))
    }


def main():
    results = example()
    before, after = (results[name][0] for name in ("Original", "Reordered"))
    print("Synthetic week only | Article 13 moves from rank 13 to rank 2 for buyer A")
    print(f"{'Metric':<20}{'Original':>12}{'Reordered':>12}")
    for name, value in before.items():
        fmt = "12d" if isinstance(value, int) else "12.6f"
        print(f"{name:<20}{value:{fmt}}{after[name]:{fmt}}")


if __name__ == "__main__":
    main()
