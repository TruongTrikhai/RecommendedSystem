"""Rehearse the homepage purchase-rate test with independent binomial counts."""

import argparse
import json
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np

from .day22 import ALPHA, BASELINE, CRITICAL_Z, PROPOSED_MDE, TARGET_POWER, sample_size


SEED = 42
REPETITIONS = 2_000
PER_ARM = sample_size(BASELINE, PROPOSED_MDE)
# Day 21's decision floor and Day 22's planning effect have different roles.
MIN_USEFUL_GAIN = .005
SCENARIOS = {"A/A": (0., ALPHA), "A/B": (PROPOSED_MDE, TARGET_POWER)}
REPORT = Path(__file__).resolve().parents[1] / "reports/day-23/simulation.json"


@dataclass(frozen=True)
class Trials:
    delta: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    rejected: np.ndarray

    @property
    def purchase_rule(self):
        return self.rejected & (self.lower > 0) & (self.delta >= MIN_USEFUL_GAIN)


def compare(buyers_a, buyers_b, n=PER_ARM):
    """Pooled two-sided z-test and separate-variance 95% intervals for B minus A."""
    a, b = np.asarray(buyers_a), np.asarray(buyers_b)
    if type(n) is not int or n < 1 or a.ndim != 1 or not a.size or a.shape != b.shape:
        raise ValueError("Expected equal-length count vectors and a positive arm size")
    for counts in (a, b):
        if counts.dtype.kind not in "iu" or np.any((counts < 0) | (counts > n)):
            raise ValueError("Invalid buyer count")
    a, b = a.astype(float), b.astype(float)
    delta = (b - a) / n
    pooled = (a + b) / (2 * n)
    # Compare in rate units. Equal all-zero or all-one arms never reject.
    rejected = np.abs(delta) > CRITICAL_Z * np.sqrt(2 * pooled * (1 - pooled) / n)
    pa, pb = a / n, b / n
    margin = CRITICAL_Z * np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / n)
    return Trials(delta, delta - margin, delta + margin, rejected)


def simulate():
    """Each scenario has its own stream. Draw all A counts, then all B counts."""
    streams = np.random.SeedSequence(SEED).spawn(len(SCENARIOS))
    trials = {}
    for (name, (lift, _)), stream in zip(SCENARIOS.items(), streams, strict=True):
        rng = np.random.Generator(np.random.PCG64(stream))
        a = rng.binomial(PER_ARM, BASELINE, REPETITIONS)
        b = rng.binomial(PER_ARM, BASELINE + lift, REPETITIONS)
        trials[name] = compare(a, b)
    return trials


def frequency(k, total):
    """Monte Carlo standard error and Wilson interval for a simulated frequency."""
    if total <= 0 or not 0 <= k <= total:
        raise ValueError("Expected a count between zero and the number of trials")
    rate = k / total
    se = sqrt(rate * (1 - rate) / total)
    adjustment = CRITICAL_Z ** 2 / total
    center = (rate + adjustment / 2) / (1 + adjustment)
    half = CRITICAL_Z * sqrt(se ** 2 + adjustment / (4 * total)) / (1 + adjustment)
    return {
        "count": k, "rate": rate, "mcse": round(se, 9),
        "wilson_95": [round(center - half, 9), round(center + half, 9)],
    }


def summarize(trials):
    results = {}
    for name, (lift, target) in SCENARIOS.items():
        t = trials[name]
        if t.delta.size != REPETITIONS:
            raise ValueError("Unexpected number of simulated experiments")
        results[name] = {
            "rate_a": BASELINE, "rate_b": BASELINE + lift,
            "target_rejection_rate": target,
            "rejection": frequency(int(t.rejected.sum()), REPETITIONS),
            "significant_decrease": int((t.rejected & (t.delta < 0)).sum()),
            "significant_increase": int((t.rejected & (t.delta > 0)).sum()),
            "purchase_rule": frequency(int(t.purchase_rule.sum()), REPETITIONS),
            "mean_difference": round(float(t.delta.mean()), 9),
            "intervals_covering_truth": int(((t.lower <= lift) & (lift <= t.upper)).sum()),
        }
    return {
        "source": "synthetic_binomial", "seed": SEED, "generator": "PCG64",
        "repetitions_per_scenario": REPETITIONS, "customers_per_arm": PER_ARM,
        "two_sided_alpha": ALPHA, "minimum_useful_gain": MIN_USEFUL_GAIN,
        "scenarios": results,
    }


def table(report):
    lines = [
        "| Simulation | Assumed A / B | Rejections | Rate | Target | MCSE | 95% Monte Carlo interval |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in report["scenarios"].items():
        r = row["rejection"]
        low, high = r["wilson_95"]
        lines.append(f"| {name} | {row['rate_a']:.2%} / {row['rate_b']:.2%} | "
                     f"{r['count']:,}/{report['repetitions_per_scenario']:,} | {r['rate']:.2%} | "
                     f"{row['target_rejection_rate']:.0%} | {100 * r['mcse']:.2f} pp | "
                     f"{low:.2%} to {high:.2%} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the synthetic summary")
    args = parser.parse_args()
    report = summarize(simulate())
    if args.write:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    elif json.loads(REPORT.read_bytes()) != report:
        raise ValueError("Simulated results differ from the published summary")
    print(f"Synthetic only | seed {SEED} | {PER_ARM:,} customers per arm | two-sided alpha {ALPHA:.0%}")
    print(table(report))
    rule = report["scenarios"]["A/B"]["purchase_rule"]
    print(f"A/B runs meeting the purchase rule: {rule['count']:,}/{REPETITIONS:,} ({rule['rate']:.2%})")


if __name__ == "__main__":
    main()
