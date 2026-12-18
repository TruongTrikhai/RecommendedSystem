"""Plan a fixed-horizon, equally allocated test of two independent purchase rates."""

import argparse
from dataclasses import dataclass
from math import ceil, sqrt
from statistics import NormalDist


BASELINE = .05
DAILY_ASSIGNMENTS = 2_000  # Across both arms, counting each new account once.
FOLLOWUP_DAYS = 7
ALPHA = .05
TARGET_POWER = .80
PROPOSED_MDE = .005
SCENARIOS = (.0025, PROPOSED_MDE, .01)

NORMAL = NormalDist()
CRITICAL_Z = NORMAL.inv_cdf(1 - ALPHA / 2)


def _scales(baseline: float, lift: float) -> tuple[float, float]:
    """Standard error multipliers before division by sqrt(customers per arm)."""
    treatment = baseline + lift
    if not 0 < baseline <= treatment < 1:
        raise ValueError("Expected 0 < control rate <= treatment rate < 1")
    pooled = (baseline + treatment) / 2
    return (sqrt(2 * pooled * (1 - pooled)),
            sqrt(baseline * (1 - baseline) + treatment * (1 - treatment)))


def sample_size(baseline: float, mde: float) -> int:
    """Customers per arm for an absolute lift, using the normal approximation."""
    if baseline + mde <= baseline:
        raise ValueError("The detectable increase must be positive")
    null_sd, alt_sd = _scales(baseline, mde)
    required = (CRITICAL_Z * null_sd + NORMAL.inv_cdf(TARGET_POWER) * alt_sd) / mde
    return ceil(required ** 2)


def rejection_probability(baseline: float, lift: float, per_arm: int) -> float:
    """Approximate both rejection tails at a fixed true lift, including zero."""
    if type(per_arm) is not int or per_arm < 1:
        raise ValueError("The arm size must be a positive integer")
    null_sd, alt_sd = _scales(baseline, lift)
    cutoff = CRITICAL_Z * null_sd
    shift = lift * sqrt(per_arm)
    return NORMAL.cdf((shift - cutoff) / alt_sd) + NORMAL.cdf((-shift - cutoff) / alt_sd)


@dataclass(frozen=True)
class Scenario:
    mde: float
    rate_b: float
    per_arm: int
    enrollment_days: int

    @property
    def total_days(self) -> int:
        return self.enrollment_days + FOLLOWUP_DAYS


def plan(baseline=BASELINE, daily_assignments=DAILY_ASSIGNMENTS) -> list[Scenario]:
    if type(daily_assignments) is not int or daily_assignments < 1:
        raise ValueError("Daily assignments across both arms must be a positive integer")
    rows = []
    for mde in SCENARIOS:
        n = sample_size(baseline, mde)
        rows.append(Scenario(mde, baseline + mde, n, ceil(2 * n / daily_assignments)))
    return rows


def table(rows: list[Scenario]) -> str:
    lines = [
        "| MDE | B rate | Per arm | Total assigned | Enrollment days | Follow-up days | Total days |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(f"| +{100 * row.mde:.2f} pp | {row.rate_b:.2%} | {row.per_arm:,} | "
                     f"{2 * row.per_arm:,} | {row.enrollment_days} | {FOLLOWUP_DAYS} | {row.total_days} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=float, default=BASELINE,
                        help="Assumed seven-day control purchase probability, e.g. 0.05")
    parser.add_argument("--daily-assignments", type=int, default=DAILY_ASSIGNMENTS,
                        help="Newly assigned customers per day across both arms")
    args = parser.parse_args()
    try:
        rows = plan(args.baseline, args.daily_assignments)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Planning assumptions only | A {args.baseline:.2%} | 50/50 | "
          f"two-sided alpha {ALPHA:.0%} | power {TARGET_POWER:.0%} | "
          f"{args.daily_assignments:,} new assignments/day across both arms")
    print(table(rows))


if __name__ == "__main__":
    main()
