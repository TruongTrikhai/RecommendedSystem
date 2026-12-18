"""Build the product dashboard's comparisons from published aggregates only."""

import json
from dataclasses import dataclass
from datetime import date, timedelta
from math import isclose
from pathlib import Path

from . import day19, holdout_report
from .protocol import BANDS


ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "output/pdf/homepage-dashboard.pdf"
PREVIEW = ROOT / "reports/day-24/dashboard.png"


@dataclass(frozen=True)
class Comparison:
    buyers: int
    b0_hits: int
    r2_hits: int

    @property
    def net(self):
        return self.r2_hits - self.b0_hits

    @property
    def per_thousand(self):
        return 1000 * self.net / self.buyers


@dataclass(frozen=True)
class Dashboard:
    weeks: dict[date, Comparison]
    test_start: date
    eligible: int
    groups: dict[str, Comparison]
    hit_interval: tuple[float, float]
    b0_map: float
    r2_map: float
    map_interval: tuple[float, float]
    resamples: int

    @property
    def test(self):
        return self.weeks[self.test_start]

    @property
    def recent_net(self):
        return self.groups["1-7"].net + self.groups["8-30"].net


def comparison(rows, buyers, policy):
    def count(method):
        value = rows[method]["HitRate@12"] * buyers
        if not 0 <= value <= buyers or not isclose(value, round(value), rel_tol=0, abs_tol=1e-8):
            raise ValueError("Hit rate does not correspond to a whole number of buyers")
        return round(value)

    if type(buyers) is not int or buyers <= 0:
        raise ValueError("Missing buyer denominator")
    return Comparison(buyers, count("B0"), count(policy))


def build(validation, test):
    day19.verify_probe(validation)
    if holdout_report.verify(test) != "propose A/B":
        raise ValueError("Revisit the product recommendation before publishing")
    weeks = {}
    for week in validation["weeks"]:
        # H still denotes unprotected L3 in this exploratory comparison.
        rows = week["overall"]
        weeks[date.fromisoformat(week["week_start"])] = comparison(rows, rows["B0"]["buyers"], "R2")

    start = date.fromisoformat(test["start"])
    if list(weeks) != [start - timedelta(weeks=i) for i in (3, 2, 1)]:
        raise ValueError("Expected three validation weeks immediately before Test")
    rows = test["overall"]
    # Only the amended, single Test uses H for R2.
    weeks[start] = comparison(rows, test["buyers"], "H")
    groups = {}
    for band in BANDS:
        segment = test["segments"][band]
        groups[band] = comparison(segment, segment["buyers"], "H")
    for field in ("buyers", "b0_hits", "r2_hits"):
        if sum(getattr(row, field) for row in groups.values()) != getattr(weeks[start], field):
            raise ValueError("Recency totals disagree with Test")

    pair = test["H_minus_B0"]
    for name in ("hit", "map"):
        low, high = pair[name + "_delta_ci"]
        if not -1 <= low <= pair[name + "_delta"] <= high <= 1:
            raise ValueError("Unexpected paired interval")
    if test["inference"]["confidence_level"] != .95 or weeks[start].net <= 0:
        raise ValueError("Unexpected primary comparison")
    return Dashboard(weeks, start, test["eligible"], groups,
                     tuple(x * 1000 for x in pair["hit_delta_ci"]),
                     rows["B0"]["MAP@12"], rows["H"]["MAP@12"],
                     tuple(pair["map_delta_ci"]), test["inference"]["paired_resamples"])


def load():
    validation = json.loads((day19.REPORT / "coverage.json").read_bytes())
    test = json.loads((day19.REPORT / "metrics.json").read_bytes())
    return build(validation, test)


def main():
    data = load()
    print("Saved offline estimates | additional buyers matched per 1,000 buyers")
    for start, row in data.weeks.items():
        phase = "Test" if start == data.test_start else "Validation"
        print(f"{phase:10} {start}  n={row.buyers:,}  {row.per_thousand:+.1f}")
    for band, row in data.groups.items():
        print(f"Test {band:>5} days  n={row.buyers:,}  net={row.net:+,}  {row.per_thousand:+.1f}")
    print(f"Prior 30 days: {data.recent_net:,} of {data.test.net:,} net matches")


if __name__ == "__main__":
    main()
