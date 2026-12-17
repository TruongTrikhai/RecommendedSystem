"""Check aggregate replay evidence and render the Day 17 validation report."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from statistics import fmean

from . import day16, day17
from .protocol import check_hybrid, load_config


REPORT = day16.ROOT / "reports" / "day-17"


def validate(report):
    """Verify the public results without reading private transactions or weights."""
    lock = day16.verify()
    control = day17.identical_scores(lock["inference"])
    if (report["split"] != "validation" or report["inference"] != lock["inference"]
            or report["frozen_sha256"] != day16.text_digest(day16.ROOT / "frozen.json")
            or report["model_sha256"] != lock["ranker"]["sha256"]
            or report["lightgbm"] != lock["ranker"]["lightgbm"]
            or report["identical_scores"] != json.loads(json.dumps(control))):
        raise ValueError("Validation inputs or paired control differ from the frozen protocol")
    previous = json.loads((day16.ROOT / day16.EVIDENCE["replay"]).read_bytes())
    weeks = report["weeks"]
    for week, old in zip(weeks, previous["weeks"], strict=True):
        day17.compare_week(week, old)
        checks = week["gpu_check"]
        if set(checks) != set(day17.METHODS) or any(
                c["verified_buyers"] != week["overall"]["H"]["buyers"] or not c["device"]
                for c in checks.values()):
            raise ValueError("Missing CUDA verification for a method or buyer")
    expected = {m: previous["weekly_mean"][m] for m in day17.METHODS}
    if report["weekly_mean"] != expected or report["policy_check"] != check_hybrid(weeks, load_config()):
        raise ValueError("Unexpected weekly mean or policy decision")
    return lock


def render(report):
    lock = validate(report)
    weeks = report["weeks"]
    n = sum(w["overall"]["H"]["buyers"] for w in weeks)
    missed = sum(w["unmatched_scored_zero"] for w in weeks)
    checks = sum(c["verified_buyers"] for w in weeks for c in w["gpu_check"].values())
    device = weeks[0]["gpu_check"]["H"]["device"]
    means = report["weekly_mean"]
    gap = fmean(w["H_minus_B0"]["hit_delta"] for w in weeks)
    ratio = report["policy_check"]["coverage_ratio"]
    threshold = lock["decision"]["min_coverage_ratio_vs_b1"]
    secondary = means["L"]["MAP@12"] - means["B2"]["MAP@12"]
    rows = []
    for w in weeks:
        start = date.fromisoformat(w["week_start"])
        result = w["H_minus_B0"]
        m1, m2 = result["map_delta_ci"]
        h1, h2 = result["hit_delta_ci"]
        rows.append(f"| {start.isoformat()} | {w['overall']['H']['buyers']:,} "
                    f"| {result['map_delta']:+.6f} | [{m1:+.6f}, {m2:+.6f}] "
                    f"| {100 * result['hit_delta']:+.2f} | [{100*h1:+.2f}, {100*h2:+.2f}] |")
    table = "\n".join(rows)
    return f"""# Day 17 · Replaying the frozen policy on Validation

**The replay reproduced all five methods across all three weeks. Test stays closed.** H matched purchases for about {gap*1000:.0f} more buyers per 1,000 than the shared bestseller list B0, averaging weeks equally. H retained {ratio:.2%} of B1's catalog coverage against the {threshold:.0%} minimum. The [Day 16 decision](../day-16/decision.md) still applies.

## How much did H gain over B0?

The table reports H minus B0. HitRate differences are in percentage points. Each interval describes one validation week.

| Week starting | Buyers | ΔMAP@12 | 95% interval | ΔHitRate@12 | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
{table}

![Paired differences by validation week with 95% bootstrap intervals](intervals.png)

H uses L3 for all three recency groups. Relative to its own candidate rule B2, L3 improved mean MAP@12 by {secondary:.6f} with Recall@200 unchanged at {means['L']['Recall@200']:.2%}. This secondary comparison isolates ordering.

**Interpretation.** These intervals describe buyer sampling variation conditional on the selected policy and each observed week. The same weeks informed selection, and a buyer can appear in multiple weeks. We report no pooled interval or independent confirmation. A match to a historical purchase cannot establish that showing a recommendation caused a sale.

## What did the replay check?

1. **Rebuild from transactions.** The [runner](../../src/day17.py) reads the development file, runs the original [eligibility](../../sql/01_customer_week.sql) and [outcome](../../sql/02_weekly_outcomes.sql) queries for Validation, then reconstructs [co-purchases](../../sql/04_copurchases.sql) and [features](../../sql/07_candidate_features.sql) from pre-cutoff history. All {n:,} buyer–weeks count, including {missed:,} with zero B2 matches.
2. **Verify the ranking.** Check the [frozen configuration and model digest](../../frozen.json) before reading transactions. LightGBM {report['lightgbm']} scores the original weights on CPU. CUDA on a {device} sorts the scores and independently verifies AP, hit and recall for {checks:,} buyer–method observations. Weekly and recency-group summaries match [Day 15](../day-15/ablation.json). The replay took {report['total_seconds']:,.2f} seconds.
3. **Pair by buyer.** Subtract each buyer's B0 scores from their H scores. Sort IDs and initialize seed {lock['inference']['seed']} for each week. Draw the week's buyer count with replacement {lock['inference']['paired_resamples']:,} times, sharing each draw across AP@12 and Hit@12. Use linearly interpolated 2.5th and 97.5th percentiles.
4. **Test identical inputs.** Give the same four synthetic buyers different scores from each other, then reverse the order of the second copy. Both point differences are exactly **0** and both 95% intervals are exactly **[0, 0]**. Any nonzero result stops the run.

[Aggregate results](validation.json) · [Reproduction instructions](../../README.md#replay-day-17-on-validation)

The public checks reproduce the control and reconcile point estimates, cohorts and coverage with prior reports. Recomputing the buyer-level intervals requires the private Kaggle inputs. The replay never fits a model or scores the reserved week.
"""


def check_rerun(report, published):
    """Runtime can vary, but fixed buyer draws must reproduce both sets of bounds."""
    for row, original in zip(report["weeks"], published["weeks"], strict=True):
        if (row["week_start"] != original["week_start"]
                or row["H_minus_B0"] != original["H_minus_B0"]):
            raise ValueError("Paired estimates or intervals changed on replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--input", type=Path, help="Compare a new private run with published results")
    actions.add_argument("--write", action="store_true", help="Regenerate the published Markdown")
    args = parser.parse_args()
    published = json.loads((REPORT / "validation.json").read_bytes())
    report = json.loads(args.input.read_bytes()) if args.input else published
    content = render(report)
    if args.input:
        check_rerun(report, published)
    if args.write:
        (REPORT / "replay.md").write_text(content, encoding="utf-8", newline="\n")
    else:
        # Piped Windows output may otherwise use a legacy code page without Δ.
        sys.stdout.reconfigure(encoding="utf-8")
        print(content, end="")


if __name__ == "__main__":
    main()
