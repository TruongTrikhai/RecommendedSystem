"""Compare Validation replays and verify the single published Test record offline."""

import argparse
import json
from math import isfinite
from pathlib import Path

from . import day16, day18, day19, day20, error_report, validation_report


def valid_duration(seconds):
    return type(seconds) in (int, float) and isfinite(seconds) and seconds > 0


def compare_validation(reference, rerun):
    """Return the rerun with the original runtime for the published Markdown."""
    for result in (reference, rerun):
        if not isinstance(result, dict) or result.get("split") != "validation":
            raise ValueError("Only Validation reports can be compared")
        if not valid_duration(result.get("total_seconds")):
            raise ValueError("Expected a positive Validation runtime")
    if reference.keys() != rerun.keys():
        raise ValueError("Validation report fields changed")
    # Preserve JSON types (in Python, True == 1) and ignore object key order.
    for field in sorted(reference.keys() - {"total_seconds"}):
        expected = json.dumps(reference[field], sort_keys=True, allow_nan=False)
        if json.dumps(rerun[field], sort_keys=True, allow_nan=False) != expected:
            raise ValueError(f"Validation mismatch in {field}")
    return dict(rerun, total_seconds=reference["total_seconds"])


def verify_validation(paths=None):
    """Check the original L3 replay and the separate R2 comparison."""
    replay = json.loads((validation_report.REPORT / "validation.json").read_bytes())
    coverage = json.loads((day19.REPORT / "coverage.json").read_bytes())
    if paths is not None:
        replay_path, coverage_path = paths
        replay = compare_validation(replay, json.loads(replay_path.read_bytes()))
        coverage = compare_validation(coverage, json.loads(coverage_path.read_bytes()))

    saved = (validation_report.REPORT / "replay.md").read_text(encoding="utf-8")
    if validation_report.render(replay) != saved:
        raise ValueError("The published Validation report differs from the rendered report")
    day19.verify_probe(coverage)
    audit = json.loads((day16.ROOT / "reports/day-18/audit.json").read_bytes())
    totals = day18.verify_report(audit)
    buyer_weeks = sum(w["overall"]["H"]["buyers"] for w in replay["weeks"])
    if buyer_weeks != totals["buyers"]:
        raise ValueError("Validation population differs from the independent audit")
    return replay, coverage, buyer_weeks


def verify_saved_test():
    """Follow the R2 decision through to the saved aggregates and error analysis."""
    result = json.loads(day20.METRICS.read_bytes())
    errors = json.loads(day20.REPORT.read_bytes())
    # This also verifies the original holdout, its SHA-256 and the R2 amendment.
    error_report.verify(errors)
    if not valid_duration(result.get("total_seconds")):
        raise ValueError("Missing or invalid saved Test runtime")
    gpu = result["gpu_check"].values()
    devices = {(check["device"], check.get("torch")) for check in gpu}
    if len(devices) != 1:
        raise ValueError("Inconsistent GPU metadata across Test methods")
    device, torch = devices.pop()
    if not device or not torch:
        raise ValueError("Missing GPU metadata in saved Test")
    checks = sum(check["verified_buyers"] for check in gpu)
    return [
        f"Saved Test only | {result['policy']} | {result['evaluations']} evaluation | "
        f"{result['decision']}",
        f"{result['start']} to {result['end_exclusive']} (exclusive) | "
        f"{result['buyers']:,} buyers | {result['total_seconds']:.2f} seconds",
        f"{device} | PyTorch {torch} | {checks:,} buyer-method checks",
        f"R2 decision SHA-256  {result['frozen_sha256']}",
        f"Test metrics SHA-256 {errors['source_sha256']}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("VALIDATION", "COVERAGE"),
                        help="Also check two independently regenerated Validation JSON files")
    args = parser.parse_args()
    replay, coverage, buyers = verify_validation(args.compare)
    saved = verify_saved_test()
    source = "supplied files match except for runtime" if args.compare else "published aggregates"
    print(f"Validation | {source} | {buyers:,} buyer-weeks | published Markdown matches")
    print("Week          Buyers    L3 MAP@12    R2 MAP@12    R2 HitRate@12")
    for row in coverage["weeks"]:
        # H denotes L3 during the replay. The saved Test uses H for R2.
        base, final = row["overall"]["H"], row["overall"]["R2"]
        print(f"{row['week_start']}  {final['buyers']:>8,}    {base['MAP@12']:>9.6f}"
              f"    {final['MAP@12']:>9.6f}    {final['HitRate@12']:>13.2%}")
    print("L3 weights SHA-256  ", replay["model_sha256"])
    print(*saved, sep="\n")


if __name__ == "__main__":
    main()
