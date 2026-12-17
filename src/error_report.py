"""Reconcile the public error breakdown with the saved Day 19 aggregates."""

import argparse
import json
from pathlib import Path

from . import day20, holdout_report
from .protocol import BANDS


def check_fields(row, *keys):
    if not isinstance(row, dict) or set(row) != set(keys):
        raise ValueError("Unexpected fields in public aggregates")


def valid_counts(row):
    check_fields(row, "buyers", "multi_item", "changed_sets", "b0_hit", "b1_hit", "b2_hit", "l_hit")
    if any(type(v) is not int or not 0 <= v <= row["buyers"] for v in row.values()):
        raise ValueError("Invalid case counts")


def check_population(row, reference, buyers):
    check_fields(row, "buyers", "r2_hit", "vs_B0", "vs_L", "misses")
    n = row["buyers"]
    hits = row["r2_hit"]
    if (type(n) is not int or type(hits) is not int or n != buyers
            or hits != round(n * reference["H"]["HitRate@12"])):
        raise ValueError("R2 counts differ from Day 19")
    for method in ("B0", "L"):
        pair = row["vs_" + method]
        check_fields(pair, "both_hit", "gained", "lost", "both_miss")
        if (any(type(v) is not int or v < 0 for v in pair.values()) or sum(pair.values()) != n
                or pair["both_hit"] + pair["gained"] != hits
                or pair["both_hit"] + pair["lost"] != round(n * reference[method]["HitRate@12"])):
            raise ValueError("Paired hit totals differ")
    misses = row["misses"]
    check_fields(misses, *day20.SOURCES)
    for counts in misses.values():
        valid_counts(counts)
    if (sum(m["buyers"] for m in misses.values()) != n - hits
            or sum(m["b0_hit"] for m in misses.values()) != row["vs_B0"]["lost"]
            or misses["displaced"]["buyers"] != row["vs_L"]["lost"]):
        raise ValueError("Miss groups do not reconcile")


def verify(report):
    check_fields(report, "source", "source_sha256", "seed", "sample_per_source",
                 "sample", "overall", "groups", "gpu_check")
    reference = json.loads(day20.METRICS.read_bytes())
    holdout_report.verify(reference)
    if (report["source"] != "saved_day19_R2" or report["source_sha256"] != day20.digest()
            or report["seed"] != day20.SEED or report["sample_per_source"] != day20.PER_SOURCE):
        raise ValueError("Wrong source or sampling plan")
    all_rows, groups = report["overall"], report["groups"]
    check_fields(groups, *BANDS)
    check_fields(report["sample"], *day20.SOURCES)
    check_population(all_rows, reference["overall"], reference["buyers"])
    for g in BANDS:
        segment = reference["segments"][g]
        check_population(groups[g], segment, segment["buyers"])
    for method in ("vs_B0", "vs_L"):
        for k, value in all_rows[method].items():
            if value != sum(group[method][k] for group in groups.values()):
                raise ValueError("Recency groups disagree with paired outcomes")
    for source in day20.SOURCES:
        whole, sample = all_rows["misses"][source], report["sample"][source]
        valid_counts(sample)
        if sample["buyers"] != day20.PER_SOURCE:
            raise ValueError("Wrong sample size")
        for row in (whole, sample, *(v["misses"][source] for v in groups.values())):
            if (row["l_hit"] != (row["buyers"] if source == "displaced" else 0)
                    or (source == "outside_pool" and row["b2_hit"] != 0)
                    or (source == "displaced" and row["changed_sets"] != row["buyers"])):
                raise ValueError("Inconsistent miss classification")
        for k, count in whole.items():
            if (sum(group["misses"][source][k] for group in groups.values()) != count
                    or not 0 <= count - sample[k] <= whole["buyers"] - sample["buyers"]):
                raise ValueError("Inconsistent sample or group breakdown")
    cuda = report["gpu_check"]
    check_fields(cuda, "device", "buyers", "cells")
    if (not isinstance(cuda["device"], str) or not cuda["device"] or cuda["buyers"] != reference["buyers"]
            or cuda["cells"] != len(BANDS) * (len(day20.SOURCES) + 1) * 2):
        raise ValueError("Incomplete CUDA check")
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Compare a private rerun with the published counts")
    args = parser.parse_args()
    report = json.loads(day20.REPORT.read_bytes())
    total = verify(report)
    if args.input:
        other = json.loads(args.input.read_bytes())
        verify(other)
        if any(other[k] != v for k, v in report.items() if k != "gpu_check"):
            raise ValueError("The rerun differs from the published counts")
    delta = total["vs_B0"]["gained"] - total["vs_B0"]["lost"]
    print("Reviewed cases:", sum(r["buyers"] for r in report["sample"].values()))
    print("All R2 misses:", total["buyers"] - total["r2_hit"])
    for key, row in total["misses"].items():
        print(key, row["buyers"])
    print(f"Net additional hits per 1,000 buyers vs B0: {1000 * delta / total['buyers']:.1f}")


if __name__ == "__main__":
    main()
