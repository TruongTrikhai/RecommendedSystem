"""Check only the saved public Test aggregates against the R2 amendment."""

import json
from math import isclose

from . import day16, day17, day19
from .protocol import BANDS, TOLERANCE, load_config, recommendation


def same(a, b):
    if not isclose(a, b, abs_tol=TOLERANCE, rel_tol=0):
        raise ValueError("Aggregate estimates disagree")


def verify(result):
    lock = day19.verify_revision()
    test = lock["test"]
    if (result["split"] != "test" or result["status"] != "scored" or result["evaluations"] != 1
            or result["policy"] != lock["policy"]["variant"]
            or result["frozen_sha256"] != day16.text_digest(day19.REVISION)
            or result["inference"] != lock["inference"]
            or any(result[k] != test[k] for k in ("primary", "secondary", "start", "end_exclusive"))):
        raise ValueError("Report differs from the pre-Test amendment")
    n, eligible = result["buyers"], result["eligible"]
    groups, overall, gpu = result["segments"], result["overall"], result["gpu_check"]
    methods = set(test["scored_methods"])
    if (not 0 < n <= eligible or result["outside_buyers"] < 0
            or result["all_buyers"] != n + result["outside_buyers"]
            or set(groups) != set(BANDS) or sum(s["buyers"] for s in groups.values()) != n
            or set(overall) != methods or set(gpu) != methods):
        raise ValueError("Invalid Test cohort or methods")
    for m, row in overall.items():
        if (row["eligible"] != eligible or row["buyers"] != n
                or gpu[m]["verified_buyers"] != n or not gpu[m]["device"]
                or row["catalog_size"] != overall["B0"]["catalog_size"]
                or not 0 < row["shown_slots"] <= n * lock["ranking"]["display_k"]):
            raise ValueError("Scoring denominators or GPU check differ")
        same(row["coverage"], row["distinct_shown"] / row["catalog_size"])
        same(row["repeat_share"], row["repeat_slots"] / row["shown_slots"])
        same(row["purchase_rate"], n / eligible)
        for k in ("shown_slots", "repeat_slots"):
            same(row[k], sum(s[m][k] for s in groups.values()))
        for key in day17.KEYS:
            same(row[key], sum(s[m][key] * s["buyers"] for s in groups.values() if s["buyers"]) / n)
    for name in ("H", "L"):
        same(overall[name]["Recall@200"], overall["B2"]["Recall@200"])
    for key in day17.KEYS:
        same(result["L_minus_B2"][key], overall["L"][key] - overall["B2"][key])
    pair = result["H_minus_B0"]
    for metric, key in zip(("map", "hit"), day17.KEYS[:2], strict=True):
        same(pair[metric + "_delta"], overall["H"][key] - overall["B0"][key])
    expected = "investigate"
    if all(s["buyers"] for s in groups.values()):
        deltas = {g: s["H"]["HitRate@12"] - s["B0"]["HitRate@12"] for g, s in groups.items()}
        checks = lock["validation"]["checks"]
        expected = recommendation(load_config(), wins=checks["wins"],
                                  validation_passed=checks["validation_passed"],
                                  map_delta_ci=pair["map_delta_ci"], hit_delta_ci=pair["hit_delta_ci"],
                                  group_hit_deltas=deltas)
    if result["decision"] != expected:
        raise ValueError("Decision differs from the frozen criteria")
    return expected


def main():
    result = json.loads((day19.REPORT / "metrics.json").read_bytes())
    print("Verified saved Test results |", verify(result), "| buyers", result["buyers"])
    print("R2 minus B0", result["H_minus_B0"])


if __name__ == "__main__":
    main()
