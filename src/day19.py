"""Verify the pre-Test R2 amendment and run the single reserved comparison privately."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np

from . import coverage_probe, day16, day17, validation_report
from .candidate_features import build_week
from .day02 import development_transactions
from .day08 import band
from .decomposition import segment_scores
from .metrics import evaluate_week, paired_intervals
from .protocol import BANDS, load_config, recommendation, window


REPORT = day16.ROOT / "reports" / "day-19"
REVISION = day16.ROOT / "frozen-r2.json"
BOUND = ("frozen.json", "reports/day-19/original_gate.json", "reports/day-19/coverage.json",
         coverage_probe.REFERENCE, "src/coverage_probe.py", "src/day02.py", "src/day08.py",
         "src/day16.py", "src/day17.py", "src/day19.py", "src/decomposition.py",
         "src/validation_report.py", "src/gpu_metrics.py")


def blocked_record():
    """A non-evaluation has no sample size, estimates or confidence intervals."""
    lock = day16.verify()
    test, val = lock["test"], lock["validation"]
    if test["status"] != "blocked" or val["validation_passed"] or not val["blockers"]:
        raise ValueError("Cannot report a blocked Test for an eligible policy")
    return {
        "split": "test", "status": "blocked", "evaluations": 0,
        "start": test["start"], "end_exclusive": test["end_exclusive"],
        "primary": test["primary"], "secondary": test["secondary"],
        "frozen_sha256": day16.text_digest(day16.ROOT / "frozen.json"),
        "validation": {
            "blockers": val["blockers"], "coverage": val["coverage"],
            "coverage_ratio": val["coverage_ratio"],
            "required_ratio": lock["decision"]["min_coverage_ratio_vs_b1"],
            "required_H_coverage": val["required_H_coverage"],
        },
        "buyers": None, "overall": None, "segments": None, "H_minus_B0": None,
        "L_minus_B2": None, "decision": "investigate",
    }


def verify_probe(report):
    """The diagnostic is never an input to the Test readiness decision."""
    reference = json.loads((day16.ROOT / coverage_probe.REFERENCE).read_bytes())
    validation_report.validate(reference)
    if (report["split"] != "validation" or report["exploratory"] is not True
            or report["slot_budgets"] != list(coverage_probe.BUDGETS)
            or any(report[k] != reference[k] for k in ("frozen_sha256", "model_sha256"))):
        raise ValueError("Unexpected diagnostic inputs")
    weeks = report["weeks"]
    for w, old in zip(weeks, reference["weeks"], strict=True):
        if w["week_start"] != old["week_start"]:
            raise ValueError("Unexpected evaluation week")
        for method in day17.METHODS:
            if (w["overall"][method] != old["overall"][method]
                    or any(w["segments"][g][method] != old["segments"][g][method] for g in BANDS)):
                raise ValueError("A frozen method changed")
        base = old["overall"]["H"]
        n = base["buyers"]
        for name, budget in zip(coverage_probe.PROBES, coverage_probe.BUDGETS, strict=True):
            row = w["overall"][name]
            changes = w["changes_vs_H"][name]
            if (any(row[k] != base[k] for k in ("buyers", "eligible", "catalog_size",
                                                 "shown_slots", "Recall@200"))
                    or w["gpu_check"][name]["verified_buyers"] != n
                    or any(w["segments"][g]["buyers"] != old["segments"][g]["buyers"]
                           for g in BANDS)):
                raise ValueError("Probe cohort, pool or CUDA count changed")
            if (changes["catalog_added"] - changes["catalog_lost"]
                    != row["distinct_shown"] - base["distinct_shown"]
                    or row["coverage"] != row["distinct_shown"] / base["catalog_size"]
                    or changes["gained_hits"] - changes["lost_hits"]
                    != round(n * (row["HitRate@12"] - base["HitRate@12"]))
                    or not 0 <= changes["changed_buyers"] <= n
                    or not changes["changed_buyers"] <= changes["promoted_slots"]
                    <= budget * changes["changed_buyers"]):
                raise ValueError("Inconsistent display or hit counts")
    if report["summary"] != coverage_probe.summarize(weeks, load_config()):
        raise ValueError("Inconsistent diagnostic summary")


def amendment():
    """Preserve the original blocked policy and bind a new pre-Test comparison."""
    original = day16.verify()
    if json.loads((REPORT / "original_gate.json").read_bytes()) != blocked_record():
        raise ValueError("Original Test status changed")
    probe = json.loads((REPORT / "coverage.json").read_bytes())
    verify_probe(probe)
    summaries = probe["summary"]
    rule = original["decision"]
    passing = [m for m in coverage_probe.PROBES
               if summaries[m]["checks"]["validation_passed"]
               and summaries[m]["checks"]["wins"] >= rule["min_validation_wins"]]
    if (not passing or passing[0] != "R2" or coverage_probe.BUDGETS != (1, 2, 4)
            or max(passing, key=lambda m: summaries[m]["mean"]["MAP@12"]) != "R2"
            or original["validation"]["blockers"] != ["catalog_coverage"]
            or set(original["policy"]["routes"].values()) != {"L"}):
        raise PermissionError("R2 amendment is not eligible")
    r2 = summaries["R2"]
    return {
        "schema_version": 2, "timing": "after_validation_before_test",
        "supersedes": "frozen.json", "reason": "original_H_failed_catalog_coverage",
        "selection": "smallest passing budget and highest mean MAP among passing probes",
        "probes_evaluated": list(coverage_probe.PROBES), "passing_probes": passing,
        "policy": {"method": "H", "variant": "R2", "base_routes": original["policy"]["routes"],
                   "routes": {g: "R2" for g in BANDS}, "max_protected": 2,
                   "eligible_items": "12 most recent distinct purchases in history",
                   "priority": "buyers_90d ascending, most recent first, then article ID",
                   "ordering": "preserve L3 order within displayed and remaining items"},
        "test": {**original["test"], "status": "eligible"},
        "inherited_rules": "All thresholds, cohorts, dates, inference and the L3 model are unchanged.",
        "validation": r2, "baseline_coverage": original["validation"]["coverage"]["B1"],
        **{k: original[k] for k in ("calendar", "ranking", "ranker", "inference", "decision",
                                    "candidate_week", "copurchase", "retrieval")},
        "input_sha256": {p: day16.text_digest(day16.ROOT / p) for p in BOUND},
    }


def verify_revision():
    lock = amendment()
    if REVISION.read_text(encoding="utf-8") != json.dumps(lock, indent=2, allow_nan=False) + "\n":
        raise ValueError("R2 decision or its inputs changed")
    return lock


def available():
    if (REPORT / "metrics.json").exists():
        raise FileExistsError("The published Test result already exists")
    return verify_revision()


def save_scores(db, scores, recency, output):
    """Write one private row per buyer with a score column for each method and metric."""
    users = sorted(scores["B0"])
    columns = {
        "customer_id": np.asarray(users, dtype=object),
        "recency_group": np.asarray([band(recency[u]) for u in users], dtype=object),
    }
    for name, records in scores.items():
        for attr in ("ap", "hit", "recall"):
            columns[f"{name}_{attr}"] = np.asarray([getattr(records[u], attr) for u in users])
    db.register("private_scores", columns)
    try:
        db.table("private_scores").write_parquet(str(output / "scores.parquet"), compression="zstd")
    finally:
        db.unregister("private_scores")


def prepare(day02, day14, output, *, verify_gpu=False):
    """Never read the private model or either transaction partition if the check fails."""
    start = perf_counter()
    lock = available()
    test, val = lock["test"], lock["validation"]["checks"]
    if (test["status"] != "eligible" or not val["validation_passed"]
            or test["max_evaluations"] != 1 or lock["policy"]["variant"] != "R2"):
        raise PermissionError("Test is not eligible")
    if output.exists():
        raise FileExistsError("A Test attempt already exists in this workspace")
    model_path = day14 / "L3.txt"
    if day16.model_digest(model_path) != lock["ranker"]["sha256"]:
        raise ValueError("Private model checksum differs from the R2 lock")
    config = load_config()
    cal = config["calendar"]
    first, cutoff, end = window(cal["holdout"], cal)
    model = lgb.Booster(model_file=str(model_path))
    if (model.feature_name() != lock["ranker"]["features"]
            or model.current_iteration() != lock["ranker"]["rounds"]
            or lgb.__version__ != lock["ranker"]["lightgbm"]):
        raise ValueError("Unexpected L3 model")
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
        development_transactions(db, day02).create_view("development")
        eligible = {r[0] for r in db.execute("""
            SELECT DISTINCT customer_id FROM development WHERE t_dat >= ? AND t_dat < ?
        """, [first, cutoff]).fetchall()}
        if not eligible:
            raise ValueError("No eligible shoppers")
        # Claim before opening the target file. Preserve the directory on any failure.
        output.mkdir(parents=True, exist_ok=False)
        db.read_parquet(str(day02 / "sealed" / "transactions.parquet")).create_view("reserved")
        db.execute("CREATE TEMP TABLE outcomes AS SELECT DISTINCT t_dat, customer_id, article_id "
                   "FROM reserved")
        days, invalid = db.execute("""
            SELECT count(DISTINCT t_dat), count(*) FILTER (
                WHERE t_dat IS NULL OR t_dat < ? OR t_dat >= ?
                OR customer_id IS NULL OR article_id IS NULL)
            FROM outcomes
        """, [cutoff, end]).fetchone()
        if days != cal["horizon_days"] or invalid:
            raise ValueError("Invalid reserved week")
        all_buyers = {u for u, in db.execute("SELECT DISTINCT customer_id FROM outcomes").fetchall()}
        users = sorted(eligible.intersection(all_buyers))
        week = build_week(db, cutoff, users, config)
        if eligible != week.history.keys():
            raise ValueError("Test eligibility changed")
        top, pool = config["ranking"]["display_k"], config["ranking"]["candidate_k"]
        lists = day17.rank(week, users, model, config, lock["policy"]["base_routes"],
                           verify_gpu=verify_gpu)
        popularity = {a: int(week.items["buyers_90d"][i]) for a, i in week.item_index.items()}
        lists["H"] = {u: coverage_probe.protect_repeats(
            lists["L"][u], week.history[u], popularity, lock["policy"]["max_protected"], top)
            for u in users}
        labels = {u: items for u, items in db.execute("""
            SELECT customer_id, list(DISTINCT article_id) FROM outcomes GROUP BY customer_id
        """).fetchall() if u in eligible}
        overall, scores, gpu = {}, {}, {}
        for name in test["scored_methods"]:
            if lists[name].keys() != labels.keys():
                raise ValueError("Test methods must score the same cohort")
            overall[name], scores[name] = evaluate_week(
                week.history, labels, lists[name], display_k=top, candidate_k=pool)
            if verify_gpu:
                from .gpu_metrics import verify_scores

                gpu[name] = verify_scores(labels, lists[name], scores[name], top, pool)
        if any(scores[m][u].recall != scores["B2"][u].recall
               for u in users for m in ("H", "L")):
            raise ValueError("Candidate recall changed")
        segments, _ = segment_scores(week.history, week.recency, lists, scores, overall,
                                     top, day17.KEYS)
        paired = paired_intervals(scores["H"], scores["B0"], lock["inference"])
        secondary = {k: overall["L"][k] - overall["B2"][k] for k in day17.KEYS}
        save_scores(db, scores, week.recency, output)
        # Retain the evidence for error analysis without a second Test evaluation.
        review = {"customer_id": np.asarray(users, dtype=object),
                  "purchased": np.asarray([" ".join(sorted(labels[u])) for u in users], dtype=object)}
        for m in test["scored_methods"]:
            review[m] = np.asarray([" ".join(lists[m][u][:top]) for u in users], dtype=object)
        db.register("review", review)
        db.table("review").write_parquet(str(output / "review.parquet"), compression="zstd")
    decision = "investigate"
    if all(segments[g]["buyers"] for g in BANDS):
        deltas = {g: segments[g]["H"]["HitRate@12"] - segments[g]["B0"]["HitRate@12"]
                  for g in BANDS}
        decision = recommendation(config, wins=val["wins"], validation_passed=val["validation_passed"],
                                  map_delta_ci=paired["map_delta_ci"],
                                  hit_delta_ci=paired["hit_delta_ci"], group_hit_deltas=deltas)
    result = {
        "split": "test", "status": "scored", "evaluations": 1,
        "start": cutoff.isoformat(), "end_exclusive": end.isoformat(),
        "primary": test["primary"], "secondary": test["secondary"],
        "frozen_sha256": day16.text_digest(REVISION), "policy": lock["policy"]["variant"],
        "eligible": len(eligible), "all_buyers": len(all_buyers),
        "buyers": len(users), "outside_buyers": len(all_buyers) - len(users),
        "overall": overall, "segments": segments, "gpu_check": gpu,
        "inference": lock["inference"], "total_seconds": round(perf_counter() - start, 2),
        "H_minus_B0": paired, "L_minus_B2": secondary, "decision": decision,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, help="Compare an exploratory validation rerun")
    args = parser.parse_args()
    lock = verify_revision()
    probe = json.loads((REPORT / "coverage.json").read_bytes())
    verify_probe(probe)
    if args.probe:
        rerun = json.loads(args.probe.read_bytes())
        verify_probe(rerun)
        for new, old in zip(rerun["weeks"], probe["weeks"], strict=True):
            if any(new[k] != old[k] for k in ("overall", "segments", "changes_vs_H")):
                raise ValueError("The validation probe did not reproduce the published results")
    print("R2 amendment verified |", lock["validation"]["checks"])
    for name, summary in probe["summary"].items():
        print("Validation", name, summary["mean"], summary["checks"])


if __name__ == "__main__":
    main()
