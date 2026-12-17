"""Explain misses using only the two private tables saved by the Day 19 run."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from random import Random
from statistics import fmean

import duckdb

from .protocol import BANDS


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "reports/day-19/metrics.json"
REPORT = ROOT / "reports/day-20/errors.json"
METHODS = ("B0", "B1", "B2", "L", "H")
SOURCES = ("outside_pool", "below_display", "displaced")
SEED, PER_SOURCE = 42, 10


@dataclass
class Review:
    buyer: str
    group: str
    hits: dict
    ap: dict
    recall: dict
    purchased: int
    retrieved: int
    ranks: dict
    replacements: int
    outcome: str


def review_row(row):
    """Use stored hit and recall flags for classification. Check list evidence separately."""
    group = row["recency_group"]
    bought = row["purchased"].split()
    truth = set(bought)
    if group not in BANDS or not truth or len(bought) != len(truth):
        raise ValueError("Invalid group or distinct purchases")
    hits, ap, recall, ranks, displayed = {}, {}, {}, {}, {}
    for name in METHODS:
        items = row[name].split()
        displayed[name] = items
        if len(items) != 12 or len(set(items)) != 12:
            raise ValueError("Expected twelve distinct displayed items")
        positions = [i for i, a in enumerate(items, 1) if a in truth]
        ranks[name] = positions
        hits[name] = row[name + "_hit"]
        ap[name] = row[name + "_ap"]
        recall[name] = row[name + "_recall"]
        n = recall[name] * len(truth)
        if (hits[name] != bool(positions) or bool(positions) != (ap[name] > 0)
                or not 0 <= ap[name] <= 1 or not 0 <= recall[name] <= 1
                or not isclose(n, round(n), abs_tol=1e-10, rel_tol=0) or round(n) < len(positions)):
            raise ValueError("Saved scores and review evidence disagree")
    if not recall["B2"] == recall["L"] == recall["H"]:
        raise ValueError("Expected an unchanged B2 candidate pool")
    original, revised = displayed["L"], displayed["H"]
    replaced = len(set(revised) - set(original))
    if replaced > 2 or revised[:10] != original[:10]:
        raise ValueError("Unexpected R2 slot changes")
    retrieved = round(recall["B2"] * len(truth))
    if hits["H"]:
        outcome = "hit"
    elif not retrieved:
        outcome = "outside_pool"
    elif hits["L"]:
        outcome = "displaced"
    else:
        outcome = "below_display"
    return Review(row["customer_id"], group, hits, ap, recall, len(truth), retrieved, ranks,
                  replaced, outcome)


def read_saved(source):
    with duckdb.connect(config={"threads": 2}) as db:
        counts = []
        for table in ("scores", "review"):
            db.read_parquet(str(source / f"{table}.parquet")).create_view(table)
            n, unique = db.execute(
                f"SELECT count(*), count(DISTINCT customer_id) FROM {table}").fetchone()
            if n != unique or not n:
                raise ValueError("Duplicate or missing buyer key")
            counts.append(n)
        data = db.execute("""
            SELECT * FROM scores JOIN review USING (customer_id) ORDER BY customer_id
        """)
        columns = [d[0] for d in data.description]
        records = []
        while batch := data.fetchmany(2048):
            for values in batch:
                if any(v is None for v in values):
                    raise ValueError("Null in saved review")
                records.append(review_row(dict(zip(columns, values, strict=True))))
        if counts != [len(records)] * 2:
            raise ValueError("Saved buyer keys differ")
        return records


def check_saved(records, reference):
    """Reconcile saved scores to the published means without fitting or scoring a model."""
    if (reference["split"] != "test" or reference["status"] != "scored"
            or reference["evaluations"] != 1 or reference["policy"] != "R2"):
        raise ValueError("Expected the saved R2 result")
    for group in ("all", *BANDS):
        rows = records if group == "all" else [r for r in records if r.group == group]
        ref = reference["overall"] if group == "all" else reference["segments"][group]
        if len(rows) != (reference["buyers"] if group == "all" else ref["buyers"]) or not rows:
            raise ValueError("Saved group size differs from Day 19")
        for m in METHODS:
            for field, metric in (("ap", "MAP@12"), ("hits", "HitRate@12"), ("recall", "Recall@200")):
                mean = fmean(getattr(r, field)[m] for r in rows)
                if not isclose(mean, ref[m][metric], abs_tol=1e-12, rel_tol=0):
                    raise ValueError("Saved score means differ from Day 19")


def select_cases(records):
    rng = Random(SEED)
    cases = []
    for source in SOURCES:
        pool = sorted((r for r in records if r.outcome == source), key=lambda r: r.buyer)
        if len(pool) < PER_SOURCE:
            raise ValueError("Insufficient distinct misses in a review stratum")
        cases.extend(rng.sample(pool, PER_SOURCE))
    if len({r.buyer for r in cases}) != len(cases):
        raise ValueError("A buyer was sampled more than once")
    return cases


def describe_misses(rows):
    return {
        "buyers": len(rows),
        "multi_item": sum(r.purchased > 1 for r in rows),
        "changed_sets": sum(r.replacements > 0 for r in rows),
        "b0_hit": sum(r.hits["B0"] for r in rows),
        "b1_hit": sum(r.hits["B1"] for r in rows),
        "b2_hit": sum(r.hits["B2"] for r in rows),
        "l_hit": sum(r.hits["L"] for r in rows),
    }


def summarize(rows):
    def pair(name):
        return {
            "both_hit": sum(r.hits["H"] and r.hits[name] for r in rows),
            "gained": sum(r.hits["H"] and not r.hits[name] for r in rows),
            "lost": sum(not r.hits["H"] and r.hits[name] for r in rows),
            "both_miss": sum(not r.hits["H"] and not r.hits[name] for r in rows),
        }

    return {
        "buyers": len(rows), "r2_hit": sum(r.hits["H"] for r in rows),
        "vs_B0": pair("B0"), "vs_L": pair("L"),
        "misses": {k: describe_misses([r for r in rows if r.outcome == k]) for k in SOURCES},
    }


def check_cuda(records):
    """Independently count outcomes from the saved scores on CUDA by band and B0 hit."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Enable the GPU accelerator")
    device = torch.device("cuda")
    flags = torch.tensor([[r.hits["H"], r.recall["B2"] > 0, r.hits["L"], r.hits["B0"]]
                          for r in records], dtype=torch.bool, device=device)
    h, retrieved, learned, baseline = flags.T
    bands = torch.tensor([BANDS.index(r.group) for r in records], device=device)
    # Codes 0 to 3 denote outside, below, displaced and hit.
    code = torch.where(h, 3, retrieved.long() + learned.long())
    bins = torch.bincount(bands * 8 + code * 2 + baseline.long(), minlength=len(BANDS) * 8)
    expected = Counter((r.group, r.outcome, r.hits["B0"]) for r in records)
    if bins.tolist() != [expected[g, k, b] for g in BANDS for k in (*SOURCES, "hit")
                         for b in (False, True)]:
        raise ValueError("GPU and CPU error breakdowns differ")
    return {"device": torch.cuda.get_device_name(device), "buyers": len(records),
            "cells": bins.numel()}


def private_review(cases):
    """Write one explanation per case with no customer or article identifiers."""
    lines = ["# Day 20 · Private case notes", "",
             "The case numbers follow sampling order. A dash indicates no top-12 match.", ""]
    for i, r in enumerate(cases, 1):
        if r.outcome == "outside_pool":
            finding = "No purchased item entered B2. Reordering this pool cannot recover a match."
        elif r.outcome == "below_display":
            finding = "B2 retrieved a purchase. Both L3 and R2 left all matches below position 12."
        else:
            finding = "R2 displaced the last L3 match when protecting past purchases."
        if r.hits["B0"]:
            finding += " The bestseller list matched a purchase that R2 missed."
        if r.hits["B2"]:
            finding += " B2's original top 12 contained a match."
        hits = " · ".join(f"{m} {', '.join(map(str, r.ranks[m])) or '-'}" for m in METHODS)
        lines += [f"## Case {i:02d} · {r.outcome}", "",
                  f"Last purchase {r.group} days ago. B2 retrieved {r.retrieved} of "
                  f"{r.purchased} distinct purchases. R2 replaced {r.replacements} displayed items.",
                  "", f"Matching ranks by method — {hits}", "", finding, ""]
    return "\n".join(lines)


def prepare(day19_test, output, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    reference = json.loads(METRICS.read_bytes())
    if json.loads((day19_test / "metrics.json").read_bytes()) != reference:
        raise ValueError("Wrong private run")
    records = read_saved(day19_test)
    check_saved(records, reference)
    cases = select_cases(records)
    report = {
        "source": "saved_day19_R2", "source_sha256": digest(), "seed": SEED,
        "sample_per_source": PER_SOURCE,
        "sample": {k: describe_misses([r for r in cases if r.outcome == k]) for k in SOURCES},
        "overall": summarize(records),
        "groups": {g: summarize([r for r in records if r.group == g]) for g in BANDS},
        "gpu_check": check_cuda(records) if verify_gpu else None,
    }
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    (output / "case_review.md").write_text(private_review(cases), encoding="utf-8")
    (output / "errors.json").write_text(payload, encoding="utf-8")
    return report


def digest():
    return hashlib.sha256(METRICS.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
