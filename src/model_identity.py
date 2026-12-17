"""Identify the private Day 14 weights by replaying label-free validation features."""

import hashlib
import json

import duckdb
import lightgbm as lgb

from .candidate_features import FEATURES
from .protocol import load_config
from .ranker import batches, rerank


def model_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def display_counts(db, day12, meta, model, config, *, verify_gpu):
    shown = set()
    repeats = slots = buyers = 0
    top = config["ranking"]["display_k"]
    for batch in batches(db, day12, meta, config, split="validation"):
        _, lists = rerank(batch, model, config["ranker"]["num_threads"], gpu=verify_gpu)
        repeat = batch.features[:, FEATURES.index("repeat_rank")] > 0
        for user, start, n in zip(batch.users, batch.starts, batch.sizes, strict=True):
            positions = slice(start, start + n)
            previous = batch.articles[positions][repeat[positions]]
            items = lists[user][:top]
            shown.update(items)
            repeats += len(set(items).intersection(previous))
            slots += len(items)
            buyers += 1
    return {"buyers": buyers, "shown_slots": slots, "distinct_shown": len(shown),
            "repeat_slots": repeats}


def prepare(day12, day14, output, *, verify_gpu=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    config = load_config()
    audit = json.loads((day12 / "candidate_audit.json").read_bytes())
    comparison = json.loads((day14 / "validation_comparison.json").read_bytes())
    trial = comparison["selection"]["ranker"]
    if trial not in ("L2", "L3"):
        raise ValueError("This notebook expects a model stored in Day 14")
    path = day14 / f"{trial}.txt"
    info = comparison["training"]["trials"][trial]
    if (comparison["lightgbm"] != lgb.__version__ or info["source"] != f"day14/{path.name}"
            or audit["features"] != list(FEATURES) or comparison["features"] != list(FEATURES)
            or audit["settings"] != config["candidate_week"] or comparison["pool"] != "B2"):
        raise ValueError("Model inputs differ from the development run")
    inputs = [w for w in audit["weeks"] if w["split"] == "validation"]
    dates = [d.isoformat() for d in config["calendar"]["validation"]]
    if any([w["week_start"] for w in rows] != dates for rows in (inputs, comparison["weeks"])):
        raise ValueError("Expected only the configured validation dates")
    model = lgb.Booster(model_file=str(path))
    if model.feature_name() != list(FEATURES) or model.current_iteration() != info["trees"]:
        raise ValueError("Model schema or tree count differs")
    device = "cpu"
    if verify_gpu:
        import torch

        device = torch.cuda.get_device_name(0)
    weeks = []
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
        for meta, week in zip(inputs, comparison["weeks"], strict=True):
            counts = display_counts(db, day12, meta, model, config, verify_gpu=verify_gpu)
            if any(week["overall"]["L"][key] != value for key, value in counts.items()):
                raise ValueError("Display counts differ from the selected model")
            weeks.append({"week_start": meta["week_start"], **counts})
    report = {
        "trial": trial, "file": f"hm_day14/{path.name}", "sha256": model_digest(path),
        "bytes": path.stat().st_size, "trees": model.current_iteration(),
        "lightgbm": lgb.__version__, "sort_device": device, "weeks": weeks,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "model_identity.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
