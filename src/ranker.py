"""Load complete buyer–week groups and fit a single B2 reranker."""

from dataclasses import dataclass
from datetime import date

import lightgbm as lgb
import numpy as np

from .candidate_features import FEATURES
from .protocol import window


@dataclass
class Batch:
    users: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray
    articles: np.ndarray
    features: np.ndarray
    target: np.ndarray | None


def read_batch(db, path, cutoff, k, *, training):
    """A Day 12 partition has one week and no partial buyer lists."""
    columns = ["week_start", "customer_id", "article_id", "b2_rank", *FEATURES]
    if training:
        columns.append("target")
    data = (db.read_parquet(str(path)).project(", ".join(columns))
            .order("customer_id, b2_rank").fetchnumpy())
    if any(np.ma.is_masked(v) for v in data.values()):
        raise ValueError("Missing candidate values")
    ids = data["customer_id"]
    if not len(ids) or not np.all(data["week_start"] == np.datetime64(cutoff)):
        raise ValueError("Missing rows or incorrect prediction week")
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(ids)])
    ranks = np.arange(1, len(ids) + 1) - np.repeat(starts, sizes)
    if sizes.max() > k or not np.array_equal(ranks, data["b2_rank"]):
        raise ValueError("Expected consecutive B2 positions within budget")
    articles = data["article_id"]
    if any(len(set(articles[s:s+n])) != n for s, n in zip(starts, sizes, strict=True)):
        raise ValueError("Duplicate article within a buyer-week")
    features = np.column_stack([data[key] for key in FEATURES]).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite candidate feature")
    return Batch(ids[starts], starts, sizes, articles, features, data.get("target"))


def batches(db, root, meta, config, *, split):
    """Check the partition manifest and reject overlapping or incomplete groups."""
    cutoff = date.fromisoformat(meta["week_start"])
    cal = config["calendar"]
    if (split not in ("train", "validation") or meta["split"] != split
            or cutoff not in cal[split] or window(cutoff, cal)[2] > cal["holdout"]):
        raise ValueError("Unexpected candidate split or date")
    folder = root / "candidate_week" / split / cutoff.isoformat()
    paths = sorted(folder.glob("part-*.parquet"))
    if not paths or [p.name for p in paths] != [
        f"part-{i:04d}.parquet" for i in range(meta["parts"])
    ]:
        raise ValueError("Missing or extra candidate partitions")
    last = None
    rows = groups = 0
    for path in paths:
        batch = read_batch(db, path, cutoff, config["ranking"]["candidate_k"],
                           training=split == "train")
        if last is not None and batch.users[0] <= last:
            raise ValueError("Buyer groups overlap across partitions")
        last = batch.users[-1]
        rows += len(batch.articles)
        groups += len(batch.users)
        yield batch
    if (rows, groups) != (meta["rows"], meta["buyers"]):
        raise ValueError("Incomplete candidate week")


def mixed_groups(batch):
    """Keep all rows of a group iff at least one positive–negative pair exists."""
    y = batch.target
    if y is None or not np.logical_or(y == 0, y == 1).all():
        raise ValueError("Expected binary training labels")
    positives = np.add.reduceat(y, batch.starts)
    keep = (positives > 0) & (positives < batch.sizes)
    return keep, positives


def training_data(db, root, weeks, config):
    if [w["week_start"] for w in weeks] != [d.isoformat() for d in config["calendar"]["train"]]:
        raise ValueError("Expected each training week exactly once")
    features, targets, sizes, stats = [], [], [], []
    for meta in weeks:
        summary = dict(week_start=meta["week_start"], groups=0, rows=0, positive_rows=0,
                       all_negative=0, all_positive=0)
        for batch in batches(db, root, meta, config, split="train"):
            keep, positives = mixed_groups(batch)
            mask = np.repeat(keep, batch.sizes)
            features.append(batch.features[mask])
            targets.append(batch.target[mask])
            sizes.append(batch.sizes[keep])
            summary["groups"] += int(keep.sum())
            summary["rows"] += int(mask.sum())
            summary["positive_rows"] += int(positives[keep].sum())
            summary["all_negative"] += int((positives == 0).sum())
            summary["all_positive"] += int((positives == batch.sizes).sum())
        for key, field in (("groups", "mixed_groups"), ("all_negative", "zero_hit_groups"),
                           ("all_positive", "all_positive_groups")):
            if summary[key] != meta[field]:
                raise ValueError("Group counts disagree with Day 12")
        stats.append(summary)
        print("Train", summary, flush=True)
    group = np.concatenate(sizes).astype(np.int32)
    if not len(group):
        raise ValueError("No mixed training groups")
    return np.concatenate(features), np.concatenate(targets), group, stats


def project_features(matrix, names):
    """Use the same ordered feature projection for training and inference."""
    names = tuple(names)
    if (matrix.shape[1] != len(FEATURES) or not names or len(set(names)) != len(names)
            or not set(names).issubset(FEATURES)):
        raise ValueError("Invalid ranker feature projection")
    if names == FEATURES:
        return matrix
    return np.take(matrix, [FEATURES.index(name) for name in names], axis=1)


def fit(features, target, group, settings, *, gpu=False, feature_names=FEATURES):
    """Fixed boosting budget. Validation is never passed to the learner."""
    params = dict(settings)
    rounds = params.pop("rounds")
    params.update(objective="lambdarank", label_gain=[0, 1], metric="None", verbosity=-1)

    def train():
        dataset = lgb.Dataset(features, label=target, group=group, feature_name=list(feature_names))
        return lgb.train(params, dataset, num_boost_round=rounds)

    fallback = None
    if gpu:
        params.update(device_type="gpu", gpu_use_dp=True)
        try:
            return train(), params, fallback
        except lgb.basic.LightGBMError as exc:
            # CUDA for PyTorch does not guarantee an OpenCL runtime for LightGBM.
            if not any(msg in str(exc) for msg in (
                "No OpenCL device found", "GPU Tree Learner was not enabled", "CL_PLATFORM_NOT_FOUND",
            )):
                raise
            fallback = "LightGBM GPU learner or OpenCL device unavailable"
            params.pop("gpu_use_dp")
    params.update(device_type="cpu", deterministic=True, force_col_wise=True)
    return train(), params, fallback


def rerank(batch, model, threads, *, gpu=False, feature_names=FEATURES):
    """Stable descending model score, then original B2 position. No labels required."""
    scores = model.predict(project_features(batch.features, feature_names), num_threads=threads)
    if scores.shape != (len(batch.articles),) or not np.isfinite(scores).all():
        raise ValueError("Expected a finite score for every candidate")
    # Pad only the scores. In a short list, padding must sort after every real item.
    width = int(batch.sizes.max())
    matrix = np.full((len(batch.users), width), -np.inf)
    matrix[np.arange(width) < batch.sizes[:, None]] = scores
    if gpu:
        import torch

        order = torch.as_tensor(matrix, device="cuda").argsort(
            dim=1, descending=True, stable=True
        ).cpu().numpy()
    else:
        order = np.argsort(-matrix, axis=1, kind="stable")
    baseline, learned = {}, {}
    for user, start, size, idx in zip(batch.users, batch.starts, batch.sizes, order, strict=True):
        items = batch.articles[start:start+size]
        baseline[user] = items.tolist()
        learned[user] = items[idx[:size]].tolist()
        if set(baseline[user]) != set(learned[user]):
            raise ValueError("Reranking changed the candidate pool")
    return baseline, learned
