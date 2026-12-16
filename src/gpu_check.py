"""Independently reconstruct eligibility, frequency and recency on a Kaggle GPU."""

from datetime import timedelta


def verify_customer_weeks(db, starts, days):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run. Enable a Kaggle GPU accelerator.")
    # The audit runs in a fresh process. Initialize CUDA before querying its allocator.
    device = torch.device("cuda", torch.cuda.current_device())
    # The temporary key is only for aligning checks, never a model feature.
    db.execute("""
        CREATE TEMP TABLE audit_ids AS
        SELECT customer_id, (row_number() OVER () - 1)::INTEGER AS idx
        FROM (SELECT DISTINCT customer_id FROM transactions)
    """)
    first = starts[0] - timedelta(days=days)
    width = (starts[-1] - first).days
    size = db.execute("SELECT count(*) FROM audit_ids").fetchone()[0]
    events = db.execute(
        """SELECT idx, t_dat - ?::DATE AS offset_day
           FROM transactions JOIN audit_ids USING (customer_id) WHERE t_dat >= ?""",
        [first, first],
    ).fetchnumpy()

    def tensor(values):
        return torch.as_tensor(values, dtype=torch.int64, device=device)

    # Count raw events per customer-day on CUDA, then collapse same-day repeats.
    keys = tensor(events["idx"]) * width + tensor(events["offset_day"])
    counts = torch.zeros(size * width, dtype=torch.int32, device=device)
    counts.scatter_add_(0, keys, torch.ones_like(keys, dtype=torch.int32))
    active = counts.view(size, width) > 0
    del counts, keys
    checked = 0
    for start in starts:
        stop = (start - first).days
        history = active[:, stop - days:stop]
        frequency = history.sum(dim=1)
        ids = torch.nonzero(frequency, as_tuple=True)[0]
        recency = history.flip(1).int().argmax(dim=1) + 1
        expected = db.execute(
            """SELECT idx, purchase_days, recency_days
               FROM customer_week JOIN audit_ids USING (customer_id)
               WHERE week_start = ? ORDER BY idx""",
            [start],
        ).fetchnumpy()
        if not (
            torch.equal(ids, tensor(expected["idx"]))
            and torch.equal(frequency[ids], tensor(expected["purchase_days"]))
            and torch.equal(recency[ids], tensor(expected["recency_days"]))
        ):
            raise ValueError(f"CUDA and DuckDB disagree for {start}")
        checked += ids.numel()
    return {
        "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "matched_customer_weeks": checked,
    }
