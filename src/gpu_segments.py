"""Check DuckDB segment counts by reconstructing day offsets on CUDA."""

from datetime import date


def verify_segments(db, rows, weeks):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the segment audit")
    device = torch.device("cuda", torch.cuda.current_device())
    boundaries = torch.tensor([7, 30], device=device)
    matched = 0
    for start, _ in weeks:
        # Recompute recency and buyer status independently of the SQL inputs.
        values = db.execute("""
            SELECT last_purchase_date - DATE '1970-01-01' AS last_day,
                   items_7d, repeat_items_7d
            FROM weekly_outcomes WHERE week_start = ?
        """, [start]).fetchnumpy()

        def column(key):
            return torch.as_tensor(values[key], dtype=torch.int64, device=device)

        days = (start - date(1970, 1, 1)).days - column("last_day")
        band = torch.bucketize(days, boundaries, right=False)
        items = column("items_7d")
        repeat = column("repeat_items_7d")
        counts = torch.stack((
            torch.ones_like(items), (items > 0).long(), (items == 0).long(),
            items, repeat, items - repeat,
        ), dim=1)
        totals = torch.zeros((3, 6), dtype=torch.int64, device=device)
        totals.index_add_(0, band, counts)
        expected = [
            [r["eligible"], r["buyers"], r["non_buyers"], r["distinct_items"],
             r["repeat_items"], r["new_items"]]
            for r in rows if r["week_start"] == start.isoformat()
        ]
        if totals.tolist() != expected:
            raise ValueError(f"CUDA and SQL segment counts differ for {start}")
        matched += days.numel()
    return {
        "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "input_customer_weeks": matched,
        "matched_segments": len(rows),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
    }
