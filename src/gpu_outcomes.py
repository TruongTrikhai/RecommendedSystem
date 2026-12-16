"""Rebuild seven-day labels on CUDA directly from the development events."""


def verify_outcomes(db, weeks):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The Kaggle audit requires CUDA")
    device = torch.device("cuda", torch.cuda.current_device())

    def tensor(values):
        return torch.as_tensor(values, dtype=torch.int64, device=device)

    # Dense keys avoid hash collisions and preserve the original string IDs in Parquet.
    db.execute("""
        CREATE TEMP TABLE audit_users AS
        SELECT customer_id, (row_number() OVER () - 1)::INTEGER AS uid FROM (
            SELECT customer_id FROM transactions UNION SELECT customer_id FROM cohort
        );
        CREATE TEMP TABLE audit_items AS
        SELECT article_id, (row_number() OVER () - 1)::INTEGER AS aid
        FROM (SELECT DISTINCT article_id FROM transactions);
    """)
    users = db.execute("SELECT count(*) FROM audit_users").fetchone()[0]
    width = db.execute("SELECT count(*) FROM audit_items").fetchone()[0]
    origin = weeks[0][0]
    data = db.execute("""
        SELECT uid, aid, t_dat - ?::DATE AS day_index FROM transactions
        JOIN audit_users USING (customer_id) JOIN audit_items USING (article_id)
    """, [origin]).fetchnumpy()
    who = tensor(data["uid"])
    keys = who * width + tensor(data["aid"])
    when = tensor(data["day_index"])
    matched_rows = matched_items = 0
    for history, start, end, _ in weeks:
        prior = (when >= (history - origin).days) & (when < (start - origin).days)
        future = (when >= (start - origin).days) & (when < (end - origin).days)
        eligible = torch.bincount(who[prior], minlength=users) > 0
        ids = torch.nonzero(eligible, as_tuple=True)[0]
        labels, counts = torch.unique(
            keys[future & eligible[who]], sorted=True, return_counts=True
        )
        # Search a sorted set of past customer–article pairs, with an end sentinel.
        old = torch.cat((torch.unique(keys[prior], sorted=True), keys.new_tensor([users * width])))
        repeats = old[torch.searchsorted(old, labels)] == labels
        buyers = labels // width
        totals = torch.bincount(buyers, minlength=users)[ids]
        repeated = torch.bincount(buyers[repeats], minlength=users)[ids]

        items = db.execute("""
            SELECT uid, aid, is_repeat, purchase_rows FROM weekly_items
            JOIN audit_users USING (customer_id) JOIN audit_items USING (article_id)
            WHERE week_start = ? ORDER BY uid, aid
        """, [start]).fetchnumpy()
        if not (
            torch.equal(labels, tensor(items["uid"]) * width + tensor(items["aid"]))
            and torch.equal(repeats, tensor(items["is_repeat"]).bool())
            and torch.equal(counts, tensor(items["purchase_rows"]))
        ):
            raise ValueError(f"Item labels differ on {start}")
        outcomes = db.execute("""
            SELECT uid, bought_7d, items_7d, repeat_items_7d, new_items_7d
            FROM weekly_outcomes JOIN audit_users USING (customer_id)
            WHERE week_start = ? ORDER BY uid
        """, [start]).fetchnumpy()
        if not (
            torch.equal(ids, tensor(outcomes["uid"]))
            and torch.equal(totals > 0, tensor(outcomes["bought_7d"]).bool())
            and torch.equal(totals, tensor(outcomes["items_7d"]))
            and torch.equal(repeated, tensor(outcomes["repeat_items_7d"]))
            and torch.equal(totals - repeated, tensor(outcomes["new_items_7d"]))
        ):
            raise ValueError(f"Customer outcomes differ on {start}")
        matched_rows += ids.numel()
        matched_items += labels.numel()
    return {
        "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "matched_customer_weeks": matched_rows, "matched_item_labels": matched_items,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
    }
