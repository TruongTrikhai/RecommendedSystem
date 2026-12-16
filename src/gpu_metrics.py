"""Recompute AP, recall and hit indicators from ranked IDs on Kaggle CUDA."""


def verify_scores(labels, rankings, scores, display_k, candidate_k):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Enable CUDA to verify the baseline scores")
    device = torch.device("cuda", torch.cuda.current_device())
    users = list(labels)
    if scores.keys() != labels.keys():
        raise ValueError("Expected a score for every eligible buyer")
    # Only purchased items can match. Reserve 0 for other candidates and -1 for label padding.
    ids = {item: i for i, item in enumerate({x for items in labels.values() for x in items}, 1)}
    positions = torch.arange(1, display_k + 1, dtype=torch.float64, device=device)
    for start in range(0, len(users), 2048):
        batch = users[start:start + 2048]
        width = max(len(labels[u]) for u in batch)
        targets = torch.tensor([
            [ids[i] for i in labels[u]] + [-1] * (width - len(labels[u])) for u in batch
        ], dtype=torch.int32, device=device)
        predictions = torch.tensor([
            [ids.get(i, 0) for i in rankings[u][:candidate_k]]
            + [0] * (candidate_k - len(rankings[u])) for u in batch
        ], dtype=torch.int32, device=device)
        matched = (predictions[:, :, None] == targets[:, None, :]).any(dim=2)
        visible = matched[:, :display_k]
        sizes = (targets > 0).sum(dim=1).double()
        precision = visible.cumsum(dim=1) / positions
        ap = (precision * visible).sum(dim=1) / sizes.clamp(max=display_k)
        recall = matched.sum(dim=1) / sizes
        actual = torch.stack((ap, recall, visible.any(dim=1).double()), dim=1)
        expected = torch.tensor([
            [scores[u].ap, scores[u].recall, scores[u].hit] for u in batch
        ], dtype=torch.float64, device=device)
        if not torch.allclose(actual, expected, atol=1e-12, rtol=0):
            raise ValueError("CUDA disagrees with the weekly scorer")
    return {"device": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
            "verified_buyers": len(users)}
