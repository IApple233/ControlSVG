import torch
from torch.utils.checkpoint import checkpoint


def neighbor_ids(targets: torch.Tensor, offset: int = 152072, width: int = 200, radius: int = 5):
    """Return 2D Chebyshev neighborhood token IDs and validity masks for coordinate targets."""
    if radius < 0 or width < 1:
        raise ValueError("radius must be non-negative and width must be positive")
    idx = targets - offset
    if ((idx < 0) | (idx >= width * width)).any():
        raise ValueError("non-coordinate target passed to neighbor_ids")

    d = torch.arange(-radius, radius + 1, device=targets.device)
    dy, dx = torch.meshgrid(d, d, indexing="ij")
    x = idx[:, None] % width + dx.flatten()
    y = idx[:, None] // width + dy.flatten()
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < width)
    ids = offset + y.clamp(0, width - 1) * width + x.clamp(0, width - 1)
    return ids, valid


def _chunk_loss(logits: torch.Tensor, targets: torch.Tensor, offset: int, width: int, radius: int):
    z = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    logz = torch.logsumexp(z, dim=-1)
    ce = logz - z.gather(1, targets[:, None]).squeeze(1)

    is_coord = (targets >= offset) & (targets < offset + width * width)
    if is_coord.any():
        ids, valid = neighbor_ids(targets[is_coord], offset, width, radius)
        near = z[is_coord].gather(1, ids).masked_fill(~valid, -torch.inf)
        ncce = (logz[is_coord] - torch.logsumexp(near, dim=-1)).sum()
    else:
        ncce = z.sum() * 0.0
    return torch.stack((ce.sum(), ncce))


def spatial_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    offset: int = 152072,
    width: int = 200,
    radius: int = 5,
    ce_weight: float = 1.0,
    ncce_weight: float = 1.0,
    chunk_size: int = 128,
    causal_shift: bool = True,
):
    """Spatially aware loss combining token CE and coordinate neighborhood NLL."""
    if ce_weight < 0 or ncce_weight < 0:
        raise ValueError("loss weights must be non-negative")
    if offset < 0 or offset + width * width > logits.shape[-1]:
        raise ValueError("coordinate range exceeds model vocabulary size")

    if causal_shift:
        logits, labels = logits[:, :-1], labels[:, 1:]

    flat_logits = logits.reshape(-1, logits.shape[-1])
    targets = labels.reshape(-1)
    selected = torch.nonzero(targets != -100, as_tuple=False).flatten()
    if selected.numel() == 0:
        raise ValueError("no supervised tokens in batch")

    terms = []
    for indices in selected.split(chunk_size):
        z, y = flat_logits[indices], targets[indices]
        if z.requires_grad:
            part = checkpoint(
                lambda a, b: _chunk_loss(a, b, offset, width, radius),
                z,
                y,
                use_reentrant=False,
            )
        else:
            part = _chunk_loss(z, y, offset, width, radius)
        terms.append(part)

    ce, ncce = torch.stack(terms).sum(0) / selected.numel()
    loss = ce_weight * ce + ncce_weight * ncce
    coord_count = ((targets[selected] >= offset) & (targets[selected] < offset + width * width)).sum()

    return loss, {
        "ce": ce.detach(),
        "ncce": ncce.detach(),
        "supervised_tokens": int(selected.numel()),
        "coordinate_tokens": int(coord_count.item()),
    }
