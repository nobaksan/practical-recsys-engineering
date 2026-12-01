import torch


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.nn.functional.normalize(a, dim=-1, eps=eps) @ torch.nn.functional.normalize(b, dim=-1, eps=eps).T


def slot_max(slots: torch.Tensor, item_vecs: torch.Tensor) -> torch.Tensor:
    """slots: (B, S, d), item_vecs: (B, I, d) → score (B, I): max over slots of cos."""
    s = torch.nn.functional.normalize(slots, dim=-1)
    v = torch.nn.functional.normalize(item_vecs, dim=-1)
    return torch.einsum("bsd,bid->bsi", s, v).amax(dim=1)


def interval_slots(hidden: torch.Tensor, mask: torch.Tensor, short: int = 4, mid: int = 16) -> torch.Tensor:
    """hidden: (B, T, d) item-position hidden states (right-aligned seq).
    Returns (B, 3, d): short/mid/long means, as in D-CAMS."""
    B, T, d = hidden.shape
    lens = mask.sum(1).clamp(min=1)
    out = []
    for w in (short, mid, T):
        lo = (T - torch.minimum(lens, torch.tensor(w))).clamp(min=0)
        rng = torch.arange(T).expand(B, T)
        m = (rng >= lo.unsqueeze(1)) & mask
        out.append((hidden * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1))
    return torch.stack(out, dim=1)
