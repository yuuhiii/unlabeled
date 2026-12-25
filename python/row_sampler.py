"""Spend policy gradient time on the rows that matter without biasing the gradient."""

from __future__ import annotations

import torch

BISECTIONS = 24
PROBE_ROWS = 1 << 16


def keep_probability(size: torch.Tensor, share: float, floor: float) -> torch.Tensor:
    """Chance per row, proportional to ``size``, clipped to ``[floor, 1]`` and averaging ``share``."""
    if not 0.0 < floor <= share <= 1.0:
        raise ValueError(f"need 0 < floor <= share <= 1, got floor={floor} share={share}")
    stride = max(1, size.numel() // PROBE_ROWS)
    probe = size[::stride]
    lo = torch.zeros((), device=size.device)
    hi = 1.0 / probe.mean().clamp_min(1e-12) * (share / floor + 1.0)
    hi = torch.maximum(hi, 1.0 / probe.clamp_min(1e-12).quantile(0.01))
    for _ in range(BISECTIONS):
        mid = 0.5 * (lo + hi)
        low = (probe * mid).clamp(floor, 1.0).mean() < share
        lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
    return (size * hi).clamp(floor, 1.0)


def sample_rows(
    adv: torch.Tensor, valid: torch.Tensor | None, share: float, floor: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(rows, adv_scaled)``: kept rows, and advantages scaled so their mean gradient is unbiased."""
    prob = keep_probability(adv.abs() if valid is None else adv[valid].abs(), share, floor)
    kept = (torch.rand_like(prob) < prob).nonzero().squeeze(-1)
    scale = kept.numel() / prob.numel() / prob
    if valid is None:
        return kept, adv * scale
    scaled = adv.clone()
    scaled[valid] = adv[valid] * scale
    return valid[kept], scaled
