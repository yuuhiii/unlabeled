"""Skip rollout rows whose advantage is too small to move the networks."""

from __future__ import annotations

import torch

PEAK_DECAY = 0.75


class AdvantageFilter:
    """Keep rows with ``|advantage|`` above a share of its running peak.

    The rule from Gigaflow (arXiv 2502.03349): rows near zero advantage carry
    almost no gradient, so the time goes to the rows that do.
    """

    def __init__(self, peak_share: float) -> None:
        if not 0.0 < peak_share < 1.0:
            raise ValueError(f"peak_share must be between 0 and 1, got {peak_share}")
        self.peak_share = peak_share
        self.kept_share = 1.0
        self._peak: torch.Tensor | None = None

    def select(self, adv: torch.Tensor, valid: torch.Tensor | None, min_rows: int) -> torch.Tensor:
        """Row indices to train on: at least ``min_rows`` whenever that many are valid."""
        size = (adv if valid is None else adv[valid]).abs()
        peak = size.max()
        self._peak = peak if self._peak is None else torch.lerp(peak, self._peak, PEAK_DECAY)
        kept = (size >= self.peak_share * self._peak).nonzero().squeeze(-1)
        floor = min(min_rows, size.numel())
        if kept.numel() < floor:
            kept = size.topk(floor, sorted=False).indices
        self.kept_share = kept.numel() / size.numel()
        return kept if valid is None else valid[kept]
