"""Penalty for rapid control switches (left/right steering wobble), from the action table.

Each step a car pays ``sum_c weight_c * |control_c(now) - control_c(previous step)|`` over
the analog channels, so a full left-to-right flip (|1 - -1| = 2) costs the most and small
corrections little. The first step of an episode is free: there is no previous action.
"""
from __future__ import annotations

from typing import Any

import torch

# Column order of the rocketsim_cuda action table (rsc controls).
CHANNELS = {"throttle": 0, "steer": 1, "pitch": 2, "yaw": 3, "roll": 4}


class ActionSmoothness:
    def __init__(self, table: torch.Tensor, weights: dict[str, float]):
        unknown = set(weights) - set(CHANNELS)
        if unknown:
            raise ValueError(f"action_smoothness: unknown channels {sorted(unknown)} (use {sorted(CHANNELS)})")
        cols = [CHANNELS[c] for c in weights]
        self.table = table[:, cols].float()                                  # [rows, C]
        self.weights = torch.tensor(list(weights.values()), dtype=torch.float32, device=table.device)
        self.steer_col = list(weights).index("steer") if "steer" in weights else None
        self._prev: torch.Tensor | None = None                               # [N, 2] action indices
        self._valid: torch.Tensor | None = None                              # [N] has a previous action
        self._steer_sum = torch.zeros((), device=table.device)
        self._count = 0

    @staticmethod
    def from_config(cfg: dict[str, Any], table: torch.Tensor) -> "ActionSmoothness | None":
        weights = {k: float(v) for k, v in (cfg.get("action_smoothness") or {}).items() if float(v) != 0.0}
        return ActionSmoothness(table, weights) if weights else None

    def penalty(self, actions: torch.Tensor) -> torch.Tensor:
        """-> [N, 2] reward (<= 0) for these actions given the previous step's."""
        cur = self.table[actions.long()]                                     # [N, 2, C]
        if self._prev is None or self._prev.shape != actions.shape:
            self._prev = actions.clone()
            self._valid = torch.zeros(actions.shape[0], dtype=torch.bool, device=actions.device)
        change = (cur - self.table[self._prev.long()]).abs() * self._valid.view(-1, 1, 1)
        if self.steer_col is not None:
            self._steer_sum += change[..., self.steer_col].mean()
            self._count += 1
        self._prev.copy_(actions)
        return -(change * self.weights).sum(-1)

    def end_step(self, done: torch.Tensor) -> None:
        """Episodes that just ended restart without a previous action."""
        if self._valid is not None:
            self._valid = ~done.bool()

    def pop_mean_steer_change(self) -> float | None:
        """Mean |steer change| per car-step since the last call (one host sync)."""
        if self._count == 0:
            return None
        v = float(self._steer_sum) / self._count
        self._steer_sum.zero_()
        self._count = 0
        return v
