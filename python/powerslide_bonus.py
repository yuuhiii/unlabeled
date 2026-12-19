"""Temporary bonus for powerslide turns toward the ball, fading to zero.

Each step a car gets ``weight * clamp(angle_drop / 0.3 rad, -1, 1)`` while it holds
handbrake on the ground above ``min_speed`` with the ball more than ``min_angle`` off its
nose. ``angle_drop`` is signed, so a full handbrake circle nets about zero; turning away
under handbrake costs what turning toward pays. The weight fades linearly from
``fade_start`` to ``fade_end`` (absolute update numbers, so a resume keeps the schedule),
long enough to discover slides; afterwards speed_toward_ball and winning keep them :3
"""
from __future__ import annotations

from typing import Any

import torch

from python.rewards.state import StateView

HANDBRAKE_COL = 7
FULL_DROP_RAD = 0.3


def _flat_angle(fwd: torch.Tensor, to_ball: torch.Tensor) -> torch.Tensor:
    """Unsigned angle in the ground plane between the nose and the ball, [N, 2]."""
    cross = fwd[..., 0] * to_ball[..., 1] - fwd[..., 1] * to_ball[..., 0]
    dot = fwd[..., 0] * to_ball[..., 0] + fwd[..., 1] * to_ball[..., 1]
    return torch.atan2(cross, dot).abs()


class PowerslideBonus:
    def __init__(self, table: torch.Tensor, weight: float, fade_start: int, fade_end: int,
                 min_speed: float = 800.0, min_angle_deg: float = 30.0):
        if fade_end <= fade_start:
            raise ValueError("powerslide_bonus: fade_end must be after fade_start")
        self.handbrake = table[:, HANDBRAKE_COL].float() > 0.5             # [rows]
        self.weight, self.fade_start, self.fade_end = weight, fade_start, fade_end
        self.min_speed = min_speed
        self.min_angle = torch.deg2rad(torch.tensor(min_angle_deg)).item()
        self.scale = 1.0
        self._sum = torch.zeros((), device=table.device)
        self._count = 0

    @staticmethod
    def from_config(cfg: dict[str, Any], table: torch.Tensor) -> "PowerslideBonus | None":
        c = cfg.get("powerslide_bonus") or {}
        if float(c.get("weight", 0.0)) == 0.0:
            return None
        return PowerslideBonus(table, float(c["weight"]), int(c["fade_start"]), int(c["fade_end"]),
                               float(c.get("min_speed", 800.0)), float(c.get("min_angle_deg", 30.0)))

    def set_update(self, update: int) -> None:
        span = self.fade_end - self.fade_start
        self.scale = min(1.0, max(0.0, (self.fade_end - update) / span))

    def bonus(self, actions: torch.Tensor, prev: torch.Tensor, cur: torch.Tensor,
              done: torch.Tensor) -> torch.Tensor:
        """-> [N, 2] reward for the step prev -> cur taken with these actions."""
        if self.scale == 0.0:
            return torch.zeros(actions.shape, device=prev.device)
        p, c = StateView.of(prev), StateView.of(cur)
        a0 = _flat_angle(p.car.forward, p.ball_pos - p.car.pos)
        a1 = _flat_angle(c.car.forward, c.ball_pos - c.car.pos)
        speed = torch.linalg.vector_norm(p.car.vel[..., :2], dim=-1)
        live = (self.handbrake[actions.long()] & (p.car.on_ground > 0.5) & (speed > self.min_speed)
                & (torch.maximum(a0, a1) > self.min_angle) & ~done.bool().unsqueeze(-1))
        r = (self.weight * self.scale) * ((a0 - a1) / FULL_DROP_RAD).clamp(-1.0, 1.0) * live
        self._sum += r[:, 0].mean()
        self._count += 1
        return r

    def pop_mean(self) -> float | None:
        """Mean learner bonus per step since the last call (one host sync)."""
        if self._count == 0:
            return None
        v = float(self._sum) / self._count
        self._sum.zero_()
        self._count = 0
        return v
