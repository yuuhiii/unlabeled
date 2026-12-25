"""Behaviour numbers of a rollout, read from the stored observations and actions."""

from __future__ import annotations

from typing import Any

import torch

from python.giga_arch import Q_IS_FLIPPING

SPEED_SCALE = 2300.0
OPPONENT_SEAT_TOKENS = (1, 0)
TOKEN_DIM = 24


@torch.no_grad()
def rollout_stats(buf: Any, action_table: torch.Tensor, stride: int = 8) -> dict[str, float]:
    """Averages over every ``stride``-th arena; blue is always the learner."""
    q = buf.q[:, ::stride, 0].float()
    kvp = buf.kvp[:, ::stride, 0].float()
    act = action_table[buf.actions[:, ::stride, 0]]
    speed = q[..., 8:11].norm(dim=-1) * SPEED_SCALE
    ball = kvp[..., 2 * TOKEN_DIM + 5 : 2 * TOKEN_DIM + 8].norm(dim=-1) * SPEED_SCALE
    other = kvp[..., TOKEN_DIM + 5 : TOKEN_DIM + 8].norm(dim=-1) * SPEED_SCALE
    ball_z = (kvp[..., 2 * TOKEN_DIM + 7] + q[..., 7]) * SPEED_SCALE
    airborne = q[..., 22] < 0.5
    named = {
        "speed": speed.mean(), "supersonic_pct": 100.0 * (speed > 2200.0).float().mean(),
        "boost_left": 100.0 * q[..., 20].mean(), "air_pct": 100.0 * airborne.float().mean(),
        "flip_pct": 100.0 * (q[..., Q_IS_FLIPPING] > 0.5).float().mean(),
        "ball_dist": ball.mean(), "opponent_dist": other.mean(),
        "cars_close_pct": 100.0 * (other < 400.0).float().mean(),
        "ball_high_pct": 100.0 * (ball_z > 500.0).float().mean(),
        "hold_boost_pct": 100.0 * act[..., 6].mean(), "hold_jump_pct": 100.0 * act[..., 5].mean(),
        "hold_drift_pct": 100.0 * act[..., 7].mean(),
    }
    return dict(zip(named, torch.stack(list(named.values())).tolist()))


@torch.no_grad()
def goal_split(rewards: torch.Tensor, terminated: torch.Tensor, groups: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Goals blue scored and conceded per arena range, from the raw (not yet zero-sum) rewards."""
    side = torch.sign(rewards[..., 0] - rewards[..., 1]) * (terminated > 0)
    counts = [torch.stack(((side[:, lo:hi] > 0).sum(), (side[:, lo:hi] < 0).sum())) for lo, hi in groups]
    return [(int(a), int(b)) for a, b in torch.stack(counts).tolist()]
