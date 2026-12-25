"""Behaviour numbers of a rollout, read from the stored observations and actions."""

from __future__ import annotations

from typing import Any

import torch

from python.giga_arch import DEMOED, Q_IS_FLIPPING

SPEED_SCALE = 2300.0
OPPONENT_SEAT_TOKENS = (1, 0)
TOKEN_DIM = 24
SUPERSONIC = 2200.0
BALL_AT_REST = 50.0
THREAT_RANGE, THREAT_MISS, THREAT_SECONDS = 2500.0, 180.0, 1.0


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
    ball_speed = kvp[..., 2 * TOKEN_DIM + 8 : 2 * TOKEN_DIM + 11].norm(dim=-1) * SPEED_SCALE
    airborne = q[..., 22] < 0.5
    named = {
        "speed": speed.mean(), "supersonic_pct": 100.0 * (speed > 2200.0).float().mean(),
        "boost_left": 100.0 * q[..., 20].mean(), "air_pct": 100.0 * airborne.float().mean(),
        "flip_pct": 100.0 * (q[..., Q_IS_FLIPPING] > 0.5).float().mean(),
        "ball_dist": ball.mean(), "opponent_dist": other.mean(),
        "cars_close_pct": 100.0 * (other < 400.0).float().mean(),
        "ball_high_pct": 100.0 * (ball_z > 500.0).float().mean(),
        "ball_idle_pct": 100.0 * (ball_speed < BALL_AT_REST).float().mean(),
        "hold_boost_pct": 100.0 * act[..., 6].mean(), "hold_jump_pct": 100.0 * act[..., 5].mean(),
        "powerslide_pct": 100.0 * (act[..., 7] * ~airborne).sum() / (~airborne).sum().clamp(min=1),
    }
    return dict(zip(named, torch.stack(list(named.values())).tolist()))


@torch.no_grad()
def goal_split(rewards: torch.Tensor, terminated: torch.Tensor, groups: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Goals blue scored and conceded per arena range, from the raw (not yet zero-sum) rewards."""
    side = torch.sign(rewards[..., 0] - rewards[..., 1]) * (terminated > 0)
    counts = [torch.stack(((side[:, lo:hi] > 0).sum(), (side[:, lo:hi] < 0).sum())) for lo, hi in groups]
    return [(int(a), int(b)) for a, b in torch.stack(counts).tolist()]


def demo_threats(q: torch.Tensor) -> torch.Tensor:
    """``[T, N, 2]``: the rival is supersonic and on course to run this seat over within a second."""
    turn = torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0]], device=q.device)
    pos, vel = (q[..., i : i + 3].float() * turn * SPEED_SCALE for i in (5, 8))
    alive = q[..., DEMOED] <= 0.0
    gap, closing = pos.flip(2) - pos, vel.flip(2) - vel
    when = (-(gap * closing).sum(-1) / closing.square().sum(-1).clamp(min=1.0)).clamp(0.0, THREAT_SECONDS)
    miss = (gap + closing * when[..., None]).norm(dim=-1)
    fast = vel.norm(dim=-1).flip(2) >= SUPERSONIC
    return fast & alive.all(-1, keepdim=True) & (when > 0.0) & (miss < THREAT_MISS) & (gap.norm(dim=-1) < THREAT_RANGE)


@torch.no_grad()
def demo_stats(q: torch.Tensor, step_seconds: float) -> dict[str, float]:
    """Demos and demo threats per game minute, and the share of threats survived, from ``q`` ``[T, N, 2, 32]``."""
    gone = q[..., DEMOED] > 0.0
    demoed = gone[1:] & ~gone[:-1]
    threat = demo_threats(q)
    starts = threat[1:] & ~threat[:-1]
    window = min(round((THREAT_SECONDS + 0.2) / step_seconds), len(starts) - 1)
    soon = torch.stack([demoed[k : len(demoed) - window + k + 1] for k in range(window)]).any(0)
    judged = starts[: len(soon)]
    hits, seen, demos, threats = torch.stack(
        ((judged & soon).sum(), judged.sum(), demoed.sum(), starts.sum())).tolist()
    minutes = len(starts) * q.shape[1] * step_seconds / 60.0
    out = {"demos_per_min": demos / minutes, "demo_threats_per_min": threats / minutes}
    if seen:
        out["demo_survived_pct"] = 100.0 * (1.0 - hits / seen)
    return out
