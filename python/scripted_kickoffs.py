"""Opens most training kickoffs with searched speedflips so the main bot learns to play on from them."""

from __future__ import annotations

import torch

from python.kickoff_drill import (
    BALL, POS_SCALE, SPAWNS, Openers, ball_moved, idle_row, spawn_of,
)

NEITHER, BOTH, ONE = 0.2, 0.5, 0.3
MAX_WAIT = 7
SPAWN_TOLERANCE = 20.0


def is_kickoff(q: torch.Tensor, kvp: torch.Tensor) -> torch.Tensor:
    """Arenas ``[N]`` with a resting centre ball and both cars on kickoff spots.

    Cars see the ball in their own heading frame, so only its distance is comparable.
    """
    spots = torch.tensor(SPAWNS, device=q.device)
    gap = torch.cdist(q[..., 5:7].float().reshape(-1, 2) * POS_SCALE, spots).amin(-1).view(-1, 2)
    to_ball = kvp[..., BALL + 5 : BALL + 7].float().norm(dim=-1)
    to_centre = q[..., 5:7].float().norm(dim=-1)
    central = (to_ball - to_centre).abs() * POS_SCALE < SPAWN_TOLERANCE
    return (gap < SPAWN_TOLERANCE).all(-1) & central.all(-1) & ~ball_moved(kvp)


class ScriptedKickoffs:
    """Drives chosen seats from a kickoff reset until the ball is hit; other seats keep their action."""

    def __init__(self, openers: Openers, count: int, device: torch.device) -> None:
        self.openers = openers
        self.idle = idle_row()
        self.fresh = torch.ones(count, dtype=torch.bool, device=device)
        self.seats = torch.zeros((count, 2), dtype=torch.bool, device=device)
        self.age = torch.zeros((count, 1), dtype=torch.int64, device=device)
        self.spawn = torch.zeros((count, 2), dtype=torch.int64, device=device)
        self.wait = torch.zeros((count, 2), dtype=torch.int64, device=device)

    def _deal(self, start: torch.Tensor) -> None:
        n, device = start.numel(), start.device
        roll = torch.rand(n, device=device)
        blue = torch.rand(n, device=device) < 0.5
        both = roll < BOTH
        one = (roll >= BOTH) & (roll < BOTH + ONE)
        seats = torch.stack((both | (one & blue), both | (one & ~blue)), dim=-1)
        late = torch.randint(0, MAX_WAIT + 1, (n, 2), device=device)
        late *= torch.rand((n, 2), device=device) < 0.5
        self.seats = torch.where(start[:, None], seats, self.seats)
        self.wait = torch.where(start[:, None], late, self.wait)
        self.age.masked_fill_(start[:, None], 0)

    @torch.no_grad()
    def drive(self, q: torch.Tensor, kvp: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Overwrite ``actions`` ``[N, 2]`` in place; returns the mask of seats driven this step."""
        start = self.fresh & is_kickoff(q, kvp)
        self._deal(start)
        self.spawn = torch.where(start[:, None], spawn_of(q), self.spawn)
        running = ~ball_moved(kvp) & (start | ~self.fresh) & (self.age[:, 0] < self.openers.actions.shape[1])
        self.seats &= running[:, None]
        step = self.age - self.wait
        script = torch.where(step < 0, self.idle, self.openers.at(self.spawn, step))
        actions.copy_(torch.where(self.seats, script.to(actions.dtype), actions))
        self.age += 1
        return self.seats.clone()

    def end_step(self, done: torch.Tensor) -> None:
        self.fresh = done.bool().clone()
