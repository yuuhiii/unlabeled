"""Kickoff episodes: searched speedflips as teacher, first-touch bookkeeping, main-bot rival."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from python.giga_actions import build_giga_action_table

SPAWNS = ((-2048.0, -2560.0), (2048.0, -2560.0), (-256.0, -3840.0), (256.0, -3840.0), (0.0, -4608.0))
POS_SCALE = 2300.0
TOKEN_DIM = 24
BALL = 2 * TOKEN_DIM


@dataclass
class Openers:
    actions: torch.Tensor     # [5, T] action rows per spawn
    touch_step: torch.Tensor  # [5] step whose ticks contain the first touch
    ticks: int
    delay: int
    physics: str = "rocketsim"

    @staticmethod
    def load(path: Path, device: torch.device) -> "Openers":
        raw = json.loads(Path(path).read_text())
        rows = sorted(raw["openers"], key=lambda o: o["spawn"])
        return Openers(
            torch.tensor([o["actions"] for o in rows], device=device),
            torch.tensor([(o["touch_tick"] - 1) // raw["ticks"] for o in rows], device=device),
            raw["ticks"], raw["delay"], raw.get("physics", "rocketsim"))

    def expect(self, physics: str) -> None:
        if self.physics != physics:
            raise SystemExit(f"these openers were searched with {self.physics} physics, the run uses {physics}")

    def at(self, spawn: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        return self.actions[spawn, step.clamp(0, self.actions.shape[1] - 1)]


def spot_gaps(q: torch.Tensor) -> torch.Tensor:
    """Distance ``[..., 5]`` of each car to every kickoff spot.

    Plain subtraction: ``torch.cdist`` multiplies matrices and is 128 uu off once TF32 is allowed.
    """
    spots = torch.tensor(SPAWNS, device=q.device)
    return (q[..., None, 5:7].float() * POS_SCALE - spots).norm(dim=-1)


def spawn_of(q: torch.Tensor) -> torch.Tensor:
    """Kickoff slot of each row from the car position in its own team's frame."""
    return spot_gaps(q).argmin(-1)


def ball_moved(kvp: torch.Tensor) -> torch.Tensor:
    """True once somebody touched the kickoff ball (``kvp`` is ``[N, 2, 242]``)."""
    return kvp[:, 0, BALL + 8 : BALL + 10].float().norm(dim=-1) * POS_SCALE > 1.0


def blue_first(kvp: torch.Tensor) -> torch.Tensor:
    gap = kvp[..., BALL + 5 : BALL + 8].float().norm(dim=-1)
    return gap[:, 0] <= gap[:, 1]


def touch_reward(late_steps: torch.Tensor, per_step: float = 0.1) -> torch.Tensor:
    """1 for matching the searched kickoff, ``per_step`` less for every step later."""
    return (1.0 - per_step * late_steps.float()).clamp(0.0, 1.2)


def hold_some(act: torch.Tensor, last: torch.Tensor, chance: float) -> torch.Tensor:
    """Repeat ``last`` for a random few of the rows, like a decision the game got too late.

    Arenas with an even index stay clean, see ``clean_arenas``.
    """
    late = torch.rand(act.shape, device=act.device) < chance
    late[::2] = False
    return torch.where(late, last, act)


def clean_arenas(count: int, device: torch.device) -> torch.Tensor:
    """Arenas ``hold_some`` never touches; timing statistics read these."""
    return torch.arange(count, device=device) % 2 == 0


class HalfRateRival:
    """The main bot inside the kickoff simulation: decides every other step, acts 7 ticks later."""

    def __init__(self, actor: Any) -> None:
        self.actor = actor
        self._last: torch.Tensor | None = None
        self._next: torch.Tensor | None = None

    def act(self, step: int, q: torch.Tensor, kvp: torch.Tensor) -> torch.Tensor:
        if step == 0:
            self._last = self._next = self.actor.act(q, kvp).clone()
        elif step % 2 == 0:
            self._next = self.actor.act(q, kvp).clone()
        else:
            self._last = self._next
        return self._last


def idle_row() -> int:
    table = build_giga_action_table()
    return int((abs(table).sum(-1) == 0).nonzero()[0][0])
