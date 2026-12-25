"""Past selves of the giga bot: training opponents and the Elo ladder."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import torch

State = dict[str, torch.Tensor]


def copy_state(model: torch.nn.Module) -> State:
    """Half-precision copy: plenty to act with, and checkpoints with many past selves stay small."""
    return {k: v.detach().to(torch.float16, copy=True) if v.is_floating_point() else v.detach().clone()
            for k, v in model.state_dict().items()}


def elo_gap(goals_for: float, goals_against: float) -> float:
    """Rating distance explained by a goal split, half a goal of doubt on both sides."""
    return 400.0 * math.log10((goals_for + 0.5) / (goals_against + 0.5))


@dataclass
class Past:
    state: State
    steps: int
    elo: float
    share: float = 0.5


@dataclass
class League:
    """Keeps snapshots spread evenly over the run and prefers the ones that still win."""

    capacity: int = 16
    pasts: list[Past] = field(default_factory=list)

    def add(self, state: State, steps: int, elo: float) -> None:
        self.pasts.append(Past(state, steps, elo))
        if len(self.pasts) > self.capacity:
            times = [p.steps for p in self.pasts]
            gaps = [(times[i + 1] - times[i - 1], i) for i in range(1, len(times) - 1)]
            self.pasts.pop(min(gaps)[1])

    def pick(self, rng: random.Random) -> Past | None:
        if not self.pasts:
            return None
        weights = [0.1 + (1.0 - p.share) for p in self.pasts]
        return rng.choices(self.pasts, weights=weights, k=1)[0]

    @staticmethod
    def record(past: Past, goals_for: int, goals_against: int) -> None:
        """Move the learner's goal share against ``past`` by the evidence in this rollout."""
        n = goals_for + goals_against
        if n:
            rate = n / (n + 200.0)
            past.share += rate * (goals_for / n - past.share)

    def before(self, steps: int) -> Past | None:
        """Newest snapshot taken at or before ``steps``, else the oldest."""
        older = [p for p in self.pasts if p.steps <= steps]
        return older[-1] if older else (self.pasts[0] if self.pasts else None)

    def state_dict(self) -> list[dict[str, Any]]:
        return [vars(p) for p in self.pasts]

    def load_state_dict(self, rows: list[dict[str, Any]]) -> None:
        self.pasts = [Past(**row) for row in rows]
