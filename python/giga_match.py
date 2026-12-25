"""Plays the main bot and its kickoff specialist together inside the 4-tick kickoff simulation."""

from __future__ import annotations

from typing import Any

import torch


class Side:
    """One team: the specialist acts every step until handover, then the main bot decides every other step.

    The main bot was trained with 8 ticks per choice and a 7-tick delay. In steps of
    4 ticks with a 3-tick delay that means: choose on even steps, act one step later.
    """

    def __init__(self, main: Any, kickoff: Any | None, handover_steps: int) -> None:
        self.main, self.kickoff = main, kickoff
        self.handover_steps = handover_steps if kickoff is not None else 0
        self._held: torch.Tensor | None = None
        self._chosen: torch.Tensor | None = None

    def act(self, age: torch.Tensor, q: torch.Tensor, kvp: torch.Tensor) -> torch.Tensor:
        """``age`` counts each arena's steps since its last reset."""
        fresh = self.main.act(q, kvp)
        if self._held is None:
            self._held, self._chosen = fresh.clone(), fresh.clone()
        even = age % 2 == 0
        self._chosen = torch.where(even, fresh, self._chosen)
        out = torch.where(even & (age > 0), self._held, self._chosen)
        if self.kickoff is not None:
            out = torch.where(age < self.handover_steps, self.kickoff.act(q, kvp), out)
        self._held = out.clone()
        return out
