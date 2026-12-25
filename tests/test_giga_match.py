"""Timing of a full line-up inside the 4-tick simulation (CPU only)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python.giga_match import Side  # noqa: E402


class Counter:
    def __init__(self, start: int) -> None:
        self.value = start

    def act(self, q: torch.Tensor, kvp: torch.Tensor) -> torch.Tensor:
        self.value += 1
        return torch.full((q.shape[0],), self.value)


def run(side: Side, ages: list[list[int]]) -> list[list[int]]:
    q = torch.zeros(len(ages[0]), 1)
    return [side.act(torch.tensor(age), q, q).tolist() for age in ages]


class SideTest(unittest.TestCase):
    def test_main_acts_one_step_after_choosing(self) -> None:
        out = run(Side(Counter(0), None, 0), [[t] for t in range(7)])
        self.assertEqual([x[0] for x in out], [1, 1, 1, 3, 3, 5, 5])

    def test_reset_arena_starts_fresh_while_the_other_continues(self) -> None:
        out = run(Side(Counter(0), None, 0), [[0, 0], [1, 1], [2, 2], [3, 0], [4, 1], [5, 2], [6, 3]])
        self.assertEqual([x[0] for x in out], [1, 1, 1, 3, 3, 5, 5])
        self.assertEqual([x[1] for x in out], [1, 1, 1, 4, 4, 4, 6])

    def test_specialist_hands_over_and_its_last_action_is_held(self) -> None:
        out = run(Side(Counter(0), Counter(100), 4), [[t] for t in range(8)])
        self.assertEqual([x[0] for x in out], [101, 102, 103, 104, 104, 5, 5, 7])


if __name__ == "__main__":
    unittest.main()
