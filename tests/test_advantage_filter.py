"""Advantage filter: keeps the rows that matter, never starves a minibatch."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python.advantage_filter import PEAK_DECAY, AdvantageFilter  # noqa: E402


class AdvantageFilterTest(unittest.TestCase):
    def test_keeps_large_rows_of_either_sign(self) -> None:
        rows = AdvantageFilter(0.1)
        adv = torch.tensor([10.0, -0.5, 0.5, -2.0, 1.0, 0.0])
        self.assertEqual(rows.select(adv, None, 1).tolist(), [0, 3, 4])
        self.assertEqual(rows.kept_share, 0.5)

    def test_only_returns_valid_rows(self) -> None:
        adv = torch.tensor([10.0, 9.0, 0.1, -8.0, 7.0])
        kept = AdvantageFilter(0.1).select(adv, torch.tensor([1, 2, 4]), 1)
        self.assertEqual(kept.tolist(), [1, 4])

    def test_threshold_follows_a_running_peak(self) -> None:
        rows = AdvantageFilter(0.5)
        rows.select(torch.tensor([8.0, 0.0]), None, 1)
        peak = 8.0 * PEAK_DECAY + 4.0 * (1.0 - PEAK_DECAY)
        adv = torch.tensor([4.0, peak * 0.5 + 0.01, peak * 0.5 - 0.01])
        self.assertEqual(rows.select(adv, None, 1).tolist(), [0, 1])

    def test_falls_back_to_the_largest_rows(self) -> None:
        adv = torch.tensor([100.0, 0.1, -0.3, 0.2])
        valid = torch.tensor([0, 1, 2, 3])
        kept = AdvantageFilter(0.9).select(adv, valid, 3)
        self.assertEqual(sorted(kept.tolist()), [0, 2, 3])
        self.assertEqual(len(AdvantageFilter(0.9).select(adv, valid, 99)), 4)

    def test_rejects_shares_outside_the_open_unit_interval(self) -> None:
        for share in (0.0, 1.0, -0.1):
            with self.assertRaises(ValueError):
                AdvantageFilter(share)


if __name__ == "__main__":
    unittest.main()
