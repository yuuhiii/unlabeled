"""Kickoff bot pieces on CPU: openers, touch bookkeeping, half-rate rival, mixed zero-sum."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import train_giga  # noqa: E402
import train_kickoff  # noqa: E402

from python.giga_learner import zero_sum_  # noqa: E402
from python.kickoff_drill import (  # noqa: E402
    BALL, POS_SCALE, SPAWNS, HalfRateRival, Openers, ball_moved, blue_first, clean_arenas, hold_some, idle_row,
    spawn_of, touch_reward,
)


class KickoffTest(unittest.TestCase):
    def setUp(self) -> None:
        self.openers = Openers.load(ROOT / "configs" / "speedflips.json", torch.device("cpu"))

    def test_openers(self) -> None:
        self.assertEqual((self.openers.ticks, self.openers.delay), (4, 3))
        self.assertEqual(self.openers.touch_step.tolist(), [56, 56, 64, 64, 73])
        self.assertEqual(int(self.openers.at(torch.tensor(0), torch.tensor(999))), int(self.openers.actions[0, -1]))
        self.assertLess(int(self.openers.actions.max()), 123)

    def test_openers_belong_to_one_physics(self) -> None:
        self.openers.expect("rocketsim")
        with self.assertRaises(SystemExit):
            self.openers.expect("real_game")
        for name, timing in (("speedflips_real.json", (4, 3)), ("speedflips_main_real.json", (8, 7))):
            real = Openers.load(ROOT / "configs" / name, torch.device("cpu"))
            real.expect("real_game")
            self.assertEqual((real.ticks, real.delay), timing)
            self.assertEqual(real.actions.shape[0], 5)

    def test_defaults_pair_real_physics_with_real_openers(self) -> None:
        for trainer in (train_kickoff, train_giga):
            args = trainer.parse_args(["--out", "x", "--soccar", "y"])
            Openers.load(Path(args.openers), torch.device("cpu")).expect(args.physics)

    def test_held_actions_leave_even_arenas_alone(self) -> None:
        last, act = torch.zeros((6, 2)), torch.ones((6, 2))
        self.assertTrue(torch.equal(hold_some(act, last, 0.0), act))
        always = hold_some(act, last, 1.0)
        clean = clean_arenas(6, torch.device("cpu"))
        self.assertEqual(always[clean].tolist(), [[1.0, 1.0]] * 3)
        self.assertEqual(always[~clean].tolist(), [[0.0, 0.0]] * 3)

    def test_handover_waits_for_the_slowest_opener(self) -> None:
        for name in ("speedflips.json", "speedflips_real.json"):
            openers = Openers.load(ROOT / "configs" / name, torch.device("cpu"))
            handover = round(train_kickoff.PLAY_SECONDS * 120 / openers.ticks)
            self.assertGreater(handover, int(openers.touch_step.max()) + 5)

    def test_spawn_outcomes(self) -> None:
        got = train_kickoff.spawn_outcomes(torch.tensor([1.0, 0.0, -1.0, 0.5]), torch.tensor([0, 1, 3, 4]))
        self.assertEqual({k: float(v) for k, v in got.items()}, {
            "outcome_main_diagonal": 0.5, "outcome_main_offset": -1.0, "outcome_main_back": 0.5})

    def test_spawn_of(self) -> None:
        q = torch.zeros(5, 2, 32)
        q[:, :, 5:7] = torch.tensor(SPAWNS)[:, None] / POS_SCALE
        self.assertEqual(spawn_of(q).tolist(), [[i, i] for i in range(5)])

    def test_touch_bookkeeping(self) -> None:
        kvp = torch.zeros(2, 2, 242)
        kvp[1, 0, BALL + 8] = 0.5
        kvp[0, 0, BALL + 5], kvp[0, 1, BALL + 5] = 0.2, 0.1
        self.assertEqual(ball_moved(kvp).tolist(), [False, True])
        self.assertEqual(blue_first(kvp).tolist(), [False, True])
        torch.testing.assert_close(touch_reward(torch.tensor([-1, 0, 3, 50])), torch.tensor([1.1, 1.0, 0.7, 0.0]))

    def test_half_rate_rival_acts_one_step_late(self) -> None:
        class Counter:
            calls = 0

            def act(self, q: torch.Tensor, kvp: torch.Tensor) -> torch.Tensor:
                self.calls += 1
                return torch.tensor([self.calls])

        rival = HalfRateRival(Counter())
        sent = [int(rival.act(t, torch.zeros(1), torch.zeros(1))) for t in range(6)]
        self.assertEqual(sent, [1, 1, 1, 2, 2, 3])

    def test_drill_arenas_keep_their_own_reward(self) -> None:
        x = zero_sum_(torch.tensor([[1.0, 0.0], [1.0, 0.0]]), torch.tensor([False, True]))
        torch.testing.assert_close(x, torch.tensor([[1.0, 0.0], [0.5, -0.5]]))

    def test_idle_row(self) -> None:
        self.assertEqual(idle_row(), 8)


if __name__ == "__main__":
    unittest.main()
