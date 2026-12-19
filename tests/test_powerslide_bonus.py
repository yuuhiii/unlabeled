import math
import unittest

import torch

from python.powerslide_bonus import PowerslideBonus
from python.rewards.state import SELF_OFFSET, STATE_DIM

# Two rows: plain full-steer drive, and the same with handbrake.
TABLE = torch.tensor([[1, 1, 0, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 1]], dtype=torch.float32)
DRIVE, SLIDE = 0, 1


def state(yaw: float, ball_x: float = 0.0, ball_y: float = 3000.0, speed: float = 1400.0) -> torch.Tensor:
    s = torch.zeros(1, 2, STATE_DIM)
    s[..., 0:3] = torch.tensor([ball_x, ball_y, 93.0])
    o = SELF_OFFSET
    s[..., o + 3:o + 6] = torch.tensor([speed * math.cos(yaw), speed * math.sin(yaw), 0.0])
    s[..., o + 6:o + 9] = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0])
    s[..., o + 16] = 1.0  # on_ground
    return s


def run(yaws: list[float], action: int, bonus: PowerslideBonus) -> float:
    acts = torch.full((1, 2), action)
    done = torch.zeros(1, dtype=torch.bool)
    return sum(bonus.bonus(acts, state(a), state(b), done)[0, 0].item() for a, b in zip(yaws, yaws[1:]))


class PowerslideBonusTest(unittest.TestCase):
    def setUp(self):
        self.bonus = PowerslideBonus(TABLE, weight=0.05, fade_start=100, fade_end=300)

    def test_slide_toward_ball_pays_and_plain_turn_does_not(self):
        turn = [i * (math.pi / 2) / 10 for i in range(11)]   # nose from +x to +y (the ball)
        self.assertGreater(run(turn, SLIDE, self.bonus), 0.1)
        self.assertEqual(run(turn, DRIVE, self.bonus), 0.0)

    def test_full_handbrake_circle_nets_about_zero(self):
        circle = [i * 2 * math.pi / 40 for i in range(41)]
        self.assertAlmostEqual(run(circle, SLIDE, self.bonus), 0.0, delta=0.01)

    def test_fades_to_zero_on_the_absolute_schedule(self):
        turn = [i * (math.pi / 2) / 10 for i in range(11)]
        full = run(turn, SLIDE, self.bonus)
        self.bonus.set_update(200)
        self.assertAlmostEqual(run(turn, SLIDE, self.bonus), full / 2, delta=1e-4)
        self.bonus.set_update(300)
        self.assertEqual(run(turn, SLIDE, self.bonus), 0.0)

    def test_slow_cars_and_reset_steps_earn_nothing(self):
        acts = torch.full((1, 2), SLIDE)
        slow = self.bonus.bonus(acts, state(0.0, speed=300.0), state(0.2, speed=300.0), torch.zeros(1, dtype=torch.bool))
        reset = self.bonus.bonus(acts, state(0.0), state(0.2), torch.ones(1, dtype=torch.bool))
        self.assertEqual(slow.abs().sum().item(), 0.0)
        self.assertEqual(reset.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
