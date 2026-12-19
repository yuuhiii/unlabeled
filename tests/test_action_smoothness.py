import sys
import tomllib
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.action_smoothness import ActionSmoothness  # noqa: E402

# rows: steer left, steer right, straight (columns: throttle, steer, pitch, yaw, roll, ...)
TABLE = torch.tensor([[1, -1, 0, -1, 0, 0, 0, 0],
                      [1, 1, 0, 1, 0, 0, 0, 0],
                      [1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)


class ActionSmoothnessTest(unittest.TestCase):
    def test_charges_control_changes_and_skips_episode_starts(self):
        s = ActionSmoothness(TABLE, {"steer": 0.5, "yaw": 0.25})
        a = lambda rows: torch.tensor(rows)
        torch.testing.assert_close(s.penalty(a([[0, 0], [0, 0]])), torch.zeros(2, 2))   # no previous action
        s.end_step(torch.tensor([False, True]))
        p = s.penalty(a([[1, 2], [1, 1]]))
        # arena 0: seat 0 flips left->right (steer 2, yaw 2), seat 1 left->straight (1, 1)
        torch.testing.assert_close(p[0], torch.tensor([-(0.5 * 2 + 0.25 * 2), -(0.5 + 0.25)]))
        torch.testing.assert_close(p[1], torch.zeros(2))                                 # arena 1 just reset
        s.end_step(torch.tensor([False, False]))
        torch.testing.assert_close(s.penalty(a([[1, 2], [1, 1]])), torch.zeros(2, 2))   # held steady
        self.assertAlmostEqual(s.pop_mean_steer_change(), (0.0 + 0.75 + 0.0) / 3, places=6)
        self.assertIsNone(s.pop_mean_steer_change())

    def test_shipped_config_enables_it_and_rejects_typos(self):
        with open(ROOT / "configs" / "rewards_d3.toml", "rb") as fh:
            cfg = tomllib.load(fh)
        self.assertIsNotNone(ActionSmoothness.from_config(cfg, TABLE))
        self.assertIsNone(ActionSmoothness.from_config({}, TABLE))
        with self.assertRaises(ValueError):
            ActionSmoothness(TABLE, {"stear": 1.0})


if __name__ == "__main__":
    unittest.main()
