"""Nexto's scripted kickoff in the sim opponent."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.nexto_opponent import (  # noqa: E402
    KICKOFF_CONTROLS, NextoOpponent, ball_at_kickoff, kickoff_action_indices,
)
from python.rl_arch import build_nexto_action_table  # noqa: E402

TABLE = torch.tensor(build_nexto_action_table())
NET_ACTION = 7


def seat_obs(n: int, ball_xy: tuple[float, float], ball_speed: float = 0.0):
    """Orange seat at (0, -4608) facing +y, so its yaw-local ball offset is plain world offset."""
    q = torch.zeros(n, 2, 32)
    kv = torch.zeros(n, 2, 37, 24)
    q[..., 6] = -4608.0 / 2300.0
    q[..., 12] = 1.0
    kv[..., 2, 5] = ball_xy[0] / 2300.0
    kv[..., 2, 6] = (ball_xy[1] + 4608.0) / 2300.0
    kv[..., 2, 9] = ball_speed / 2300.0
    return {"q": q, "kv": kv}


def stub_nexto() -> NextoOpponent:
    opp = NextoOpponent.__new__(NextoOpponent)
    opp.device = torch.device("cpu")
    opp.deterministic = True
    opp.act = lambda q, kv: torch.full((q.shape[0],), NET_ACTION, dtype=torch.long)
    opp._init_kickoff(TABLE)
    return opp


class NextoKickoffTest(unittest.TestCase):
    def test_every_kickoff_control_is_a_table_row(self):
        idx = kickoff_action_indices(TABLE)
        self.assertEqual(idx.numel(), len(KICKOFF_CONTROLS))
        torch.testing.assert_close(TABLE[idx], torch.tensor(KICKOFF_CONTROLS, dtype=TABLE.dtype))

    def test_ball_at_kickoff_needs_a_still_ball_on_the_spot(self):
        self.assertTrue(bool(ball_at_kickoff(*seat_obs(1, (0.0, 0.0)).values())[0, 1]))
        self.assertFalse(bool(ball_at_kickoff(*seat_obs(1, (300.0, 0.0)).values())[0, 1]))
        self.assertFalse(bool(ball_at_kickoff(*seat_obs(1, (0.0, 0.0), 500.0).values())[0, 1]))

    def test_script_plays_then_hands_back_to_the_network(self):
        opp, idx = stub_nexto(), kickoff_action_indices(TABLE)
        kick = seat_obs(2, (0.0, 0.0))
        for t in range(len(KICKOFF_CONTROLS)):
            self.assertEqual(opp.act_obs(kick, 0, 2).tolist(), [int(idx[t])] * 2)
        self.assertEqual(opp.act_obs(kick, 0, 2).tolist(), [NET_ACTION] * 2)
        self.assertEqual(opp.act_obs(seat_obs(2, (0.0, 0.0), 800.0), 0, 2).tolist(), [NET_ACTION] * 2)
        self.assertEqual(opp.act_obs(kick, 0, 2).tolist(), [int(idx[0])] * 2)  # next kickoff restarts

    def test_done_restarts_the_clock(self):
        opp, idx = stub_nexto(), kickoff_action_indices(TABLE)
        kick = seat_obs(2, (0.0, 0.0))
        opp.act_obs(kick, 0, 2)
        opp.act_obs(kick, 0, 2)
        opp.reset_where(torch.tensor([True, False]))
        self.assertEqual(opp.act_obs(kick, 0, 2).tolist(), [int(idx[0]), int(idx[2])])


if __name__ == "__main__":
    unittest.main()
