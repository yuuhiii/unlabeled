"""Training kickoffs opened by searched speedflips."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import match_giga  # noqa: E402,F401
import train_d3_1v1 as td  # noqa: E402
from python.kickoff_drill import BALL, POS_SCALE, SPAWNS, Openers  # noqa: E402
from python.scripted_kickoffs import ScriptedKickoffs, is_kickoff  # noqa: E402

CPU = torch.device("cpu")
BALL_SEEN = ((-362.0, 3258.0), (362.0, 3258.0), (256.0, 3840.0), (-256.0, 3840.0), (0.0, 4608.0))
KEEP = 99


def kickoff_obs(n: int, spawn: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    q, kvp = torch.zeros(n, 2, 32), torch.zeros(n, 2, 242)
    q[..., 5:7] = torch.tensor(SPAWNS[spawn]) / POS_SCALE
    kvp[..., BALL + 5 : BALL + 7] = torch.tensor(BALL_SEEN[spawn]) / POS_SCALE
    return q, kvp


def scripted(n: int) -> ScriptedKickoffs:
    return ScriptedKickoffs(Openers.load(ROOT / "configs" / "speedflips_main.json", CPU), n, CPU)


class ScriptedKickoffsTest(unittest.TestCase):
    def test_openers_match_the_main_bot(self) -> None:
        openers = scripted(1).openers
        self.assertEqual((openers.ticks, openers.delay), (8, 7))
        self.assertTrue(((openers.touch_step + 1) * 8 / 120 < 2.6).all())
        self.assertTrue((openers.actions < 123).all())

    def test_only_kickoffs_are_recognised(self) -> None:
        q, kvp = kickoff_obs(4)
        q[1, 0, 5] += 0.1
        kvp[2, :, BALL + 6] += 0.1
        kvp[3, :, BALL + 8] = 0.5
        self.assertEqual(is_kickoff(q, kvp).tolist(), [True, False, False, False])

    def test_every_spawn_is_recognised(self) -> None:
        for spawn in range(5):
            q, kvp = kickoff_obs(1, spawn)
            self.assertTrue(is_kickoff(q.half(), kvp.half()).all(), spawn)

    @unittest.skipUnless(torch.cuda.is_available(), "TF32 only exists on the GPU")
    def test_kickoffs_are_recognised_with_low_precision_matmul(self) -> None:
        before = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", before)
        for spawn in range(5):
            q, kvp = (x.half().cuda() for x in kickoff_obs(64, spawn))
            self.assertTrue(is_kickoff(q, kvp).all(), spawn)

    def test_seats_are_shared_out(self) -> None:
        torch.manual_seed(0)
        q, kvp = kickoff_obs(8000)
        seats = scripted(8000).drive(q, kvp, torch.full((8000, 2), KEEP))
        self.assertAlmostEqual(seats.all(-1).float().mean().item(), 0.5, delta=0.03)
        self.assertAlmostEqual((~seats).all(-1).float().mean().item(), 0.2, delta=0.03)

    def test_script_plays_the_opener_until_the_ball_moves(self) -> None:
        script = scripted(3)
        q, kvp = kickoff_obs(3)
        script._deal = lambda start: None
        script.seats[:2] = True
        opener = script.openers.actions[2]
        for t in range(6):
            act = torch.full((3, 2), KEEP)
            if t == 4:
                kvp[1, :, BALL + 8] = 0.5
            seats = script.drive(q, kvp, act)
            self.assertEqual(act[0].tolist(), [opener[t].item()] * 2)
            self.assertEqual(act[2].tolist(), [KEEP, KEEP])
            self.assertEqual(seats[1].all().item(), t < 4)
            self.assertEqual((act[1] == KEEP).all().item(), t >= 4)
            script.end_step(torch.zeros(3))

    def test_other_resets_are_left_alone(self) -> None:
        script = scripted(2)
        script.seats[:] = True
        q, kvp = kickoff_obs(2)
        q[..., 5] += 0.3
        act = torch.full((2, 2), KEEP)
        self.assertFalse(script.drive(q, kvp, act).any())
        self.assertTrue((act == KEEP).all())

    def test_a_late_seat_waits_first(self) -> None:
        script = scripted(1)
        q, kvp = kickoff_obs(1)
        script._deal = lambda start: None
        script.seats[:] = True
        script.wait[0, 1] = 2
        seen = []
        for _ in range(4):
            act = torch.full((1, 2), KEEP)
            script.drive(q, kvp, act)
            seen.append(act[0].tolist())
            script.end_step(torch.zeros(1))
        opener = script.openers.actions[2].tolist()
        self.assertEqual([x[0] for x in seen], opener[:4])
        self.assertEqual([x[1] for x in seen], [script.idle] * 2 + opener[:2])

    def test_scripted_samples_are_not_trained_on(self) -> None:
        buf = td.RolloutStorage(2, 3, CPU)
        buf.exclude_orange(1)
        buf.scripted[1, 2, 0] = True
        buf.exclude_scripted()
        self.assertEqual(buf.valid_idx.tolist(), [0, 2, 3, 4, 5, 6, 8, 9, 11])
        buf.exclude_orange(0)
        buf.exclude_scripted()
        self.assertEqual(buf.valid_idx.numel(), 11)


if __name__ == "__main__":
    unittest.main()
