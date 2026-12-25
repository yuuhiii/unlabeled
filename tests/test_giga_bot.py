"""In-game side of the giga bot: timing, handover, timers and export (no RLBot, no GPU)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("rlbot_giga_bot", "rlbot_d3_bot", "python", "tools", "tests")]

import export_giga_bot  # noqa: E402
from giga_actions import build_giga_action_table  # noqa: E402
from giga_arch import GigaNet  # noqa: E402
from giga_brain import ActionQueue, Brain, Danger, JumpClock, JumpClocks, JumpState, Timing, build_giga_obs, danger  # noqa: E402
from kickoff_log import HEADER, KEEP_FRAMES, KickoffLog  # noqa: E402
from test_d3_bot import rand_arena  # noqa: E402


def counting_decider() -> tuple[list[float], object]:
    seen: list[float] = []

    def decide(previous: np.ndarray) -> np.ndarray:
        seen.append(float(previous[0]))
        return np.full(8, len(seen), dtype=np.float32)

    return seen, decide


def checkpoint(ticks: int, delay: int, seed: int, **extra: float) -> dict:
    torch.manual_seed(seed)
    net = GigaNet(build_giga_action_table(), d_model=32)
    return {"obs_profile": "giga", "ticks": ticks, "delay": delay, "arch_config": net.arch_config(),
            "model_state_dict": net.state_dict(), "update": 1, "total_agent_steps": 2, **extra}


class QueueTest(unittest.TestCase):
    def test_first_action_is_instant_and_later_ones_wait(self) -> None:
        seen, decide = counting_decider()
        queue = ActionQueue()
        played = [int(queue.step(f, Timing(4, 3), decide)[0]) for f in range(100, 116)]
        self.assertEqual(played, [1] * 7 + [2] * 4 + [3] * 4 + [4])
        self.assertEqual(seen, [0.0, 1.0, 2.0, 3.0])

    def test_countdown_chooses_once_and_clock_starts_at_go(self) -> None:
        seen, decide = counting_decider()
        queue = ActionQueue()
        for frame in range(50):
            queue.prepare(frame, Timing(4, 3), decide)
        self.assertEqual(len(seen), 1)
        played = [int(queue.step(f, Timing(4, 3), decide)[0]) for f in range(50, 57)]
        self.assertEqual(played, [1] * 6 + [2])

    def test_skipped_frames_do_not_lose_actions(self) -> None:
        _, decide = counting_decider()
        queue = ActionQueue()
        played = [int(queue.step(f, Timing(8, 7), decide)[0]) for f in range(0, 90, 3)]
        self.assertEqual(sorted(set(played)), list(range(1, max(played) + 1)))


class BrainTest(unittest.TestCase):
    def test_kickoff_player_opens_then_main_takes_over(self) -> None:
        main = NS(ticks=8, delay=7, takeover_ticks=0)
        kick = NS(ticks=4, delay=3, takeover_ticks=480)
        brain = Brain(main, kick)
        self.assertIs(brain.player_at(5), main)
        brain._go = 10
        self.assertIs(brain.player_at(489), kick)
        self.assertIs(brain.player_at(490), main)
        brain.reset()
        self.assertIs(brain.player_at(11), main)

    def test_jump_timers_follow_the_simulator(self) -> None:
        def jump_state(player: NS) -> JumpState:
            clock = JumpClock()
            clock.update(0, player)
            return clock.state(0, player)

        car = dict(air_state=2, has_dodged=False, dodge_elapsed=0.0, has_jumped=True, dodge_timeout=1.0)
        self.assertEqual(jump_state(NS(**car)), JumpState(True, 0.25, 0.0, False, False))
        flip = {**car, "air_state": 4, "has_dodged": True, "dodge_elapsed": 0.5, "dodge_timeout": -1.0}
        self.assertEqual(jump_state(NS(**flip)), JumpState(True, 0.0, 0.5, False, True))
        self.assertFalse(jump_state(NS(**{**flip, "dodge_elapsed": 0.7})).flipping)
        for ticks, flipping in ((79, True), (80, False)):
            self.assertEqual(jump_state(NS(**{**flip, "dodge_elapsed": ticks / 120})).flipping, flipping)
        ground = {**car, "air_state": 0, "has_jumped": False, "dodge_elapsed": 0.4, "dodge_timeout": -1.0}
        self.assertEqual(jump_state(NS(**ground)), JumpState())

    def test_ground_contact_and_jump_age_follow_the_simulator(self) -> None:
        arena = rand_arena(np.random.default_rng(0))
        arena = replace(arena, cars=tuple(replace(c, on_ground=False) for c in arena.cars))
        still = NS(air_state=4, has_dodged=False, dodge_elapsed=0.0, has_jumped=False, dodge_timeout=-1.0)
        clocks, touching, ages = JumpClocks(), [], []
        for frame, state in enumerate([0] + [1] * 8 + [4] * 3):
            me = NS(**{**vars(still), "air_state": state, "has_jumped": state != 0, "dodge_timeout": 1.45})
            seen, jump = clocks.read(100 + frame, arena, (still, me), 1)
            touching.append(seen.cars[1].on_ground)
            ages.append(round(jump.since_jump * 120))
            self.assertFalse(seen.cars[0].on_ground)
        self.assertEqual(touching[1:], [True] * 6 + [False] * 5)
        self.assertEqual(ages, [0] * 9 + [1, 2, 3])

    def test_kickoff_clock_starts_when_the_car_leaves(self) -> None:
        for leaves, first in ((3, 6), (99, 15)):
            decided: list[int] = []
            kick = NS(ticks=4, delay=3, takeover_ticks=360)
            brain = Brain(NS(ticks=8, delay=7, takeover_ticks=0), kick)
            arena = rand_arena(np.random.default_rng(0))
            for frame in range(30):
                kick.act = lambda *_, f=frame: decided.append(f) or np.zeros(8, np.float32)
                speed = np.array([0.0, 21.0 * max(0, frame - leaves + 1), 0.0], np.float32)
                view = replace(arena, cars=tuple(replace(c, vel=speed) for c in arena.cars))
                args = (frame, view, 0, JumpState(), Danger())
                brain.countdown(*args) if frame == 0 else brain.play(*args, kickoff=True)
            self.assertEqual(decided[:3], [0, first, first + 4])

    def test_timers_land_in_the_trained_slots(self) -> None:
        q, _ = build_giga_obs(rand_arena(np.random.default_rng(0)), 0, JumpState(True, 0.625, 0.325, False, True),
                              Danger(), np.zeros(8, np.float32))
        np.testing.assert_allclose(q[:5], [1.0, 0.5, 0.5, 0.0, 1.0], rtol=1e-6)

    def test_demo_state_lands_in_the_trained_slots(self) -> None:
        demo = danger(NS(demolished_timeout=-1.0, is_supersonic=True), NS(demolished_timeout=1.5, is_supersonic=False))
        for seat, gone in ((0, 0.0), (1, 0.5)):
            q, kv = build_giga_obs(rand_arena(np.random.default_rng(0)), seat, JumpState(), demo, np.zeros(8, np.float32))
            self.assertEqual(q[21], gone)
            self.assertEqual((kv[:2, 21].tolist(), kv[:2, 3].tolist()), ([0.0, 0.5], [1.0, 0.0]))

    def test_air_states_match_rlbot(self) -> None:
        try:
            from rlbot import flat
        except ImportError:
            self.skipTest("rlbot is not installed")
        self.assertEqual((int(flat.AirState.OnGround), int(flat.AirState.Jumping)), (0, 1))


class KickoffLogTest(unittest.TestCase):
    def test_writes_each_opening_once(self) -> None:
        vec = NS(x=1.0, y=2.0, z=3.0)
        body = NS(location=vec, velocity=vec, angular_velocity=vec, rotation=NS(pitch=0.0, yaw=0.0, roll=0.0))
        car = NS(physics=body, hitbox=NS(length=118.0, width=84.0, height=36.0), boost=33.0, air_state=0,
                 has_jumped=False, has_dodged=False, has_double_jumped=False, dodge_timeout=-1.0, dodge_elapsed=0.0,
                 is_supersonic=False)
        with tempfile.TemporaryDirectory() as tmp:
            log = KickoffLog(Path(tmp) / "kickoffs.csv")
            for frame in range(2 * KEEP_FRAMES):
                log.add(frame, 3, frame % KEEP_FRAMES < 5, (car, car), body, np.zeros(8, np.float32))
            rows = [line.split(",") for line in log.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual({len(row) for row in rows}, {len(HEADER)})
        self.assertEqual([row[0] for row in rows[1:]], ["0"] * (KEEP_FRAMES - 4))


class ExportTest(unittest.TestCase):
    def test_folder_runs_on_its_own(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            export_giga_bot.export(checkpoint(8, 7, 0), checkpoint(4, 3, 1, takeover_seconds=4.0), out)
            code = ("from pathlib import Path; from giga_brain import Brain; b = Brain.load(Path('model.pt')); "
                    "print(b.main.ticks, b.main.delay, b.kickoff.ticks, b.kickoff.takeover_ticks)")
            done = subprocess.run([sys.executable, "-c", code], cwd=out, capture_output=True, text=True, check=False)
            self.assertEqual(done.stdout.split(), ["8", "7", "4", "480"], done.stderr)
            arena = rand_arena(np.random.default_rng(3))
            action = Brain.load(out / "model.pt").countdown(0, arena, 0, JumpState(), Danger())
            self.assertEqual(action.shape, (8,))

    def test_other_bots_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            export_giga_bot.slim({"obs_profile": "nexto"})


if __name__ == "__main__":
    unittest.main()
