import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.d3_dribble_profile import build_d3_profile, build_d3_reset_spec  # noqa: E402
from python.rewards import RewardStack  # noqa: E402
from tools import train_d3_1v1 as td  # noqa: E402


class KickoffProfileTest(unittest.TestCase):
    def test_kickoff_only_resets_every_episode_to_a_kickoff(self):
        scenarios = build_d3_reset_spec(kickoff_only=True).to_dict()["scenarios"]
        self.assertEqual([(s["kind"], s["weight"]) for s in scenarios], [("kickoff", 1.0)])
        self.assertGreater(len(build_d3_reset_spec().to_dict()["scenarios"]), 1)

    def test_profile_carries_episode_length_and_kickoff_resets(self):
        d = build_d3_profile(soccar_dir="x", count=64, kickoff_only=True, max_episode_steps=60).to_dict()
        self.assertEqual(d["env"]["max_episode_steps"], 60)
        self.assertEqual(len(d["reset"]["reset_spec"]["scenarios"]), 1)

    def test_kickoff_config_is_all_zero_sum_or_mirrored(self):
        s = RewardStack.from_toml(ROOT / "configs" / "rewards_kickoff.toml")
        self.assertEqual(set(s.labels), {"kickoff_speed", "kickoff_win", "kickoff_outcome",
                                         "ball_velocity_to_goal", "goal"})
        a = td.parse_args(["--kickoff-only", "--max-episode-steps", "60", "--init-weights", "w.pt"])
        self.assertEqual((a.kickoff_only, a.max_episode_steps, a.init_weights), (True, 60, "w.pt"))
        self.assertEqual(td.parse_args([]).max_episode_steps, 900)


if __name__ == "__main__":
    unittest.main()
