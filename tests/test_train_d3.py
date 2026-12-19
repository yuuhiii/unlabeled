"""CPU tests for tools/train_d3_1v1.py rollout bootstrapping (no CUDA needed)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_d3_1v1 as td  # noqa: E402

N = 3


def obs_for(step: int, salt: float = 0.0) -> dict[str, torch.Tensor]:
    q = torch.full((N, 2, td.NEXTO_Q_DIM), float(step) + salt)
    q[:, 1] += 0.5
    q += torch.arange(N, dtype=torch.float32).view(N, 1, 1)
    kv = torch.zeros((N, 2, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM))
    return {"q": q, "kv": kv}


class FakeEnv:
    def __init__(self, truncate_at: dict[int, list[int]]) -> None:
        self.count = N
        self.collect_final_obs = True
        self.t = 0
        self.truncate_at = truncate_at
        self.obs = obs_for(0)
        self.terminal_obs = obs_for(0, salt=100.0)

    def step(self, actions):
        self.t += 1
        trunc = torch.zeros(N, dtype=torch.uint8)
        for i in self.truncate_at.get(self.t, []):
            trunc[i] = 1
        self.terminal_obs = obs_for(self.t, salt=100.0)
        self.obs = obs_for(self.t)
        return NS(obs=self.obs, rewards=torch.zeros((N, 2)),
                  terminated=torch.zeros(N, dtype=torch.uint8), truncated=trunc)


class FakeModel:
    def eval(self):
        return self

    def value(self, obs):
        return obs["q"][:, 0] * 2.0

    def act_and_value(self, obs):
        v = self.value(obs)
        return torch.zeros(v.shape[0], dtype=torch.int64), torch.zeros_like(v), v


class RolloutBootstrapTest(unittest.TestCase):
    def test_next_values_match_reference_three_forward_rule(self):
        t_steps = 5
        env = FakeEnv({2: [1], 5: [0, 2]})
        model = FakeModel()
        buf = td.RolloutStorage(t_steps, N, torch.device("cpu"))
        td.collect_rollout_fast(env, model, buf, None)
        for t in range(t_steps):
            v_next = model.value(td._seat_obs(obs_for(t + 1))).reshape(N, 2)
            v_term = model.value(td._seat_obs(obs_for(t + 1, 100.0))).reshape(N, 2)
            trunc = buf.truncated[t].bool().unsqueeze(-1)
            expected = torch.where(trunc, v_term, v_next)
            torch.testing.assert_close(buf.next_values[t], expected)
        self.assertEqual(int(buf.truncated.sum()), 3)



class GoalEnv(FakeEnv):
    """Arena 0: ball in orange's half then a goal (blue scores); arena 1: blue's half then a goal."""

    def _with_state(self, obs):
        state = torch.zeros((N, 2, 4))
        state[0, :, 1], state[1, :, 1] = 5000.0, -5000.0
        return {**obs, "state": state}

    def __init__(self):
        super().__init__({})
        self.obs = self._with_state(self.obs)

    def step(self, actions):
        out = super().step(actions)
        self.obs = self._with_state(self.obs)
        term = torch.zeros(N, dtype=torch.uint8)
        if self.t == 2:
            term[0] = term[1] = 1
        return NS(obs=self.obs, rewards=out.rewards, terminated=term, truncated=out.truncated)


class LiveGoalTest(unittest.TestCase):
    def test_rollout_records_scoring_side_and_counts_per_group(self):
        buf = td.RolloutStorage(3, N, torch.device("cpu"))
        td.collect_rollout_fast(GoalEnv(), FakeModel(), buf, None)
        self.assertEqual(buf.goal_side[1, :2].tolist(), [1, -1])
        self.assertEqual(int(buf.goal_side.abs().sum()), 2)
        live = td.live_goal_counts(buf.goal_side, {"nexto": (0, 1), "qm": (1, 2), "pool": (2, 2)})
        self.assertEqual(live["live_for_vs_nexto"], 1.0)
        self.assertEqual(live["live_share_vs_nexto"], 1.0)
        self.assertEqual(live["live_against_vs_qm"], 1.0)
        self.assertEqual(live["live_share_vs_qm"], 0.0)
        self.assertNotIn("live_for_vs_pool", live)


class InPlaceStateEnv(FakeEnv):
    """Like the real simulator: every step rewrites one persistent state buffer in place."""

    def __init__(self):
        super().__init__({})
        self.state = torch.zeros((N, 2, 4))
        self.obs = {**self.obs, "state": self.state}

    def step(self, actions):
        out = super().step(actions)
        self.state.add_(1.0)
        self.obs = {**self.obs, "state": self.state}
        done = torch.zeros(N, dtype=torch.uint8)
        return NS(obs=self.obs, rewards=out.rewards, terminated=done, truncated=out.truncated, done=done)


class RecordingSlide:
    def __init__(self):
        self.seen = []

    def bonus(self, actions, prev, cur, done):
        self.seen.append((prev[0, 0, 0].item(), cur[0, 0, 0].item()))
        return torch.zeros(actions.shape)


class SlideStateTest(unittest.TestCase):
    def test_bonus_sees_the_state_before_the_step_not_the_live_buffer(self):
        slide = RecordingSlide()
        td.collect_rollout_fast(InPlaceStateEnv(), FakeModel(), td.RolloutStorage(3, N, torch.device("cpu")),
                                None, slide=slide)
        self.assertEqual(slide.seen, [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)])


class HighVramFlagTest(unittest.TestCase):
    def test_presets_and_explicit_override(self):
        a = td.parse_args([])
        self.assertEqual((a.rollout_steps, a.pool_size), (32, 8))
        b = td.parse_args(["--high-vram"])
        self.assertEqual((b.rollout_steps, b.pool_size), (64, 32))
        c = td.parse_args(["--high-vram", "--rollout-steps", "48"])
        self.assertEqual((c.rollout_steps, c.pool_size), (48, 32))


class OpponentMaskTest(unittest.TestCase):
    def test_exclude_orange_drops_only_opponent_seats(self):
        buf = td.RolloutStorage(3, 4, torch.device("cpu"))
        buf.exclude_orange(2)
        keep = torch.zeros(3 * 4 * 2, dtype=torch.bool)
        keep[buf.valid_idx] = True
        keep = keep.view(3, 4, 2)
        self.assertFalse(bool(keep[:, :2, 1].any()))
        self.assertTrue(bool(keep[:, :2, 0].all()) and bool(keep[:, 2:, :].all()))
        self.assertEqual(int(buf.valid_idx.numel()), 3 * (4 * 2 - 2))

    def test_ppo_update_trains_on_valid_samples_only(self):
        torch.manual_seed(0)
        buf = td.RolloutStorage(4, 8, torch.device("cpu"))
        for name in ("q", "kvp", "logp", "values", "rewards", "next_values"):
            getattr(buf, name).normal_()
        buf.actions.random_(0, 90)
        buf.terminated.zero_()
        buf.truncated.zero_()
        buf.exclude_orange(4)
        model = td.StrikerNet()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        stats = td.ppo_update_fast(model, opt, buf, epochs=1, minibatch_size=16, gamma=0.99, lam=0.95,
                                   clip_eps=0.2, vf_coef=0.5, ent_coef=0.01, grad_clip=0.5, amp_dtype=None)
        self.assertTrue(all(torch.isfinite(torch.tensor(stats))))


if __name__ == "__main__":
    unittest.main()
