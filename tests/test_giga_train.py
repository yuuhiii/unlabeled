"""Giga bot training pieces on CPU: specs, schedules, league, zero-sum learning step."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import train_d3_1v1 as td  # noqa: E402
from train_giga import match_win_pct  # noqa: E402

from python.giga_arch import GigaNet  # noqa: E402
from python.giga_league import League, copy_state, elo_gap  # noqa: E402
from python.giga_learner import Learner, Ramp, SafePoint, StepSettings, zero_sum_  # noqa: E402
from python.giga_profile import build_giga_profile, giga_obs_spec, reset_weights, reward_weights  # noqa: E402
from python.giga_stats import TOKEN_DIM, demo_stats, demo_threats, goal_split, rollout_stats  # noqa: E402


def _net() -> GigaNet:
    torch.manual_seed(1)
    return GigaNet(d_model=32, d_pad=8, n_blocks=1, critic_d_model=32, critic_blocks=1)


def _rollout(net: GigaNet, t: int = 8, n: int = 32, device: str = "cpu") -> td.RolloutStorage:
    buf = td.RolloutStorage(t, n, torch.device(device))
    buf.q.copy_(torch.randn_like(buf.q))
    buf.kvp.copy_(torch.randn_like(buf.kvp))
    obs = {"q": buf.q.reshape(-1, 32).float(), "kvp": buf.kvp.reshape(-1, 242).float()}
    with torch.no_grad():
        act, logp, value = net.act_and_value(obs)
    buf.actions.copy_(act.view(t, n, 2))
    buf.logp.copy_(logp.view(t, n, 2))
    buf.values.copy_(value.view(t, n, 2))
    buf.next_values.zero_()
    buf.truncated.zero_()
    buf.terminated.copy_((torch.rand(t, n) < 0.2).to(torch.uint8))
    side = torch.sign(torch.randn(t, n, device=buf.terminated.device)) * buf.terminated
    buf.rewards.copy_(torch.stack((side, -side), dim=-1))
    return buf


class ProfileTest(unittest.TestCase):
    def test_only_jump_and_respawn_fields_change(self) -> None:
        from python.rl_schema import make_obs_profile
        base = make_obs_profile("nexto_packed")["sections"][0]["fields"]
        ours = giga_obs_spec()["sections"][0]["fields"]
        self.assertEqual([i for i, (a, b) in enumerate(zip(ours, base)) if a != b], [0, 1, 2, 3, 4, 21])
        self.assertEqual(ours[2]["property"], "flip_time")

    def test_demo_state_is_visible(self) -> None:
        q, tokens = (giga_obs_spec()["sections"][i]["fields"] for i in (0, 2))
        self.assertEqual([f["property"] for f in (q[21], tokens[21], tokens[45])], ["respawn_timer"] * 3)
        self.assertEqual([(tokens[i]["property"], tokens[i]["slot"]) for i in (3, 27)],
                         [("is_supersonic", 0), ("is_supersonic", 1)])

    def test_profiles_validate(self) -> None:
        for kickoff_only in (False, True):
            build_giga_profile(soccar_dir="x", count=4, kickoff_only=kickoff_only, with_state=kickoff_only)

    def test_scaffold_vanishes(self) -> None:
        self.assertEqual(reward_weights(0.0), [1.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(sum(reset_weights(0.4)), 1.0)


class ScheduleTest(unittest.TestCase):
    def test_ramp(self) -> None:
        ramp = Ramp(1.0, 0.0, 10.0, 20.0)
        self.assertEqual([ramp.at(x) for x in (0, 15, 99)], [1.0, 0.5, 0.0])
        geo = Ramp(1e-3, 1e-5, 0.0, 100.0, geometric=True)
        self.assertAlmostEqual(geo.at(50), 1e-4)
        self.assertEqual(geo.at(50.1), geo.at(50.4))

    def test_match_win_pct(self) -> None:
        self.assertAlmostEqual(match_win_pct(10, 10, 10), 50.0, places=3)
        self.assertGreater(match_win_pct(20, 10, 10), 90.0)


class LeagueTest(unittest.TestCase):
    def test_keeps_first_last_and_even_spread(self) -> None:
        league = League(capacity=4)
        for steps in range(12):
            league.add({}, steps, 0.0)
        kept = [p.steps for p in league.pasts]
        self.assertEqual((kept[0], kept[-1], len(kept)), (0, 11, 4))

    def test_prefers_rivals_that_beat_us(self) -> None:
        league = League()
        league.add({}, 0, 0.0)
        league.add({}, 1, 0.0)
        for _ in range(50):
            league.record(league.pasts[0], 90, 10)
            league.record(league.pasts[1], 30, 70)
        rng = random.Random(0)
        hard = sum(league.pick(rng) is league.pasts[1] for _ in range(1000))
        self.assertGreater(hard, 700)

    def test_elo_gap(self) -> None:
        self.assertAlmostEqual(elo_gap(5, 5), 0.0)
        self.assertGreater(elo_gap(50, 5), 300.0)


class LearnerTest(unittest.TestCase):
    def test_zero_sum(self) -> None:
        x = zero_sum_(torch.tensor([[3.0, 1.0], [1.0, -1.0]]))
        torch.testing.assert_close(x, torch.tensor([[1.0, -1.0], [1.0, -1.0]]))

    def test_update_learns_and_moves_ema_slowly(self) -> None:
        net = _net()
        learner = Learner(net, lr=1e-3, minibatch_size=64, amp_dtype=None, graphed=False)
        before = {k: v.clone() for k, v in net.state_dict().items()}
        stats = learner.update(_rollout(net), StepSettings(0.99, 0.95, 0.01, 0.3))
        self.assertAlmostEqual(stats["kept_share"], 0.3, delta=0.08)
        self.assertGreater(stats["actor_grad"], 0.0)
        self.assertGreater(stats["critic_grad"], 0.0)
        name = "actor_head.weight"
        moved = (net.state_dict()[name] - before[name]).abs().max()
        ema_moved = (learner.ema.state_dict()[name] - before[name]).abs().max()
        self.assertGreater(float(moved), 0.0)
        self.assertAlmostEqual(float(ema_moved / moved), 0.01, delta=0.002)

    def test_update_ends_early_once_the_policy_moved_too_far(self) -> None:
        net = _net()
        learner = Learner(net, lr=1e-3, minibatch_size=32, amp_dtype=None, graphed=False)
        buf = _rollout(net)
        free = learner.update(buf, StepSettings(0.99, 0.95, 0.01, 0.5))
        capped = learner.update(buf, StepSettings(0.99, 0.95, 0.01, 0.5, max_kl=-1.0))
        self.assertGreater(free["opt_steps"], 2.0)
        self.assertEqual(capped["opt_steps"], 1.0)

    def test_safe_point_returns_to_the_last_solid_weights(self) -> None:
        learner = Learner(_net(), lr=1e-3, minibatch_size=64, amp_dtype=None, graphed=False)
        safe = SafePoint(learner, floor=90.0, solid=97.0, streak=2)

        def shift(by: float) -> None:
            with torch.no_grad():
                for net in (learner.model, learner.ema):
                    for p in net.parameters():
                        p.add_(by)

        def weights(net: GigaNet) -> torch.Tensor:
            return torch.cat([p.detach().flatten() for p in net.parameters()])

        shift(0.1)
        self.assertFalse(safe.watch(99.0))
        self.assertFalse(safe.watch(99.0))
        good = weights(learner.ema)
        shift(0.1)
        self.assertFalse(safe.watch(99.0))
        self.assertFalse(safe.watch(93.0))
        self.assertFalse(safe.watch(99.0))
        self.assertTrue(safe.watch(46.0))
        self.assertTrue(torch.equal(weights(learner.ema), good))
        self.assertTrue(torch.equal(weights(learner.model), good))

    def test_ema_keeps_no_autograd_history(self) -> None:
        net = _net()
        learner = Learner(net, lr=1e-3, minibatch_size=64, amp_dtype=None, graphed=False)
        learner.update(_rollout(net), StepSettings(0.99, 0.95, 0.01, 0.3))
        for name, p in learner.ema.named_parameters():
            self.assertFalse(p.requires_grad, name)
            self.assertIsNone(p.grad_fn, name)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_learning_rate_change_re_records_the_step(self) -> None:
        net = _net().cuda()
        learner = Learner(net, lr=1e-3, minibatch_size=64, amp_dtype=torch.bfloat16)
        buf = _rollout(net, device="cuda")
        for lr in (1e-3, 1e-3, 1e-3, 5e-4, 2e-4):
            learner.set_lr(lr)
            before = net.actor_head.weight.detach().clone()
            learner.update(buf, StepSettings(0.99, 0.95, 0.01, 0.3))
            self.assertGreater(float((net.actor_head.weight.detach() - before).abs().max()), 0.0)

    def test_critic_learns_who_scores(self) -> None:
        net = _net()
        learner = Learner(net, lr=3e-3, minibatch_size=128, amp_dtype=None, graphed=False)
        buf = _rollout(net)
        side = torch.sign(buf.q[:, :, 0, 6] - buf.q[:, :, 1, 6]).float()
        first = last = None
        for _ in range(60):
            buf.terminated.fill_(1)
            buf.rewards.copy_(torch.stack((side, -side), dim=-1))
            stats = learner.update(buf, StepSettings(0.99, 0.95, 0.0, 0.5))
            obs = {"q": buf.q.reshape(-1, 32).float(), "kvp": buf.kvp.reshape(-1, 242).float()}
            with torch.no_grad():
                buf.values.copy_(net.forward_value(obs).view_as(buf.values))
            first = stats["vf"] if first is None else first
            last = stats["vf"]
        self.assertLess(last, first)

    def test_pool_rows_stay_out(self) -> None:
        net = _net()
        buf = _rollout(net)
        buf.exclude_orange(16)
        self.assertEqual(buf.valid_idx.numel(), 8 * (32 * 2 - 16))
        Learner(net, lr=1e-3, minibatch_size=64, amp_dtype=None, graphed=False).update(
            buf, StepSettings(0.99, 0.95, 0.01, 0.3))


class StatsTest(unittest.TestCase):
    def test_demo_threats_and_outcomes(self) -> None:
        q = torch.zeros(32, 3, 2, 32)
        t = torch.arange(32) / 15.0
        q[:, :, 1, 6] = ((1500.0 - 2300.0 * (t - 0.2).clamp(min=0.0)) / -2300.0)[:, None]
        q[4:, :, 1, 9] = 1.0
        q[:, 2, 0, 5] = 1000.0 / 2300.0
        q[13:, 0, 0, 21] = 1.0
        threat = demo_threats(q)
        self.assertTrue(threat[5, :2, 0].all())
        self.assertFalse(threat[:4].any() or threat[:, 2].any() or threat[:, :, 1].any())
        stats = demo_stats(q, 1.0 / 15.0)
        self.assertAlmostEqual(stats["demo_survived_pct"], 50.0)
        self.assertAlmostEqual(stats["demos_per_min"], 1.0 / (31 * 3 / 15.0 / 60.0), places=4)
        self.assertNotIn("demo_survived_pct", demo_stats(torch.zeros(32, 3, 2, 32), 1.0 / 15.0))

    def test_goal_split_and_rollout_stats(self) -> None:
        rewards = torch.tensor([[[1.0, -1.0], [-1.0, 1.0], [0.1, 0.0]]])
        done = torch.tensor([[1, 1, 0]], dtype=torch.uint8)
        self.assertEqual(goal_split(rewards, done, [(0, 1), (1, 3)]), [(1, 0), (0, 1)])
        net = _net()
        stats = rollout_stats(_rollout(net), net.action_table, stride=1)
        self.assertGreaterEqual(stats["hold_boost_pct"], 0.0)

    def test_ball_idle_counts_only_a_resting_ball(self) -> None:
        net = _net()
        buf = _rollout(net)
        ball_velocity = slice(2 * TOKEN_DIM + 8, 2 * TOKEN_DIM + 11)
        buf.kvp[..., ball_velocity] = 1.0
        buf.kvp[0, :, :, ball_velocity] = 0.0
        stats = rollout_stats(buf, net.action_table, stride=1)
        self.assertAlmostEqual(stats["ball_idle_pct"], 100.0 / len(buf.kvp), places=3)


if __name__ == "__main__":
    unittest.main()
