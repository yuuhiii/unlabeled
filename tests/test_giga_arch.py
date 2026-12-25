"""Giga bot network: exact left-right symmetry, value histogram, action table and row sampler."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "rlbot_d3_bot"), str(ROOT / "tests")]

import nexto_obs as no  # noqa: E402
from test_d3_bot import rand_arena  # noqa: E402

from python.giga_actions import build_giga_action_table, mirror_rows  # noqa: E402
from python.giga_arch import MIRROR_PADS, GigaNet, actor_parameters, critic_parameters  # noqa: E402
from python.rl_arch import build_nexto_action_table  # noqa: E402
from python.row_sampler import keep_probability, sample_rows  # noqa: E402

X_FLIP = np.array([-1.0, 1.0, 1.0], dtype=np.float32)
SPIN_FLIP = np.array([1.0, -1.0, -1.0], dtype=np.float32)
ACTION_FLIP = np.array([1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)


def _left_right(arena: no.ArenaObs) -> no.ArenaObs:
    def car(c: no.CarObs) -> no.CarObs:
        return no.CarObs(
            pos=c.pos * X_FLIP, vel=c.vel * X_FLIP, forward=c.forward * X_FLIP, up=c.up * X_FLIP,
            ang_vel=c.ang_vel * SPIN_FLIP, boost=c.boost, demoed=c.demoed, on_ground=c.on_ground,
            has_flip=c.has_flip)

    b = arena.ball
    return no.ArenaObs(
        cars=(car(arena.cars[0]), car(arena.cars[1])),
        ball=no.BallObs(b.pos * X_FLIP, b.vel * X_FLIP, b.ang_vel * SPIN_FLIP),
        pad_active=arena.pad_active[list(MIRROR_PADS)],
    )


def _obs(arena: no.ArenaObs, seat: int, prev: np.ndarray, extra: np.ndarray) -> dict[str, torch.Tensor]:
    q, kv = no.build_obs(arena, seat, prev)
    q[:5] = extra
    return {"q": torch.from_numpy(q)[None], "kv": torch.from_numpy(kv)[None]}


def _small_net() -> GigaNet:
    torch.manual_seed(3)
    net = GigaNet(d_model=64, d_pad=16, n_blocks=1, critic_d_model=64, critic_blocks=1)
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.2)
    return net.eval()


class GigaActionsTest(unittest.TestCase):
    def test_keeps_old_rows_first_and_is_unique(self) -> None:
        table = build_giga_action_table()
        np.testing.assert_array_equal(table[:90], build_nexto_action_table())
        self.assertEqual(table.shape, (123, 8))
        self.assertEqual(len(np.unique(table, axis=0)), len(np.unique(table[:90], axis=0)) + 33)

    def test_mirror_is_an_involution(self) -> None:
        table = build_giga_action_table()
        rows = mirror_rows(table)
        np.testing.assert_array_equal(rows[rows], np.arange(len(table)))
        np.testing.assert_allclose(table[rows], table * ACTION_FLIP)


class GigaNetTest(unittest.TestCase):
    def test_pad_mirror_matches_locations(self) -> None:
        np.testing.assert_allclose(no.NEXTO_PAD_LOCS[list(MIRROR_PADS)], no.NEXTO_PAD_LOCS * X_FLIP)

    def test_mirrored_game_gives_mirrored_policy_and_same_value(self) -> None:
        net = _small_net()
        rng = np.random.default_rng(0)
        spread = 0.0
        for case in range(24):
            arena, seat = rand_arena(rng), case % 2
            prev = net.action_table.numpy()[rng.integers(123)]
            extra = rng.uniform(0, 1.5, 5).astype(np.float32)
            with torch.no_grad():
                la, va = net.forward_all(_obs(arena, seat, prev, extra))
                lb, vb = net.forward_all(_obs(_left_right(arena), seat, prev * ACTION_FLIP, extra))
            torch.testing.assert_close(lb, la[:, net.action_mirror], atol=2e-3, rtol=2e-3)
            torch.testing.assert_close(va, vb, atol=1e-4, rtol=1e-4)
            spread += float((la - la[:, net.action_mirror]).abs().max())
        self.assertGreater(spread, 1.0)

    def test_split_paths_match_joint_path(self) -> None:
        net = _small_net()
        obs = _obs(rand_arena(np.random.default_rng(1)), 0, np.zeros(8, np.float32), np.zeros(5, np.float32))
        logits, value = net.forward_all(obs)
        torch.testing.assert_close(net.actor_logits(obs), logits)
        torch.testing.assert_close(net.forward_value(obs), value)

    def test_old_weights_ignore_the_new_inputs_until_trained(self) -> None:
        old = GigaNet()
        state = {k: v for k, v in old.state_dict().items() if k != "obs_version"}
        new = GigaNet()
        new.load_state_dict(state)
        q, kvp = torch.randn(16, 32), torch.randn(16, 242)
        kvp[:, 0], kvp[:, 24] = 1.0, 0.0
        kvp[:, [3, 27]] = 0.0
        want = old.forward_all({"q": q, "kvp": kvp})
        kvp[:, [3, 27]] = 1.0
        for a, b in zip(want, new.forward_all({"q": q, "kvp": kvp})):
            torch.testing.assert_close(a, b)
        again = GigaNet()
        again.load_state_dict(old.state_dict())
        self.assertGreater(again.core_in[0].weight[:, [35, 59]].abs().sum().item(), 0.0)

    def test_config_round_trip(self) -> None:
        net = _small_net()
        again = GigaNet.from_arch_config(net.arch_config())
        again.load_state_dict(net.state_dict())
        obs = _obs(rand_arena(np.random.default_rng(2)), 1, np.zeros(8, np.float32), np.ones(5, np.float32))
        torch.testing.assert_close(again.forward_all(obs)[0], net.forward_all(obs)[0])

    def test_value_histogram_decodes_to_the_return(self) -> None:
        net = _small_net()
        returns = torch.linspace(-1.0, 1.0, 41)
        target = net.value_target(returns)
        torch.testing.assert_close(target.sum(-1), torch.ones(41))
        torch.testing.assert_close((target * net.bin_centers).sum(-1), returns, atol=2e-3, rtol=0)

    def test_value_loss_fits_returns(self) -> None:
        net = _small_net().train()
        rng = np.random.default_rng(4)
        rows = [_obs(rand_arena(rng), 0, np.zeros(8, np.float32), np.zeros(5, np.float32)) for _ in range(16)]
        obs = {k: torch.cat([r[k] for r in rows]) for k in ("q", "kv")}
        returns = torch.linspace(-1.0, 1.0, 16)
        opt = torch.optim.Adam(critic_parameters(net), lr=3e-3)
        for _ in range(150):
            opt.zero_grad()
            net.value_loss(obs, returns).backward()
            opt.step()
        self.assertLess(float((net.forward_value(obs) - returns).abs().mean()), 0.05)
        self.assertTrue(all(p.grad is None for p in actor_parameters(net)))

    def test_groups_cover_every_parameter_once(self) -> None:
        net = _small_net()
        self.assertEqual(len(actor_parameters(net)) + len(critic_parameters(net)), len(list(net.parameters())))


class RowSamplerTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_share_and_bounds(self) -> None:
        size = torch.randn(200_000).abs() ** 3
        prob = keep_probability(size, 0.3, 0.1)
        self.assertAlmostEqual(float(prob.mean()), 0.3, delta=0.01)
        self.assertGreaterEqual(float(prob.min()), 0.1)
        self.assertLessEqual(float(prob.max()), 1.0)

    def test_all_zero_sizes_stay_finite(self) -> None:
        self.assertTrue(bool(torch.isfinite(keep_probability(torch.zeros(1000), 0.3, 0.1)).all()))

    def test_weighted_mean_is_unbiased(self) -> None:
        adv = torch.randn(400_000) + 0.2
        grad = torch.randn(400_000) + adv
        valid = torch.arange(0, 400_000, 2)
        rows, scaled = sample_rows(adv, valid, 0.3, 0.1)
        self.assertTrue(bool((rows % 2 == 0).all()))
        self.assertAlmostEqual(rows.numel() / valid.numel(), 0.3, delta=0.01)
        self.assertAlmostEqual(
            float((scaled[rows] * grad[rows]).mean()), float((adv[valid] * grad[valid]).mean()), delta=0.02)


if __name__ == "__main__":
    unittest.main()
