"""StrikerNet norm folding: same function, gradients and checkpoints as plain norms."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python.rl_arch import StrikerNet, _PreNormResBlock, norm_linear  # noqa: E402


def _randomized(module: nn.Module) -> nn.Module:
    with torch.no_grad():
        for p in module.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    return module


class NormLinearTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(3)

    def _compare(self, bias: bool) -> None:
        norm = _randomized(nn.LayerNorm(24)).double()
        linear = _randomized(nn.Linear(24, 7, bias=bias)).double()
        x = (torch.randn(50, 24, dtype=torch.float64) * 3.0 + 1.0).requires_grad_()
        params = [x, *norm.parameters(), *linear.parameters()]
        target = torch.randn(50, 7, dtype=torch.float64)
        plain = linear(norm(x))
        folded = norm_linear(norm, linear, x)
        torch.testing.assert_close(folded, plain, rtol=1e-5, atol=1e-5)
        want = torch.autograd.grad((plain * target).sum(), params)
        got = torch.autograd.grad((folded * target).sum(), params)
        for g, w in zip(got, want, strict=True):
            torch.testing.assert_close(g, w, rtol=1e-5, atol=1e-4)

    def test_matches_plain_modules(self) -> None:
        self._compare(bias=True)

    def test_matches_plain_modules_without_bias(self) -> None:
        self._compare(bias=False)

    def test_statistics_stay_fp32_under_bf16_autocast(self) -> None:
        norm, linear = _randomized(nn.LayerNorm(64)), _randomized(nn.Linear(64, 8))
        x = torch.randn(256, 64) * 0.01 + 5.0
        want = linear(norm(x))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            got = norm_linear(norm, linear, x)
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertLess((got.float() - want).abs().max().item(), 0.05 * want.std().item())


class ResBlockPrecisionTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.block = _randomized(_PreNormResBlock(64))
        self.x = torch.randn(512, 64)

    def test_full_precision_output_is_unchanged(self) -> None:
        blk, x = self.block, self.x
        want = x + blk.fc2(torch.nn.functional.silu(norm_linear(blk.norm, blk.fc1, x)))
        self.assertTrue(torch.equal(blk(x), want))

    def test_residual_stays_bf16_and_close_under_autocast(self) -> None:
        want = self.block(self.x)
        params = list(self.block.parameters())
        want_grads = torch.autograd.grad(want.square().mean(), params)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            got = self.block(self.x)
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertLess((got.float() - want).norm() / want.norm(), 0.01)
        got_grads = torch.autograd.grad(got.float().square().mean(), params)
        for g, w in zip(got_grads, want_grads, strict=True):
            self.assertLess((g - w).norm() / w.norm(), 0.02)


class StrikerNetFoldTest(unittest.TestCase):
    def test_every_entry_point_agrees_with_plain_norms(self) -> None:
        torch.manual_seed(5)
        for critic in (0, 48):
            net = _randomized(StrikerNet(d_model=32, d_pad=16, critic_d_model=critic))
            obs = {"q": torch.randn(20, 32), "kvp": torch.randn(20, 242)}
            core, pads = net._features(obs)
            shared = net.fuse(torch.cat((net.core_in(core), net.pad_in(pads)), dim=-1))
            own = shared if not critic else net.critic_fuse(
                torch.cat((net.critic_core_in(core), net.critic_pad_in(pads)), dim=-1))
            for h, blocks, norm, head, got in (
                (shared, net.actor_blocks, net.actor_norm, net.actor_head, net.actor_logits(obs)),
                (own, net.critic_blocks, net.critic_norm, net.critic_head,
                 net.forward_value(obs).unsqueeze(-1)),
            ):
                for blk in blocks:
                    h = h + blk.fc2(torch.nn.functional.silu(blk.fc1(blk.norm(h))))
                torch.testing.assert_close(got, head(norm(h)), rtol=1e-4, atol=1e-4)
            logits, value = net(obs)
            torch.testing.assert_close(logits, net.actor_logits(obs))
            torch.testing.assert_close(value, net.forward_value(obs))


if __name__ == "__main__":
    unittest.main()
