"""Micro-batched PPO steps: same weights and stats as one pass over the whole minibatch."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import train_d3_1v1 as td  # noqa: E402

from python.microbatch_ppo import WARMUP_STEPS, MicrobatchPpo, PpoCoefs  # noqa: E402

COEFS = PpoCoefs(clip_eps=0.2, vf_coef=0.5, ent_coef=0.01, grad_clip=0.5)
ROWS = 256


def _batch(device: str = "cpu") -> list[torch.Tensor]:
    rows = [
        torch.randn(ROWS, td.NEXTO_Q_DIM),
        torch.randn(ROWS, td.PACKED_KV_DIM),
        torch.randint(0, td.ACTION_DIM_90, (ROWS,)),
        torch.randn(ROWS) * 0.1 - 4.5,
        torch.randn(ROWS),
        torch.randn(ROWS),
    ]
    return [r.to(device) for r in rows]


def _optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=1e-3, eps=1e-5, weight_decay=1e-4, fused=True)


def _reference(model: Any, opt: Any, batch: list[torch.Tensor], order: list[torch.Tensor],
               coefs: PpoCoefs = COEFS) -> torch.Tensor:
    stats = []
    for idx in order:
        loss, *parts = td.ppo_minibatch_loss(
            model, *batch, idx, coefs.clip_eps, coefs.vf_coef, coefs.ent_coef, None)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), coefs.grad_clip)
        opt.step()
        stats.append(torch.stack(parts))
    return torch.stack(stats).mean(dim=0)


def _assert_same_weights(got: Any, want: Any, tol: float) -> None:
    for (name, g), w in zip(got.named_parameters(), want.parameters(), strict=True):
        torch.testing.assert_close(g, w, rtol=tol, atol=tol, msg=lambda m, n=name: f"{n}: {m}")


class MicrobatchPpoTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(5)

    def _compare(self, micro_rows: int, critic_d_model: int) -> None:
        want = td.StrikerNet(critic_d_model=critic_d_model)
        got = copy.deepcopy(want)
        batch = _batch()
        order = list(torch.randperm(ROWS).split(64))
        want_stats = _reference(want, _optimizer(want), batch, order)
        steps = MicrobatchPpo(got, _optimizer(got), 64, None, micro_rows=micro_rows,
                              compiled=False, graphed=False)
        steps.begin(batch, COEFS)
        for idx in order:
            steps.step(idx)
        _assert_same_weights(got, want, 2e-5)
        torch.testing.assert_close(steps.mean_stats(), want_stats, rtol=1e-4, atol=1e-5)

    def test_matches_whole_minibatch(self) -> None:
        self._compare(16, 384)

    def test_uneven_last_slice_is_weighted(self) -> None:
        self._compare(24, 384)

    def test_shared_trunk_gradients_add_up(self) -> None:
        self._compare(16, 0)

    def test_gradients_equal_backward_bit_for_bit(self) -> None:
        for critic_d_model in (0, 384):
            model = td.StrikerNet(critic_d_model=critic_d_model)
            other = copy.deepcopy(model)
            steps = MicrobatchPpo(model, _optimizer(model), 64, None, compiled=False, graphed=False)
            for _ in range(3):
                obs = {"q": torch.randn(16, td.NEXTO_Q_DIM), "kvp": torch.randn(16, td.PACKED_KV_DIM)}
                steps._add_grads(model.actor_logits(obs).square().mean())
                steps._add_grads(model.forward_value(obs).square().mean())
                other.actor_logits(obs).square().mean().backward()
                other.forward_value(obs).square().mean().backward()
            for got, want in zip(model.parameters(), other.parameters(), strict=True):
                self.assertTrue(torch.equal(got.grad, want.grad))

    def test_begin_replaces_batch_coefs_and_stats(self) -> None:
        want = td.StrikerNet()
        got = copy.deepcopy(want)
        want_opt, got_opt = _optimizer(want), _optimizer(got)
        steps = MicrobatchPpo(got, got_opt, 64, None, micro_rows=16, compiled=False, graphed=False)
        for coefs in (COEFS, PpoCoefs(0.1, 1.0, 0.05, 0.1)):
            batch = _batch()
            order = list(torch.randperm(ROWS).split(64))
            want_stats = _reference(want, want_opt, batch, order, coefs)
            steps.begin(batch, coefs)
            for idx in order:
                steps.step(idx)
            torch.testing.assert_close(steps.mean_stats(), want_stats, rtol=1e-4, atol=1e-5)
        _assert_same_weights(got, want, 5e-5)

    def test_parameters_without_gradient_are_left_alone(self) -> None:
        model = td.StrikerNet()
        model.spare = torch.nn.Parameter(torch.ones(3))
        steps = MicrobatchPpo(model, _optimizer(model), 64, None, compiled=False, graphed=False)
        steps.begin(_batch(), COEFS)
        steps.step(torch.arange(64))
        steps.step(torch.arange(64, 128))
        self.assertTrue(torch.equal(model.spare, torch.ones(3)))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class RecordedPpoTest(unittest.TestCase):
    def test_replay_follows_new_data_lr_and_loaded_state(self) -> None:
        torch.manual_seed(5)
        want = td.StrikerNet().cuda()
        got = copy.deepcopy(want)
        want_opt, got_opt = _optimizer(want), _optimizer(got)
        steps = MicrobatchPpo(got, got_opt, 64, None, micro_rows=16, compiled=False)
        recordings = []
        with mock.patch.object(steps, "_record", side_effect=steps._record) as record:
            for update in range(5):
                if update == 3:
                    for opt in (want_opt, got_opt):
                        opt.param_groups[0]["lr"] = 3e-4
                if update == 4:
                    got_opt.load_state_dict(copy.deepcopy(got_opt.state_dict()))
                batch = _batch("cuda")
                if update:
                    for held, new in zip(steps._batch[:4], batch[:4]):
                        held.copy_(new)
                    batch[:4] = steps._batch[:4]
                order = list(torch.randperm(ROWS, device="cuda").split(64))
                want_stats = _reference(want, want_opt, batch, order)
                steps.begin(batch, COEFS)
                for idx in order:
                    steps.step(idx)
                torch.testing.assert_close(steps.mean_stats(), want_stats, rtol=1e-3, atol=1e-4)
                recordings.append(record.call_count)
        self.assertLess(WARMUP_STEPS, 4)
        self.assertEqual(recordings, [1, 1, 1, 2, 3])
        _assert_same_weights(got, want, 1e-3)


class ActInChunksTest(unittest.TestCase):
    class Echo:
        def __init__(self, act_rows: int | None) -> None:
            self.rows: list[int] = []
            if act_rows is not None:
                self.act_rows = act_rows

        def act_and_value(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
            q = obs["q"]
            self.rows.append(q.shape[0])
            return q[:, 0].long(), q[:, 0] + 0.5, obs["kvp"][:, 0]

    def test_chunks_keep_row_order(self) -> None:
        q = torch.arange(20.0).view(10, 2, 1).expand(10, 2, td.NEXTO_Q_DIM)
        kvp = torch.arange(20.0).view(10, 2, 1).expand(10, 2, td.PACKED_KV_DIM) * 2
        for act_rows, calls in ((None, [20]), (8, [8, 8, 4]), (64, [20])):
            model = self.Echo(act_rows)
            actions, logp, values = td._act_in_chunks(model, q, kvp)
            self.assertEqual(model.rows, calls)
            self.assertEqual(actions.tolist(), list(range(20)))
            self.assertEqual(logp.tolist(), [i + 0.5 for i in range(20)])
            self.assertEqual(values.tolist(), [2.0 * i for i in range(20)])


if __name__ == "__main__":
    unittest.main()
