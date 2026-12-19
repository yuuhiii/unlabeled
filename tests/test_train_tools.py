"""Unit tests for python/train_tools.py (CPU)."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.rl_arch import StrikerNet  # noqa: E402
from python.train_tools import (  # noqa: E402
    OpponentPool, ReturnNormalizer, RunLogger, StageController, elo_expected, elo_update,
)


class ReturnNormalizerTest(unittest.TestCase):
    def test_scale_invariant(self):
        torch.manual_seed(0)
        r = torch.randn(64, 32, 2).abs()
        done = torch.zeros(64, 32, dtype=torch.bool)
        done[::16] = True
        a = ReturnNormalizer((32, 2), 0.99, torch.device("cpu"), clip=1e9)
        b = ReturnNormalizer((32, 2), 0.99, torch.device("cpu"), clip=1e9)
        ra = a.normalize_(r.clone(), done)
        rb = b.normalize_(r.clone() * 60.0, done)
        self.assertTrue(torch.allclose(ra, rb, rtol=1e-4, atol=1e-6))

    def test_running_return_resets_on_done(self):
        n = ReturnNormalizer((1,), 0.5, torch.device("cpu"))
        r = torch.ones(3, 1)
        n.normalize_(r, torch.tensor([[True], [False], [False]]))
        self.assertAlmostEqual(n.ret.item(), 1.5)

    def test_state_roundtrip(self):
        a = ReturnNormalizer((4, 2), 0.99, torch.device("cpu"))
        a.normalize_(torch.rand(8, 4, 2) * 5, torch.zeros(8, 4, dtype=torch.bool))
        b = ReturnNormalizer((4, 2), 0.99, torch.device("cpu"))
        b.load_state_dict(a.state_dict())
        self.assertAlmostEqual(a.std.item(), b.std.item(), places=9)


class EloPoolTest(unittest.TestCase):
    def test_elo(self):
        self.assertAlmostEqual(elo_expected(1500, 1500), 0.5)
        ra, rb = elo_update(1000, 1000, 1.0, k=32)
        self.assertAlmostEqual(ra, 1016.0)
        self.assertAlmostEqual(rb, 984.0)

    def test_pool_capacity_keeps_newest(self):
        pool = OpponentPool(capacity=3)
        m = StrikerNet(d_model=32, d_pad=16, n_blocks=1)
        for u in range(5):
            pool.learner_elo = 1000 + 10 * u
            pool.add(m, u)
        self.assertEqual(len(pool.snapshots), 3)
        self.assertEqual(pool.snapshots[-1].update, 4)
        self.assertFalse(any(p.requires_grad for p in pool.snapshots[0].model.parameters()))

    def test_record_vs_nexto_moves_only_learner(self):
        pool = OpponentPool()
        pool.record(None, 0.0, 16)
        self.assertLess(pool.learner_elo, 1000.0)
        self.assertEqual(pool.nexto_elo, 1500.0)
        before = pool.learner_elo
        pool.record(None, 0.5, 0)
        self.assertEqual(pool.learner_elo, before)

    def test_pool_state_roundtrip(self):
        pool = OpponentPool()
        m = StrikerNet(d_model=32, d_pad=16, n_blocks=1)
        pool.add(m, 7)
        p2 = OpponentPool()
        p2.load_state_dict(pool.state_dict(), lambda: StrikerNet(d_model=32, d_pad=16, n_blocks=1))
        self.assertEqual(p2.snapshots[0].update, 7)
        self.assertIsNotNone(p2.pick(random.Random(0)))


class StageControllerTest(unittest.TestCase):
    def test_gates_open_in_order_with_patience(self):
        cfg = {"gate_patience": 2, "gate": [
            {"stage": "score", "metric": "touches_per_min", "threshold": 12, "lr": 1e-4},
            {"stage": "outplay", "metric": "elo", "threshold": 1300},
        ]}
        c = StageController.from_config(cfg)
        self.assertIsNone(c.observe({"touches_per_min": 13, "elo": 2000}))
        self.assertIsNone(c.observe({"touches_per_min": 5}))   # streak broken
        self.assertIsNone(c.observe({"touches_per_min": 13}))
        g = c.observe({"touches_per_min": 13})
        self.assertEqual((g.stage, g.lr), ("score", 1e-4))
        self.assertEqual(c.stage_name, "score")
        c.observe({"elo": 1350})
        self.assertEqual(c.observe({"elo": 1350}).stage, "outplay")
        self.assertIsNone(c.observe({"elo": 9999}))


class RunLoggerTest(unittest.TestCase):
    def test_rows_are_json_with_common_fields(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            lg = RunLogger(Path(d) / "run.jsonl")
            lg.log("train", 5, 1000, ent=torch.tensor(3.5), bad=float("nan"), terms={"goal": 0.1})
            lg.log("stage", 6, 1200, stage="score")
            lg.close()
            rows = [json.loads(line) for line in open(Path(d) / "run.jsonl", encoding="utf-8")]
        self.assertEqual([r["kind"] for r in rows], ["train", "stage"])
        self.assertEqual(rows[0]["ent"], 3.5)
        self.assertIsNone(rows[0]["bad"])
        self.assertEqual(rows[0]["terms"]["goal"], 0.1)
        self.assertTrue(all("wall_min" in r and "total_agent_steps" in r for r in rows))


class CriticTest(unittest.TestCase):
    def test_separate_critic_gradients_stay_out_of_actor(self):
        m = StrikerNet(d_model=32, d_pad=16, n_blocks=1, critic_d_model=48, critic_blocks=1)
        obs = {"q": torch.randn(4, 32), "kv": torch.randn(4, 37, 24)}
        _, v = m(obs)
        v.sum().backward()
        self.assertIsNone(m.core_in[0].weight.grad)
        self.assertIsNotNone(m.critic_core_in[0].weight.grad)
        m2 = StrikerNet.from_arch_config(m.arch_config())
        m2.load_state_dict(m.state_dict())


if __name__ == "__main__":
    unittest.main()
