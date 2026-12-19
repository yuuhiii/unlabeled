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


if __name__ == "__main__":
    unittest.main()
