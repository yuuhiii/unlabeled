"""Nexto (Rolv-Arild/Necto, rlbot-support/Nexto) as a batched GPU opponent.

Our ``nexto`` obs profile emits Nexto's own observation layout for 1v1 (players,
ball, 34 pads; 37 tokens x 24), so its TorchScript actor runs on the env's obs
tensors directly. Actions index Nexto's lookup table, which is why the D3
profile now trains on that same table :3
"""

from __future__ import annotations

from pathlib import Path

import torch

NEXTO_TOKENS = 37


class NextoOpponent:
    """``act_and_value``-compatible wrapper (values/logp are not produced)."""

    def __init__(self, model_path: str | Path, device: torch.device | str = "cuda",
                 deterministic: bool = True) -> None:
        self.device = torch.device(device)
        self.actor = torch.jit.load(str(model_path), map_location=self.device).eval()
        self.deterministic = deterministic  # Nexto's RLBot default is beta=1 (argmax)

    def eval(self) -> "NextoOpponent":
        return self

    @torch.no_grad()
    def logits(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        b = q.shape[0]
        mask = torch.zeros((b, kv.shape[1]), device=q.device, dtype=torch.float32)
        out, _ = self.actor((q.float().reshape(b, 1, -1), kv.float(), mask))
        return out.float()

    @torch.no_grad()
    def act(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        lg = self.logits(q, kv)
        if self.deterministic:
            return lg.argmax(dim=-1)
        return torch.distributions.Categorical(logits=lg).sample()

    def act_and_value(self, obs: dict[str, torch.Tensor], deterministic: bool = True):
        return self.act(obs["q"], obs["kv"]), None, None
