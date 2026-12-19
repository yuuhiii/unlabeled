"""Load an exported StrikerNet ``model.pt`` and pick actions on CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rl_arch import StrikerNet


class Policy:
    def __init__(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.model = StrikerNet.from_arch_config(payload["arch_config"])
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.eval()
        self.table = np.asarray(payload["action_table"], dtype=np.float32)
        self.ticks = int(payload.get("ticks", 8))

    @torch.inference_mode()
    def act(self, q: np.ndarray, kv: np.ndarray, stochastic: bool = False) -> np.ndarray:
        obs = {"q": torch.from_numpy(q)[None], "kv": torch.from_numpy(kv)[None]}
        logits, _ = self.model.forward_all(obs)
        if stochastic:
            idx = int(torch.distributions.Categorical(logits=logits).sample())
        else:
            idx = int(logits.argmax(dim=-1))
        return self.table[idx].copy()
