"""Nexto (Rolv-Arild/Necto, rlbot-support/Nexto) as a batched GPU opponent.

The ``nexto`` obs profile emits Nexto's own observation layout for 1v1 (players,
ball, 34 pads; 37 tokens x 24), so its TorchScript actor runs on the env's obs
tensors directly. The packed ``nexto_packed`` profile emits ``q`` + ``kvp``
instead; :func:`python.rl_arch.unpack_kv` rebuilds the full ``kv`` Nexto needs
from those 242 fields (the omitted pad fields are schema constants). Actions
index Nexto's lookup table, which is why the D3 profile trains on that table :3
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import torch

try:
    from python.rl_arch import PACKED_KV_DIM, unpack_kv
except ModuleNotFoundError:  # imported with only ``python/`` on sys.path
    from rl_arch import PACKED_KV_DIM, unpack_kv

NEXTO_TOKENS = 37
_CPU_PIN = b'device=torch.device("cpu")'


def load_nexto_actor(model_path: str | Path, device: torch.device) -> torch.jit.ScriptModule:
    """Load Nexto's TorchScript actor on ``device``.

    The archive was traced on CPU and its ControlsPredictorDot code pins one constant
    with ``device=torch.device("cpu")``, so plain ``map_location="cuda"`` fails with a
    cpu/cuda addmm mismatch. Rewrite that literal to the target device in memory.
    """
    src = io.BytesIO(Path(model_path).read_bytes())
    out = io.BytesIO()
    patched = 0
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename.endswith(".py") and _CPU_PIN in data:
                data = data.replace(_CPU_PIN, f'device=torch.device("{device}")'.encode())
                patched += 1
            zout.writestr(info, data)
    if device.type != "cpu" and patched == 0:
        raise RuntimeError("Nexto archive layout changed: CPU device pin not found")
    out.seek(0)
    return torch.jit.load(out, map_location=device).eval()


class NextoOpponent:
    """``act_and_value``-compatible wrapper (values/logp are not produced)."""

    def __init__(self, model_path: str | Path, device: torch.device | str = "cuda",
                 deterministic: bool = True) -> None:
        self.device = torch.device(device)
        self.actor = load_nexto_actor(model_path, self.device)
        self.deterministic = deterministic  # Nexto's RLBot default is beta=1 (argmax)

    def eval(self) -> "NextoOpponent":
        return self

    @torch.no_grad()
    def logits(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        if kv.shape[-1] == PACKED_KV_DIM:
            kv = unpack_kv(kv)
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
        kv = obs["kv"] if "kv" in obs else obs["kvp"]
        return self.act(obs["q"], kv), None, None

    def act_obs(self, obs: dict[str, torch.Tensor], lo: int, hi: int) -> torch.Tensor:
        """Orange-seat actions for arenas ``[lo, hi)`` from packed or legacy obs."""
        kv = obs["kv"] if "kv" in obs else obs["kvp"]
        return self.act(obs["q"][lo:hi, 1], kv[lo:hi, 1])
