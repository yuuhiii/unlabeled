"""Nexto (Rolv-Arild/Necto, rlbot-support/Nexto) as a batched GPU opponent.

Our ``nexto`` obs profile emits Nexto's own observation layout for 1v1 (players,
ball, 34 pads; 37 tokens x 24), so its TorchScript actor runs on the env's obs
tensors directly. Actions index Nexto's lookup table, which is why the D3
profile now trains on that same table :3
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import torch

NEXTO_TOKENS = 37
_CPU_PIN = b'device=torch.device("cpu")'

# Nexto's hardcoded kickoff (rlbot-support/Nexto/bot.py KICKOFF_CONTROLS), which the
# real bot runs in every match. The original is in 4-tick blocks; resampled here to our
# 8-tick decisions, steering 16 ticks and dodging on tick 72 exactly like the original.
# Rows are [throttle, steer, pitch, yaw, roll, jump, boost, handbrake] in Nexto's table;
# the diagonal dodge uses roll because the table drops yaw while jumping (same flip).
_BOOST = (1, 0, 0, 0, 0, 0, 1, 0)
_TURN = (1, -1, 0, -1, 0, 0, 1, 0)
_JUMP = (1, 0, 0, 0, 0, 1, 1, 0)
_DODGE = (1, 0, -1, 0, 1, 1, 1, 1)
_NOSE_UP = (1, 0, 1, 0, 0, 0, 1, 0)
_RECOVER = (0, 0, 1, 0, 1, 0, 0, 0)
KICKOFF_CONTROLS = (
    [_BOOST] * 5 + [_TURN] * 2 + [_JUMP] + [_BOOST] + [_DODGE] + [_NOSE_UP] * 6 + [_RECOVER] * 5
)
_KICKOFF_TOL_UU = 20.0  # obs round-trip error is a few uu; a ball resting this close to centre is a kickoff


def kickoff_action_indices(table: torch.Tensor) -> torch.Tensor:
    """Row index in ``table`` for each kickoff step (every row must exist exactly)."""
    want = torch.tensor(KICKOFF_CONTROLS, dtype=table.dtype, device=table.device)
    match = (want.unsqueeze(1) == table.unsqueeze(0)).all(-1)
    if not bool(match.any(-1).all()):
        raise ValueError("Nexto kickoff control missing from the action table")
    return match.float().argmax(-1)


def ball_at_kickoff(q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
    """True where the ball sits still on the centre spot, from one seat's ``nexto`` obs."""
    car = q[..., 5:8].float() * 2300.0
    fwd = q[..., 11:14].float()
    rel = kv[..., 2, 5:8].float() * 2300.0
    vel = kv[..., 2, 8:11].float() * 2300.0
    theta = torch.atan2(fwd[..., 0], fwd[..., 1])
    ct, st = torch.cos(theta), torch.sin(theta)
    bx = car[..., 0] + ct * rel[..., 0] + st * rel[..., 1]
    by = car[..., 1] - st * rel[..., 0] + ct * rel[..., 1]
    still = torch.linalg.vector_norm(vel, dim=-1) < _KICKOFF_TOL_UU
    return (bx.abs() < _KICKOFF_TOL_UU) & (by.abs() < _KICKOFF_TOL_UU) & still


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
                 deterministic: bool = True, kickoff_table: torch.Tensor | None = None) -> None:
        self.device = torch.device(device)
        self.actor = load_nexto_actor(model_path, self.device)
        self.deterministic = deterministic  # Nexto's RLBot default is beta=1 (argmax)
        self._init_kickoff(kickoff_table)

    def _init_kickoff(self, table: torch.Tensor | None) -> None:
        """With the env's action table, play Nexto's scripted kickoff like the real bot :3"""
        self.kickoff_idx = None if table is None else kickoff_action_indices(table.to(self.device))
        self._kick_step: dict[tuple[int, int, int], torch.Tensor] = {}
        self._last_key: tuple[int, int, int] | None = None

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

    @torch.no_grad()
    def act_obs(self, obs: dict[str, torch.Tensor], lo: int, hi: int) -> torch.Tensor:
        """Orange seat's action for arenas ``lo:hi``, the scripted kickoff overriding the net.

        Arena ranges of the training and eval envs keep separate kickoff clocks.
        """
        q, kv = obs["q"][lo:hi, 1], obs["kv"][lo:hi, 1]
        act = self.act(q, kv)
        if self.kickoff_idx is None:
            return act
        key = (lo, hi, obs["q"].shape[0])
        step = self._kick_step.get(key)
        if step is None:
            step = torch.full((hi - lo,), -1, dtype=torch.long, device=act.device)
        step = torch.where(ball_at_kickoff(q, kv), step + 1, torch.full_like(step, -1))
        n = self.kickoff_idx.numel()
        scripted = (step >= 0) & (step < n)
        act = torch.where(scripted, self.kickoff_idx[step.clamp(0, n - 1)], act)
        self._kick_step[key] = step
        self._last_key = key
        return act

    def reset_where(self, done: torch.Tensor) -> None:
        step = self._kick_step.get(self._last_key) if self._last_key else None
        if step is not None:
            step[done.bool()] = -1
