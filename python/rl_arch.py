"""Custom fast, seat-equivariant RL policy/value architecture and 90-action table.

Pure PyTorch + NumPy (no CUDA extension dependency at import or inference time)
so the exact same model and discrete action lookup table run in both GPU PPO
training (``RLTrainEnv``) and CPU RLBotGUI inference (``rlbot_d3_bot``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

__all__ = [
    "ACTION_DIM_90",
    "NEXTO_Q_DIM",
    "NEXTO_KV_TOKENS",
    "NEXTO_KV_DIM",
    "NEXTO_FLAT_DIM",
    "build_action_table_90",
    "StrikerNet",
    "build_striker_net",
]

ACTION_DIM_90 = 90
NEXTO_Q_DIM = 32
NEXTO_KV_TOKENS = 37
NEXTO_KV_DIM = 24
NEXTO_FLAT_DIM = NEXTO_Q_DIM + NEXTO_KV_TOKENS * NEXTO_KV_DIM  # 920


def build_action_table_90() -> np.ndarray:
    """Return the standard 90-action Rocket League discrete lookup table.

    Layout is ``[90, 8]`` float32 with channels:
    ``[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]``.

    - 24 ground actions: ``throttle in {-1, 0, 1}``, ``steer in {-1, 0, 1}``,
      ``boost in {0, 1}`` (only with ``throttle == 1``), ``handbrake in {0, 1}``.
      Covers smooth ground-dribble feathering, braking, and powerslide cuts.
    - 18 jump / flip / flick actions: ``pitch in {-1, 0, 1}``,
      ``yaw in {-1, 0, 1}``, ``roll = 0``, ``jump = 1``, ``boost in {0, 1}``.
      Covers jumps, double jumps, fast aerials, speedflips, and 45/90 flicks.
    - 48 3D aerial actions: ``pitch in {-1, 0, 1}``, ``yaw in {-1, 0, 1}``,
      ``roll in {-1, 0, 1}``, ``jump = 0``, ``boost in {0, 1}`` (excluding
      ``pitch == roll == 0``, which are already in ground). Covers full 3D air
      dribbles, directional air-roll adjustments, and recoveries.
    """
    actions: list[list[float]] = []

    # 24 ground actions
    for throttle in (-1.0, 0.0, 1.0):
        for steer in (-1.0, 0.0, 1.0):
            for boost in (0.0, 1.0):
                if boost == 1.0 and throttle != 1.0:
                    continue
                for handbrake in (0.0, 1.0):
                    actions.append(
                        [throttle, steer, 0.0, steer, 0.0, 0.0, boost, handbrake]
                    )

    # 66 aerial + jump/flip actions (18 jump/flip + 48 aerial)
    for pitch in (-1.0, 0.0, 1.0):
        for yaw in (-1.0, 0.0, 1.0):
            for roll in (-1.0, 0.0, 1.0):
                for jump in (0.0, 1.0):
                    for boost in (0.0, 1.0):
                        if pitch == 0.0 and roll == 0.0 and jump == 0.0:
                            continue
                        if jump == 1.0 and roll != 0.0:
                            continue
                        throttle = boost
                        steer = yaw
                        actions.append(
                            [throttle, steer, pitch, yaw, roll, jump, boost, 0.0]
                        )

    table = np.asarray(actions, dtype=np.float32)
    assert table.shape == (ACTION_DIM_90, 8), f"unexpected shape {table.shape}"
    return table


def _ortho_init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class _PreNormResBlock(nn.Module):
    """Pre-norm residual MLP block with SiLU activation."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = _ortho_init(nn.Linear(width, width), gain=math.sqrt(2.0))
        self.fc2 = _ortho_init(nn.Linear(width, width), gain=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        return x + self.fc2(h)


class StrikerNet(nn.Module):
    """Fast, seat-equivariant 1v1 Actor-Critic for Nexto ``(q, kv)`` obs.

    Design highlights:
    - Canonicalizes ``kv[:, 0]`` (Blue slot) and ``kv[:, 1]`` (Orange slot)
      into ``(self_tok, opp_tok)`` using ``kv[:, 0, 0]`` (``is_self``), making
      the policy 100% invariant between Blue and Orange seats.
    - Appends 8 physics-aligned geometric interaction features (car-ball
      distance, yaw-local relative ball velocity, opp-to-ball vector, opp
      distance) for crisp ground/air dribble control and challenge timing.
    - Replaces full 37x37 self-attention with single-query 4-head cross-
      attention over the 34 boost pads (>97% fewer attention FLOPs).
    - Uses split Pre-Norm Residual Actor and Critic trunks so value-loss
      gradients never interfere with policy precision.
    """

    accepts_dict_obs: bool = True

    def __init__(
        self,
        action_dim: int = ACTION_DIM_90,
        *,
        d_model: int = 384,
        d_pad: int = 128,
        n_heads: int = 4,
        n_blocks: int = 2,
    ) -> None:
        super().__init__()
        if d_pad % n_heads != 0:
            raise ValueError(f"d_pad ({d_pad}) must be divisible by n_heads ({n_heads})")
        self.action_dim = int(action_dim)
        self.d_model = int(d_model)
        self.d_pad = int(d_pad)
        self.n_heads = int(n_heads)
        self.n_blocks = int(n_blocks)
        self.head_dim = self.d_pad // self.n_heads

        # Core input: q[32] + self_yaw[24] + opp_yaw[24] + ball_yaw[24] + geom[8] = 112
        core_in = NEXTO_Q_DIM + 3 * NEXTO_KV_DIM + 8
        self.core_in = nn.Sequential(
            _ortho_init(nn.Linear(core_in, self.d_model), gain=math.sqrt(2.0)),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )

        # Single-query cross-attention from core state to 34 boost pads.
        self.pad_q = _ortho_init(nn.Linear(self.d_model, self.d_pad), gain=1.0)
        self.pad_kv = _ortho_init(nn.Linear(NEXTO_KV_DIM, 2 * self.d_pad), gain=1.0)
        self.pad_norm = nn.LayerNorm(self.d_pad)

        # Fuse core state + pad context.
        self.fuse = nn.Sequential(
            _ortho_init(nn.Linear(self.d_model + self.d_pad, self.d_model), gain=math.sqrt(2.0)),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )

        # Split Pre-Norm Residual trunks for Actor and Critic.
        self.actor_blocks = nn.ModuleList(
            [_PreNormResBlock(self.d_model) for _ in range(self.n_blocks)]
        )
        self.actor_norm = nn.LayerNorm(self.d_model)
        self.actor_head = _ortho_init(nn.Linear(self.d_model, self.action_dim), gain=0.01)

        self.critic_blocks = nn.ModuleList(
            [_PreNormResBlock(self.d_model) for _ in range(self.n_blocks)]
        )
        self.critic_norm = nn.LayerNorm(self.d_model)
        self.critic_head = _ortho_init(nn.Linear(self.d_model, 1), gain=1.0)

    def arch_config(self) -> dict[str, Any]:
        return {
            "type": "StrikerNet",
            "action_dim": self.action_dim,
            "d_model": self.d_model,
            "d_pad": self.d_pad,
            "n_heads": self.n_heads,
            "n_blocks": self.n_blocks,
        }

    @classmethod
    def from_arch_config(cls, cfg: Mapping[str, Any]) -> "StrikerNet":
        return cls(
            action_dim=int(cfg.get("action_dim", ACTION_DIM_90)),
            d_model=int(cfg.get("d_model", 384)),
            d_pad=int(cfg.get("d_pad", 128)),
            n_heads=int(cfg.get("n_heads", 4)),
            n_blocks=int(cfg.get("n_blocks", 2)),
        )

    @staticmethod
    def _unpack_obs(obs: Mapping[str, torch.Tensor] | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(obs, Mapping):
            return obs["q"], obs["kv"]
        # Flat fallback: [B, 920] -> q [B, 32], kv [B, 37, 24]
        q = obs[..., :NEXTO_Q_DIM]
        kv = obs[..., NEXTO_Q_DIM:].reshape(*obs.shape[:-1], NEXTO_KV_TOKENS, NEXTO_KV_DIM)
        return q, kv

    def _encode(self, obs: Mapping[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        q, kv = self._unpack_obs(obs)
        # Canonicalize slot 0 (Blue) and slot 1 (Orange) into (self, opp).
        is_tok0_self = (kv[:, 0, 0] > 0.5).unsqueeze(-1)
        self_tok = torch.where(is_tok0_self, kv[:, 0], kv[:, 1])
        opp_tok = torch.where(is_tok0_self, kv[:, 1], kv[:, 0])
        ball_tok = kv[:, 2]
        pad_toks = kv[:, 3:NEXTO_KV_TOKENS]  # [B, 34, 24]

        # Physics-aligned geometric interaction cues (all yaw-local, already scaled / 2300).
        ball_pos = ball_tok[:, 5:8]
        ball_vel = ball_tok[:, 8:11]
        self_vel = self_tok[:, 8:11]
        opp_pos = opp_tok[:, 5:8]
        ball_dist = torch.linalg.vector_norm(ball_pos, dim=-1, keepdim=True)
        rel_ball_vel = ball_vel - self_vel
        opp_ball_rel = ball_pos - opp_pos
        opp_dist = torch.linalg.vector_norm(opp_pos, dim=-1, keepdim=True)

        core_feat = torch.cat(
            (q, self_tok, opp_tok, ball_tok, ball_dist, rel_ball_vel, opp_ball_rel, opp_dist),
            dim=-1,
        )
        core = self.core_in(core_feat)  # [B, d_model]

        # 4-head single-query boost-pad cross-attention as plain einsums:
        # SDPA routes a 1-query x 34-key problem to FlashAttention, which spent
        # ~45% of a PPO step there; this is the same math, several times faster.
        bsz = core.shape[0]
        q_pad = self.pad_q(core).view(bsz, self.n_heads, self.head_dim)
        kv_pad = self.pad_kv(pad_toks).view(bsz, 34, 2, self.n_heads, self.head_dim)
        k_pad = kv_pad[:, :, 0]
        v_pad = kv_pad[:, :, 1]
        scores = torch.einsum("bhd,bthd->bht", q_pad, k_pad) * (self.head_dim ** -0.5)
        weights = torch.softmax(scores.float(), dim=-1).to(v_pad.dtype)
        pad_ctx = torch.einsum("bht,bthd->bhd", weights, v_pad)
        pad_ctx = self.pad_norm(pad_ctx.reshape(bsz, self.d_pad))

        return self.fuse(torch.cat((core, pad_ctx), dim=-1))

    def forward_all(
        self, obs: Mapping[str, torch.Tensor] | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass ``(logits [B, A], value [B])`` for fast PPO & inference."""
        h = self._encode(obs)
        ha = h
        for blk in self.actor_blocks:
            ha = blk(ha)
        logits = self.actor_head(self.actor_norm(ha))

        hc = h
        for blk in self.critic_blocks:
            hc = blk(hc)
        value = self.critic_head(self.critic_norm(hc)).squeeze(-1)
        return logits, value

    def forward(
        self, obs: Mapping[str, torch.Tensor] | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_all(obs)

    def distribution(self, obs: Mapping[str, torch.Tensor] | torch.Tensor) -> Categorical:
        logits, _ = self.forward_all(obs)
        return Categorical(logits=logits.float())

    def value(self, obs: Mapping[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        _, val = self.forward_all(obs)
        return val.float()

    def act_and_value(
        self,
        obs: Mapping[str, torch.Tensor] | torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(actions [B], logp [B], value [B])`` in a single forward pass."""
        logits, val = self.forward_all(obs)
        dist = Categorical(logits=logits.float())
        if deterministic:
            actions = logits.argmax(dim=-1)
        else:
            actions = dist.sample()
        logp = dist.log_prob(actions)
        return actions, logp, val.float()

    def evaluate_actions_and_value(
        self,
        obs: Mapping[str, torch.Tensor] | torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(logp [B], entropy [B], value [B])`` in a single forward pass."""
        logits, val = self.forward_all(obs)
        dist = Categorical(logits=logits.float())
        return dist.log_prob(actions), dist.entropy(), val.float()


def build_striker_net(
    action_dim: int = ACTION_DIM_90,
    d_model: int = 384,
    d_pad: int = 128,
    n_heads: int = 4,
    n_blocks: int = 2,
    **_unused: Any,
) -> StrikerNet:
    """Profile factory entrypoint for ``python.rl_profile.build_policy``."""
    return StrikerNet(
        action_dim=action_dim,
        d_model=d_model,
        d_pad=d_pad,
        n_heads=n_heads,
        n_blocks=n_blocks,
    )
