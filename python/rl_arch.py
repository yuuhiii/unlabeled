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
    "pack_kv",
    "unpack_kv",
]

ACTION_DIM_90 = 90
NEXTO_Q_DIM = 32
NEXTO_KV_TOKENS = 37
NEXTO_KV_DIM = 24
NEXTO_FLAT_DIM = NEXTO_Q_DIM + NEXTO_KV_TOKENS * NEXTO_KV_DIM  # 920
NUM_PADS = NEXTO_KV_TOKENS - 3
PAD_FIELDS = [5, 6, 7, 20, 21]  # yaw-local pos xyz, size, active
# Packed kv: the 3 car/ball tokens in full + only the pad fields the net reads.
PACKED_KV_DIM = 3 * NEXTO_KV_DIM + NUM_PADS * len(PAD_FIELDS)  # 242 vs 888


def pack_kv(kv: torch.Tensor) -> torch.Tensor:
    """``[..., 37, 24] -> [..., 242]``: lossless for StrikerNet, 3.7x less memory traffic :3"""
    toks = kv[..., :3, :].flatten(-2)
    pads = kv[..., 3:NEXTO_KV_TOKENS, PAD_FIELDS].flatten(-2)
    return torch.cat((toks, pads), dim=-1)


def unpack_kv(kvp: torch.Tensor) -> torch.Tensor:
    """``[..., 242] -> [..., 37, 24]``: inverse of :func:`pack_kv` on Nexto's schema.

    Only the 34 pad rows drop fields; the Nexto profile writes them as static
    zeros except field 4 == 1, so rebuilding those constants restores the full
    ``kv`` tensor bit-exactly for observers such as the Nexto TorchScript actor.
    """
    lead = kvp.shape[:-1]
    out = kvp.new_zeros((*lead, NEXTO_KV_TOKENS, NEXTO_KV_DIM))
    toks = kvp[..., : 3 * NEXTO_KV_DIM].reshape(*lead, 3, NEXTO_KV_DIM)
    pads = kvp[..., 3 * NEXTO_KV_DIM :].reshape(*lead, NUM_PADS, len(PAD_FIELDS))
    out[..., :3, :] = toks
    out[..., 3:, 4] = 1.0
    out[..., 3:, PAD_FIELDS] = pads
    return out


def build_nexto_action_table() -> np.ndarray:
    """Nexto's exact 90-row lookup table (Rolv-Arild/Necto ``Agent.make_lookup_table``).

    Training on this table lets Nexto's action indices drive the same env as our
    policy, so it can be a live opponent. Channels as in ``build_action_table_90``.
    """
    actions: list[list[float]] = []
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:
                            continue
                        if pitch == roll == jump == 0:
                            continue
                        handbrake = jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, float(handbrake)])
    return np.asarray(actions, dtype=np.float32)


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


def norm_linear(norm: nn.LayerNorm, linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """``linear(norm(x))`` with the norm's scale and shift folded into the weights.

    Same function and same gradients, but the scale and shift gradients come
    from the weight gradient instead of a reduction over the whole batch.
    """
    unit = F.layer_norm(x.to(norm.weight.dtype), norm.normalized_shape, None, None, norm.eps)
    bias = (linear.weight * norm.bias).sum(dim=1)
    if linear.bias is not None:
        bias = bias + linear.bias
    return F.linear(unit, linear.weight * norm.weight, bias)


class _PreNormResBlock(nn.Module):
    """Pre-norm residual MLP block with SiLU activation."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = _ortho_init(nn.Linear(width, width), gain=math.sqrt(2.0))
        self.fc2 = _ortho_init(nn.Linear(width, width), gain=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc2(F.silu(norm_linear(self.norm, self.fc1, x)))
        return x.to(out.dtype) + out


class StrikerNet(nn.Module):
    """Fast, seat-equivariant 1v1 Actor-Critic for Nexto ``(q, kv)`` obs.

    Design highlights:
    - Canonicalizes ``kv[:, 0]`` (Blue slot) and ``kv[:, 1]`` (Orange slot)
      into ``(self_tok, opp_tok)`` using ``kv[:, 0, 0]`` (``is_self``), making
      the policy 100% invariant between Blue and Orange seats.
    - Appends 8 physics-aligned geometric interaction features (car-ball
      distance, yaw-local relative ball velocity, opp-to-ball vector, opp
      distance) for crisp ground/air dribble control and challenge timing.
    - Encodes the 34 boost pads as one flat vector (position, size, active
      per pad) through a single linear layer. Pad order is fixed per seat, so
      the orange seat reverses it to keep blue/orange situations identical.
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
        n_blocks: int = 2,
        critic_d_model: int = 0,
        critic_blocks: int = 0,
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.d_model = int(d_model)
        self.d_pad = int(d_pad)
        self.n_blocks = int(n_blocks)
        # critic_d_model > 0: the critic gets its own encoder + trunk of that width, so
        # value-loss gradients never touch the actor's features. 0 = legacy shared encoder.
        self.critic_d_model = int(critic_d_model)
        self.critic_n_blocks = int(critic_blocks) if critic_blocks > 0 else self.n_blocks
        cw = self.critic_d_model if self.critic_d_model > 0 else self.d_model

        # Core input: q[32] + self_yaw[24] + opp_yaw[24] + ball_yaw[24] + geom[8] = 112
        core_in = NEXTO_Q_DIM + 3 * NEXTO_KV_DIM + 8
        self.core_in = nn.Sequential(
            _ortho_init(nn.Linear(core_in, self.d_model), gain=math.sqrt(2.0)),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )

        # Flat pad encoder: 34 pads x (pos xyz, size, active) -> d_pad.
        self.pad_in = nn.Sequential(
            _ortho_init(nn.Linear(NUM_PADS * len(PAD_FIELDS), self.d_pad), gain=math.sqrt(2.0)),
            nn.LayerNorm(self.d_pad),
            nn.SiLU(),
        )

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

        if self.critic_d_model > 0:
            self.critic_core_in = nn.Sequential(
                _ortho_init(nn.Linear(core_in, cw), gain=math.sqrt(2.0)), nn.LayerNorm(cw), nn.SiLU()
            )
            self.critic_pad_in = nn.Sequential(
                _ortho_init(nn.Linear(NUM_PADS * len(PAD_FIELDS), self.d_pad), gain=math.sqrt(2.0)),
                nn.LayerNorm(self.d_pad), nn.SiLU(),
            )
            self.critic_fuse = nn.Sequential(
                _ortho_init(nn.Linear(cw + self.d_pad, cw), gain=math.sqrt(2.0)), nn.LayerNorm(cw), nn.SiLU()
            )
        self.critic_blocks = nn.ModuleList(
            [_PreNormResBlock(cw) for _ in range(self.critic_n_blocks)]
        )
        self.critic_norm = nn.LayerNorm(cw)
        self.critic_head = _ortho_init(nn.Linear(cw, 1), gain=1.0)

    def arch_config(self) -> dict[str, Any]:
        return {
            "type": "StrikerNet",
            "action_dim": self.action_dim,
            "d_model": self.d_model,
            "d_pad": self.d_pad,
            "pad_encoder": "flat",
            "n_blocks": self.n_blocks,
            "critic_d_model": self.critic_d_model,
            "critic_blocks": self.critic_n_blocks,
        }

    @classmethod
    def from_arch_config(cls, cfg: Mapping[str, Any]) -> "StrikerNet":
        return cls(
            action_dim=int(cfg.get("action_dim", ACTION_DIM_90)),
            d_model=int(cfg.get("d_model", 384)),
            d_pad=int(cfg.get("d_pad", 128)),
            n_blocks=int(cfg.get("n_blocks", 2)),
            critic_d_model=int(cfg.get("critic_d_model", 0)),
            critic_blocks=int(cfg.get("critic_blocks", 0)),
        )

    @staticmethod
    def _unpack_obs(
        obs: Mapping[str, torch.Tensor] | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(q [B,32], tokens [B,3,24], pads [B,34,5])`` from full or packed obs."""
        if isinstance(obs, Mapping) and "kvp" in obs:
            q, kvp = obs["q"], obs["kvp"]
            toks = kvp[:, : 3 * NEXTO_KV_DIM].reshape(-1, 3, NEXTO_KV_DIM)
            pads = kvp[:, 3 * NEXTO_KV_DIM :].reshape(-1, NUM_PADS, len(PAD_FIELDS))
            return q, toks, pads
        if isinstance(obs, Mapping):
            q, kv = obs["q"], obs["kv"]
        else:
            # Flat fallback: [B, 920] -> q [B, 32], kv [B, 37, 24]
            q = obs[..., :NEXTO_Q_DIM]
            kv = obs[..., NEXTO_Q_DIM:].reshape(*obs.shape[:-1], NEXTO_KV_TOKENS, NEXTO_KV_DIM)
        return q, kv[:, :3], kv[:, 3:NEXTO_KV_TOKENS, PAD_FIELDS]

    def _features(
        self, obs: Mapping[str, torch.Tensor] | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Parameter-free ``(core_feat [B,112], pads_flat [B,170])`` shared by actor and critic."""
        q, toks, pad_toks = self._unpack_obs(obs)
        # Canonicalize slot 0 (Blue) and slot 1 (Orange) into (self, opp).
        is_tok0_self = (toks[:, 0, 0] > 0.5).unsqueeze(-1)
        self_tok = torch.where(is_tok0_self, toks[:, 0], toks[:, 1])
        opp_tok = torch.where(is_tok0_self, toks[:, 1], toks[:, 0])
        ball_tok = toks[:, 2]
        pad_toks = torch.where(is_tok0_self.unsqueeze(-1), pad_toks, pad_toks.flip(1))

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
        return core_feat, pad_toks.reshape(pad_toks.shape[0], -1)

    def _encode(self, obs: Mapping[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        core_feat, pads = self._features(obs)
        return self.fuse(torch.cat((self.core_in(core_feat), self.pad_in(pads)), dim=-1))

    def forward_all(
        self, obs: Mapping[str, torch.Tensor] | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass ``(logits [B, A], value [B])`` for fast PPO & inference."""
        core_feat, pads = self._features(obs)
        h = self.fuse(torch.cat((self.core_in(core_feat), self.pad_in(pads)), dim=-1))
        ha = h
        for blk in self.actor_blocks:
            ha = blk(ha)
        logits = norm_linear(self.actor_norm, self.actor_head, ha)

        if self.critic_d_model > 0:
            hc = self.critic_fuse(
                torch.cat((self.critic_core_in(core_feat), self.critic_pad_in(pads)), dim=-1)
            )
        else:
            hc = h
        for blk in self.critic_blocks:
            hc = blk(hc)
        value = norm_linear(self.critic_norm, self.critic_head, hc).squeeze(-1)
        return logits, value

    def forward(
        self, obs: Mapping[str, torch.Tensor] | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_all(obs)

    def distribution(self, obs: Mapping[str, torch.Tensor] | torch.Tensor) -> Categorical:
        logits, _ = self.forward_all(obs)
        return Categorical(logits=logits.float())

    def actor_logits(self, obs: Mapping[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        """Actor-only forward: ``logits [B, A]`` without running the critic."""
        core_feat, pads = self._features(obs)
        h = self.fuse(torch.cat((self.core_in(core_feat), self.pad_in(pads)), dim=-1))
        for blk in self.actor_blocks:
            h = blk(h)
        return norm_linear(self.actor_norm, self.actor_head, h)

    def act_only(
        self,
        obs: Mapping[str, torch.Tensor] | torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Eager actor-only sampling helper (Gumbel-max matches ``act_and_value``)."""
        logp_all = F.log_softmax(self.actor_logits(obs).float(), dim=-1)
        if deterministic:
            return logp_all.argmax(dim=-1)
        u = torch.rand_like(logp_all).clamp_(1e-20, 1.0)
        return (logp_all - torch.log(-torch.log(u))).argmax(dim=-1)

    def value(self, obs: Mapping[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        _, val = self.forward_all(obs)
        return val.float()

    def forward_value(
        self, obs: Mapping[str, torch.Tensor] | torch.Tensor
    ) -> torch.Tensor:
        """Critic-only forward: ``value [B]`` without running actor blocks or heads."""
        core_feat, pads = self._features(obs)
        if self.critic_d_model > 0:
            hc = self.critic_fuse(
                torch.cat((self.critic_core_in(core_feat), self.critic_pad_in(pads)), dim=-1)
            )
        else:
            hc = self.fuse(torch.cat((self.core_in(core_feat), self.pad_in(pads)), dim=-1))
        for blk in self.critic_blocks:
            hc = blk(hc)
        return norm_linear(self.critic_norm, self.critic_head, hc).squeeze(-1).float()

    def act_and_value(
        self,
        obs: Mapping[str, torch.Tensor] | torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(actions [B], logp [B], value [B])`` in a single forward pass.

        Sampling is Gumbel-max (an exact categorical sample) so the whole step
        fuses under ``torch.compile`` instead of building a distribution object.
        """
        logits, val = self.forward_all(obs)
        logp_all = F.log_softmax(logits.float(), dim=-1)
        if deterministic:
            actions = logp_all.argmax(dim=-1)
        else:
            u = torch.rand_like(logp_all).clamp_(1e-20, 1.0)
            actions = (logp_all - torch.log(-torch.log(u))).argmax(dim=-1)
        logp = logp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        return actions, logp, val.float()

    def evaluate_actions_and_value(
        self,
        obs: Mapping[str, torch.Tensor] | torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(logp [B], entropy [B], value [B])`` in a single forward pass."""
        logits, val = self.forward_all(obs)
        logp_all = F.log_softmax(logits.float(), dim=-1)
        logp = logp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        entropy = -(logp_all.exp() * logp_all).sum(dim=-1)
        return logp, entropy, val.float()


def build_striker_net(
    action_dim: int = ACTION_DIM_90,
    d_model: int = 384,
    d_pad: int = 128,
    n_blocks: int = 2,
    critic_d_model: int = 0,
    critic_blocks: int = 0,
    **_unused: Any,
) -> StrikerNet:
    """Profile factory entrypoint for ``python.rl_profile.build_policy``."""
    return StrikerNet(
        action_dim=action_dim,
        d_model=d_model,
        d_pad=d_pad,
        n_blocks=n_blocks,
        critic_d_model=critic_d_model,
        critic_blocks=critic_blocks,
    )
