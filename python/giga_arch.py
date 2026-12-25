"""Network of the giga bot: StrikerNet's features, exact left-right symmetry, distributional critic."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from python.giga_actions import build_giga_action_table, mirror_rows
    from python.rl_arch import (
        NEXTO_KV_DIM, NEXTO_Q_DIM, NUM_PADS, PAD_FIELDS, StrikerNet, _ortho_init, norm_linear, pack_kv,
    )
except ModuleNotFoundError:
    from giga_actions import build_giga_action_table, mirror_rows
    from rl_arch import (
        NEXTO_KV_DIM, NEXTO_Q_DIM, NUM_PADS, PAD_FIELDS, StrikerNet, _ortho_init, norm_linear, pack_kv,
    )

Q_HAS_JUMPED, Q_JUMP_AGE, Q_FLIP_AGE, Q_IS_JUMPING, Q_IS_FLIPPING = range(5)
Q_SELF_X = 5
Q_HAS_FLIP = 23
DEMOED = 21
TOKEN_SUPERSONIC = 3
OBS_VERSION = 2
JUMP_AGE_SCALE = 1.0 / 1.25
FLIP_AGE_SCALE = 1.0 / 0.65
RESPAWN_SCALE = 1.0 / 3.0
MIRRORED_BODY = (5, 8, 11, 14, 18, 19)
MIRRORED_PREV_ACTION = (25, 27, 28)
MIRROR_PADS = (
    0, 2, 1, 4, 3, 6, 5, 7, 9, 8, 11, 10, 14, 13, 12, 18, 17, 16, 15,
    21, 20, 19, 23, 22, 25, 24, 26, 28, 27, 30, 29, 32, 31, 33,
)


def _signs(width: int, negative: Sequence[int]) -> torch.Tensor:
    out = torch.ones(width)
    out[list(negative)] = -1.0
    return out


def _mirror_layout() -> tuple[torch.Tensor, torch.Tensor]:
    """``(order, sign)`` turning a packed ``kvp`` row into its left-right mirror image."""
    tokens = 3 * NEXTO_KV_DIM
    fields = len(PAD_FIELDS)
    pads = torch.arange(NUM_PADS * fields).reshape(NUM_PADS, fields)[list(MIRROR_PADS)]
    order = torch.cat((torch.arange(tokens), tokens + pads.reshape(-1)))
    sign = torch.cat((
        _signs(NEXTO_KV_DIM, MIRRORED_BODY).repeat(3),
        _signs(fields, (0,)).repeat(NUM_PADS),
    ))
    return order, sign


def _upgrade_state(module: nn.Module, state: dict[str, Any], prefix: str, *_: Any) -> None:
    """Version 1 fed a constant zero where cars now report supersonic, so those weights were never trained."""
    if prefix + "obs_version" in state:
        return
    columns = [NEXTO_Q_DIM + car * NEXTO_KV_DIM + TOKEN_SUPERSONIC for car in (0, 1)]
    for name in ("core_in.0.weight", "critic_core_in.0.weight"):
        weight = state[prefix + name].clone()
        weight[:, columns] = 0.0
        state[prefix + name] = weight
    state[prefix + "obs_version"] = torch.tensor(OBS_VERSION)


class GigaNet(StrikerNet):
    """Separate actor and critic towers that see every situation from the car's right half.

    A car left of the centre line is mirrored before the towers and its action
    logits are mirrored back, so one half of the field teaches the other. The
    critic predicts a histogram of the outcome (HL-Gauss, arXiv 2403.03950).
    """

    def __init__(
        self,
        action_table: np.ndarray | Sequence[Sequence[float]] | None = None,
        *,
        d_model: int = 512,
        d_pad: int = 128,
        n_blocks: int = 3,
        critic_d_model: int = 512,
        critic_blocks: int = 3,
        bins: int = 128,
        value_limit: float = 1.2,
        value_sigma: float = 0.03,
    ) -> None:
        table = build_giga_action_table() if action_table is None else np.asarray(action_table, np.float32)
        if critic_d_model <= 0:
            raise ValueError("GigaNet always has its own critic tower; critic_d_model must be positive")
        super().__init__(
            action_dim=len(table), d_model=d_model, d_pad=d_pad, n_blocks=n_blocks,
            critic_d_model=critic_d_model, critic_blocks=critic_blocks,
        )
        self.bins = int(bins)
        self.value_limit = float(value_limit)
        self.value_sigma = float(value_sigma)
        self.critic_head = _ortho_init(nn.Linear(self.critic_d_model, self.bins), gain=0.01)
        edges = torch.linspace(-self.value_limit, self.value_limit, self.bins + 1)
        kvp_order, kvp_sign = _mirror_layout()
        self.register_buffer("action_table", torch.from_numpy(table.copy()), persistent=False)
        self.register_buffer("action_mirror", torch.from_numpy(mirror_rows(table)), persistent=False)
        self.register_buffer(
            "q_sign", _signs(NEXTO_Q_DIM, MIRRORED_BODY + MIRRORED_PREV_ACTION), persistent=False)
        self.register_buffer("kvp_order", kvp_order, persistent=False)
        self.register_buffer("kvp_sign", kvp_sign, persistent=False)
        self.register_buffer("bin_edges", edges, persistent=False)
        self.register_buffer("bin_centers", 0.5 * (edges[1:] + edges[:-1]), persistent=False)
        self.register_buffer("obs_version", torch.tensor(OBS_VERSION))
        self.register_load_state_dict_pre_hook(_upgrade_state)

    def arch_config(self) -> dict[str, Any]:
        cfg = super().arch_config()
        cfg.update(
            type="GigaNet", action_table=self.action_table.cpu().tolist(), bins=self.bins,
            value_limit=self.value_limit, value_sigma=self.value_sigma,
        )
        return cfg

    @classmethod
    def from_arch_config(cls, cfg: Mapping[str, Any]) -> "GigaNet":
        keys = ("d_model", "d_pad", "n_blocks", "critic_d_model", "critic_blocks", "bins",
                "value_limit", "value_sigma")
        return cls(cfg["action_table"], **{k: cfg[k] for k in keys})

    def _canonical(
        self, obs: Mapping[str, torch.Tensor]
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        q = obs["q"]
        kvp = obs["kvp"] if "kvp" in obs else pack_kv(obs["kv"])
        left = q[:, Q_SELF_X : Q_SELF_X + 1] < 0.0
        q = torch.where(left, q * self.q_sign, q)
        kvp = torch.where(left, kvp[:, self.kvp_order] * self.kvp_sign, kvp)
        jump_age = q[:, Q_JUMP_AGE : Q_JUMP_AGE + 1].clamp(max=1.0) * q[:, Q_HAS_FLIP : Q_HAS_FLIP + 1]
        flip_age = q[:, Q_FLIP_AGE : Q_FLIP_AGE + 1].clamp(max=1.0)
        q = torch.cat((q[:, :Q_JUMP_AGE], jump_age, flip_age, q[:, Q_IS_JUMPING:]), dim=1)
        return self._features({"q": q, "kvp": kvp}), left

    def _actor(self, feats: tuple[torch.Tensor, torch.Tensor], left: torch.Tensor) -> torch.Tensor:
        core, pads = feats
        h = self.fuse(torch.cat((self.core_in(core), self.pad_in(pads)), dim=-1))
        for blk in self.actor_blocks:
            h = blk(h)
        logits = norm_linear(self.actor_norm, self.actor_head, h)
        return torch.where(left, logits[:, self.action_mirror], logits)

    def _critic(self, feats: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        core, pads = feats
        h = self.critic_fuse(torch.cat((self.critic_core_in(core), self.critic_pad_in(pads)), dim=-1))
        for blk in self.critic_blocks:
            h = blk(h)
        return norm_linear(self.critic_norm, self.critic_head, h)

    def _expected(self, bin_logits: torch.Tensor) -> torch.Tensor:
        return (F.softmax(bin_logits.float(), dim=-1) * self.bin_centers).sum(-1)

    def forward_all(self, obs: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        feats, left = self._canonical(obs)
        return self._actor(feats, left), self._expected(self._critic(feats))

    def actor_logits(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self._actor(*self._canonical(obs))

    def value_logits(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self._critic(self._canonical(obs)[0])

    def forward_value(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self._expected(self.value_logits(obs))

    def value_target(self, returns: torch.Tensor) -> torch.Tensor:
        """Share of a narrow bell curve around each return that falls in every bin."""
        y = returns.float().clamp(-self.value_limit, self.value_limit).unsqueeze(-1)
        cdf = torch.erf((self.bin_edges - y) / (math.sqrt(2.0) * self.value_sigma))
        return (cdf[..., 1:] - cdf[..., :-1]) / (cdf[..., -1:] - cdf[..., :1])

    def value_loss(self, obs: Mapping[str, torch.Tensor], returns: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(self.value_logits(obs).float(), dim=-1)
        return -(self.value_target(returns) * logp).sum(-1).mean()


def actor_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for name, p in model.named_parameters() if not name.startswith("critic")]


def critic_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for name, p in model.named_parameters() if name.startswith("critic")]
