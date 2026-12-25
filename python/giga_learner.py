"""One learning step of the giga bot: zero-sum returns, targeted rows, one recorded PPO pass."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch

from python.giga_arch import GigaNet, actor_parameters, critic_parameters
from python.microbatch_ppo import MicrobatchPpo, PpoCoefs
from python.rl_trainer import compute_gae
from python.row_sampler import sample_rows

STAT_NAMES = ("pg", "vf", "ent", "kl", "clip_share", "actor_grad", "critic_grad")


@dataclass(frozen=True)
class Ramp:
    """``start`` until ``begin`` agent steps, ``stop`` from ``end`` on, straight in between."""

    start: float
    stop: float
    begin: float
    end: float
    geometric: bool = False

    def at(self, steps: float) -> float:
        x = min(1.0, max(0.0, (steps - self.begin) / max(self.end - self.begin, 1.0)))
        if self.geometric:
            x = round(x * 24.0) / 24.0
            return self.start * (self.stop / self.start) ** x
        return self.start + (self.stop - self.start) * x


@dataclass
class StepSettings:
    gamma: float
    lam: float
    ent_coef: float
    keep_share: float
    keep_floor: float = 0.1
    clip_eps: float = 0.2
    grad_clip: float = 0.5
    max_kl: float = math.inf


def zero_sum_(per_seat: torch.Tensor, arenas: torch.Tensor | None = None) -> torch.Tensor:
    """Replace ``[..., blue, orange]`` by half their difference, so both seats always cancel.

    ``arenas`` is an optional ``[N]`` mask; seats of other arenas keep their own numbers.
    """
    half = 0.5 * (per_seat[..., 0] - per_seat[..., 1])
    both = torch.stack((half, -half), dim=-1)
    if arenas is not None:
        both = torch.where(arenas[:, None], both, per_seat)
    return per_seat.copy_(both)


class Learner:
    def __init__(
        self, model: GigaNet, *, lr: float, minibatch_size: int, amp_dtype: torch.dtype | None,
        ema_decay: float = 0.99, graphed: bool = True, micro_rows: int = 8192,
    ) -> None:
        self.model = model
        self.minibatch_size = minibatch_size
        self.ema_decay = ema_decay
        self.ema = copy.deepcopy(model).eval().requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4,
            fused=next(model.parameters()).is_cuda)
        self._steps = MicrobatchPpo(
            model, self.optimizer, minibatch_size, amp_dtype, micro_rows=micro_rows,
            compiled=graphed, graphed=graphed,
            clip_groups=(actor_parameters(model), critic_parameters(model)))

    def set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def update(self, buf: Any, cfg: StepSettings, duels: torch.Tensor | None = None) -> dict[str, float]:
        """Learn from one rollout; rewards, values and next values become zero-sum in ``duels``."""
        for column in (buf.rewards, buf.values, buf.next_values):
            zero_sum_(column, duels)
        adv, ret = compute_gae(buf.rewards, buf.values, buf.terminated, buf.truncated, buf.next_values,
                               gamma=cfg.gamma, lam=cfg.lam)
        flat = [t.reshape(-1, *t.shape[3:]) for t in (buf.q, buf.kvp, buf.actions, buf.logp, adv, ret)]
        valid = buf.valid_idx
        rows = torch.arange(flat[4].numel(), device=adv.device) if valid is None else valid
        ref, seen = flat[4][rows], flat[5][rows]
        std = ref.std(unbiased=False)
        explained = 1.0 - ref.var(unbiased=False) / seen.var(unbiased=False).clamp_min(1e-8)
        scaled = (flat[4] - ref.mean()) / (std + 1e-8)
        kept, flat[4] = sample_rows(scaled, valid, cfg.keep_share, cfg.keep_floor)
        n_steps = max(1, kept.numel() // self.minibatch_size)
        need = n_steps * self.minibatch_size
        kept = kept[torch.randperm(kept.numel(), device=kept.device)]
        if kept.numel() < need:
            kept = kept.repeat(math.ceil(need / kept.numel()))
        critic_rows = rows[torch.randint(rows.numel(), (need,), device=rows.device)]

        self.model.train()
        self._steps.begin(flat, PpoCoefs(cfg.clip_eps, 1.0, cfg.ent_coef, cfg.grad_clip))
        done = 0
        for lo in range(0, need, self.minibatch_size):
            hi = lo + self.minibatch_size
            self._steps.step(kept[lo:hi], critic_rows[lo:hi])
            done += 1
            if cfg.max_kl < math.inf and float(self._steps.mean_stats()[3]) > cfg.max_kl:
                break
        self.model.eval()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.ema.parameters()), list(self.model.parameters()), 1.0 - self.ema_decay)
        stats = torch.cat((self._steps.mean_stats(), self._steps.mean_details(),
                           torch.stack((std, explained, seen.std())))).tolist()
        out = dict(zip((*STAT_NAMES, "adv_std", "explained_var", "return_std"), stats))
        out["kept_share"] = kept.numel() / rows.numel()
        out["opt_steps"] = float(done)
        return out


class SafePoint:
    """Averaged weights from the last solid stretch, to return to when a skill collapses."""

    def __init__(self, learner: Learner, *, floor: float, solid: float, streak: int = 10) -> None:
        self.learner = learner
        self.floor, self.solid, self.streak = floor, solid, streak
        self.keep()

    def keep(self) -> None:
        self.run = 0
        self.state = {k: v.detach().clone() for k, v in self.learner.ema.state_dict().items()}

    def watch(self, score: float) -> bool:
        """Remember or restore after an update; True when the weights were put back."""
        if score < self.floor:
            self.learner.model.load_state_dict(self.state)
            self.learner.ema.load_state_dict(self.state)
            self.run = 0
            return True
        self.run = self.run + 1 if score >= self.solid else 0
        if self.run >= self.streak:
            self.keep()
        return False
