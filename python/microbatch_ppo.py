"""PPO minibatch steps built from cache-sized slices, optionally replayed as one CUDA graph."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

MICRO_ROWS = 8192
WARMUP_STEPS = 3


@dataclass(frozen=True)
class PpoCoefs:
    clip_eps: float
    vf_coef: float
    ent_coef: float
    grad_clip: float


def _autocast(amp_dtype: torch.dtype | None) -> torch.autocast:
    return torch.autocast("cuda", enabled=amp_dtype is not None, dtype=amp_dtype or torch.float32)


def actor_loss(
    model: nn.Module,
    amp_dtype: torch.dtype | None,
    q: torch.Tensor,
    kvp: torch.Tensor,
    act: torch.Tensor,
    logp: torch.Tensor,
    adv: torch.Tensor,
    idx: torch.Tensor,
    coefs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Policy and entropy loss with detached ``[pg, entropy, approx_kl, clipped share]``."""
    with _autocast(amp_dtype):
        logits = model.actor_logits({"q": q[idx].float(), "kvp": kvp[idx].float()})
    logp_all = F.log_softmax(logits.float(), dim=-1)
    new_logp = logp_all.gather(-1, act[idx].unsqueeze(-1)).squeeze(-1)
    entropy = -(logp_all.exp() * logp_all).sum(dim=-1).mean()
    log_ratio = new_logp - logp[idx]
    ratio = torch.exp(log_ratio)
    mb_adv = adv[idx]
    clipped = torch.clamp(ratio, 1.0 - coefs[0], 1.0 + coefs[0])
    pg = -torch.min(ratio * mb_adv, clipped * mb_adv).mean()
    kl = ((ratio - 1.0) - log_ratio).mean()
    hit = ((ratio - 1.0).abs() > coefs[0]).float().mean()
    return pg - coefs[2] * entropy, torch.stack((pg, entropy, kl, hit)).detach()


def critic_loss(
    model: nn.Module,
    amp_dtype: torch.dtype | None,
    q: torch.Tensor,
    kvp: torch.Tensor,
    ret: torch.Tensor,
    idx: torch.Tensor,
    coefs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaled value loss with the detached unscaled value loss.

    A model with its own ``value_loss(obs, returns)`` is trained on that loss.
    """
    obs = {"q": q[idx].float(), "kvp": kvp[idx].float()}
    own_loss = getattr(model, "value_loss", None)
    with _autocast(amp_dtype):
        if own_loss is not None:
            vf = own_loss(obs, ret[idx])
        else:
            vf = F.mse_loss(model.forward_value(obs).float(), ret[idx])
    return coefs[1] * vf, vf.detach()


class MicrobatchPpo:
    """Same minibatch gradient as one big pass, computed in slices that stay in cache.

    Every input lives at a fixed address, so a whole optimizer step can be
    recorded once and replayed. A new address or optimizer setting re-records.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        minibatch_size: int,
        amp_dtype: torch.dtype | None,
        *,
        micro_rows: int = MICRO_ROWS,
        compiled: bool = True,
        graphed: bool = True,
        clip_groups: Sequence[Sequence[nn.Parameter]] | None = None,
    ) -> None:
        device = next(model.parameters()).device
        self.optimizer = optimizer
        self.params = list(model.parameters())
        self.clip_groups = [list(g) for g in clip_groups or [self.params]]
        self.micro_rows = min(micro_rows, minibatch_size)
        self.graphed = graphed
        self._actor: Any = functools.partial(actor_loss, model, amp_dtype)
        self._critic: Any = functools.partial(critic_loss, model, amp_dtype)
        if compiled:
            self._actor = torch.compile(self._actor, dynamic=False)
            self._critic = torch.compile(self._critic, dynamic=False)
        self._idx = torch.empty(minibatch_size, dtype=torch.int64, device=device)
        self._critic_idx = torch.empty_like(self._idx)
        self._coefs = torch.zeros(3, device=device)
        self._stats = torch.zeros(5 + len(self.clip_groups), device=device)
        self._batch: list[torch.Tensor] = []
        self._grad_clip = 0.0
        self._graph: Any = None
        self._key: tuple[Any, ...] = ()
        self._eager_left = WARMUP_STEPS
        self._steps = 0

    def begin(self, batch: Sequence[torch.Tensor], coefs: PpoCoefs) -> None:
        """Take ``(q, kvp, act, logp, adv, ret)`` for one update and reset the stats."""
        q, kvp, act, logp, adv, ret = batch
        if self._batch and self._batch[4].shape == adv.shape:
            self._batch[4].copy_(adv)
            self._batch[5].copy_(ret)
            adv, ret = self._batch[4], self._batch[5]
        else:
            adv, ret = adv.clone(), ret.clone()
        self._batch = [q, kvp, act, logp, adv, ret]
        self._coefs.copy_(torch.tensor((coefs.clip_eps, coefs.vf_coef, coefs.ent_coef)))
        self._grad_clip = coefs.grad_clip
        self._stats.zero_()
        self._steps = 0
        if self.graphed:
            for group in self.optimizer.param_groups:
                group["capturable"] = True
            if self._graph is not None and self._recording_key() != self._key:
                self._graph = None

    def step(self, idx: torch.Tensor, critic_idx: torch.Tensor | None = None) -> None:
        """Run one optimizer step on the rows in ``idx`` (the critic may use its own rows)."""
        self._idx.copy_(idx)
        self._critic_idx.copy_(idx if critic_idx is None else critic_idx)
        self._steps += 1
        if not self.graphed or self._eager_left > 0:
            self._run()
            self._eager_left = max(0, self._eager_left - 1)
            return
        if self._graph is None:
            self._record()
        self._graph.replay()

    def mean_stats(self) -> torch.Tensor:
        """Mean ``[pg, vf, entropy, approx_kl]`` over the steps since ``begin``."""
        return self._stats[:4] / max(self._steps, 1)

    def mean_details(self) -> torch.Tensor:
        """Mean ``[clipped share, grad norm per clip group...]`` over the steps since ``begin``."""
        return self._stats[4:] / max(self._steps, 1)

    def _recording_key(self) -> tuple[Any, ...]:
        tensors = [*self._batch, *self.params]
        tensors += [p.grad for p in self.params if p.grad is not None]
        for p in self.params:
            state = self.optimizer.state.get(p, {})
            tensors += [v for v in state.values() if torch.is_tensor(v)]
        settings = [
            repr(sorted((k, v) for k, v in group.items() if k != "params"))
            for group in self.optimizer.param_groups
        ]
        return (*(t.data_ptr() for t in tensors), *settings, self._grad_clip)

    def _record(self) -> None:
        self._key = self._recording_key()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._run()
        self._graph = graph

    def _add_grads(self, loss: torch.Tensor) -> None:
        """Same sums as ``loss.backward()``, added in a few batched kernels."""
        grads = torch.autograd.grad(loss, self.params, allow_unused=True)
        held, new = [], []
        for p, g in zip(self.params, grads):
            if g is None:
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            held.append(p.grad)
            new.append(g)
        torch._foreach_add_(held, new)

    def _run(self) -> None:
        q, kvp, act, logp, adv, ret = self._batch
        grads = [p.grad for p in self.params if p.grad is not None]
        if grads:
            torch._foreach_zero_(grads)
        total = self._idx.numel()
        for part in self._idx.split(self.micro_rows):
            weight = part.numel() / total
            loss, stats = self._actor(q, kvp, act, logp, adv, part, self._coefs)
            self._add_grads(loss * weight)
            self._stats[0].add_(stats[0], alpha=weight)
            self._stats[2:5].add_(stats[1:], alpha=weight)
        for part in self._critic_idx.split(self.micro_rows):
            weight = part.numel() / total
            loss, vf = self._critic(q, kvp, ret, part, self._coefs)
            self._add_grads(loss * weight)
            self._stats[1].add_(vf, alpha=weight)
        for slot, group in enumerate(self.clip_groups, start=5):
            self._stats[slot].add_(nn.utils.clip_grad_norm_(group, self._grad_clip))
        self.optimizer.step()
