"""Config-driven reward stack: any number of terms, combinators and stage weights.

TOML layout (see ``configs/rewards_d3.toml``)::

    imports = ["my_rewards"]          # optional modules that register more rewards
    device_rewards = false            # keep the profile's GPU-native terms too?

    [[term]]
    reward = "touch_height"           # registry name
    label = "air_touch"               # optional, unique; defaults to the reward name
    weight = 1.0
    params = { power = 1.2 }
    wrap = [{ op = "when", cond = "airborne" }, { op = "clip", hi = 1.0 }]
    potential = 0.995                 # optional: gamma*phi(s') - phi(s) shaping

    [stage.stage2_diamond3_1v1_match] # weight overrides by label, applied live
    air_touch = 0.5

Ops: scale(k), clip(lo, hi), positive, negative, pow(p), when/unless(cond, params),
zero_sum(k=1: r - k * opponent r), multiply(reward, params) :3
"""

from __future__ import annotations

import importlib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

import python.rewards.library  # noqa: F401  (registers the built-ins)
from python.rewards.context import RewardContext
from python.rewards.registry import evaluate, get_condition, get_reward

Op = Callable[[torch.Tensor, RewardContext], torch.Tensor]


def _op_when(spec: dict, negate: bool) -> Op:
    cond = get_condition(spec["cond"])
    params = dict(spec.get("params", {}))

    def op(r: torch.Tensor, ctx: RewardContext) -> torch.Tensor:
        mask = cond(ctx, **params)
        return r * (~mask if negate else mask).float()
    return op


def _op_multiply(spec: dict) -> Op:
    name = spec["reward"]
    get_reward(name)
    params = dict(spec.get("params", {}))
    return lambda r, ctx: r * evaluate(name, ctx, params)


def _build_op(spec: dict[str, Any]) -> Op:
    kind = spec.get("op")
    if kind == "scale":
        k = float(spec["k"])
        return lambda r, ctx: r * k
    if kind == "clip":
        lo, hi = spec.get("lo"), spec.get("hi")
        return lambda r, ctx: r.clamp(min=lo, max=hi)
    if kind == "positive":
        return lambda r, ctx: r.clamp_min(0)
    if kind == "negative":
        return lambda r, ctx: r.clamp_max(0)
    if kind == "pow":
        p = float(spec["p"])
        return lambda r, ctx: r.sign() * r.abs().pow(p)
    if kind in ("when", "unless"):
        return _op_when(spec, negate=kind == "unless")
    if kind == "zero_sum":
        k = float(spec.get("k", 1.0))
        return lambda r, ctx: r - k * r.flip(-1)
    if kind == "multiply":
        return _op_multiply(spec)
    raise ValueError(f"unknown wrap op {kind!r}")


@dataclass
class Term:
    label: str
    reward: str
    weight: float
    params: dict[str, Any] = field(default_factory=dict)
    ops: list[Op] = field(default_factory=list)
    potential: float | None = None

    def _chain(self, ctx: RewardContext) -> torch.Tensor:
        r = evaluate(self.reward, ctx, self.params)
        for op in self.ops:
            r = op(r, ctx)
        return r

    def value(self, ctx: RewardContext) -> torch.Tensor:
        if self.potential is None:
            return self._chain(ctx)
        return self.potential * self._chain(ctx) - self._chain(ctx.swapped())


def _parse_term(raw: dict[str, Any]) -> Term:
    name = raw["reward"]
    get_reward(name)
    pot = raw.get("potential")
    return Term(
        label=str(raw.get("label", name)),
        reward=name,
        weight=float(raw.get("weight", 1.0)),
        params=dict(raw.get("params", {})),
        ops=[_build_op(w) for w in raw.get("wrap", [])],
        potential=None if pot is None else float(pot),
    )


class RewardStack:
    """Evaluates active (non-zero-weight) terms, sums ``weight * value``, tracks a per-term breakdown."""

    def __init__(self, config: dict[str, Any], device: torch.device | str = "cpu") -> None:
        for mod in config.get("imports", []):
            importlib.import_module(mod)
        self.terms = [_parse_term(t) for t in config.get("term", [])]
        labels = [t.label for t in self.terms]
        if len(set(labels)) != len(labels):
            raise ValueError(f"duplicate reward term labels: {labels}")
        self.device_rewards = bool(config.get("device_rewards", True))
        self.stages: dict[str, dict[str, float]] = {
            name: {k: float(v) for k, v in over.items()}
            for name, over in config.get("stage", {}).items()
        }
        for name, over in self.stages.items():
            unknown = set(over) - set(labels)
            if unknown:
                raise ValueError(f"stage {name!r} overrides unknown terms {sorted(unknown)}")
        self.labels = labels
        self._host_weights = [t.weight for t in self.terms]
        self.weights = torch.tensor(self._host_weights, dtype=torch.float32, device=device)
        self._weights_sig = (id(self.weights), self.weights._version)
        self._terms_sig = tuple(id(t) for t in self.terms)
        self.active_mask = tuple(w != 0.0 for w in self._host_weights)
        self._active_idx = tuple(i for i, on in enumerate(self.active_mask) if on)
        self._eager_fns: dict[tuple[int, ...], Any] = {}
        self._compiled_fns: dict[tuple[int, ...], Any] = {}
        self._ctx_fns: dict[tuple[int, ...], Any] = {}
        self._use_compiled = False
        self._acc = torch.zeros(len(self.terms), dtype=torch.float32, device=device)
        self._acc_steps = 0
        self._step_fn = self._build_step_fn(self._active_idx)

    def compile(self) -> "RewardStack":
        """Fuse the active terms into one graph per active mask (hundreds of tiny kernels -> a few), nyaa~"""
        self._use_compiled = True
        self._compiled_fns.clear()
        self._refresh_terms()
        self._refresh_weights()
        self._step_fn = self._build_step_fn(self._active_idx)
        return self

    @classmethod
    def from_toml(cls, path: str | Path, device: torch.device | str = "cpu") -> "RewardStack":
        with open(path, "rb") as fh:
            return cls(tomllib.load(fh), device)

    def set_stage(self, name: str) -> bool:
        """Apply a stage's weight overrides (unknown stage names change nothing)."""
        over = self.stages.get(name)
        if over is None:
            return False
        for i, label in enumerate(self.labels):
            if label in over:
                self.weights[i] = over[label]
        self._refresh_weights()
        return True

    def _make_step_fn(self, active: tuple[int, ...]) -> Any:
        terms = [self.terms[i] for i in active]
        n_terms = len(self.terms)
        active_index = torch.tensor(active, dtype=torch.long, device=self.weights.device)
        if not terms:
            def _step_zero(prev: torch.Tensor, cur: torch.Tensor, terminated: torch.Tensor,
                           truncated: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                ctx = RewardContext(prev, cur, terminated, truncated)
                return ctx.zeros(), torch.zeros(n_terms, dtype=weights.dtype, device=weights.device)
            return _step_zero

        def _step_active(prev: torch.Tensor, cur: torch.Tensor, terminated: torch.Tensor,
                         truncated: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ctx = RewardContext(prev, cur, terminated, truncated)
            raw = torch.stack([t.value(ctx) for t in terms])
            weighted = raw * weights.index_select(0, active_index).view(-1, 1, 1)
            total = weighted.sum(dim=0)
            active_means = weighted.mean(dim=(1, 2))
            means = torch.zeros(n_terms, dtype=active_means.dtype, device=active_means.device)
            means = means.index_copy(0, active_index, active_means)
            return total, means
        return _step_active

    def _make_ctx_fn(self, active: tuple[int, ...]) -> Any:
        terms = [self.terms[i] for i in active]
        n_terms = len(self.terms)
        active_index = torch.tensor(active, dtype=torch.long, device=self.weights.device)
        if not terms:
            def _ctx_zero(ctx: RewardContext, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                return ctx.zeros(), torch.zeros(n_terms, dtype=weights.dtype, device=weights.device)
            return _ctx_zero

        def _ctx_active(ctx: RewardContext, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            raw = torch.stack([t.value(ctx) for t in terms])
            weighted = raw * weights.index_select(0, active_index).view(-1, 1, 1)
            total = weighted.sum(dim=0)
            active_means = weighted.mean(dim=(1, 2))
            means = torch.zeros(n_terms, dtype=active_means.dtype, device=active_means.device)
            means = means.index_copy(0, active_index, active_means)
            return total, means
        return _ctx_active

    def _build_step_fn(self, active: tuple[int, ...]) -> Any:
        if self._use_compiled:
            fn = self._compiled_fns.get(active)
            if fn is None:
                fn = torch.compile(self._make_step_fn(active), dynamic=False)
                self._compiled_fns[active] = fn
            return fn
        fn = self._eager_fns.get(active)
        if fn is None:
            fn = self._make_step_fn(active)
            self._eager_fns[active] = fn
        return fn

    def _refresh_weights(self) -> None:
        """Update the host-side active mask when the weights tensor changes (stage/live edits)."""
        sig = (id(self.weights), self.weights._version)
        if sig == self._weights_sig:
            return
        prev_weight_id = self._weights_sig[0]
        self._weights_sig = sig
        if prev_weight_id != id(self.weights):
            self._eager_fns.clear()
            self._compiled_fns.clear()
            self._ctx_fns.clear()
        self._host_weights = [float(w) for w in self.weights.detach().to("cpu").reshape(-1).tolist()]
        active_idx = tuple(i for i, w in enumerate(self._host_weights) if w != 0.0)
        if active_idx == self._active_idx and prev_weight_id == id(self.weights):
            return
        self._active_idx = active_idx
        self.active_mask = tuple(i in active_idx for i in range(len(self.terms)))
        self._step_fn = self._build_step_fn(active_idx)

    def _refresh_terms(self) -> None:
        """Rebuild cached term closures when ``self.terms`` entries are replaced."""
        terms_sig = tuple(id(t) for t in self.terms)
        if terms_sig == self._terms_sig:
            return
        self._terms_sig = terms_sig
        self._eager_fns.clear()
        self._compiled_fns.clear()
        self._ctx_fns.clear()
        self._step_fn = self._build_step_fn(self._active_idx)

    def raw_values(self, ctx: RewardContext) -> torch.Tensor:
        """Unweighted term values ``[K, N, 2]``."""
        if not self.terms:
            return ctx.zeros().unsqueeze(0)[:0]
        return torch.stack([t.value(ctx) for t in self.terms])

    def _step_eager(
        self, prev: torch.Tensor, cur: torch.Tensor, terminated: torch.Tensor,
        truncated: torch.Tensor, weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-coverage eager reference (all terms, including zero-weight ones)."""
        weighted = self.raw_values(RewardContext(prev, cur, terminated, truncated)) * weights.view(-1, 1, 1)
        return weighted.sum(dim=0), weighted.mean(dim=(1, 2))

    def step(
        self, prev: torch.Tensor, cur: torch.Tensor, terminated: torch.Tensor, truncated: torch.Tensor,
    ) -> torch.Tensor:
        """Total reward ``[N, 2]`` from raw state tensors (the compiled hot path)."""
        if not self.terms:
            return torch.zeros(cur.shape[:2], device=cur.device)
        self._refresh_terms()
        self._refresh_weights()
        total, means = self._step_fn(prev, cur, terminated, truncated, self.weights)
        self._acc += means
        self._acc_steps += 1
        return total

    def __call__(self, ctx: RewardContext) -> torch.Tensor:
        if not self.terms:
            return ctx.zeros()
        self._refresh_terms()
        self._refresh_weights()
        fn = self._ctx_fns.get(self._active_idx)
        if fn is None:
            fn = self._make_ctx_fn(self._active_idx)
            self._ctx_fns[self._active_idx] = fn
        total, means = fn(ctx, self.weights)
        self._acc += means
        self._acc_steps += 1
        return total

    def pop_breakdown(self) -> dict[str, float]:
        """Mean weighted contribution per term per agent-step since the last pop (one sync)."""
        if self._acc_steps == 0:
            return {}
        vals = (self._acc / self._acc_steps).tolist()
        self._acc.zero_()
        self._acc_steps = 0
        return dict(zip(self.labels, vals))
