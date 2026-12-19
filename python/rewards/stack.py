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
    """Evaluates every term, sums ``weight * value``, and tracks a per-term breakdown."""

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
        self.weights = torch.tensor([t.weight for t in self.terms], dtype=torch.float32, device=device)
        self._acc = torch.zeros(len(self.terms), dtype=torch.float32, device=device)
        self._acc_steps = 0
        self._step_fn = self._step_eager

    def compile(self) -> "RewardStack":
        """Fuse every term into one graph (hundreds of tiny kernels -> a few), nyaa~"""
        self._step_fn = torch.compile(self._step_eager, dynamic=False)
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
        return True

    def raw_values(self, ctx: RewardContext) -> torch.Tensor:
        """Unweighted term values ``[K, N, 2]``."""
        if not self.terms:
            return ctx.zeros().unsqueeze(0)[:0]
        return torch.stack([t.value(ctx) for t in self.terms])

    def _step_eager(
        self, prev: torch.Tensor, cur: torch.Tensor, terminated: torch.Tensor,
        truncated: torch.Tensor, weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weighted = self.raw_values(RewardContext(prev, cur, terminated, truncated)) * weights.view(-1, 1, 1)
        return weighted.sum(dim=0), weighted.mean(dim=(1, 2))

    def step(
        self, prev: torch.Tensor, cur: torch.Tensor, terminated: torch.Tensor, truncated: torch.Tensor,
    ) -> torch.Tensor:
        """Total reward ``[N, 2]`` from raw state tensors (the compiled hot path)."""
        if not self.terms:
            return torch.zeros(cur.shape[:2], device=cur.device)
        total, means = self._step_fn(prev, cur, terminated, truncated, self.weights)
        self._acc += means
        self._acc_steps += 1
        return total

    def __call__(self, ctx: RewardContext) -> torch.Tensor:
        if not self.terms:
            return ctx.zeros()
        weighted = self.raw_values(ctx) * self.weights.view(-1, 1, 1)
        self._acc += weighted.mean(dim=(1, 2))
        self._acc_steps += 1
        return weighted.sum(dim=0)

    def pop_breakdown(self) -> dict[str, float]:
        """Mean weighted contribution per term per agent-step since the last pop (one sync)."""
        if self._acc_steps == 0:
            return {}
        vals = (self._acc / self._acc_steps).tolist()
        self._acc.zero_()
        self._acc_steps = 0
        return dict(zip(self.labels, vals))
