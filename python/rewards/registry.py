"""Reward and condition registries.

A reward is ``fn(ctx, **params) -> Tensor[N, 2]``; a condition is
``fn(ctx, **params) -> BoolTensor[N, 2]``. Register new ones with a decorator
from anywhere (your own module works too) and reference them by name in TOML :3
"""

from __future__ import annotations

from typing import Callable

import torch

from python.rewards.context import RewardContext

RewardFn = Callable[..., torch.Tensor]

REWARDS: dict[str, RewardFn] = {}
CONDITIONS: dict[str, RewardFn] = {}


def reward(name: str) -> Callable[[RewardFn], RewardFn]:
    def deco(fn: RewardFn) -> RewardFn:
        if name in REWARDS:
            raise ValueError(f"reward {name!r} registered twice")
        fn.__reward_name__ = name
        REWARDS[name] = fn
        return fn
    return deco


def condition(name: str) -> Callable[[RewardFn], RewardFn]:
    def deco(fn: RewardFn) -> RewardFn:
        if name in CONDITIONS:
            raise ValueError(f"condition {name!r} registered twice")
        CONDITIONS[name] = fn
        return fn
    return deco


def get_reward(name: str) -> RewardFn:
    try:
        return REWARDS[name]
    except KeyError:
        raise KeyError(f"unknown reward {name!r}; known: {sorted(REWARDS)}") from None


def get_condition(name: str) -> RewardFn:
    try:
        return CONDITIONS[name]
    except KeyError:
        raise KeyError(f"unknown condition {name!r}; known: {sorted(CONDITIONS)}") from None


def evaluate(name: str, ctx: RewardContext, params: dict) -> torch.Tensor:
    return get_reward(name)(ctx, **params).float()
