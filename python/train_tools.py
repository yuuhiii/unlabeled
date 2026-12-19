"""PPO training helpers: return normalization, opponent pool with Elo, behaviour-gated stages.

All GPU-side and sync-free in the hot path; the pool/stage logic only runs at
eval time, nyaa~
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch


class RunLogger:
    """Append-only JSONL run log for graphs (``tools/plot_run.py`` reads it).

    One object per line, each with ``kind``: ``meta`` (once per launch: args and
    reward config), ``train`` (per log interval), ``eval``, ``stage`` (gate opened),
    ``pool`` (snapshot added), ``stop``. Every row carries ``update``,
    ``total_agent_steps`` and ``wall_min`` so any series can be plotted against
    steps or time. Lines are flushed immediately: a crash keeps everything so far.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._t0 = time.time()
        self._fh = open(self.path, "a", encoding="utf-8")

    @staticmethod
    def _clean(v: Any) -> Any:
        if isinstance(v, torch.Tensor):
            v = v.item() if v.numel() == 1 else v.tolist()
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {str(k): RunLogger._clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [RunLogger._clean(x) for x in v]
        return v

    def log(self, kind: str, update: int, total_agent_steps: int, **fields: Any) -> None:
        row = {"kind": kind, "update": int(update), "total_agent_steps": int(total_agent_steps),
               "wall_min": round((time.time() - self._t0) / 60.0, 4), "unix": round(time.time(), 1)}
        row.update(self._clean(fields))
        self._fh.write(json.dumps(row) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


class ReturnNormalizer:
    """Scale rewards by the running std of the discounted return (rlgym-ppo / SB3 VecNormalize).

    Keeps value targets near unit scale whatever the reward weights are, so the
    critic learns at the same speed for a 0.01-weight config and a 60-weight one.
    The ratio between reward terms (what actually shapes behaviour) is untouched.
    """

    def __init__(self, shape: tuple[int, ...], gamma: float, device: torch.device, eps: float = 1e-8,
                 clip: float = 10.0) -> None:
        self.gamma = float(gamma)
        self.eps = eps
        self.clip = clip
        self.ret = torch.zeros(shape, dtype=torch.float64, device=device)
        self.mean = torch.zeros((), dtype=torch.float64, device=device)
        self.var = torch.ones((), dtype=torch.float64, device=device)
        self.count = torch.full((), 1e-4, dtype=torch.float64, device=device)

    @property
    def std(self) -> torch.Tensor:
        return (self.var + self.eps).sqrt()

    def _update(self, x: torch.Tensor) -> None:
        b_mean = x.mean()
        b_var = x.var(unbiased=False)
        b_n = torch.tensor(float(x.numel()), dtype=torch.float64, device=x.device)
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean = self.mean + delta * b_n / tot
        m2 = self.var * self.count + b_var * b_n + delta.pow(2) * self.count * b_n / tot
        self.var = m2 / tot
        self.count = tot

    @torch.no_grad()
    def normalize_(self, rewards: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        """In place on ``rewards [T, ...]``; ``done [T, N]`` resets the running return."""
        rets = torch.empty_like(rewards, dtype=torch.float64)
        for t in range(rewards.shape[0]):
            self.ret = self.ret * self.gamma + rewards[t].double()
            rets[t] = self.ret
            d = done[t].bool()
            while d.dim() < self.ret.dim():
                d = d.unsqueeze(-1)
            self.ret = torch.where(d, torch.zeros_like(self.ret), self.ret)
        self._update(rets)
        rewards.div_(self.std.float()).clamp_(-self.clip, self.clip)
        return rewards

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.item(), "var": self.var.item(), "count": self.count.item()}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.mean.fill_(sd["mean"])
        self.var.fill_(sd["var"])
        self.count.fill_(sd["count"])


def elo_expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def elo_update(ra: float, rb: float, score_a: float, k: float = 32.0) -> tuple[float, float]:
    """``score_a`` in [0, 1] (goal share); returns new ``(ra, rb)``."""
    e = elo_expected(ra, rb)
    return ra + k * (score_a - e), rb - k * (score_a - e)


@dataclass
class Snapshot:
    model: Any
    elo: float
    update: int


@dataclass
class OpponentPool:
    """Past selves the learner trains against, so self-play doesn't chase its own tail."""

    capacity: int = 8
    snapshots: list[Snapshot] = field(default_factory=list)
    learner_elo: float = 1000.0
    nexto_elo: float = 1500.0  # fixed anchor: ratings read as "distance from Nexto"
    current: Snapshot | None = None

    def add(self, model: torch.nn.Module, update: int) -> None:
        snap = Snapshot(copy.deepcopy(model).eval().requires_grad_(False), self.learner_elo, update)
        self.snapshots.append(snap)
        if len(self.snapshots) > self.capacity:
            # Drop the weakest-but-not-newest so the pool keeps a spread of strengths.
            weakest = min(range(len(self.snapshots) - 1), key=lambda i: self.snapshots[i].elo)
            self.snapshots.pop(weakest)

    def pick(self, rng: random.Random) -> Snapshot | None:
        """Prefer opponents near the learner's rating (most informative games)."""
        if not self.snapshots:
            self.current = None
            return None
        w = [0.25 + elo_expected(s.elo, self.learner_elo) for s in self.snapshots]
        self.current = rng.choices(self.snapshots, weights=w, k=1)[0]
        return self.current

    def record(self, opponent: Snapshot | None, goal_share: float, n_goals: int) -> None:
        if n_goals <= 0:
            return
        k = min(32.0, 4.0 * n_goals ** 0.5)
        if opponent is None:  # vs Nexto: the anchor doesn't move
            self.learner_elo, _ = elo_update(self.learner_elo, self.nexto_elo, goal_share, k)
        else:
            self.learner_elo, opponent.elo = elo_update(self.learner_elo, opponent.elo, goal_share, k)

    def state_dict(self) -> dict[str, Any]:
        return {"learner_elo": self.learner_elo,
                "snapshots": [{"update": s.update, "elo": s.elo, "state": s.model.state_dict()}
                              for s in self.snapshots]}

    def load_state_dict(self, sd: dict[str, Any], make_model: Callable[[], torch.nn.Module]) -> None:
        self.learner_elo = float(sd.get("learner_elo", self.learner_elo))
        self.snapshots = []
        for s in sd.get("snapshots", []):
            m = make_model()
            m.load_state_dict(s["state"])
            self.snapshots.append(Snapshot(m.eval().requires_grad_(False), float(s["elo"]), int(s["update"])))


@dataclass
class StageGate:
    stage: str
    metric: str
    threshold: float
    lr: float | None = None


class StageController:
    """Advance reward stages on *behaviour*, not on a step count.

    Config (in the rewards TOML)::

        start_lr = 2e-4
        [[gate]]
        stage = "score"           # name of a [stage.score] override table
        metric = "touches_per_min"
        threshold = 12.0
        lr = 1e-4

    A gate opens after ``patience`` consecutive evals at or above threshold;
    gates open strictly in order.
    """

    def __init__(self, gates: list[StageGate], patience: int = 2) -> None:
        self.gates = gates
        self.patience = patience
        self.index = 0
        self.streak = 0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "StageController":
        gates = [StageGate(str(g["stage"]), str(g["metric"]), float(g["threshold"]),
                           float(g["lr"]) if "lr" in g else None) for g in cfg.get("gate", [])]
        return cls(gates, int(cfg.get("gate_patience", 2)))

    @property
    def stage_name(self) -> str:
        return self.gates[self.index - 1].stage if self.index > 0 else "start"

    def observe(self, metrics: dict[str, float]) -> StageGate | None:
        """Feed one eval; returns the gate that just opened, if any."""
        if self.index >= len(self.gates):
            return None
        g = self.gates[self.index]
        if metrics.get(g.metric, float("-inf")) >= g.threshold:
            self.streak += 1
        else:
            self.streak = 0
        if self.streak < self.patience:
            return None
        self.index += 1
        self.streak = 0
        return g

    def state_dict(self) -> dict[str, Any]:
        return {"index": self.index, "streak": self.streak}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.index = int(sd.get("index", 0))
        self.streak = int(sd.get("streak", 0))
