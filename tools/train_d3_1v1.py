"""Fast GPU PPO trainer for the Diamond 3 1v1 StrikerNet bot.

Built on ``RLTrainEnv.from_profile`` + ``StrikerNet`` + ``ProfileSchedule``:
- Single-pass actor-critic forward (``act_and_value`` / ``evaluate_actions_and_value``)
- Native CUDA ``bfloat16`` AMP (with fp32 fallback) + optional ``torch.compile``
- Live 3-stage curriculum shifting drills -> match play without env rebuilds
- Periodic automated eval metrics directly from GPU ``nexto`` observations:
  goals/min, ground dribble carry %, air dribble control/touches, defensive
  saves, own-half goal-side positioning %, and win rate vs previous snapshot
- Atomic Google Drive checkpointing (``latest.pt``, ``best.pt``, ``metrics.jsonl``)
  and seamless ``--resume`` for unattended 1-2 hr Colab L4 runs.
"""

from __future__ import annotations

import argparse
import random
import tomllib
import copy
import functools
import json
import math
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.d3_dribble_profile import (
    OBS_PROFILE_CHOICES,
    REWARD_TERM_NAMES,
    build_d3_profile,
    build_d3_schedule,
)
from python.rl_arch import (
    ACTION_DIM_90,
    NEXTO_KV_DIM,
    NEXTO_KV_TOKENS,
    NEXTO_Q_DIM,
    PACKED_KV_DIM,
    StrikerNet,
    build_action_table_90,
    build_nexto_action_table,
    pack_kv,
)
from python.advantage_filter import AdvantageFilter
from python.microbatch_ppo import MicrobatchPpo, PpoCoefs
from python.rl_trainer import RLTrainEnv, compute_gae, loss_mask, team_reward
from python.nexto_opponent import NextoOpponent
from python.action_smoothness import ActionSmoothness
from python.powerslide_bonus import PowerslideBonus
from python.train_tools import OpponentPool, ReturnNormalizer, RunLogger, StageController
from python.rewards import STATE_OUTPUT, RewardStack


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def _extract_nexto_kinematics(
    q: torch.Tensor, kv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recover team-mirrored car/ball kinematics from ``nexto`` obs on GPU.

    Returns ``(car_pos, ball_pos, ball_vel, car_ball_dist, on_ground, boost)``
    each with leading shape ``[N, 2, ...]`` in each seat's team-mirrored frame
    (own goal at ``y = -5120``, opponent goal at ``y = +5120``).

    ``kv`` may be native packed ``[..., 242]`` or legacy full ``[..., 37, 24]``.
    """
    car_pos = q[..., 5:8] * 2300.0
    fwd = q[..., 11:14]
    on_ground = q[..., 22] > 0.5
    boost = q[..., 20] * 100.0

    # Ball token is token 2 in yaw-local frame (theta = atan2(fwd.x, fwd.y));
    # packed kvp starts with the 3 full 24-float tokens flattened.
    ball_token = (
        kv[..., 2 * NEXTO_KV_DIM : 3 * NEXTO_KV_DIM]
        if kv.shape[-1] == PACKED_KV_DIM
        else kv[..., 2, :]
    )
    ball_rel_yaw = ball_token[..., 5:8] * 2300.0
    ball_vel_yaw = ball_token[..., 8:11] * 2300.0
    car_ball_dist = torch.linalg.vector_norm(ball_rel_yaw, dim=-1)

    theta = torch.atan2(fwd[..., 0], fwd[..., 1])
    ct = torch.cos(theta)
    st = torch.sin(theta)

    # Inverse of rotate_yaw_xy: (ct*rx + st*ry, -st*rx + ct*ry)
    rx, ry, rz = ball_rel_yaw[..., 0], ball_rel_yaw[..., 1], ball_rel_yaw[..., 2]
    ball_x = car_pos[..., 0] + (ct * rx + st * ry)
    ball_y = car_pos[..., 1] + (-st * rx + ct * ry)
    ball_z = car_pos[..., 2] + rz
    ball_pos = torch.stack((ball_x, ball_y, ball_z), dim=-1)

    vx, vy, vz = ball_vel_yaw[..., 0], ball_vel_yaw[..., 1], ball_vel_yaw[..., 2]
    bvx = ct * vx + st * vy
    bvy = -st * vx + ct * vy
    ball_vel = torch.stack((bvx, bvy, vz), dim=-1)
    return car_pos, ball_pos, ball_vel, car_ball_dist, on_ground, boost


# Rollout obs are stored in fp16: half the gather/cast traffic in PPO, and the
# policy acts on the same rounded obs it later trains on, so ratios stay exact.
OBS_DTYPE = torch.float16
# Upper bound on truncated rows whose terminal value is bootstrapped per step.
# Beyond this (practically impossible at N=32k/64k), overflow rows fall back to
# the next step's (post-reset) value in the shifted bootstrap below.
TERMINAL_BOOTSTRAP_CAP = 4096
# Rows per policy call while acting: small enough for activations to stay in the L2 cache.
ACT_ROWS = 8192
ACT_ROWS_UNGRAPHED = 16384


class CompiledPolicy:
    """Compiles the methods the trainer calls; ``torch.compile(model)`` only
    compiles ``forward()``, leaving ``act_and_value`` & co. in eager mode."""

    def __init__(self, model: StrikerNet, cudagraphs: bool = False) -> None:
        self._orig_mod = model
        self.cudagraphs = cudagraphs
        self.act_rows = ACT_ROWS if cudagraphs else ACT_ROWS_UNGRAPHED
        hot = "reduce-overhead" if cudagraphs else None
        self.act_and_value = torch.compile(model.act_and_value, mode=hot)
        self.value_only = torch.compile(model.forward_value)
        self.forward_value = self.value_only
        self.value = torch.compile(model.value)
        self.evaluate_actions_and_value = torch.compile(model.evaluate_actions_and_value)
        self._ppo_loss: Any = None
        self._ppo_steps: dict[Any, MicrobatchPpo] = {}

    def ppo_steps(
        self, optimizer: torch.optim.Optimizer, minibatch_size: int, amp_dtype: torch.dtype | None
    ) -> MicrobatchPpo:
        """Recorded optimizer steps, kept across updates so the recording is reused."""
        key = (id(optimizer), minibatch_size, amp_dtype)
        if key not in self._ppo_steps:
            self._ppo_steps[key] = MicrobatchPpo(self._orig_mod, optimizer, minibatch_size, amp_dtype)
        return self._ppo_steps[key]

    def ppo_loss(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        """Gather + cast + forward + PPO loss as one compiled region."""
        if self._ppo_loss is None:
            fn = functools.partial(ppo_minibatch_loss, self._orig_mod)
            self._ppo_loss = torch.compile(fn)
        return self._ppo_loss(*args, **kwargs)

    def train(self, mode: bool = True) -> "CompiledPolicy":
        self._orig_mod.train(mode)
        return self

    def eval(self) -> "CompiledPolicy":
        return self.train(False)

    def parameters(self):
        return self._orig_mod.parameters()


class SnapshotActor:
    """``act(q, kv)`` for a frozen past StrikerNet driving opponent seats."""

    def __init__(
        self, model: StrikerNet, amp_dtype: torch.dtype | None, *, compile: bool = True
    ) -> None:
        self.model = model
        self.amp_dtype = amp_dtype
        self._actor_logits = getattr(model, "actor_logits", None)
        self._compiled_actor_logits: Any = None
        if callable(self._actor_logits) and compile:
            self._compiled_actor_logits = torch.compile(self._actor_logits, dynamic=False)

    @torch.no_grad()
    def act(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        """Act from legacy full ``kv [B,37,24]`` or native packed ``kvp [B,242]``."""
        logits_fn = self._compiled_actor_logits or self._actor_logits
        if callable(logits_fn):
            q = q.reshape(-1, NEXTO_Q_DIM).float()
            if kv.shape[-1] == PACKED_KV_DIM:
                kvp = kv.reshape(-1, PACKED_KV_DIM).float()
            else:
                kvp = pack_kv(kv.reshape(-1, NEXTO_KV_TOKENS, NEXTO_KV_DIM)).float()
            with torch.autocast("cuda", enabled=self.amp_dtype is not None, dtype=self.amp_dtype or torch.float32):
                logits = logits_fn({"q": q, "kvp": kvp})
                logp_all = F.log_softmax(logits.float(), dim=-1)
                u = torch.rand_like(logp_all).clamp_(1e-20, 1.0)
                return (logp_all - torch.log(-torch.log(u))).argmax(dim=-1)
        obs = (
            {"q": q.float(), "kvp": kv.float()}
            if kv.shape[-1] == PACKED_KV_DIM
            else {"q": q.float(), "kv": kv.float()}
        )
        with torch.autocast("cuda", enabled=self.amp_dtype is not None, dtype=self.amp_dtype or torch.float32):
            return self.model.act_and_value(obs)[0]


class PyRewards:
    """Runs a :class:`RewardStack` on the env's ``state`` output each step (no host syncs)."""

    def __init__(self, stack: RewardStack, env: RLTrainEnv) -> None:
        self.stack = stack
        self.prev = env.obs[STATE_OUTPUT].float().clone()

    def __call__(self, out: Any, env: RLTrainEnv) -> torch.Tensor:
        done = out.done.bool().view(-1, 1, 1)
        nxt = out.obs[STATE_OUTPUT].float()
        cur = torch.where(done, env.terminal_obs[STATE_OUTPUT].float(), nxt)
        r = self.stack.step(self.prev, cur, out.terminated, out.truncated)
        self.prev.copy_(nxt)
        return r


class RolloutStorage:
    """Pre-allocated GPU rollout buffers for Nexto dict obs + 90 discrete actions."""

    def __init__(self, t_steps: int, n_envs: int, device: torch.device) -> None:
        self.t_steps = t_steps
        self.n_envs = n_envs
        f32 = {"dtype": torch.float32, "device": device}
        u8 = {"dtype": torch.uint8, "device": device}
        obs = {"dtype": OBS_DTYPE, "device": device}
        self.q = torch.empty((t_steps, n_envs, 2, NEXTO_Q_DIM), **obs)
        self.kvp = torch.empty((t_steps, n_envs, 2, PACKED_KV_DIM), **obs)
        self.actions = torch.empty((t_steps, n_envs, 2), dtype=torch.int64, device=device)
        self.logp = torch.empty((t_steps, n_envs, 2), **f32)
        self.values = torch.empty((t_steps, n_envs, 2), **f32)
        self.rewards = torch.empty((t_steps, n_envs, 2), **f32)
        self.next_values = torch.empty((t_steps, n_envs, 2), **f32)
        self.terminal_covered = torch.zeros((t_steps, n_envs, 2), dtype=torch.bool, device=device)
        self.terminal_overflow = torch.zeros((), dtype=torch.int64, device=device)
        self.terminated = torch.empty((t_steps, n_envs), **u8)
        self.truncated = torch.empty((t_steps, n_envs), **u8)
        # +1 blue scored, -1 orange scored, 0 no goal (needs the "state" obs output)
        self.goal_side = torch.zeros((t_steps, n_envs), dtype=torch.int8, device=device)
        self.scripted = torch.zeros((t_steps, n_envs, 2), dtype=torch.bool, device=device)
        self.valid_idx: torch.Tensor | None = None

    def exclude_scripted(self) -> None:
        """Drop samples whose action came from a script, on top of ``exclude_orange``."""
        free = ~self.scripted.view(-1)
        self.valid_idx = free.nonzero().squeeze(-1) if self.valid_idx is None else self.valid_idx[free[self.valid_idx]]

    def exclude_orange(self, n_arenas: int) -> None:
        """Drop orange samples of arenas ``[0, n_arenas)`` (opponent-controlled) from training."""
        if n_arenas <= 0:
            self.valid_idx = None
            return
        dev = self.actions.device
        idx = torch.arange(self.t_steps * self.n_envs * 2, device=dev).view(self.t_steps, self.n_envs, 2)
        keep = torch.ones_like(idx, dtype=torch.bool)
        keep[:, :n_arenas, 1] = False
        self.valid_idx = idx[keep]


def _seat_obs(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Per-seat policy obs: native packed ``kvp`` when present, else legacy full ``kv``."""
    q = obs["q"]
    n = q.shape[0]
    kvp = obs.get("kvp")
    if kvp is not None:
        return {
            "q": q.reshape(n * 2, NEXTO_Q_DIM).float(),
            "kvp": kvp.reshape(n * 2, PACKED_KV_DIM).float(),
        }
    kv = obs["kv"]
    return {
        "q": q.reshape(n * 2, NEXTO_Q_DIM).float(),
        "kv": kv.reshape(n * 2, NEXTO_KV_TOKENS, NEXTO_KV_DIM).float(),
    }


def _obs_kvp(obs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Packed kv ``[N,2,242]``: native ``kvp`` view directly, or legacy ``kv`` via pack_kv."""
    kvp = obs.get("kvp")
    if kvp is not None:
        return kvp
    return pack_kv(obs["kv"])


def _packed_seat_obs(q: torch.Tensor, kvp: torch.Tensor) -> dict[str, torch.Tensor]:
    n = q.shape[0]
    return {"q": q.reshape(n * 2, NEXTO_Q_DIM).float(), "kvp": kvp.reshape(n * 2, PACKED_KV_DIM).float()}


def _rounded_packed_seat_obs(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    q = obs["q"].reshape(-1, NEXTO_Q_DIM).to(OBS_DTYPE).float()
    kvp = obs.get("kvp")
    if kvp is not None:
        kvp = kvp.reshape(-1, PACKED_KV_DIM).to(OBS_DTYPE).float()
    else:
        kv = obs["kv"].reshape(-1, NEXTO_KV_TOKENS, NEXTO_KV_DIM)
        kvp = pack_kv(kv).to(OBS_DTYPE).float()
    return {"q": q, "kvp": kvp}


def _has_terminal_obs(obs: Any) -> bool:
    return (
        isinstance(obs, Mapping)
        and obs.get("q") is not None
        and (obs.get("kv") is not None or obs.get("kvp") is not None)
    )


def ppo_minibatch_loss(
    model: StrikerNet,
    b_q: torch.Tensor,
    b_kvp: torch.Tensor,
    b_act: torch.Tensor,
    b_logp: torch.Tensor,
    b_adv: torch.Tensor,
    b_ret: torch.Tensor,
    idx: torch.Tensor,
    clip_eps: float,
    vf_coef: float,
    ent_coef: float,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clipped PPO loss for one minibatch; returns ``(loss, pg, vf, entropy, approx_kl)``."""
    mb_obs = {"q": b_q[idx].float(), "kvp": b_kvp[idx].float()}
    mb_adv = b_adv[idx]
    with torch.autocast("cuda", enabled=amp_dtype is not None, dtype=amp_dtype or torch.float32):
        new_logp, entropy, new_val = model.evaluate_actions_and_value(mb_obs, b_act[idx])
    log_ratio = new_logp.float() - b_logp[idx]
    ratio = torch.exp(log_ratio)
    surr1 = ratio * mb_adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
    pg_loss = -torch.min(surr1, surr2).mean()
    vf_loss = F.mse_loss(new_val.float(), b_ret[idx])
    ent_mean = entropy.float().mean()
    loss = pg_loss + vf_coef * vf_loss - ent_coef * ent_mean
    kl = ((ratio - 1.0) - log_ratio).mean()
    return loss, pg_loss.detach(), vf_loss.detach(), ent_mean.detach(), kl.detach()


def _rounded(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.to(OBS_DTYPE) for k, v in obs.items()}


def _act_in_chunks(
    model: Any, q: torch.Tensor, kvp: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``act_and_value`` for ``[N, 2, ...]`` obs, at most ``model.act_rows`` rows per call."""
    n = q.shape[0]
    arenas = max(1, getattr(model, "act_rows", 2 * n) // 2)
    graphed = getattr(model, "cudagraphs", False)
    parts = []
    for lo in range(0, n, arenas):
        if graphed:
            torch.compiler.cudagraph_mark_step_begin()
        out = model.act_and_value(_packed_seat_obs(q[lo : lo + arenas], kvp[lo : lo + arenas]))
        # Graphed outputs are overwritten by the next replay: keep a copy.
        parts.append(tuple(v.clone() for v in out) if graphed else out)
    if len(parts) == 1:
        return parts[0]
    actions, logp, values = (torch.cat(column) for column in zip(*parts))
    return actions, logp, values


@torch.no_grad()
def collect_rollout_fast(
    env: RLTrainEnv,
    model: StrikerNet,
    buf: RolloutStorage,
    amp_dtype: torch.dtype | None,
    py_rewards: PyRewards | None = None,
    opponents: list[tuple[int, int, Any]] | None = None,
    reward_scale: float = 1.0,
    smoothness: Any = None,
    slide: Any = None,
    script: Any = None,
) -> None:
    """Collect rollout in a single actor-critic pass per step (zero host syncs)."""
    model.eval()
    n = env.count
    total_rows = n * 2
    use_amp = amp_dtype is not None
    cur_obs = env.obs
    buf.terminal_overflow.zero_()

    collect_final = bool(getattr(env, "collect_final_obs", False))
    value_fn = getattr(model, "value_only", None)
    if value_fn is None:
        value_fn = getattr(model, "forward_value", None)
    fast_terminal = collect_final and value_fn is not None
    legacy_terminal = collect_final and value_fn is None
    if fast_terminal:
        k_rows = min(TERMINAL_BOOTSTRAP_CAP, total_rows)
        all_rows = k_rows >= total_rows
        row_ids = (
            torch.arange(total_rows, device=buf.actions.device, dtype=torch.int64)
            if all_rows else None
        )

    for t in range(buf.t_steps):
        cur_kvp = _obs_kvp(cur_obs)
        # Native packed obs has only q+kvp; legacy nexto keeps full kv for callers/tests.
        cur_kv = cur_obs.get("kv", cur_kvp)
        buf.q[t].copy_(cur_obs["q"])
        buf.kvp[t].copy_(cur_kvp)

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype or torch.float32):
            actions, logp, values = _act_in_chunks(model, buf.q[t], buf.kvp[t])

        act_2d = actions.reshape(n, 2).contiguous()
        for lo, hi, opp in opponents or ():
            if hasattr(opp, "act_obs"):
                act_2d[lo:hi, 1] = opp.act_obs(cur_obs, lo, hi)
            else:
                act_2d[lo:hi, 1] = opp.act(cur_obs["q"][lo:hi, 1], cur_kv[lo:hi, 1])
        for lo, hi, opp in opponents or ():
            if hasattr(opp, "observe"):
                opp.observe(act_2d[lo:hi])
        if script is not None:
            buf.scripted[t].copy_(script.drive(buf.q[t], buf.kvp[t], act_2d))
        buf.actions[t].copy_(act_2d)
        buf.logp[t].copy_(logp.reshape(n, 2))
        buf.values[t].copy_(values.reshape(n, 2))

        # The simulator rewrites its state buffer in place on step(): snapshot it first.
        prev_state = cur_obs["state"].clone() if slide is not None else None
        out = env.step(act_2d)
        buf.rewards[t].copy_(out.rewards)
        if prev_state is not None:
            buf.rewards[t].add_(slide.bonus(act_2d, prev_state, out.obs["state"], out.done))
        if py_rewards is not None:
            buf.rewards[t].add_(py_rewards(out, env))
        if smoothness is not None:
            buf.rewards[t].add_(smoothness.penalty(act_2d))
            smoothness.end_step(out.done)
        if reward_scale != 1.0:
            buf.rewards[t].mul_(reward_scale)
        buf.terminated[t].copy_(out.terminated)
        buf.truncated[t].copy_(out.truncated)
        if "state" in cur_obs:
            # the ball is in the half it went in on the step before the goal (blue's view = world frame)
            side = torch.sign(cur_obs["state"][:, 0, 1].float()) * out.terminated.float()
            buf.goal_side[t].copy_(side)
        if script is not None:
            script.end_step(out.done)
        for lo, hi, opp in opponents or ():
            if hasattr(opp, "reset_where"):
                opp.reset_where(out.done[lo:hi])

        cur_obs = out.obs
        if fast_terminal:
            # Device-only fixed-capacity gather: no host sync, critic-only forward
            # on at most K truncated rows, scatter values for selected rows.
            cover = buf.terminal_covered[t].view(-1)
            cover.zero_()
            t_obs = getattr(env, "terminal_obs", None)
            if _has_terminal_obs(t_obs):
                scores = out.truncated.reshape(n, 1).to(torch.float32).expand(n, 2).reshape(-1)
                if all_rows:
                    sel = row_ids
                    sel_scores = scores
                else:
                    sel_scores, sel = torch.topk(scores, k_rows, largest=True, sorted=False)
                covered = sel_scores.sum().to(torch.int64)
                buf.terminal_overflow.add_(scores.sum().to(torch.int64) - covered)
                q_term = t_obs["q"].reshape(total_rows, NEXTO_Q_DIM)
                kvp_term = t_obs.get("kvp")
                if kvp_term is not None:
                    kvp_sel = kvp_term.reshape(total_rows, PACKED_KV_DIM).index_select(0, sel).float()
                else:
                    kv_term = t_obs["kv"].reshape(total_rows, NEXTO_KV_TOKENS, NEXTO_KV_DIM)
                    kvp_sel = pack_kv(kv_term.index_select(0, sel)).float()
                term_obs = {
                    "q": q_term.index_select(0, sel).float(),
                    "kvp": kvp_sel,
                }
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype or torch.float32):
                    v_term = value_fn(term_obs).reshape(-1).float()
                buf.next_values[t].view(-1).index_copy_(0, sel, v_term)
                cover.index_copy_(0, sel, sel_scores.to(torch.bool))
        elif legacy_terminal:
            # Fallback for models without a critic-only/packed value method.
            buf.next_values[t].zero_()
            buf.terminal_covered[t].zero_()
            t_obs = getattr(env, "terminal_obs", None)
            if _has_terminal_obs(t_obs) and bool(out.truncated.any()):
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype or torch.float32):
                    v_term = model.value(_seat_obs(t_obs)).reshape(n, 2)
                buf.next_values[t].copy_(v_term)
                buf.terminal_covered[t].fill_(True)

    # Bootstrap from the next step's value (already computed by act_and_value),
    # except truncated rows covered above, which keep V(terminal_obs).
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype or torch.float32):
        if value_fn is not None:
            v_last = value_fn(_rounded_packed_seat_obs(cur_obs)).reshape(n, 2).float()
        else:
            v_last = model.value(_seat_obs(_rounded(cur_obs))).reshape(n, 2)
    shifted = torch.cat((buf.values[1:], v_last.float().unsqueeze(0)), dim=0)
    use_terminal = buf.truncated.bool().unsqueeze(-1) & buf.terminal_covered
    buf.next_values.copy_(torch.where(use_terminal, buf.next_values, shifted))


def ppo_update_fast(
    model: StrikerNet,
    optimizer: torch.optim.Optimizer,
    buf: RolloutStorage,
    *,
    epochs: int,
    minibatch_size: int,
    gamma: float,
    lam: float,
    clip_eps: float,
    vf_coef: float,
    ent_coef: float,
    grad_clip: float,
    amp_dtype: torch.dtype | None,
    adv_filter: AdvantageFilter | None = None,
) -> tuple[float, float, float, float]:
    """Run PPO epochs with single-pass actor+critic eval and return mean stats."""
    advantages, returns = compute_gae(
        buf.rewards,
        buf.values,
        buf.terminated,
        buf.truncated,
        buf.next_values,
        gamma=gamma,
        lam=lam,
    )
    batch = buf.t_steps * buf.n_envs * 2
    b_q = buf.q.reshape(batch, NEXTO_Q_DIM)
    b_kvp = buf.kvp.reshape(batch, PACKED_KV_DIM)
    b_act = buf.actions.reshape(batch)
    b_logp = buf.logp.reshape(batch)
    b_adv = advantages.reshape(batch)
    b_ret = returns.reshape(batch)
    valid = buf.valid_idx
    ref = b_adv if valid is None else b_adv[valid]
    if adv_filter is not None:
        valid = adv_filter.select(b_adv, valid, minibatch_size)
    b_adv = (b_adv - ref.mean()) / (ref.std(unbiased=False) + 1e-8)
    n_samples = batch if valid is None else int(valid.numel())

    model.train()
    fused = getattr(model, "ppo_loss", None)
    steps: MicrobatchPpo | None = None
    if getattr(model, "cudagraphs", False):
        steps = model.ppo_steps(optimizer, minibatch_size, amp_dtype)
        steps.begin((b_q, b_kvp, b_act, b_logp, b_adv, b_ret),
                    PpoCoefs(clip_eps, vf_coef, ent_coef, grad_clip))
    stats: list[torch.Tensor] = []
    params = list(model.parameters())

    for _ in range(epochs):
        perm = torch.randperm(n_samples, device=b_logp.device)
        if valid is not None:
            perm = valid[perm]
        for start in range(0, n_samples - minibatch_size + 1, minibatch_size):
            idx = perm[start : start + minibatch_size]
            if steps is not None:
                steps.step(idx)
                continue
            args = (b_q, b_kvp, b_act, b_logp, b_adv, b_ret, idx, clip_eps, vf_coef, ent_coef, amp_dtype)
            if fused is not None:
                loss, pg, vf, ent, kl = fused(*args)
            else:
                loss, pg, vf, ent, kl = ppo_minibatch_loss(model, *args)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, grad_clip)
            optimizer.step()
            stats.append(torch.stack((pg, vf, ent, kl)))

    means = steps.mean_stats() if steps is not None else torch.stack(stats).mean(dim=0)
    pg_m, vf_m, ent_m, kl_m = means.tolist()
    return pg_m, vf_m, ent_m, kl_m



@torch.no_grad()
def live_goal_counts(goal_side: torch.Tensor, ranges: dict[str, tuple[int, int]]) -> dict[str, float]:
    """Goals the learner (blue) scored and conceded per opponent group in this rollout (one host sync)."""
    groups = [(k, lo, hi) for k, (lo, hi) in ranges.items() if hi > lo]
    if not groups:
        return {}
    gs = goal_side.to(torch.int32)
    counts = torch.stack([torch.stack(((gs[:, lo:hi] > 0).sum(), (gs[:, lo:hi] < 0).sum()))
                          for _, lo, hi in groups]).tolist()
    out: dict[str, float] = {}
    for (k, _, _), (scored, conceded) in zip(groups, counts):
        out[f"live_for_vs_{k}"] = float(scored)
        out[f"live_against_vs_{k}"] = float(conceded)
        if scored + conceded > 0:
            out[f"live_share_vs_{k}"] = scored / (scored + conceded)
    return out


def evaluate_policy(
    eval_env: RLTrainEnv,
    model: StrikerNet,
    opponent: StrikerNet | None,
    *,
    steps: int = 120,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Run deterministic/low-noise eval and compute D3 1v1 skill metrics.

    Metrics returned:
    - ``goals_per_min``: total goals per simulated game-minute
    - ``win_rate_vs_prev``: Blue (live) goal share vs Orange (previous snapshot)
    - ``ground_dribble_pct``: % of steps carrying ball on roof/ground (<220 uu, z in [108,265])
    - ``air_dribble_pct``: % of steps controlling ball airborne (<260 uu, z >= 280)
    - ``air_touches_per_min``: high-altitude airborne ball touches per game-minute
    - ``saves_per_min``: own-box ball deflections reversing velocity away from own net
    - ``goal_side_pct``: % of own-half defensive steps positioned goal-side of ball
    """
    model.eval()
    if opponent is not None:
        opponent.eval()
    use_amp = amp_dtype is not None
    eval_env.reset()
    n = eval_env.count
    ticks = eval_env.ticks
    dt_step = ticks / 120.0

    blue_goals = 0
    orange_goals = 0
    ground_dribble_hits = 0
    air_dribble_hits = 0
    air_touches = 0
    saves = 0
    touches = 0
    own_half_steps = 0
    goal_side_hits = 0
    total_seat_steps = 0
    kickoffs = 0
    kickoff_first = 0
    kickoff_forward = 0

    prev_ball_vel: torch.Tensor | None = None
    prev_kickoff = torch.zeros((n,), dtype=torch.bool, device=eval_env.rewards.device)
    prev_done = torch.ones((n,), dtype=torch.bool, device=eval_env.rewards.device)

    for _ in range(steps):
        obs = eval_env.obs
        car_pos, ball_pos, ball_vel, dist, on_ground, _ = _extract_nexto_kinematics(
            obs["q"], _obs_kvp(obs)
        )

        # Ground dribble: on ground, ball close & elevated onto roof/hood
        g_drib = on_ground & (dist < 220.0) & (ball_pos[..., 2] >= 108.0) & (ball_pos[..., 2] <= 265.0)
        # Air dribble: airborne, ball close & above 280 uu
        a_drib = (~on_ground) & (dist < 260.0) & (ball_pos[..., 2] >= 280.0)
        # Own-half goal-side shadow defense
        in_own_half = ball_pos[..., 1] < -400.0
        goal_side = in_own_half & (car_pos[..., 1] < ball_pos[..., 1])

        ground_dribble_hits += int(g_drib[:, 0].sum().item())
        air_dribble_hits += int(a_drib[:, 0].sum().item())
        own_half_steps += int(in_own_half[:, 0].sum().item())
        goal_side_hits += int(goal_side[:, 0].sum().item())
        total_seat_steps += n

        if prev_ball_vel is not None:
            valid = ~prev_done
            dv = torch.linalg.vector_norm(ball_vel - prev_ball_vel, dim=-1)
            # Air touch: sudden ball impulse while car is airborne and near high ball
            a_touch = valid.unsqueeze(-1) & a_drib & (dv > 150.0)
            air_touches += int(a_touch[:, 0].sum().item())
            touch_hit = valid & (dist[:, 0] < 300.0) & (dv[:, 0] > 150.0)
            touches += int(touch_hit.sum().item())
            # Save: ball deep in own box heading into net, suddenly deflected forward
            save_hit = (
                valid.unsqueeze(-1)
                & (ball_pos[..., 1] < -1800.0)
                & (prev_ball_vel[..., 1] < -350.0)
                & (ball_vel[..., 1] > 80.0)
                & (dist < 380.0)
            )
            saves += int(save_hit[:, 0].sum().item())

        # Kickoff resolved: the ball sat still at centre last step and moves now.
        # The nearer car made the first touch; blue's frame has +y toward orange.
        ball_speed = torch.linalg.vector_norm(ball_vel[:, 0], dim=-1)
        resolved = prev_kickoff & ~prev_done & (ball_speed > 1.0)
        kickoffs += int(resolved.sum().item())
        kickoff_first += int((resolved & (dist[:, 0] < dist[:, 1])).sum().item())
        kickoff_forward += int((resolved & (ball_vel[:, 0, 1] > 0.0)).sum().item())
        prev_kickoff = (ball_pos[:, 0, :2].abs().amax(-1) < 1.0) & (ball_speed < 1.0)

        prev_ball_vel = ball_vel.clone()

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype or torch.float32):
            if opponent is None:
                act, _, _ = model.act_and_value(_seat_obs(obs), deterministic=False)
                act_2d = act.reshape(n, 2).contiguous()
            else:
                if "kvp" in obs:
                    blue_obs = {"q": obs["q"][:, 0], "kvp": obs["kvp"][:, 0]}
                    orange_obs = {"q": obs["q"][:, 1], "kvp": obs["kvp"][:, 1]}
                else:
                    blue_obs = {"q": obs["q"][:, 0], "kv": obs["kv"][:, 0]}
                    orange_obs = {"q": obs["q"][:, 1], "kv": obs["kv"][:, 1]}
                act_b, _, _ = model.act_and_value(blue_obs, deterministic=False)
                if hasattr(opponent, "act_obs"):
                    act_o = opponent.act_obs(obs, 0, n)
                else:
                    act_o, _, _ = opponent.act_and_value(orange_obs, deterministic=False)
                act_2d = torch.stack((act_b, act_o), dim=1).contiguous()
        if hasattr(opponent, "observe"):
            opponent.observe(act_2d)

        out = eval_env.step(act_2d)
        if hasattr(opponent, "reset_where"):
            opponent.reset_where(out.done)
        prev_done = out.done.bool().clone()
        term = out.terminated.bool()
        if term.any():
            diff = out.rewards[term, 0] - out.rewards[term, 1]
            blue_goals += int((diff > 1.0).sum().item())
            orange_goals += int((diff < -1.0).sum().item())

    sim_minutes = max((n * steps * dt_step) / 60.0, 1e-6)
    total_goals = blue_goals + orange_goals
    return {
        "goals_per_min": total_goals / sim_minutes,
        "blue_goals": float(blue_goals),
        "orange_goals": float(orange_goals),
        "win_rate_vs_prev": (blue_goals / total_goals) if total_goals > 0 else 0.5,
        "ground_dribble_pct": 100.0 * ground_dribble_hits / max(total_seat_steps, 1),
        "air_dribble_pct": 100.0 * air_dribble_hits / max(total_seat_steps, 1),
        "air_touches_per_min": air_touches / sim_minutes,
        "touches_per_min": touches / sim_minutes,
        "saves_per_min": saves / sim_minutes,
        "goal_side_pct": 100.0 * goal_side_hits / max(own_half_steps, 1),
        "kickoffs": float(kickoffs),
        "kickoff_first_touch_rate": kickoff_first / kickoffs if kickoffs else 0.5,
        "kickoff_forward_rate": kickoff_forward / kickoffs if kickoffs else 0.5,
    }


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _save_checkpoint(
    ckpt_dir: Path,
    model: StrikerNet,
    optimizer: torch.optim.Optimizer,
    *,
    update: int,
    total_agent_steps: int,
    ticks: int,
    eval_metrics: dict[str, float],
    is_best: bool,
    keep_snapshot: bool,
    extra: dict[str, Any] | None = None,
) -> None:
    raw_model = getattr(model, "_orig_mod", model)
    payload = {
        "format_version": 1,
        "obs_profile": "nexto",
        "ticks": int(ticks),
        "arch_config": raw_model.arch_config(),
        "action_table": build_nexto_action_table().tolist(),
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "update": int(update),
        "total_agent_steps": int(total_agent_steps),
        "eval_metrics": dict(eval_metrics),
        **(extra or {}),
    }
    _atomic_save(payload, ckpt_dir / "latest.pt")
    if is_best:
        _atomic_save(payload, ckpt_dir / "best.pt")
    if keep_snapshot:
        _atomic_save(payload, ckpt_dir / f"update_{update:06d}.pt")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Diamond 3 1v1 StrikerNet bot.")
    p.add_argument("--soccar", default="collision_meshes/soccar")
    p.add_argument("--obs-profile", choices=OBS_PROFILE_CHOICES, default="auto",
                   help="auto = native nexto_packed when available else legacy nexto; "
                        "nexto keeps full kv for A/B")
    p.add_argument("--count", type=int, default=32768, help="Parallel training arenas N")
    p.add_argument("--eval-count", type=int, default=256, help="Parallel eval arenas")
    p.add_argument("--rollout-steps", type=int, default=None, help="Steps per arena per update (32; 64 with --high-vram)")
    p.add_argument("--updates", type=int, default=600)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch-size", type=int, default=32768)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=0.5)
    p.add_argument("--adv-filter", type=float, default=0.0,
                   help="Skip PPO rows below this share of the peak |advantage| (0 = off, Gigaflow uses 0.01)")
    p.add_argument("--ticks", type=int, default=8)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--d-pad", type=int, default=96)
    p.add_argument("--n-blocks", type=int, default=2)
    p.add_argument("--critic-d-model", type=int, default=384, help="Separate critic width (0 = shared encoder)")
    p.add_argument("--critic-blocks", type=int, default=2)
    p.add_argument("--return-norm", action=argparse.BooleanOptionalAction, default=True,
                   help="Divide rewards by the running std of discounted returns")
    p.add_argument("--pool-frac", type=float, default=0.2, help="Share of arenas vs a past snapshot")
    p.add_argument("--pool-every", type=int, default=50, help="Add a snapshot to the pool every N updates")
    p.add_argument("--pool-size", type=int, default=None, help="Past snapshots kept (8; 32 with --high-vram)")
    p.add_argument("--high-vram", action="store_true",
                   help="Spend idle VRAM where it costs ~no compute: 64-step rollouts (~1.2 GB more "
                        "buffers at N=32k, longer GAE context) and a 32-snapshot opponent pool (~5 MB each)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cudagraphs", action=argparse.BooleanOptionalAction, default=True,
                   help="Replay the rollout policy step and the PPO minibatches as CUDA graphs "
                        "(needs --compile)")
    p.add_argument("--checkpoint-dir", default="checkpoints/d3_1v1")
    p.add_argument("--resume", default=None, help="Path to .pt checkpoint to resume from (or 'auto')")
    p.add_argument("--init-weights", default=None,
                   help="Start a fresh run from this checkpoint's network weights only (no optimizer, "
                        "stage, pool or step count); ignored when --resume finds a checkpoint")
    p.add_argument("--kickoff-only", action="store_true",
                   help="Every training episode starts at a kickoff (kickoff specialist runs)")
    p.add_argument("--max-episode-steps", type=int, default=900,
                   help="Truncate training episodes after this many decision steps (900 = 60 s)")
    p.add_argument("--eval-interval", type=int, default=25)
    p.add_argument("--save-interval", type=int, default=25)
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument("--rewards", default=None,
                   help="TOML reward config for the Python reward stack (adds a state obs output)")
    p.add_argument("--nexto", default=None, help="Path to Nexto's nexto-model.pt to train/eval against")
    p.add_argument("--nexto-frac", type=float, default=0.1, help="Share of arenas where Nexto drives orange")
    p.add_argument("--qm", default=None, help="QuestionMark policy/ dir: '?' drives orange in --qm-frac arenas")
    p.add_argument("--qm-frac", type=float, default=0.1, help="Share of arenas where '?' drives orange")
    p.add_argument("--eval-steps", type=int, default=450, help="Decision steps per eval (450 = 30 s)")
    p.add_argument("--reward-scale", type=float, default=1.0, help="Multiply all rewards (keeps value targets sane)")
    p.add_argument("--max-minutes", type=float, default=0.0, help="Graceful stop after N minutes (0=off)")
    args = p.parse_args(argv)
    # Explicit values win; otherwise the flag picks the high-VRAM preset, nyaa~
    if args.rollout_steps is None:
        args.rollout_steps = 64 if args.high_vram else 32
    if args.pool_size is None:
        args.pool_size = 32 if args.high_vram else 8
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("tools/train_d3_1v1.py requires a CUDA GPU.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f"cuda:{args.device_index}")

    amp_dtype: torch.dtype | None = None
    if args.bf16 and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = ckpt_dir / "metrics.jsonl"

    qm_rows: list[list[float]] | None = None
    qm_obs = None
    if args.qm:
        from python.qm_opponent import QmOpponent, with_qm_output
        qm_rows = QmOpponent.extra_action_rows(Path(args.qm))
        qm_obs = with_qm_output
    profile = build_d3_profile(
        extra_action_rows=qm_rows,
        obs_transform=qm_obs,
        soccar_dir=args.soccar,
        count=args.count,
        rollout_steps=args.rollout_steps,
        updates=args.updates,
        epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        lr=args.lr,
        gamma=args.gamma,
        lam=args.lam,
        clip_eps=args.clip_eps,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        grad_clip=args.grad_clip,
        ticks=args.ticks,
        seed=args.seed,
        device_index=args.device_index,
        d_model=args.d_model,
        d_pad=args.d_pad,
        n_blocks=args.n_blocks,
        checkpoint_dir=str(ckpt_dir),
        with_state=args.rewards is not None,
        max_episode_steps=args.max_episode_steps,
        kickoff_only=args.kickoff_only,
        obs_profile=args.obs_profile,
    )
    profile.save(ckpt_dir / "profile.json")

    env = RLTrainEnv.from_profile(profile)
    eval_profile = build_d3_profile(
        extra_action_rows=qm_rows,
        obs_transform=qm_obs,
        soccar_dir=args.soccar,
        count=args.eval_count,
        ticks=args.ticks,
        seed=args.seed + 7777,
        device_index=args.device_index,
        d_model=args.d_model,
        d_pad=args.d_pad,
        n_blocks=args.n_blocks,
        obs_profile=args.obs_profile,
    )
    eval_env = RLTrainEnv.from_profile(eval_profile)
    # Match-focused eval mix (kickoff + aerial + backboard + slow_ball + corner + roof_ball)
    eval_env.set_reset_weights(weights=[0.40, 0.18, 0.15, 0.10, 0.07, 0.10])

    model = StrikerNet(
        action_dim=ACTION_DIM_90,
        d_model=args.d_model,
        d_pad=args.d_pad,
        n_blocks=args.n_blocks,
        critic_d_model=args.critic_d_model,
        critic_blocks=args.critic_blocks,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4, fused=device.type == "cuda"
    )

    start_update = 1
    total_agent_steps = 0
    best_score = -1e9
    prev_snapshot: StrikerNet | None = None

    resumed_extra: dict[str, Any] = {}
    resume_path: Path | None = None
    if args.resume == "auto" and (ckpt_dir / "latest.pt").exists():
        resume_path = ckpt_dir / "latest.pt"
    elif args.resume and args.resume != "auto":
        resume_path = Path(args.resume)

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            for group in optimizer.param_groups:
                group["capturable"] = False
        start_update = int(ckpt.get("update", 0)) + 1
        total_agent_steps = int(ckpt.get("total_agent_steps", 0))
        prev_snapshot = copy.deepcopy(model).eval()
        resumed_extra = ckpt
        print(f"[resume] loaded {resume_path} at update={start_update - 1}, steps={total_agent_steps:,}")
    elif args.init_weights:
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        prev_snapshot = copy.deepcopy(model).eval()
        print(f"[init] network weights from {args.init_weights} (update {ckpt.get('update', '?')}); fresh run")

    train_model: Any = CompiledPolicy(model, cudagraphs=args.cudagraphs) if args.compile else model
    schedule = build_d3_schedule(args.updates)
    py_rewards: PyRewards | None = None
    reward_terms: dict[str, float] = {}
    if args.rewards:
        stack = RewardStack.from_toml(args.rewards, device)
        if args.compile:
            stack.compile()
        py_rewards = PyRewards(stack, env)
        print(f"[rewards] {len(stack.terms)} python terms from {args.rewards} "
              f"device_rewards={stack.device_rewards}")
    buf = RolloutStorage(args.rollout_steps, env.count, device)
    nexto: NextoOpponent | None = None
    n_nexto = 0
    if args.nexto:
        nexto = NextoOpponent(args.nexto, device)
        n_nexto = int(round(env.count * args.nexto_frac))
    qm = None
    n_qm = 0
    if args.qm:
        qm = QmOpponent(Path(args.qm), device, base_table=build_nexto_action_table().tolist())
        n_qm = int(round(env.count * args.qm_frac))
    n_pool = int(round(env.count * args.pool_frac))
    buf.exclude_orange(n_nexto + n_qm + n_pool)
    print(f"[opponents] Nexto drives orange in {n_nexto}, ? in {n_qm}, past snapshots in {n_pool}, "
          f"self-play in {env.count - n_nexto - n_qm - n_pool} of {env.count} arenas")
    pool = OpponentPool(capacity=args.pool_size)
    snap_actors: dict[int, SnapshotActor] = {}
    if "pool" in resumed_extra:
        pool.load_state_dict(resumed_extra["pool"], lambda: copy.deepcopy(model))
    rng = random.Random(args.seed)
    normalizer = ReturnNormalizer((env.count, 2), args.gamma, device) if args.return_norm else None
    adv_filter = AdvantageFilter(args.adv_filter) if args.adv_filter > 0.0 else None
    if normalizer is not None and "return_norm" in resumed_extra:
        normalizer.load_state_dict(resumed_extra["return_norm"])

    # Behaviour-gated reward stages + LR (from the rewards TOML); replaces the step-count schedule.
    stage_cfg: dict[str, Any] = {}
    if args.rewards:
        with open(args.rewards, "rb") as fh:
            stage_cfg = tomllib.load(fh)
    full_table = qm.table if qm is not None else torch.tensor(
        build_nexto_action_table(), dtype=torch.float32, device=device)
    smoothness = ActionSmoothness.from_config(stage_cfg, full_table)
    if smoothness is not None:
        print(f"[smoothness] action-change penalty {stage_cfg['action_smoothness']}")
    slide = PowerslideBonus.from_config(stage_cfg, full_table)
    if slide is not None:
        print(f"[slide] powerslide bonus {stage_cfg['powerslide_bonus']}")
    stages = StageController.from_config(stage_cfg)
    if "stage_ctl" in resumed_extra:
        stages.load_state_dict(resumed_extra["stage_ctl"])
    gated = bool(stages.gates)
    if gated:
        lr_now = float(stage_cfg.get("start_lr", args.lr))
        for g in stages.gates[: stages.index]:
            if py_rewards is not None:
                py_rewards.stack.set_stage(g.stage)
            lr_now = g.lr if g.lr is not None else lr_now
        _set_optimizer_lr(optimizer, lr_now)
        print(f"[stages] {len(stages.gates)} behaviour gates, at '{stages.stage_name}', lr={lr_now:g}")

    def _extra() -> dict[str, Any]:
        out: dict[str, Any] = {"pool": pool.state_dict(), "stage_ctl": stages.state_dict()}
        if normalizer is not None:
            out["return_norm"] = normalizer.state_dict()
        return out

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[init] StrikerNet params={n_params:,} N={env.count} T={args.rollout_steps} "
        f"batch={env.count * args.rollout_steps * 2:,} epochs={args.epochs} "
        f"mb={args.minibatch_size} amp={amp_dtype} compile={args.compile}"
    )

    runlog = RunLogger(ckpt_dir / "run.jsonl")
    runlog.log(
        "meta", start_update - 1, total_agent_steps,
        args=vars(args), params=n_params, actor_params=sum(
            p.numel() for name, p in model.named_parameters() if not name.startswith("critic")),
        arenas={"total": env.count, "nexto": n_nexto, "qm": n_qm, "pool": n_pool,
                "self_play": env.count - n_nexto - n_qm - n_pool},
        reward_config=stage_cfg, resumed=resume_path is not None and resume_path.exists(),
    )
    run_start = time.perf_counter()
    last_eval: dict[str, float] = {}

    for update in range(start_update, args.updates + 1):
        # Apply live curriculum stage transitions (zero env rebuilds).
        stage_res = schedule.apply(env, update)
        if stage_res.get("changed") and not gated:
            hp = stage_res.get("hyperparams") or {}
            if "lr" in hp:
                _set_optimizer_lr(optimizer, hp["lr"])
            stage_names = [s.get("name", f"u{s['at_update']}") for s in stage_res["applied"]]
            if py_rewards is not None:
                for name in stage_names:
                    py_rewards.stack.set_stage(name)
            print(
                f"[curriculum] update={update} stage={','.join(stage_names)} "
                f"hp={hp}"
            )

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if py_rewards is not None and not py_rewards.stack.device_rewards:
            env.set_reward_weights([0.0] * len(REWARD_TERM_NAMES))
        opponents: list[tuple[int, int, Any]] = []
        if nexto is not None and n_nexto > 0:
            opponents.append((0, n_nexto, nexto))
        if qm is not None and n_qm > 0:
            opponents.append((n_nexto, n_nexto + n_qm, qm))
        if n_pool > 0:
            snap = pool.pick(rng)
            opp_model = snap.model if snap is not None else (prev_snapshot or getattr(train_model, "_orig_mod", train_model))
            lo = n_nexto + n_qm
            actor = snap_actors.get(id(opp_model))
            if actor is None or actor.model is not opp_model:
                actor = SnapshotActor(opp_model, amp_dtype, compile=args.compile)
                snap_actors[id(opp_model)] = actor
            live_ids = {id(s.model) for s in pool.snapshots}
            live_ids.add(id(opp_model))
            for key in list(snap_actors):
                if key not in live_ids:
                    del snap_actors[key]
            opponents.append((lo, lo + n_pool, actor))
        if slide is not None:
            slide.set_update(update)
        collect_rollout_fast(env, train_model, buf, amp_dtype, py_rewards, opponents, args.reward_scale,
                             smoothness, slide)
        terminal_overflow = int(buf.terminal_overflow.item())
        if terminal_overflow:
            print(f"[terminal-bootstrap] update={update} overflow_seats={terminal_overflow} "
                  f"cap={TERMINAL_BOOTSTRAP_CAP} -> shifted post-reset value")
        raw_rew_mean = buf.rewards.mean().item()
        if normalizer is not None:
            normalizer.normalize_(buf.rewards, buf.terminated.bool() | buf.truncated.bool())
        torch.cuda.synchronize()
        t_roll = time.perf_counter()

        pg, vf, ent, kl = ppo_update_fast(
            train_model,
            optimizer,
            buf,
            epochs=args.epochs,
            minibatch_size=args.minibatch_size,
            gamma=args.gamma,
            lam=args.lam,
            clip_eps=args.clip_eps,
            vf_coef=args.vf_coef,
            ent_coef=args.ent_coef,
            grad_clip=args.grad_clip,
            amp_dtype=amp_dtype,
            adv_filter=adv_filter,
        )
        stats = env.pop_stats()
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        batch_steps = args.rollout_steps * env.count * 2
        total_agent_steps += batch_steps
        roll_sps = batch_steps / max(t_roll - t0, 1e-9)
        total_sps = batch_steps / max(t1 - t0, 1e-9)
        rew_mean = raw_rew_mean
        live_frac = loss_mask(buf.terminated, buf.truncated).mean().item()
        steer_change = smoothness.pop_mean_steer_change() if smoothness is not None else None
        slide_bonus = slide.pop_mean() if slide is not None else None
        # Blue is always the learner: how often it holds handbrake / boost this rollout.
        blue_ctl = full_table[buf.actions[:, :, 0].long()]
        handbrake_pct, boost_pct = (100.0 * blue_ctl[..., [7, 6]].mean((0, 1))).tolist()
        live_goals = live_goal_counts(buf.goal_side, {
            "nexto": (0, n_nexto), "qm": (n_nexto, n_nexto + n_qm),
            "self": (n_nexto + n_qm + n_pool, env.count)})

        if update % args.log_interval == 0 or update == start_update or update == args.updates:
            elapsed_min = (t1 - run_start) / 60.0
            print(
                f"[upd {update:4d}/{args.updates}] steps={total_agent_steps/1e6:7.2f}M "
                f"roll={roll_sps/1e6:.2f}M/s e2e={total_sps/1e6:.2f}M/s "
                f"rew={rew_mean:+.4f} pg={pg:+.4f} vf={vf:.4f} ent={ent:.3f} kl={kl:.4f} "
                f"live={live_frac:.3f} goals={stats.get('terminated', 0)} t={elapsed_min:.1f}m"
                + (f" ret_std={normalizer.std.item():.3f}" if normalizer is not None else "")
                + f" stage={stages.stage_name} elo={pool.learner_elo:.0f}"
                + (f" steer_chg={steer_change:.3f}" if steer_change is not None else "")
                + (f" slide={slide_bonus:+.5f}" if slide_bonus is not None else "")
                + f" hb={handbrake_pct:.1f}% boost={boost_pct:.0f}%"
                + (f" kept={100 * adv_filter.kept_share:.0f}%" if adv_filter is not None else "")
                + "".join(f" live_vs_{k}={100 * live_goals[f'live_share_vs_{k}']:.0f}%"
                          for k in ("nexto", "qm") if f"live_share_vs_{k}" in live_goals)
            )
            if py_rewards is not None:
                reward_terms = py_rewards.stack.pop_breakdown()
                top = sorted(reward_terms.items(), key=lambda kv: -abs(kv[1]))[:8]
                print("  [rewards] " + " ".join(f"{k}={v:+.4f}" for k, v in top))
            runlog.log(
                "train", update, total_agent_steps,
                roll_sps=roll_sps, e2e_sps=total_sps, reward_raw=rew_mean, pg=pg, vf=vf, ent=ent, kl=kl,
                live_frac=live_frac, episodes_ended=stats.get("terminated", 0),
                ret_std=normalizer.std.item() if normalizer is not None else None,
                lr=optimizer.param_groups[0]["lr"], stage=stages.stage_name, elo=pool.learner_elo,
                reward_terms=reward_terms, steer_change=steer_change, slide_bonus=slide_bonus,
                handbrake_pct=handbrake_pct, boost_pct=boost_pct, terminal_overflow=terminal_overflow,
                adv_kept=adv_filter.kept_share if adv_filter is not None else None,
                **live_goals,
            )

        do_eval = (update % args.eval_interval == 0) or (update == args.updates)
        do_save = (update % args.save_interval == 0) or (update == args.updates)

        if do_eval:
            raw_m = getattr(train_model, "_orig_mod", train_model)
            last_eval = evaluate_policy(
                eval_env, raw_m, prev_snapshot, steps=args.eval_steps, amp_dtype=amp_dtype
            )
            # Head-to-head games start from kickoffs only, so set-piece resets can't
            # inflate the goal share.
            eval_env.set_reset_weights(weights=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            if nexto is not None:
                ev_n = evaluate_policy(eval_env, raw_m, nexto, steps=args.eval_steps, amp_dtype=amp_dtype)
                last_eval["win_rate_vs_nexto"] = ev_n["win_rate_vs_prev"]
                last_eval["goals_for_vs_nexto"] = ev_n["blue_goals"]
                last_eval["goals_against_vs_nexto"] = ev_n["orange_goals"]
                last_eval["kickoff_win_vs_nexto"] = ev_n["kickoff_first_touch_rate"]
                last_eval["kickoff_forward_vs_nexto"] = ev_n["kickoff_forward_rate"]
            if qm is not None:
                ev_q = evaluate_policy(eval_env, raw_m, qm, steps=args.eval_steps, amp_dtype=amp_dtype)
                last_eval["win_rate_vs_qm"] = ev_q["win_rate_vs_prev"]
                last_eval["goals_for_vs_qm"] = ev_q["blue_goals"]
                last_eval["goals_against_vs_qm"] = ev_q["orange_goals"]
                last_eval["kickoff_win_vs_qm"] = ev_q["kickoff_first_touch_rate"]
                pool.record(None, ev_n["win_rate_vs_prev"], int(ev_n["blue_goals"] + ev_n["orange_goals"]))
            snap = pool.pick(rng)
            if snap is not None:
                ev_p = evaluate_policy(eval_env, raw_m, snap.model, steps=args.eval_steps, amp_dtype=amp_dtype)
                last_eval["win_rate_vs_pool"] = ev_p["win_rate_vs_prev"]
                pool.record(snap, ev_p["win_rate_vs_prev"], int(ev_p["blue_goals"] + ev_p["orange_goals"]))
            eval_env.set_reset_weights(weights=[0.40, 0.18, 0.15, 0.10, 0.07, 0.10])
            last_eval["elo"] = pool.learner_elo
            opened = stages.observe(last_eval)
            if opened is not None:
                if py_rewards is not None:
                    py_rewards.stack.set_stage(opened.stage)
                if opened.lr is not None:
                    _set_optimizer_lr(optimizer, opened.lr)
                print(f"[stages] update={update} gate '{opened.metric}>={opened.threshold:g}' opened "
                      f"-> stage '{opened.stage}' lr={opened.lr}")
                runlog.log("stage", update, total_agent_steps, stage=opened.stage, metric=opened.metric,
                           threshold=opened.threshold, value=last_eval.get(opened.metric), lr=opened.lr)
            if update % args.pool_every == 0:
                pool.add(raw_m, update)
                runlog.log("pool", update, total_agent_steps, size=len(pool.snapshots),
                           snapshot_elo=pool.learner_elo)
            # Composite D3 quality score for best.pt selection
            score = pool.learner_elo if (nexto is not None or pool.snapshots) else (
                6.0 * last_eval.get("win_rate_vs_nexto", 0.0)
                + 2.0 * last_eval["win_rate_vs_prev"]
                + 0.3 * last_eval["goals_per_min"]
                + 0.2 * last_eval["ground_dribble_pct"]
                + 0.3 * last_eval["air_dribble_pct"]
                + 0.5 * last_eval["saves_per_min"]
                + 0.02 * last_eval["goal_side_pct"]
            )
            is_best = score > best_score
            if is_best:
                best_score = score
            print(
                f"  [eval upd={update}] goals/m={last_eval['goals_per_min']:.2f} "
                f"win_vs_prev={100*last_eval['win_rate_vs_prev']:.1f}% "
                f"g_drib={last_eval['ground_dribble_pct']:.2f}% "
                f"a_drib={last_eval['air_dribble_pct']:.2f}% "
                f"a_touch/m={last_eval['air_touches_per_min']:.2f} "
                f"saves/m={last_eval['saves_per_min']:.2f} "
                f"touch/m={last_eval['touches_per_min']:.1f} elo={pool.learner_elo:.0f} "
                f"goal_side={last_eval['goal_side_pct']:.1f}% "
                + (f"vs_nexto={100 * last_eval['win_rate_vs_nexto']:.0f}% "
                   f"({last_eval['goals_for_vs_nexto']:.0f}-{last_eval['goals_against_vs_nexto']:.0f}) "
                   f"kick_vs_nexto={100 * last_eval['kickoff_win_vs_nexto']:.0f}%/"
                   f"{100 * last_eval['kickoff_forward_vs_nexto']:.0f}% "
                   if "win_rate_vs_nexto" in last_eval else "")
                + (f"vs_qm={100 * last_eval['win_rate_vs_qm']:.0f}% "
                   f"({last_eval['goals_for_vs_qm']:.0f}-{last_eval['goals_against_vs_qm']:.0f}) "
                   if "win_rate_vs_qm" in last_eval else "")
                + f"{'(NEW BEST)' if is_best else ''}"
            )
            runlog.log("eval", update, total_agent_steps, stage=stages.stage_name, is_best=is_best,
                       **last_eval)
            with open(metrics_path, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "update": update,
                            "total_agent_steps": total_agent_steps,
                            "roll_sps": roll_sps,
                            "e2e_sps": total_sps,
                            "rew_mean": rew_mean,
                            "pg": pg,
                            "vf": vf,
                            "ent": ent,
                            "kl": kl,
                            "eval": last_eval,
                            "reward_terms": reward_terms,
                        }
                    )
                    + "\n"
                )
            if do_save:
                _save_checkpoint(
                    ckpt_dir,
                    raw_m,
                    optimizer,
                    update=update,
                    total_agent_steps=total_agent_steps,
                    ticks=args.ticks,
                    eval_metrics=last_eval,
                    is_best=is_best,
                    keep_snapshot=(update % max(args.save_interval * 4, 100) == 0),
                    extra=_extra(),
                )
            prev_snapshot = copy.deepcopy(raw_m).eval()
        elif do_save:
            raw_m = getattr(train_model, "_orig_mod", train_model)
            _save_checkpoint(
                ckpt_dir,
                raw_m,
                optimizer,
                update=update,
                total_agent_steps=total_agent_steps,
                ticks=args.ticks,
                eval_metrics=last_eval,
                is_best=False,
                keep_snapshot=False,
                extra=_extra(),
            )

        if args.max_minutes > 0.0 and (time.perf_counter() - run_start) / 60.0 >= args.max_minutes:
            raw_m = getattr(train_model, "_orig_mod", train_model)
            last_eval = evaluate_policy(
                eval_env, raw_m, prev_snapshot, steps=120, amp_dtype=amp_dtype
            )
            _save_checkpoint(
                ckpt_dir,
                raw_m,
                optimizer,
                update=update,
                total_agent_steps=total_agent_steps,
                ticks=args.ticks,
                eval_metrics=last_eval,
                is_best=False,
                keep_snapshot=True,
                extra=_extra(),
            )
            print(f"[stop] reached --max-minutes={args.max_minutes:.1f}; saved latest.pt")
            runlog.log("stop", update, total_agent_steps, reason="max_minutes")
            break


if __name__ == "__main__":
    main()
