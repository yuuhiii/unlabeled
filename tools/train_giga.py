"""Train the giga bot: goal-only self-play with a scaffold that fades out completely.

    python tools/train_giga.py --soccar collision_meshes/soccar --out /content/giga/main --resume
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import train_d3_1v1 as td  # noqa: E402

from python.giga_arch import GigaNet, actor_parameters  # noqa: E402
from python.giga_league import League, Past, copy_state, elo_gap  # noqa: E402
from python.giga_learner import Learner, Ramp, StepSettings  # noqa: E402
from python.giga_profile import build_giga_profile, reset_weights, reward_weights  # noqa: E402
from python.giga_stats import demo_stats, goal_split, rollout_stats  # noqa: E402
from python.kickoff_drill import Openers  # noqa: E402
from python.rl_trainer import RLTrainEnv  # noqa: E402
from python.scripted_kickoffs import ScriptedKickoffs  # noqa: E402
from python.train_tools import RunLogger  # noqa: E402

TICKS = 8
BILLION = 1e9
FAILED = 3


@dataclass(frozen=True)
class Recipe:
    """Everything that changes over the run, as a function of agent steps."""

    scaffold: Ramp = Ramp(1.0, 0.0, 0.4 * BILLION, 3.0 * BILLION)
    kickoff: Ramp = Ramp(0.35, 0.70, 0.5 * BILLION, 8.0 * BILLION)
    gamma: Ramp = Ramp(0.995, 0.998, 2.0 * BILLION, 8.0 * BILLION)
    lr: Ramp = Ramp(3.0e-4, 6.0e-5, 4.0 * BILLION, 30.0 * BILLION, geometric=True)
    entropy: Ramp = Ramp(0.01, 0.002, 3.0 * BILLION, 24.0 * BILLION, geometric=True)
    keep_share: float = 0.3
    lam: float = 0.95


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soccar", default="collision_meshes/soccar")
    p.add_argument("--out", required=True)
    p.add_argument("--count", type=int, default=32768)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--minibatch-size", type=int, default=32768)
    p.add_argument("--delay", type=int, default=7)
    p.add_argument("--pool-frac", type=float, default=0.2)
    p.add_argument("--past-every", type=float, default=0.25 * BILLION)
    p.add_argument("--rung-every", type=float, default=1.0 * BILLION)
    p.add_argument("--eval-minutes", type=float, default=4.0)
    p.add_argument("--save-minutes", type=float, default=5.0)
    p.add_argument("--eval-count", type=int, default=2048)
    p.add_argument("--eval-steps", type=int, default=300)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--openers", default=str(ROOT / "configs" / "speedflips_main_real.json"))
    p.add_argument("--physics", choices=("real_game", "rocketsim"), default="real_game")
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def match_win_pct(goals_for: float, goals_against: float, minutes: float) -> float:
    """Chance of winning a five-minute game with these scoring rates, overtime included."""
    if minutes <= 0.0 or goals_for + goals_against <= 0.0:
        return 50.0
    mine, theirs = 5.0 * goals_for / minutes, 5.0 * goals_against / minutes

    def chances(mean: float) -> list[float]:
        return [math.exp(-mean + k * math.log(max(mean, 1e-9)) - math.lgamma(k + 1)) for k in range(80)]

    a, b = chances(mine), chances(theirs)
    win = sum(pa * sum(b[:k]) for k, pa in enumerate(a))
    tie = sum(pa * pb for pa, pb in zip(a, b))
    return 100.0 * (win + tie * mine / (mine + theirs))


class GigaRun:
    def __init__(self, args: argparse.Namespace, recipe: Recipe = Recipe()) -> None:
        self.args, self.recipe = args, recipe
        self.device = torch.device("cuda:0")
        self.amp = torch.bfloat16
        self.out = Path(args.out)
        self.rng = random.Random(args.seed)
        torch.manual_seed(args.seed)
        self.env = self._env(args.count, args.seed)
        self.eval_env = self._env(args.eval_count, args.seed + 7777)
        self.eval_env.set_reward_weights(reward_weights(0.0))
        self.eval_env.set_reset_weights(kickoff_weight=1.0, weights=reset_weights(1.0))
        self.model = GigaNet().to(self.device)
        self.learner = Learner(self.model, lr=recipe.lr.start, minibatch_size=args.minibatch_size,
                               amp_dtype=self.amp)
        self.policy = td.CompiledPolicy(self.model, cudagraphs=True)
        self.league = League()
        n_pool = int(args.count * args.pool_frac) // 2
        self.pool_ranges = [(0, n_pool), (n_pool, 2 * n_pool)] if n_pool else []
        self.rivals = [GigaNet().to(self.device).eval().requires_grad_(False) for _ in range(2)]
        self.rival_actors = [td.SnapshotActor(m, self.amp) for m in self.rivals]
        self.buf = td.RolloutStorage(args.rollout_steps, args.count, self.device)
        self.script = self._script()
        self.steps = self.update = 0
        self.elo = 0.0
        self.rung: Past | None = None
        self.next_past = args.past_every
        self.next_rung = args.rung_every
        if args.resume and (self.out / "latest.pt").exists():
            self._load(torch.load(self.out / "latest.pt", map_location=self.device, weights_only=True))
        self.log = RunLogger(self.out / "run.jsonl")
        self.log.log("meta", self.update, self.steps, args=vars(args), delay=args.delay, ticks=TICKS,
                     params=sum(p.numel() for p in self.model.parameters()),
                     actor_params=sum(p.numel() for p in actor_parameters(self.model)))

    def _env(self, count: int, seed: int) -> RLTrainEnv:
        env = RLTrainEnv.from_profile(build_giga_profile(
            soccar_dir=self.args.soccar, count=count, ticks=TICKS, seed=seed), physics=self.args.physics)
        env.set_action_delay(self.args.delay)
        return env

    def _script(self) -> ScriptedKickoffs | None:
        if not self.args.openers:
            return None
        openers = Openers.load(Path(self.args.openers), self.device)
        if (openers.ticks, openers.delay) != (TICKS, self.args.delay):
            raise SystemExit(f"{self.args.openers} was searched for {openers.ticks} ticks with delay {openers.delay}")
        openers.expect(self.args.physics)
        return ScriptedKickoffs(openers, self.args.count, self.device)

    def _load(self, ckpt: dict[str, Any]) -> None:
        self.model.load_state_dict(ckpt["live_state_dict"])
        self.learner.ema.load_state_dict(ckpt["model_state_dict"])
        self.learner.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.steps, self.update = int(ckpt["total_agent_steps"]), int(ckpt["update"])
        self.elo, self.next_past, self.next_rung = ckpt["elo"], ckpt["next_past"], ckpt["next_rung"]
        self.league.load_state_dict(ckpt["league"])
        self.rung = Past(**ckpt["rung"]) if ckpt["rung"] else None
        print(f"[resume] update={self.update} steps={self.steps:,} past selves={len(self.league.pasts)}")

    def _payload(self) -> dict[str, Any]:
        return {
            "format_version": 2, "obs_profile": "giga", "ticks": TICKS, "delay": self.args.delay, "physics": self.args.physics,
            "arch_config": self.model.arch_config(), "model_state_dict": self.learner.ema.state_dict(),
            "update": self.update, "total_agent_steps": self.steps, "elo": self.elo,
        }

    def save(self) -> None:
        td._atomic_save({
            **self._payload(), "live_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.learner.optimizer.state_dict(),
            "league": self.league.state_dict(), "rung": vars(self.rung) if self.rung else None,
            "next_past": self.next_past, "next_rung": self.next_rung,
        }, self.out / "latest.pt")
        td._atomic_save(self._payload(), self.out / "bot.pt")

    def _apply_schedule(self) -> dict[str, float]:
        r, s = self.recipe, self.steps
        now = {"scaffold": r.scaffold.at(s), "kickoff_share": r.kickoff.at(s), "gamma": r.gamma.at(s),
               "lr": r.lr.at(s), "ent_coef": r.entropy.at(s)}
        self.env.set_reward_weights(reward_weights(now["scaffold"]))
        self.env.set_reset_weights(kickoff_weight=now["kickoff_share"],
                                   weights=reset_weights(now["kickoff_share"]))
        self.learner.set_lr(now["lr"])
        return now

    def _pick_rivals(self) -> list[tuple[int, int, Past, Any]]:
        out = []
        for (lo, hi), net, actor in zip(self.pool_ranges, self.rivals, self.rival_actors):
            past = self.league.pick(self.rng)
            if past is None:
                return []
            net.load_state_dict(past.state)
            out.append((lo, hi, past, actor))
        return out

    def train_once(self) -> dict[str, float]:
        now = self._apply_schedule()
        rivals = self._pick_rivals()
        self.buf.exclude_orange(self.pool_ranges[-1][1] if rivals else 0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        td.collect_rollout_fast(self.env, self.policy, self.buf, self.amp,
                                opponents=[(lo, hi, actor) for lo, hi, _, actor in rivals], script=self.script)
        self.buf.exclude_scripted()
        first_self = rivals[-1][1] if rivals else 0
        groups = [(lo, hi) for lo, hi, _, _ in rivals] + [(first_self, self.env.count)]
        goals = goal_split(self.buf.rewards, self.buf.terminated, groups)
        for (_, _, past, _), (won, lost) in zip(rivals, goals):
            self.league.record(past, won, lost)
        raw = self.buf.rewards[..., 0]
        shaping = (raw - torch.sign(raw) * (self.buf.terminated > 0)).mean()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        out = self.learner.update(self.buf, StepSettings(
            now["gamma"], self.recipe.lam, now["ent_coef"], self.recipe.keep_share))
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        rows = 2 * self.buf.t_steps * self.env.count
        self.steps += rows
        self.update += 1
        minutes = rows / 2 * TICKS / 120.0 / 60.0
        out["scripted_pct"] = 100.0 * float(self.buf.scripted.float().mean())
        out.update(now, play_s=t1 - t0, learn_s=t2 - t1, sps=rows / (t2 - t0), shaping=float(shaping),
                   goals_per_min=sum(a + b for a, b in goals) / minutes,
                   episodes_cut=float((self.buf.truncated > 0).sum()))
        if rivals:
            won, lost = (sum(g[i] for g in goals[:-1]) for i in (0, 1))
            out["pool_goal_pct"] = 100.0 * won / max(won + lost, 1)
        return out

    def _match(self, rival: Past) -> dict[str, float]:
        self.rivals[0].load_state_dict(rival.state)
        return td.evaluate_policy(self.eval_env, self.learner.ema, self.rivals[0],
                                  steps=self.args.eval_steps, amp_dtype=self.amp)

    def evaluate(self) -> None:
        """Play kickoff-start games against the last rung and an old self, then log everything."""
        rivals = {"rung": self.rung, "old": self.league.before(int(self.steps * 0.6)),
                  "first": self.league.pasts[0] if self.league.pasts else None}
        minutes = self.args.eval_count * self.args.eval_steps * TICKS / 7200.0
        out: dict[str, Any] = {}
        for name, past in rivals.items():
            if past is None:
                continue
            m = self._match(past)
            out[f"win_pct_{name}"] = match_win_pct(m["blue_goals"], m["orange_goals"], minutes)
            out[f"goal_pct_{name}"] = 100.0 * m["win_rate_vs_prev"]
            out[f"rival_steps_{name}"] = past.steps
            if name == "rung":
                self.elo = past.elo + elo_gap(m["blue_goals"], m["orange_goals"])
                out.update({k: m[k] for k in (
                    "goals_per_min", "blue_goals", "orange_goals", "touches_per_min", "air_touches_per_min",
                    "saves_per_min", "ground_dribble_pct", "air_dribble_pct", "goal_side_pct",
                    "kickoff_first_touch_rate", "kickoff_forward_rate")})
        out["elo"] = self.elo
        self.log.log("eval", self.update, self.steps, **out)
        print("[eval] " + " ".join(f"{k}={v:.4g}" for k, v in out.items()), flush=True)

    def _store_selves(self) -> None:
        if self.steps >= self.next_past:
            self.league.add(copy_state(self.learner.ema), self.steps, self.elo)
            self.next_past += self.args.past_every
            if self.rung is None:
                self.rung = self.league.pasts[-1]
        if self.steps >= self.next_rung:
            self.evaluate()
            self.rung = Past(copy_state(self.learner.ema), self.steps, self.elo)
            self.next_rung += self.args.rung_every
            td._atomic_save(self._payload(), self.out / f"rung_{self.steps // 10**6:06d}M.pt")
            self.log.log("rung", self.update, self.steps, elo=self.elo)

    def run(self) -> None:
        start = last_eval = last_save = time.time()
        while True:
            stats = self.train_once()
            if not all(math.isfinite(v) for v in stats.values()):
                self.log.log("stop", self.update, self.steps, reason="not finite", **stats)
                raise SystemExit(FAILED)
            if self.update % self.args.log_interval == 0:
                stats.update(rollout_stats(self.buf, self.model.action_table))
                stats.update(demo_stats(self.buf.q, TICKS / 120.0))
                stats["gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
                self.log.log("train", self.update, self.steps, elo=self.elo,
                             past_shares=[round(p.share, 3) for p in self.league.pasts], **stats)
                print(f"[{self.update}] {self.steps / BILLION:.3f}B " + " ".join(
                    f"{k}={stats[k]:.4g}" for k in ("sps", "goals_per_min", "ent", "kl", "vf", "explained_var",
                                                    "kept_share", "clip_share", "speed", "scaffold")), flush=True)
            self._store_selves()
            now = time.time()
            if now - last_eval > 60.0 * self.args.eval_minutes:
                self.evaluate()
                last_eval = time.time()
            done = self.args.max_minutes > 0.0 and now - start > 60.0 * self.args.max_minutes
            if done or now - last_save > 60.0 * self.args.save_minutes:
                self.save()
                last_save = time.time()
            if done:
                self.log.log("stop", self.update, self.steps, reason="time limit")
                return


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("train_giga.py needs a CUDA GPU")
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)
    GigaRun(args).run()


if __name__ == "__main__":
    main()
