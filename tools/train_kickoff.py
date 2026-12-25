"""Train the kickoff bot: clone searched speedflips, race the clock, then play real kickoffs.

    python tools/train_kickoff.py --soccar collision_meshes/soccar --out /content/giga/kickoff \
        --main /content/giga/main/bot.pt --resume
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import train_d3_1v1 as td  # noqa: E402

from python.giga_arch import GigaNet, actor_parameters  # noqa: E402
from python.giga_league import League, copy_state  # noqa: E402
from python.giga_learner import Learner, SafePoint, StepSettings, zero_sum_  # noqa: E402
from python.giga_profile import build_giga_profile, reward_weights  # noqa: E402
from python.kickoff_drill import (  # noqa: E402
    HalfRateRival, Openers, ball_moved, blue_first, clean_arenas, hold_some, idle_row, spawn_of, touch_reward,
)
from python.rl_trainer import RLTrainEnv  # noqa: E402
from python.train_tools import RunLogger  # noqa: E402

PLAY_SECONDS = 3.0
DRILL_STEPS = 84
SPAWN_GROUPS = {"diagonal": (0, 1), "offset": (2, 3), "back": (4, 4)}
MIN_ORANGE_WAIT, MAX_ORANGE_WAIT = 6, 40


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soccar", default="collision_meshes/soccar")
    p.add_argument("--out", required=True)
    p.add_argument("--main", default="", help="bot.pt of the main bot; real kickoffs start once it is old enough")
    p.add_argument("--main-min-steps", type=float, default=2e9)
    p.add_argument("--openers", default=str(ROOT / "configs" / "speedflips_real.json"))
    p.add_argument("--physics", choices=("real_game", "rocketsim"), default="real_game")
    p.add_argument("--hold-chance", type=float, default=0.02,
                   help="chance per step that a car repeats its last action, in every other arena")
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--minibatch-size", type=int, default=16384)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ent-coef", type=float, default=0.002)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--max-kl", type=float, default=0.008, help="end an update early once the policy moved this far")
    p.add_argument("--duty", type=float, default=0.35, help="share of wall time this process may keep the GPU busy")
    p.add_argument("--save-minutes", type=float, default=4.0)
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def spawn_outcomes(outcome: torch.Tensor, spawn: torch.Tensor) -> dict[str, torch.Tensor]:
    """Mean kickoff worth for each kind of kickoff spot."""
    out = {}
    for name, (lo, hi) in SPAWN_GROUPS.items():
        mine = (spawn >= lo) & (spawn <= hi)
        out[f"outcome_main_{name}"] = (outcome * mine).sum() / mine.sum().clamp_min(1)
    return out


class KickoffRun:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.device = torch.device("cuda:0")
        self.amp = torch.bfloat16
        self.out = Path(args.out)
        self.rng = random.Random(args.seed)
        torch.manual_seed(args.seed)
        self.openers = Openers.load(Path(args.openers), self.device)
        self.openers.expect(args.physics)
        self.ticks = self.openers.ticks
        self.env = RLTrainEnv.from_profile(build_giga_profile(
            soccar_dir=args.soccar, count=args.count, ticks=self.ticks, seed=args.seed, kickoff_only=True),
            physics=args.physics)
        self.env.set_action_delay(self.openers.delay)
        self.env.set_reward_weights(reward_weights(0.0))
        self.model = GigaNet().to(self.device)
        self.learner = Learner(self.model, lr=args.lr, minibatch_size=args.minibatch_size, amp_dtype=self.amp)
        self.policy = td.CompiledPolicy(self.model, cudagraphs=True)
        self.cloner = torch.optim.AdamW(actor_parameters(self.model), lr=3e-4, eps=1e-5, fused=True)
        self.main_net, self.past_net = (GigaNet().to(self.device).eval().requires_grad_(False) for _ in range(2))
        self.main_rival = HalfRateRival(td.SnapshotActor(self.main_net, self.amp))
        self.past_actor = td.SnapshotActor(self.past_net, self.amp)
        self.main_steps = 0
        self.main_mtime = 0.0
        self.league = League(capacity=8)
        self.play_steps = round(PLAY_SECONDS * 120.0 / self.ticks)
        self.buf = td.RolloutStorage(self.play_steps, args.count, self.device)
        self.idle = idle_row()
        self.best = self.openers.touch_step.clone()
        self.steps = self.update = 0
        self.playing = False
        self.new_openers = True
        if args.resume and (self.out / "latest.pt").exists():
            self._load(torch.load(self.out / "latest.pt", map_location=self.device, weights_only=True))
        self.log = RunLogger(self.out / "run.jsonl")
        self.log.log("meta", self.update, self.steps, args=vars(args), ticks=self.ticks, delay=self.openers.delay)

    def _load(self, ckpt: dict[str, Any]) -> None:
        self.model.load_state_dict(ckpt["live_state_dict"])
        self.learner.ema.load_state_dict(ckpt["model_state_dict"])
        self.learner.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.steps, self.update = int(ckpt["total_agent_steps"]), int(ckpt["update"])
        self.playing = bool(ckpt["playing"])
        known = ckpt.get("opener_actions")
        self.new_openers = known is None or not torch.equal(known.to(self.device), self.openers.actions)
        if not self.new_openers:
            self.best = ckpt["best_step"].to(self.device)
        self.league.load_state_dict(ckpt["league"])
        self._refresh_main()

    def _payload(self) -> dict[str, Any]:
        return {
            "format_version": 2, "obs_profile": "giga", "ticks": self.ticks, "delay": self.openers.delay,
            "physics": self.args.physics, "arch_config": self.model.arch_config(),
            "model_state_dict": self.learner.ema.state_dict(),
            "update": self.update, "total_agent_steps": self.steps, "takeover_seconds": PLAY_SECONDS,
        }

    def save(self) -> None:
        td._atomic_save({
            **self._payload(), "live_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.learner.optimizer.state_dict(), "playing": self.playing,
            "best_step": self.best, "opener_actions": self.openers.actions, "league": self.league.state_dict(),
        }, self.out / "latest.pt")
        td._atomic_save(self._payload(), self.out / "bot.pt")

    def _refresh_main(self) -> bool:
        """Load the main bot if a newer file is there; True once one is loaded."""
        path = Path(self.args.main)
        if self.args.main and path.exists() and path.stat().st_mtime > self.main_mtime:
            self.main_mtime = path.stat().st_mtime
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
            self.main_net.load_state_dict(ckpt["model_state_dict"])
            self.main_steps = int(ckpt["total_agent_steps"])
        return self.main_steps > 0

    @torch.no_grad()
    def teach(self, teacher: GigaNet | None) -> dict[str, torch.Tensor]:
        """Play one drill with the searched openers or ``teacher`` in both seats; keep the good rows."""
        self.env.reset()
        n = self.args.count
        spawn = spawn_of(self.env.obs["q"])
        wait = torch.zeros((n, 2), dtype=torch.int64, device=self.device)
        wait[:, 1] = torch.randint(MIN_ORANGE_WAIT, MAX_ORANGE_WAIT, (n,), device=self.device)
        alive = torch.ones(n, dtype=torch.bool, device=self.device)
        touch = torch.full((n,), DRILL_STEPS, device=self.device)
        qs, kvps, acts, keeps = [], [], [], []
        for t in range(DRILL_STEPS):
            obs = self.env.obs
            act = torch.where(t < wait, self.idle, self.openers.at(spawn, t - wait))
            if teacher is not None:
                with torch.autocast("cuda", dtype=self.amp):
                    logits = teacher.actor_logits({"q": obs["q"][:, 0].float(), "kvp": obs["kvp"][:, 0].float()})
                act[:, 0] = logits.argmax(-1)
            qs.append(obs["q"][:, 0].to(td.OBS_DTYPE))
            kvps.append(obs["kvp"][:, 0].to(td.OBS_DTYPE))
            acts.append(act[:, 0].clone())
            keeps.append(alive.clone())
            out = self.env.step(act.contiguous())
            now = alive & ball_moved(out.obs["kvp"])
            touch = torch.where(now & blue_first(out.obs["kvp"]), t, touch)
            alive = alive & ~now & ~out.done.bool()
        on_time = touch <= self.openers.touch_step[spawn[:, 0]] + 1
        rows = (torch.stack(keeps) & on_time).view(-1).nonzero().squeeze(-1)
        per_spawn = [touch[spawn[:, 0] == s].float().median() for s in range(5)]
        return {"q": torch.cat(qs)[rows], "kvp": torch.cat(kvps)[rows], "act": torch.cat(acts)[rows],
                "on_time": on_time.float().mean(), "touch_steps": torch.stack(per_spawn)}

    def clone(self, lesson: dict[str, torch.Tensor], iterations: int, batch: int = 8192) -> tuple[float, float]:
        """Imitate the lesson for some optimizer steps; returns the last loss and accuracy."""
        params = actor_parameters(self.model)
        loss = hit = torch.zeros(())
        for _ in range(iterations):
            rows = torch.randint(lesson["act"].numel(), (batch,), device=self.device)
            obs = {k: lesson[k][rows].float() for k in ("q", "kvp")}
            with torch.autocast("cuda", dtype=self.amp):
                logits = self.model.actor_logits(obs).float()
            loss = F.cross_entropy(logits, lesson["act"][rows])
            hit = (logits.argmax(-1) == lesson["act"][rows]).float().mean()
            for p, g in zip(params, torch.autograd.grad(loss, params, allow_unused=True)):
                if g is None:
                    continue
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                p.grad.copy_(g)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            self.cloner.step()
        return float(loss), float(hit)

    def learn_openers(self, teacher: GigaNet | None, iterations: int) -> None:
        lesson = self.teach(teacher)
        steps = [int(x) for x in lesson["touch_steps"].tolist()]
        on_time = float(lesson["on_time"])
        if on_time < 0.5:
            raise SystemExit(f"teacher reaches the ball on time in only {on_time:.1%} of kickoffs: {steps}")
        loss, hit = self.clone(lesson, iterations)
        self.learner.ema.load_state_dict(self.model.state_dict())
        self.log.log("clone", self.update, self.steps, teacher_on_time=on_time, teacher_touch_steps=steps,
                     loss=loss, accuracy=hit, rows=int(lesson["act"].numel()))
        print(f"[clone] teacher on time {on_time:.3f} steps {steps} loss {loss:.4f} accuracy {hit:.4f}", flush=True)

    def _lanes(self) -> dict[str, tuple[int, int]]:
        """Arena ranges: racing the clock, past selves, the main bot, itself."""
        n = self.args.count
        if not self.playing:
            return {"drill": (0, n), "past": (n, n), "main": (n, n), "self": (n, n)}
        cuts = [0, n // 4, n // 4 + n // 8, n // 2, n]
        if not self.league.pasts:
            cuts[2] = cuts[1]
        return dict(zip(("drill", "past", "main", "self"), zip(cuts, cuts[1:])))

    @torch.no_grad()
    def play(self) -> dict[str, float]:
        env, buf, lanes = self.env, self.buf, self._lanes()
        n = self.args.count
        drill = torch.zeros(n, dtype=torch.bool, device=self.device)
        drill[slice(*lanes["drill"])] = True
        past = self.league.pick(self.rng) if self.playing else None
        if past is not None:
            self.past_net.load_state_dict(past.state)
        self.model.eval()
        env.reset()
        spawn = spawn_of(env.obs["q"])
        wait = torch.randint(MIN_ORANGE_WAIT, MAX_ORANGE_WAIT, (n,), device=self.device)
        alive = torch.ones(n, dtype=torch.bool, device=self.device)
        touch = torch.full((n,), self.play_steps, device=self.device)
        first = torch.zeros(n, dtype=torch.bool, device=self.device)
        grounded = torch.zeros(n, dtype=torch.bool, device=self.device)
        seats = torch.ones((n, 2), dtype=torch.bool, device=self.device)
        seats[: lanes["main"][1], 1] = False
        valid = torch.zeros((buf.t_steps, n, 2), dtype=torch.bool, device=self.device)
        steps = self.play_steps if self.playing else DRILL_STEPS
        for col in (buf.rewards, buf.values, buf.next_values, buf.logp, buf.terminated, buf.truncated, buf.actions):
            col.zero_()
        for t in range(steps):
            obs = env.obs
            buf.q[t].copy_(obs["q"])
            buf.kvp[t].copy_(obs["kvp"])
            with torch.autocast("cuda", dtype=self.amp):
                act, logp, value = td._act_in_chunks(self.policy, buf.q[t], buf.kvp[t])
            act = act.reshape(n, 2).contiguous()
            act[:, 1] = torch.where(drill, torch.where(t < wait, self.idle, self.openers.at(spawn[:, 1], t - wait)),
                                    act[:, 1])
            for lane, rival in (("past", lambda q, k: self.past_actor.act(q, k)),
                                ("main", lambda q, k: self.main_rival.act(t, q, k))):
                lo, hi = lanes[lane]
                if hi > lo:
                    act[lo:hi, 1] = rival(buf.q[t, lo:hi, 1], buf.kvp[t, lo:hi, 1])
            buf.actions[t].copy_(act)
            buf.logp[t].copy_(logp.reshape(n, 2))
            buf.values[t].copy_(value.reshape(n, 2))
            valid[t] = alive[:, None] & seats
            played = act if t == 0 else hold_some(act, played, self.args.hold_chance)
            out = env.step(played.contiguous())
            kvp = out.obs["kvp"]
            now = alive & (touch == self.play_steps) & ball_moved(kvp) & ~out.done.bool()
            touch = torch.where(now, t, touch)
            first = torch.where(now, blue_first(kvp), first)
            grounded = torch.where(now, out.obs["q"][:, 0, 22] > 0.5, grounded)
            prize = touch_reward(t - self.best[spawn[:, 0]]) * (now & drill & first)
            buf.rewards[t].copy_(out.rewards * (alive & ~drill)[:, None])
            buf.rewards[t, :, 0].add_(prize)
            ended = alive & (out.done.bool() | (now & drill))
            buf.terminated[t].copy_(ended)
            alive = alive & ~ended
        self._bootstrap(steps, alive & ~drill)
        buf.valid_idx = valid.view(-1).nonzero().squeeze(-1)
        self.steps += int(buf.valid_idx.numel())
        return self._kickoff_stats(lanes, spawn, touch, first, grounded, drill)

    def _bootstrap(self, steps: int, unfinished: torch.Tensor) -> None:
        """Value the position after the last step with the main bot's critic."""
        buf = self.buf
        buf.next_values[: steps - 1] = buf.values[1:steps]
        self.outcome = zero_sum_(buf.rewards.clone())[..., 0].sum(0)
        if not self.playing:
            return
        obs = self.env.obs
        with torch.autocast("cuda", dtype=self.amp):
            worth = self.main_net.forward_value(
                {"q": obs["q"].flatten(0, 1).float(), "kvp": obs["kvp"].flatten(0, 1).float()})
        worth = zero_sum_(worth.reshape(-1, 2).float()) * unfinished[:, None]
        buf.next_values[steps - 1] = worth
        self.outcome = self.outcome + worth[:, 0]

    def _kickoff_stats(self, lanes: dict[str, tuple[int, int]], spawn: torch.Tensor, touch: torch.Tensor,
                       first: torch.Tensor, grounded: torch.Tensor, drill: torch.Tensor) -> dict[str, float]:
        late = touch - self.best[spawn[:, 0]]
        clean = clean_arenas(self.args.count, self.device)
        held = drill & ~clean
        drill = drill & clean
        own = first & drill
        named = {
            "held_on_time_pct": 100.0 * (held & first & (late <= 1)).sum() / held.sum(),
            "held_touch_pct": 100.0 * (held & first).sum() / held.sum(),
            "on_time_pct": 100.0 * (own & (late <= 1)).sum() / drill.sum(),
            "exact_pct": 100.0 * (own & (late <= 0)).sum() / drill.sum(),
            "touch_pct": 100.0 * own.sum() / drill.sum(),
            "grounded_pct": 100.0 * (own & grounded).sum() / own.sum().clamp_min(1),
            "late_ms": 1000.0 * self.ticks / 120.0 * (late * own).sum() / own.sum().clamp_min(1),
        }
        for s in range(5):
            mine = own & (spawn[:, 0] == s)
            named[f"touch_ms_{s}"] = 1000.0 * self.ticks / 120.0 * ((touch + 1) * mine).sum() / mine.sum().clamp_min(1)
        for lane in ("past", "main", "self"):
            lo, hi = lanes[lane]
            if hi > lo:
                named[f"outcome_{lane}"] = self.outcome[lo:hi].mean()
                named[f"first_touch_{lane}_pct"] = 100.0 * first[lo:hi].float().mean()
        if self.playing:
            lo, hi = lanes["main"]
            named.update(spawn_outcomes(self.outcome[lo:hi], spawn[lo:hi, 0]))
            named["race_late_ms"] = 1000.0 * self.ticks / 120.0 * late[~drill & ~held].float().mean()
        return dict(zip(named, torch.stack([v.float() for v in named.values()]).tolist()))

    def _start_playing(self) -> None:
        """Move the speedflips onto the main bot's weights and begin real kickoffs."""
        teacher = GigaNet().to(self.device).eval()
        teacher.load_state_dict(self.learner.ema.state_dict())
        self.model.load_state_dict(self.main_net.state_dict())
        self.learn_openers(teacher, 1500)
        self.safe.keep()
        self.playing = True
        self.log.log("phase", self.update, self.steps, phase="real kickoffs", main_steps=self.main_steps)

    def train_once(self) -> dict[str, float]:
        stats = self.play()
        duels = torch.ones(self.args.count, dtype=torch.bool, device=self.device)
        duels[slice(*self._lanes()["drill"])] = False
        stats.update(self.learner.update(
            self.buf, StepSettings(self.args.gamma, 0.95, self.args.ent_coef, 0.4, max_kl=self.args.max_kl), duels))
        self.update += 1
        stats["restored"] = float(self.safe.watch(stats["on_time_pct"]))
        return stats

    def run(self) -> None:
        if self.new_openers:
            self.learn_openers(None, 1500)
        self.safe = SafePoint(self.learner, floor=90.0, solid=97.0)
        start = last_save = time.time()
        solid = 0
        while True:
            t0 = time.time()
            stats = self.train_once()
            torch.cuda.synchronize()
            busy = time.time() - t0
            if not all(math.isfinite(v) for v in stats.values()):
                self.log.log("stop", self.update, self.steps, reason="not finite", **stats)
                raise SystemExit(3)
            if self.update % self.args.log_interval == 0:
                self.log.log("train", self.update, self.steps, busy_s=busy, playing=self.playing,
                             main_steps=self.main_steps, **stats)
                print(f"[{self.update}] {self.steps / 1e6:.0f}M " + " ".join(
                    f"{k}={stats[k]:.4g}" for k in ("on_time_pct", "exact_pct", "late_ms", "ent", "kl", "vf",
                                                    "explained_var", "restored", "outcome_main", "first_touch_main_pct")
                    if k in stats) + f" busy={busy:.2f}", flush=True)
            solid = solid + 1 if stats["on_time_pct"] >= 95.0 else 0
            if self.update % 50 == 0:
                ready = self._refresh_main() and self.main_steps >= self.args.main_min_steps
                if ready and not self.playing and solid >= 10:
                    self._start_playing()
            if self.playing and self.update % 200 == 0:
                self.league.add(copy_state(self.learner.ema), self.steps, 0.0)
            done = self.args.max_minutes > 0.0 and time.time() - start > 60.0 * self.args.max_minutes
            if done or time.time() - last_save > 60.0 * self.args.save_minutes:
                self.save()
                last_save = time.time()
            if done:
                self.log.log("stop", self.update, self.steps, reason="time limit")
                return
            time.sleep(busy * (1.0 / self.args.duty - 1.0))


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("train_kickoff.py needs a CUDA GPU")
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)
    KickoffRun(args).run()


if __name__ == "__main__":
    main()
