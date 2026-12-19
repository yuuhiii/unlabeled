"""Per-phase GPU time of one real D3 training update (rollout + PPO), CUDA events.

Uses the trainer's own buffers, packing, compiled policy and fused PPO loss, so
the table is where an actual update spends its time, nyaa~
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import train_d3_1v1 as td  # noqa: E402
from python.rl_trainer import compute_gae  # noqa: E402


class Timer:
    def __init__(self) -> None:
        self.ms: dict[str, float] = defaultdict(float)
        self._open: list[tuple[str, torch.cuda.Event]] = []
        self._done: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    def start(self, name: str) -> None:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self._open.append((name, ev))

    def stop(self) -> None:
        name, ev0 = self._open.pop()
        ev1 = torch.cuda.Event(enable_timing=True)
        ev1.record()
        self._done.append((name, ev0, ev1))

    def collect(self) -> None:
        torch.cuda.synchronize()
        for name, a, b in self._done:
            self.ms[name] += a.elapsed_time(b)
        self._done.clear()


def rollout(env, model, buf, amp, tm: Timer) -> None:
    model.eval()
    n = env.count
    cur = env.obs
    for t in range(buf.t_steps):
        tm.start("rollout: obs copy + pack")
        buf.q[t].copy_(cur["q"])
        buf.kvp[t].copy_(td.pack_kv(cur["kv"]))
        tm.stop()
        tm.start("rollout: policy forward + sample")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp):
            a, lp, v = model.act_and_value(td._packed_seat_obs(buf.q[t], buf.kvp[t]))
        tm.stop()
        tm.start("rollout: buffer writes")
        a2 = a.reshape(n, 2).contiguous()
        buf.actions[t].copy_(a2)
        buf.logp[t].copy_(lp.reshape(n, 2))
        buf.values[t].copy_(v.reshape(n, 2))
        tm.stop()
        tm.start("rollout: env step (physics+obs+reward)")
        out = env.step(a2)
        tm.stop()
        tm.start("rollout: buffer writes")
        buf.rewards[t].copy_(out.rewards)
        buf.terminated[t].copy_(out.terminated)
        buf.truncated[t].copy_(out.truncated)
        buf.next_values[t].zero_()
        tm.stop()
        tm.start("rollout: truncation bootstrap (host sync)")
        if bool(out.truncated.any()):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp):
                buf.next_values[t].copy_(model.value(td._seat_obs(env.terminal_obs)).reshape(n, 2))
        tm.stop()
        cur = out.obs
    tm.start("rollout: final bootstrap")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp):
        v_last = model.value(td._seat_obs(td._rounded(cur))).reshape(n, 2)
    shifted = torch.cat((buf.values[1:], v_last.float().unsqueeze(0)), dim=0)
    trunc = buf.truncated.bool().unsqueeze(-1)
    buf.next_values.copy_(torch.where(trunc, buf.next_values, shifted))
    tm.stop()


def ppo(model, opt, buf, args, amp, tm: Timer) -> None:
    tm.start("ppo: GAE + advantage norm")
    adv, ret = compute_gae(buf.rewards, buf.values, buf.terminated, buf.truncated,
                           buf.next_values, gamma=0.995, lam=0.95)
    batch = buf.t_steps * buf.n_envs * 2
    b = (buf.q.reshape(batch, -1), buf.kvp.reshape(batch, -1), buf.actions.reshape(batch),
         buf.logp.reshape(batch))
    b_adv = adv.reshape(batch)
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)
    b_ret = ret.reshape(batch)
    tm.stop()
    model.train()
    params = list(model.parameters())
    for _ in range(args.epochs):
        tm.start("ppo: randperm")
        perm = torch.randperm(batch, device="cuda")
        tm.stop()
        for s in range(0, batch, args.minibatch_size):
            idx = perm[s:s + args.minibatch_size]
            tm.start("ppo: gather + forward + loss")
            loss, *_ = model.ppo_loss(*b, b_adv, b_ret, idx, 0.2, 0.5, 0.01, amp)
            tm.stop()
            tm.start("ppo: backward")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            tm.stop()
            tm.start("ppo: grad clip")
            nn.utils.clip_grad_norm_(params, 0.5)
            tm.stop()
            tm.start("ppo: optimizer step")
            opt.step()
            tm.stop()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soccar", default=str(ROOT / "collision_meshes" / "soccar"))
    p.add_argument("--count", type=int, default=32768)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch-size", type=int, default=32768)
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--d-pad", type=int, default=96)
    p.add_argument("--n-blocks", type=int, default=1)
    args = p.parse_args()

    env = td.RLTrainEnv.from_profile(td.build_d3_profile(soccar_dir=args.soccar, count=args.count))
    raw = td.StrikerNet(d_model=args.d_model, d_pad=args.d_pad, n_blocks=args.n_blocks).cuda()
    model = td.CompiledPolicy(raw)
    opt = torch.optim.AdamW(raw.parameters(), lr=3e-4, eps=1e-5, weight_decay=1e-4, fused=True)
    buf = td.RolloutStorage(args.rollout_steps, env.count, torch.device("cuda"))
    amp = torch.bfloat16
    for _ in range(2):  # warmup + compile
        w = Timer()
        rollout(env, model, buf, amp, w)
        ppo(model, opt, buf, args, amp, w)
        w.collect()
    tm = Timer()
    wall0 = torch.cuda.Event(enable_timing=True)
    wall1 = torch.cuda.Event(enable_timing=True)
    wall0.record()
    for _ in range(args.updates):
        rollout(env, model, buf, amp, tm)
        ppo(model, opt, buf, args, amp, tm)
        tm.collect()
    wall1.record()
    torch.cuda.synchronize()
    wall = wall0.elapsed_time(wall1) / args.updates
    samples = args.rollout_steps * env.count * 2
    rows = sorted(((k, v / args.updates) for k, v in tm.ms.items()), key=lambda kv: -kv[1])
    print(f"net {args.d_model}x{args.n_blocks} N={env.count} T={args.rollout_steps} samples/update={samples:,} "
          f"wall {wall:.0f} ms/update -> {samples / wall / 1e3:.2f}M agent-steps/s")
    print(f"| phase | ms/update | % of update | ns/agent-step |\n|---|---|---|---|")
    for k, v in rows:
        print(f"| {k} | {v:.1f} | {100 * v / wall:.1f}% | {v * 1e6 / samples:.1f} |")
    other = wall - sum(v for _, v in rows)
    print(f"| untimed (launch gaps, Python) | {other:.1f} | {100 * other / wall:.1f}% | {other * 1e6 / samples:.1f} |")


if __name__ == "__main__":
    main()
