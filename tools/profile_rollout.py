"""Time each phase of a D3 rollout step on the GPU with CUDA events.

Phases: obs copy into the fp16 rollout buffer, policy forward + sampling, and
``env.step``. Also times one PPO minibatch train step per minibatch size.
Pass several ``--counts`` to sweep the number of arenas. Needs a CUDA GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_d3_1v1 as td  # noqa: E402
from python.d3_dribble_profile import build_d3_profile  # noqa: E402
from python.rl_trainer import RLTrainEnv  # noqa: E402


def _events() -> tuple[torch.cuda.Event, torch.cuda.Event]:
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def _copy_rollout_obs(buf: td.RolloutStorage, t: int, obs: dict[str, torch.Tensor]) -> None:
    """Copy obs into fp16 rollout slot ``t``: native packed ``kvp`` or legacy ``kv`` fallback."""
    buf.q[t].copy_(obs["q"])
    buf.kvp[t].copy_(td._obs_kvp(obs))


def _packed_train_batch(
    batch: int, device: torch.device | str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthetic packed PPO minibatch: ``q [B,32]``, ``kvp [B,242]``, ``actions [B]``."""
    q = torch.randn(batch, td.NEXTO_Q_DIM, device=device)
    kvp = torch.randn(batch, td.PACKED_KV_DIM, device=device)
    kvp[:, 0] = 1.0  # slot 0 is self, as in real Nexto batches
    act = torch.randint(0, 90, (batch,), device=device)
    return q, kvp, act


def profile_rollout(args, count: int, model) -> dict[str, float]:
    env = RLTrainEnv.from_profile(
        build_d3_profile(soccar_dir=args.soccar, count=count, ticks=8, seed=1))
    buf = td.RolloutStorage(1, count, torch.device("cuda"))
    totals = {"obs_copy": 0.0, "policy": 0.0, "env_step": 0.0}
    for step in range(args.warmup + args.steps):
        marks = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        obs = env.obs
        marks[0].record()
        _copy_rollout_obs(buf, 0, obs)
        marks[1].record()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            actions, _, _ = model.act_and_value(td._packed_seat_obs(buf.q[0], buf.kvp[0]))
        marks[2].record()
        env.step(actions.reshape(count, 2).contiguous())
        marks[3].record()
        torch.cuda.synchronize()
        if step >= args.warmup:
            for i, name in enumerate(totals):
                totals[name] += marks[i].elapsed_time(marks[i + 1])
    per_step = {k: v / args.steps for k, v in totals.items()}
    per_step["total"] = sum(per_step.values())
    per_step["agent_steps_per_s"] = 2 * count / (per_step["total"] / 1e3)
    del env
    return per_step


def profile_train_step(model, opt, batch: int) -> float:
    q, kvp, act = _packed_train_batch(batch, "cuda")
    start, end = _events()

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logp, ent, val = model.evaluate_actions_and_value({"q": q, "kvp": kvp}, act)
            loss = -logp.mean() + val.float().pow(2).mean() - 0.01 * ent.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    start.record()
    for _ in range(5):
        step()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 5


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soccar", default=str(ROOT / "collision_meshes" / "soccar"))
    p.add_argument("--counts", default="8192,16384,32768,65536")
    p.add_argument("--minibatches", default="32768,131072,262144")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--d-pad", type=int, default=128)
    p.add_argument("--n-blocks", type=int, default=2)
    p.add_argument("--out-json", default=None)
    args = p.parse_args(argv)

    raw = td.StrikerNet(d_model=args.d_model, d_pad=args.d_pad, n_blocks=args.n_blocks).cuda()
    print(f"StrikerNet d_model={args.d_model} d_pad={args.d_pad} n_blocks={args.n_blocks} "
          f"params={sum(p.numel() for p in raw.parameters()):,}")
    model = td.CompiledPolicy(raw) if args.compile else raw
    report: dict[str, object] = {"rollout": {}, "train_step_ms": {}}
    for count in (int(c) for c in args.counts.split(",")):
        r = profile_rollout(args, count, model)
        report["rollout"][count] = r
        print(f"N={count:6d}  obs_copy {r['obs_copy']:6.2f} ms  policy {r['policy']:6.2f} ms  "
              f"env_step {r['env_step']:6.2f} ms  total {r['total']:6.2f} ms  "
              f"-> {r['agent_steps_per_s'] / 1e6:.2f}M agent-steps/s")
    opt = torch.optim.AdamW(raw.parameters(), lr=3e-4, fused=True)
    for mb in (int(b) for b in args.minibatches.split(",")):
        ms = profile_train_step(model, opt, mb)
        report["train_step_ms"][mb] = ms
        print(f"minibatch {mb:7d}: train step {ms:7.2f} ms  ({mb / ms / 1e3:.2f}M samples/s)")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
