"""GPU check for the Python reward stack's ``state`` obs output.

1. q and kv/kvp from the state-augmented (packed when available) spec match
   the plain profile exactly.
2. state values are sane (mirroring, boost range, touch timer).
3. Times the reward stack per step at the training N, nyaa~
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.d3_dribble_profile import build_d3_profile  # noqa: E402
from python.rewards import STATE_OUTPUT, RewardStack  # noqa: E402
from python.rewards.state import EVENT_OFFSET, SELF_OFFSET  # noqa: E402
from python.rl_trainer import RLTrainEnv  # noqa: E402


def _env(count: int, with_state: bool, soccar: str) -> RLTrainEnv:
    return RLTrainEnv.from_profile(build_d3_profile(soccar_dir=soccar, count=count, with_state=with_state))


def check_parity(soccar: str, count: int, steps: int) -> None:
    a, b = _env(count, False, soccar), _env(count, True, soccar)
    gen = torch.Generator(device="cuda").manual_seed(0)
    worst = 0.0
    for _ in range(steps):
        act = torch.randint(0, 90, (count, 2), device="cuda", generator=gen, dtype=torch.int64)
        oa, ob = a.step(act).obs, b.step(act).obs
        keys = ("q", "kvp") if "kvp" in oa else ("q", "kv")
        for k in keys:
            worst = max(worst, float((oa[k].float() - ob[k].float()).abs().max()))
    kv_name = "kvp" if "kvp" in oa else "kv"
    print(f"q/{kv_name} parity over {steps} steps x {count} arenas: worst abs diff {worst:.3g}")
    assert worst == 0.0, "state output changed the policy observation"
    s = b.obs[STATE_OUTPUT].float()
    mirror = float((s[:, 0, 1] + s[:, 1, 1]).abs().max())
    boost = s[..., SELF_OFFSET + 15]
    sst = s[..., EVENT_OFFSET + 1]
    print(f"state: ball-y mirror err {mirror:.3g}, boost range [{float(boost.min()):.1f}, "
          f"{float(boost.max()):.1f}], steps_since_touch range [{float(sst.min()):.0f}, {float(sst.max()):.0f}]")
    assert mirror < 1e-3, "seats are not team-mirrored"


def time_stack(soccar: str, count: int, config: str, steps: int, compiled: bool) -> None:
    env = _env(count, True, soccar)
    stack = RewardStack.from_toml(config, "cuda")
    if compiled:
        stack.compile()
    prev = env.obs[STATE_OUTPUT].float().clone()
    act = torch.zeros((count, 2), device="cuda", dtype=torch.int64)
    total = 0.0
    for i in range(steps + 5):
        out = env.step(act)
        nxt = out.obs[STATE_OUTPUT].float()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cur = torch.where(out.done.bool().view(-1, 1, 1), env.terminal_obs[STATE_OUTPUT].float(), nxt)
        r = stack.step(prev, cur, out.terminated, out.truncated)
        prev.copy_(nxt)
        torch.cuda.synchronize()
        if i >= 5:
            total += time.perf_counter() - t0
    assert bool(torch.isfinite(r).all())
    ms = total / steps * 1e3
    print(f"reward stack ({'compiled' if compiled else 'eager'}): {len(stack.terms)} terms, N={count}: {ms:.2f} ms/step")
    print("breakdown:", {k: round(v, 5) for k, v in stack.pop_breakdown().items()})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soccar", default=str(ROOT / "collision_meshes" / "soccar"))
    p.add_argument("--config", default=str(ROOT / "configs" / "rewards_d3.toml"))
    p.add_argument("--count", type=int, default=32768)
    args = p.parse_args()
    check_parity(args.soccar, 256, 60)
    time_stack(args.soccar, args.count, args.config, 30, compiled=False)
    time_stack(args.soccar, args.count, args.config, 30, compiled=True)


if __name__ == "__main__":
    main()
