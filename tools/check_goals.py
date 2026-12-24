"""Is goal scoring wired correctly? Nexto (blue) vs an idle car (orange) from kickoffs.

For every terminated row it cross-checks three things:
  * the terminal ball position (which net the ball is in),
  * the device goal reward sign (profile term 0, weight 1, others 0),
  * the Python reward stack's ``goal`` term.
Nexto scoring a lot also proves our nexto obs feed Nexto correctly, nyaa~
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.d3_dribble_profile import REWARD_TERM_NAMES, build_d3_profile  # noqa: E402
from python.nexto_opponent import NextoOpponent  # noqa: E402
from python.rewards import STATE_OUTPUT, RewardStack  # noqa: E402
from python.rl_arch import build_nexto_action_table  # noqa: E402
from python.rl_trainer import RLTrainEnv  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soccar", default=str(ROOT / "collision_meshes" / "soccar"))
    p.add_argument("--nexto", required=True)
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--steps", type=int, default=900)
    args = p.parse_args()

    env = RLTrainEnv.from_profile(build_d3_profile(soccar_dir=args.soccar, count=args.count, with_state=True))
    env.set_reward_weights([1.0] + [0.0] * (len(REWARD_TERM_NAMES) - 1))
    env.set_reset_weights(weights=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # kickoffs only
    env.reset()
    stack = RewardStack({"term": [{"reward": "goal", "weight": 1.0}]}, "cuda")
    nexto = NextoOpponent(args.nexto)
    table = torch.as_tensor(build_nexto_action_table())
    idle = int(torch.nonzero((table == 0).all(dim=1))[0])

    n = args.count
    prev = env.obs[STATE_OUTPUT].float().clone()
    blue_net = orange_net = dev_ok = dev_bad = py_ok = py_bad = 0
    for _ in range(args.steps):
        obs = env.obs
        kv = obs["kvp"] if "kvp" in obs else obs["kv"]
        a_blue = nexto.act(obs["q"][:, 0], kv[:, 0])
        acts = torch.stack((a_blue, torch.full_like(a_blue, idle)), dim=1)
        out = env.step(acts)
        nxt = out.obs[STATE_OUTPUT].float()
        cur = torch.where(out.done.bool().view(-1, 1, 1), env.terminal_obs[STATE_OUTPUT].float(), nxt)
        py_r = stack.step(prev, cur, out.terminated, out.truncated)
        prev.copy_(nxt)
        term = out.terminated.bool()
        if not bool(term.any()):
            continue
        ball_y = cur[term, 0, 1]                       # seat 0 = blue = world frame
        expect = torch.where(ball_y > 0, 1.0, -1.0)    # +1: ball in orange's net (blue scored)
        blue_net += int((ball_y < 0).sum())
        orange_net += int((ball_y > 0).sum())
        dev = out.rewards[term]
        dev_good = (torch.sign(dev[:, 0]) == expect) & (torch.sign(dev[:, 1]) == -expect)
        dev_ok += int(dev_good.sum()); dev_bad += int((~dev_good).sum())
        py = py_r[term]
        py_good = (torch.sign(py[:, 0]) == expect) & (torch.sign(py[:, 1]) == -expect)
        py_ok += int(py_good.sum()); py_bad += int((~py_good).sum())

    minutes = n * args.steps * env.ticks / 120 / 60
    print(f"Nexto (blue) vs idle (orange): {orange_net} goals for Nexto, {blue_net} own-net "
          f"in {minutes:.0f} sim-min -> {orange_net / minutes:.2f} Nexto goals/min")
    print(f"device goal reward sign correct: {dev_ok}/{dev_ok + dev_bad}")
    print(f"python stack goal sign correct:  {py_ok}/{py_ok + py_bad}")
    assert dev_bad == 0 and py_bad == 0, "goal reward sign mismatch"


if __name__ == "__main__":
    main()
