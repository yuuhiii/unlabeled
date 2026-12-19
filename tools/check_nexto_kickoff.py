"""Does the sim Nexto's scripted kickoff work? Scripted Nexto (orange) vs network Nexto (blue).

Runs kickoff-only arenas twice: once with orange on the script, once with both cars on
the network (baseline). Prints orange's first-touch and ball-forward rates per spawn,
and a per-step trace of one scripted orange car so a broken flip is easy to spot :3

    python tools/check_nexto_kickoff.py --nexto /content/Necto/rlbot-support/Nexto/nexto-model.pt
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python.d3_dribble_profile import build_d3_profile  # noqa: E402
from python.nexto_opponent import NextoOpponent  # noqa: E402
from python.rl_arch import build_nexto_action_table  # noqa: E402
from python.rl_trainer import RLTrainEnv  # noqa: E402
from tools.train_d3_1v1 import _extract_nexto_kinematics  # noqa: E402

STEPS = 45


def spawn_name(x: float, y: float) -> str:
    ax, ay = abs(x), abs(y)
    if ax > 1500:
        return "corner"
    if ax > 100:
        return "back-side"
    return "back-centre" if ay > 4400 else "centre?"


def run(env: RLTrainEnv, blue: NextoOpponent, orange: NextoOpponent, trace: bool) -> dict[str, list[int]]:
    env.reset()
    n = env.count
    resolved = torch.zeros(n, dtype=torch.bool, device="cuda")
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    spawns: list[str] = []
    for t in range(STEPS):
        obs = env.obs
        car, ball, ball_vel, dist, ground, boost = _extract_nexto_kinematics(obs["q"].float(), obs["kv"].float())
        if t == 0:
            spawns = [spawn_name(float(car[i, 1, 0]), float(car[i, 1, 1])) for i in range(n)]
        if trace and t < 25:
            spd = float(torch.linalg.vector_norm(obs["q"][0, 1, 8:11].float()) * 2300.0)
            print(f"  t={t:2d} orange z={float(car[0, 1, 2]):6.0f} speed={spd:5.0f} ground={int(ground[0, 1])} "
                  f"boost={float(boost[0, 1]):4.0f} dist_to_ball={float(dist[0, 1]):5.0f} | blue dist={float(dist[0, 0]):5.0f}")
        moved = (torch.linalg.vector_norm(ball_vel[:, 0], dim=-1) > 1.0) & ~resolved
        for i in torch.nonzero(moved).flatten().tolist():
            s = stats[spawns[i]]
            s[0] += 1
            s[1] += int(dist[i, 1] < dist[i, 0])          # orange touched first
            s[2] += int(ball_vel[i, 1, 1] > 0.0)          # ball went into blue's half (orange's frame)
        resolved |= moved
        a_blue = blue.act(obs["q"][:, 0], obs["kv"][:, 0])
        a_orange = orange.act_obs(obs, 0, n)
        env.step(torch.stack((a_blue, a_orange), dim=1).contiguous())
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nexto", required=True)
    p.add_argument("--count", type=int, default=512)
    a = p.parse_args()
    profile = build_d3_profile(count=a.count, kickoff_only=True, max_episode_steps=STEPS + 10, seed=123)
    env = RLTrainEnv.from_profile(profile)
    table = torch.tensor(build_nexto_action_table(), dtype=torch.float32, device="cuda")
    net = NextoOpponent(a.nexto, "cuda")
    scripted = NextoOpponent(a.nexto, "cuda", kickoff_table=table)
    for label, orange, trace in (("scripted orange vs network blue", scripted, True),
                                 ("network orange vs network blue (baseline)", net, False)):
        print(f"== {label}")
        stats = run(env, net, orange, trace)
        for spawn, (k, first, fwd) in sorted(stats.items()):
            print(f"  {spawn:12s} kickoffs={k:4d} orange first touch={100 * first / k:5.1f}% "
                  f"ball into blue half={100 * fwd / k:5.1f}%")


if __name__ == "__main__":
    main()
