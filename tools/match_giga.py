"""Full kickoff-to-goal matches between two giga line-ups, for example with and without the kickoff bot.

    python tools/match_giga.py --soccar meshes/soccar --a main.pt --a-kickoff kickoff.pt --b main.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import train_d3_1v1 as td  # noqa: E402
from python.giga_arch import GigaNet  # noqa: E402
from python.giga_match import Side  # noqa: E402
from python.giga_profile import build_giga_profile, reward_weights  # noqa: E402
from python.rl_trainer import RLTrainEnv  # noqa: E402
from train_giga import match_win_pct  # noqa: E402

TICKS, DELAY = 4, 3


def load_actor(path: str, device: torch.device) -> tuple[td.SnapshotActor, float]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    net = GigaNet.from_arch_config(ckpt["arch_config"]).to(device).eval().requires_grad_(False)
    net.load_state_dict(ckpt["model_state_dict"])
    return td.SnapshotActor(net, torch.bfloat16), float(ckpt.get("takeover_seconds", 0.0))


def load_side(main: str, kickoff: str, device: torch.device) -> Side:
    actor, _ = load_actor(main, device)
    if not kickoff:
        return Side(actor, None, 0)
    opener, seconds = load_actor(kickoff, device)
    return Side(actor, opener, round(seconds * 120 / TICKS))


@torch.no_grad()
def play(env: RLTrainEnv, a: Side, b: Side, steps: int) -> dict[str, float]:
    """``a`` is blue in the first half of the arenas and orange in the rest."""
    n = env.count
    device = env.rewards.device
    env.reset()
    seat_a = (torch.arange(n, device=device) >= n // 2).long()
    rows = torch.arange(n, device=device)
    age = torch.zeros(n, dtype=torch.int64, device=device)
    goals = torch.zeros(2, dtype=torch.int64, device=device)
    act = torch.zeros((n, 2), dtype=torch.int64, device=device)
    for _ in range(steps):
        q, kvp = env.obs["q"], env.obs["kvp"]
        for side, seat in ((a, seat_a), (b, 1 - seat_a)):
            act[rows, seat] = side.act(age, q[rows, seat], kvp[rows, seat]).to(act.dtype)
        out = env.step(act)
        reward = out.rewards[rows, seat_a]
        goals += torch.stack(((reward > 0.5).sum(), (reward < -0.5).sum()))
        age = torch.where(out.done.bool(), 0, age + 1)
    won, lost = goals.tolist()
    minutes = n * steps * TICKS / 7200.0
    return {"goals_a": won, "goals_b": lost, "minutes": minutes, "goal_pct_a": 100.0 * won / max(1, won + lost),
            "win_pct_a": match_win_pct(won, lost, minutes)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soccar", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--a-kickoff", default="")
    p.add_argument("--b", required=True)
    p.add_argument("--b-kickoff", default="")
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--seconds", type=float, default=60.0, help="game seconds per arena")
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--physics", choices=("real_game", "rocketsim"), default="real_game")
    args = p.parse_args()
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    env = RLTrainEnv.from_profile(build_giga_profile(
        soccar_dir=args.soccar, count=args.count, ticks=TICKS, seed=args.seed, kickoff_only=True), physics=args.physics)
    env.set_action_delay(DELAY)
    env.set_reward_weights(reward_weights(0.0))
    a, b = load_side(args.a, args.a_kickoff, device), load_side(args.b, args.b_kickoff, device)
    print(json.dumps(play(env, a, b, round(args.seconds * 120 / TICKS))), flush=True)


if __name__ == "__main__":
    main()
