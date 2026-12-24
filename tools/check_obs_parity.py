"""GPU ``nexto`` obs vs the CPU mirror in ``rlbot_d3_bot/nexto_obs.py``.

Steps a ``nexto`` env and a ``raw_flat`` env with the same seed and the same
random discrete actions, rebuilds each sampled seat's obs on CPU from the raw
state and reports the worst difference per field. Needs a CUDA GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "python", ROOT / "rlbot_d3_bot"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import nexto_obs as no  # noqa: E402
from python.d3_dribble_profile import build_d3_profile  # noqa: E402
from python.rl_arch import build_action_table_90  # noqa: E402
from python.rl_trainer import RLTrainEnv  # noqa: E402

BIG = [(-3584, 0), (3584, 0), (-3072, 4096), (3072, 4096), (-3072, -4096), (3072, -4096)]
SMALL = [
    (0, -4240), (-1792, -4184), (1792, -4184), (-940, -3308), (940, -3308),
    (0, -2816), (-3584, -2484), (3584, -2484), (-1788, -2300), (1788, -2300),
    (-2048, -1036), (0, -1024), (2048, -1036), (-1024, 0), (1024, 0),
    (-2048, 1036), (0, 1024), (2048, 1036), (-1788, 2300), (1788, 2300),
    (-3584, 2484), (3584, 2484), (0, 2816), (-940, 3308), (940, 3308),
    (-1792, 4184), (1792, 4184), (0, 4240),
]
PHYSICAL_XY = np.array(BIG + SMALL, dtype=np.float32)
NEXTO_TO_PHYSICAL = (
    ((no.NEXTO_PAD_LOCS[:, None, :2] - PHYSICAL_XY[None]) ** 2).sum(-1).argmin(1)
)
Q_FIELDS = {"tags": slice(0, 5), "pos": slice(5, 8), "vel": slice(8, 11),
            "fwd": slice(11, 14), "up": slice(14, 17), "angvel": slice(17, 20),
            "scalars": slice(20, 24), "prev_action": slice(24, 32)}


def car_from_raw(r: np.ndarray) -> no.CarObs:
    return no.CarObs(
        pos=r[0:3], vel=r[3:6], forward=r[6:9], up=r[9:12], ang_vel=r[12:15],
        boost=float(r[15]), demoed=r[16] > 0.5, on_ground=r[17] > 0.5,
        has_flip=r[18] > 0.5,
    )


def arena_from_raw(blue_seat_row: np.ndarray) -> no.ArenaObs:
    r = blue_seat_row
    cooldown = r[47:81]
    return no.ArenaObs(
        cars=(car_from_raw(r[9:28]), car_from_raw(r[28:47])),
        ball=no.BallObs(pos=r[0:3], vel=r[3:6], ang_vel=r[6:9]),
        pad_active=(cooldown[NEXTO_TO_PHYSICAL] == 0.0).astype(np.float32),
    )


def make_env(args, obs_profile: str | None) -> RLTrainEnv:
    # This checker compares the full legacy ``kv [37,24]`` against the CPU mirror;
    # the trainer's packed profile is covered by the packed parity check instead.
    profile = build_d3_profile(soccar_dir=args.soccar, count=args.count,
                               ticks=8, seed=args.seed, obs_profile="nexto")
    if obs_profile is None:
        return RLTrainEnv.from_profile(profile)
    return RLTrainEnv.from_profile(profile, obs_profile=obs_profile)


def compare(worst: dict, gpu_q, gpu_kv, cpu_q, cpu_kv) -> None:
    for name, sl in Q_FIELDS.items():
        worst[f"q.{name}"] = max(worst.get(f"q.{name}", 0.0),
                                 float(np.abs(gpu_q[sl] - cpu_q[sl]).max()))
    for name, rows in (("cars", slice(0, 2)), ("ball", slice(2, 3)), ("pads", slice(3, 37))):
        d = float(np.abs(gpu_kv[rows] - cpu_kv[rows]).max())
        worst[f"kv.{name}"] = max(worst.get(f"kv.{name}", 0.0), d)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soccar", default=str(ROOT / "collision_meshes" / "soccar"))
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--sample", type=int, default=64)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--atol", type=float, default=2e-4)
    args = p.parse_args(argv)

    env_n = make_env(args, None)
    env_r = make_env(args, "raw_flat")
    raw_key = next(iter(env_r.obs))
    table = build_action_table_90()
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    prev = np.zeros((args.count, 2, 8), dtype=np.float32)
    sample = np.linspace(0, args.count - 1, args.sample).astype(int)
    worst: dict[str, float] = {}
    for _ in range(args.steps):
        q = env_n.obs["q"].float().cpu().numpy()
        kv = env_n.obs["kv"].float().cpu().numpy()
        raw = env_r.obs[raw_key].float().cpu().numpy()
        for i in sample:
            arena = arena_from_raw(raw[i, 0])
            for seat in (0, 1):
                cq, ckv = no.build_obs(arena, seat, prev[i, seat])
                compare(worst, q[i, seat], kv[i, seat], cq, ckv)
        acts = torch.randint(0, 90, (args.count, 2), device="cuda", generator=gen)
        out_n = env_n.step(acts)
        env_r.step(acts)
        prev = table[acts.cpu().numpy()]
        done = out_n.done.bool().cpu().numpy().reshape(args.count)
        prev[done] = 0.0
    bad = {k: v for k, v in worst.items() if v > args.atol}
    for k, v in sorted(worst.items()):
        print(f"{k:16s} max|diff| = {v:.3e}{'  FAIL' if v > args.atol else ''}")
    print("PARITY", "FAIL" if bad else "PASS",
          f"({args.steps} steps x {args.sample} arenas x 2 seats, atol {args.atol})")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
