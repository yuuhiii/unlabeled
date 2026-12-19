"""Export a ``train_d3_1v1.py`` checkpoint into the ``rlbot_d3_bot`` package.

Writes a weights-only ``model.pt`` (no optimizer state) and copies
``python/rl_arch.py`` next to it so the bot folder runs on its own.
``--random`` exports an untrained net for wiring tests.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from rl_arch import StrikerNet, build_nexto_action_table  # noqa: E402

BOT_DIR = ROOT / "rlbot_d3_bot"


def slim_payload(ckpt: dict) -> dict:
    return {
        "format_version": 1,
        "obs_profile": ckpt.get("obs_profile", "nexto"),
        "ticks": int(ckpt.get("ticks", 8)),
        "arch_config": dict(ckpt["arch_config"]),
        "action_table": list(ckpt["action_table"]),
        "model_state_dict": {
            k: v.detach().float().cpu() for k, v in ckpt["model_state_dict"].items()
        },
        "update": int(ckpt.get("update", 0)),
        "total_agent_steps": int(ckpt.get("total_agent_steps", 0)),
    }


def random_payload(seed: int) -> dict:
    torch.manual_seed(seed)
    net = StrikerNet()
    return slim_payload(
        {
            "arch_config": net.arch_config(),
            "action_table": build_nexto_action_table().tolist(),
            "model_state_dict": net.state_dict(),
        }
    )


def export(payload: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "model.pt"
    torch.save(payload, out)
    shutil.copy2(ROOT / "python" / "rl_arch.py", out_dir / "rl_arch.py")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path)
    src.add_argument("--random", action="store_true")
    p.add_argument("--out-dir", type=Path, default=BOT_DIR)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.random:
        payload = random_payload(args.seed)
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        payload = slim_payload(ckpt)
    out = export(payload, args.out_dir)
    print(f"wrote {out} (update {payload['update']}, ticks {payload['ticks']})")


if __name__ == "__main__":
    main()
