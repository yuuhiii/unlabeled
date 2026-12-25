"""Build a self-contained RLBot folder from the main bot and, if given, the kickoff specialist.

    python tools/export_giga_bot.py --main main/bot.pt --kickoff kickoff/bot.pt --out-dir dist/giga
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "rlbot_giga_bot/bot.py", "rlbot_giga_bot/giga_brain.py", "rlbot_giga_bot/kickoff_log.py",
    "rlbot_giga_bot/bot.toml", "rlbot_giga_bot/requirements.txt", "rlbot_d3_bot/nexto_obs.py", "rlbot_d3_bot/packet_adapter.py",
    "python/giga_arch.py", "python/giga_actions.py", "python/rl_arch.py",
)
KEYS = ("ticks", "delay", "arch_config", "update", "total_agent_steps", "takeover_seconds")


def slim(ckpt: dict[str, Any]) -> dict[str, Any]:
    if ckpt.get("obs_profile") != "giga":
        raise ValueError(f"not a giga checkpoint: obs_profile={ckpt.get('obs_profile')!r}")
    weights = {k: v.detach().float().cpu() for k, v in ckpt["model_state_dict"].items()}
    return {**{k: ckpt[k] for k in KEYS if k in ckpt}, "model_state_dict": weights}


def export(main: dict[str, Any], kickoff: dict[str, Any] | None, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(ROOT / name, out_dir / Path(name).name)
    out = out_dir / "model.pt"
    torch.save({"format_version": 2, "main": slim(main), "kickoff": slim(kickoff) if kickoff else None}, out)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, required=True)
    p.add_argument("--kickoff", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    load = lambda path: torch.load(path, map_location="cpu", weights_only=True)  # noqa: E731
    out = export(load(args.main), load(args.kickoff) if args.kickoff else None, args.out_dir)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
