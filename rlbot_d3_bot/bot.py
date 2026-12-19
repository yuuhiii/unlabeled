"""RLBot v5 entry point for the Diamond 3 1v1 StrikerNet bot.

Acts every ``ticks`` game frames (8 by default, as in training) with the
greedy action of the policy and holds those controls in between.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent / "python"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from rlbot import flat  # noqa: E402
from rlbot.managers import Bot  # noqa: E402

from nexto_obs import build_obs  # noqa: E402
from packet_adapter import arena_from_packet, pad_order_from_field  # noqa: E402
from policy import Policy  # noqa: E402

MODEL_PATH = _HERE / "model.pt"
PLAY_PHASES = (flat.MatchPhase.Kickoff, flat.MatchPhase.Active)


class StrikerBot(Bot):
    def initialize(self) -> None:
        torch.set_num_threads(1)
        self.policy = Policy(MODEL_PATH)
        self.pad_order = pad_order_from_field(self.field_info.boost_pads)
        self.stochastic = os.environ.get("D3_STOCHASTIC", "0") == "1"
        self.prev_action = np.zeros(8, dtype=np.float32)
        self.controls = flat.ControllerState()
        self.next_frame = -1

    def get_output(self, packet: flat.GamePacket) -> flat.ControllerState:
        if packet.match_info.match_phase not in PLAY_PHASES:
            self.prev_action[:] = 0.0
            self.next_frame = -1
            return flat.ControllerState()
        frame = packet.match_info.frame_num
        if self.next_frame < 0 or frame >= self.next_frame:
            self._act(packet)
            self.next_frame = frame + self.policy.ticks
        return self.controls

    def _act(self, packet: flat.GamePacket) -> None:
        arena = arena_from_packet(packet, self.index, self.pad_order)
        q, kv = build_obs(arena, self.team, self.prev_action)
        a = self.policy.act(q, kv, self.stochastic)
        self.prev_action = a
        self.controls = flat.ControllerState(
            throttle=float(a[0]), steer=float(a[1]), pitch=float(a[2]),
            yaw=float(a[3]), roll=float(a[4]), jump=bool(a[5] > 0.5),
            boost=bool(a[6] > 0.5), handbrake=bool(a[7] > 0.5),
        )


if __name__ == "__main__":
    StrikerBot("rlch/d3-striker").run(
        wants_match_communications=False, wants_ball_predictions=False
    )
