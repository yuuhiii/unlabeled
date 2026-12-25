"""RLBot v5 entry point of the giga 1v1 bot. ``GIGA_STOCHASTIC=1`` samples instead of playing its best guess."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from rlbot import flat
from rlbot.managers import Bot

from giga_brain import Brain, JumpClocks, danger
from kickoff_log import KickoffLog
from packet_adapter import arena_from_packet, pad_order_from_field, seat_players

MODEL_PATH = Path(__file__).resolve().with_name("model.pt")
PLAY_PHASES = (flat.MatchPhase.Kickoff, flat.MatchPhase.Active)


def controller(a: np.ndarray) -> flat.ControllerState:
    return flat.ControllerState(
        throttle=float(a[0]), steer=float(a[1]), pitch=float(a[2]), yaw=float(a[3]), roll=float(a[4]),
        jump=bool(a[5] > 0.5), boost=bool(a[6] > 0.5), handbrake=bool(a[7] > 0.5),
    )


class GigaBot(Bot):
    def initialize(self) -> None:
        torch.set_num_threads(1)
        self.brain = Brain.load(MODEL_PATH, os.environ.get("GIGA_STOCHASTIC", "0") == "1")
        self.pad_order = pad_order_from_field(self.field_info.boost_pads)
        self.clocks = JumpClocks()
        self.log = KickoffLog(MODEL_PATH.with_name("kickoffs.csv"))

    def get_output(self, packet: flat.GamePacket) -> flat.ControllerState:
        phase, frame = packet.match_info.match_phase, packet.match_info.frame_num
        counting = phase == flat.MatchPhase.Countdown
        if not packet.balls or not (counting or phase in PLAY_PHASES):
            self.brain.reset()
            self.clocks = JumpClocks()
            return flat.ControllerState()
        blue, orange = (packet.players[i] for i in seat_players(packet, self.index))
        arena, jump = self.clocks.read(
            frame, arena_from_packet(packet, self.index, self.pad_order), (blue, orange), self.team
        )
        demo = danger(blue, orange)
        if counting:
            action = self.brain.countdown(frame, arena, self.team, jump, demo)
        else:
            action = self.brain.play(frame, arena, self.team, jump, demo, phase == flat.MatchPhase.Kickoff)
        self.log.add(frame, int(phase), counting, (blue, orange), packet.balls[0].physics, action)
        return controller(action)


if __name__ == "__main__":
    GigaBot("rlch/gigabot").run(wants_match_communications=False, wants_ball_predictions=False)
