"""Keeps the opening of every kickoff as CSV, to compare the game with the simulator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

KEEP_FRAMES = 480
MAX_KICKOFFS = 40
PLAYER_FIELDS = (
    "x", "y", "z", "vx", "vy", "vz", "pitch", "yaw", "roll", "wx", "wy", "wz", "boost", "air_state",
    "has_jumped", "has_dodged", "has_double_jumped", "dodge_timeout", "dodge_elapsed", "supersonic",
    "hitbox_l", "hitbox_w", "hitbox_h",
)
BALL_FIELDS = ("x", "y", "z", "vx", "vy", "vz")
ACTION_FIELDS = ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")
HEADER = (
    "kickoff", "frame", "phase",
    *(f"{car}_{name}" for car in ("blue", "orange") for name in PLAYER_FIELDS),
    *(f"ball_{name}" for name in BALL_FIELDS),
    *(f"do_{name}" for name in ACTION_FIELDS),
)


def _xyz(v: Any) -> tuple[float, float, float]:
    return v.x, v.y, v.z


def player_row(p: Any) -> tuple[float, ...]:
    body, turn, box = p.physics, p.physics.rotation, p.hitbox
    return (
        *_xyz(body.location), *_xyz(body.velocity), turn.pitch, turn.yaw, turn.roll, *_xyz(body.angular_velocity),
        p.boost, int(p.air_state), int(p.has_jumped), int(p.has_dodged), int(p.has_double_jumped), p.dodge_timeout,
        p.dodge_elapsed, int(p.is_supersonic), box.length, box.width, box.height,
    )


class KickoffLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._rows: list[tuple[float, ...]] = []
        self._kickoffs = 0
        self._counting = False

    def add(
        self, frame: int, phase: int, counting: bool, players: tuple[Any, Any], ball: Any, action: np.ndarray
    ) -> None:
        """Remember one frame; an opening is written when it is full or the next countdown starts."""
        if counting:
            if len(self._rows) > 1:
                self._write()
            self._counting, self._rows = True, []
        elif not self._counting:
            return
        blue, orange = players
        self._rows.append((
            self._kickoffs, frame, phase, *player_row(blue), *player_row(orange), *_xyz(ball.location),
            *_xyz(ball.velocity), *action.tolist(),
        ))
        if len(self._rows) >= KEEP_FRAMES:
            self._write()

    def _write(self) -> None:
        if self._kickoffs < MAX_KICKOFFS:
            with self.path.open("w" if self._kickoffs == 0 else "a", encoding="utf-8", newline="\n") as out:
                if self._kickoffs == 0:
                    out.write(",".join(HEADER) + "\n")
                out.writelines(",".join(f"{v:.9g}" for v in row) + "\n" for row in self._rows)
        self._kickoffs += 1
        self._counting, self._rows = False, []
