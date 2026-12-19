"""World-state obs output that Python rewards read from, plus named tensor views.

The section is team-mirrored per seat, so every reward is written once from the
blue point of view: own goal at -y, opponent goal at +y, for both seats :3
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch

STATE_OUTPUT = "state"

BALL_FIELDS = (
    "ball_pos_x", "ball_pos_y", "ball_pos_z",
    "ball_vel_x", "ball_vel_y", "ball_vel_z",
    "ball_ang_vel_x", "ball_ang_vel_y", "ball_ang_vel_z",
)
CAR_FIELDS = (
    "pos_x", "pos_y", "pos_z",
    "vel_x", "vel_y", "vel_z",
    "basis_forward_x", "basis_forward_y", "basis_forward_z",
    "basis_up_x", "basis_up_y", "basis_up_z",
    "ang_vel_x", "ang_vel_y", "ang_vel_z",
    "boost", "on_ground", "demoed", "has_jump", "has_flip", "is_flipping",
    "is_jumping", "is_supersonic", "has_jumped", "has_flipped",
    "has_double_jumped", "world_contact", "air_time", "is_boosting",
)
EVENT_FIELDS = ("episode_step", "steps_since_touch")

BALL_OFFSET = 0
SELF_OFFSET = BALL_OFFSET + len(BALL_FIELDS)
OPP_OFFSET = SELF_OFFSET + len(CAR_FIELDS)
EVENT_OFFSET = OPP_OFFSET + len(CAR_FIELDS)
STATE_DIM = EVENT_OFFSET + len(EVENT_FIELDS)


def _fields(source: str, names: tuple[str, ...]) -> list[dict[str, Any]]:
    return [
        {"source": source, "property": name, "slot": 0, "scale": 1.0,
         "bias": 0.0, "flags": 0}
        for name in names
    ]


def state_section(output_id: int) -> dict[str, Any]:
    """Scalar obs section writing the full per-seat world state."""
    return {
        "kind": "scalar",
        "output_id": int(output_id),
        "start_offset": 0,
        "scope": "per_player",
        "team_mirror": True,
        "frame": "team_mirror",
        "anchor": "ball",
        "fields": (
            _fields("ball", BALL_FIELDS)
            + _fields("self_car", CAR_FIELDS)
            + _fields("opponent_car", CAR_FIELDS)
            + _fields("event_context", EVENT_FIELDS)
        ),
    }


def with_state_output(obs_spec: dict[str, Any]) -> dict[str, Any]:
    """Copy of ``obs_spec`` with the ``state`` output appended (policy outputs untouched)."""
    spec = copy.deepcopy(obs_spec)
    output_id = len(spec["outputs"])
    spec["outputs"].append({
        "name": STATE_OUTPUT,
        "layout": "scalar_flat",
        "shape": {"rank": 2, "sizes": [2, STATE_DIM]},
    })
    spec["sections"].append(state_section(output_id))
    return spec


@dataclass(frozen=True)
class CarView:
    pos: torch.Tensor          # [N, 2, 3]
    vel: torch.Tensor
    forward: torch.Tensor
    up: torch.Tensor
    ang_vel: torch.Tensor
    boost: torch.Tensor        # [N, 2], 0..100
    on_ground: torch.Tensor
    demoed: torch.Tensor
    has_jump: torch.Tensor
    has_flip: torch.Tensor
    is_flipping: torch.Tensor
    is_jumping: torch.Tensor
    is_supersonic: torch.Tensor
    has_jumped: torch.Tensor
    has_flipped: torch.Tensor
    has_double_jumped: torch.Tensor
    world_contact: torch.Tensor
    air_time: torch.Tensor
    is_boosting: torch.Tensor


def _car(s: torch.Tensor, o: int) -> CarView:
    flags = [s[..., o + 15 + i] for i in range(14)]
    return CarView(
        s[..., o:o + 3], s[..., o + 3:o + 6], s[..., o + 6:o + 9],
        s[..., o + 9:o + 12], s[..., o + 12:o + 15], *flags,
    )


@dataclass(frozen=True)
class StateView:
    """Named views into a ``[N, 2, STATE_DIM]`` state tensor (no copies)."""

    raw: torch.Tensor
    ball_pos: torch.Tensor     # [N, 2, 3]
    ball_vel: torch.Tensor
    ball_ang_vel: torch.Tensor
    car: CarView               # the seat's own car
    opp: CarView               # the other car, in this seat's mirrored frame
    episode_step: torch.Tensor  # [N, 2]
    steps_since_touch: torch.Tensor

    @staticmethod
    def of(raw: torch.Tensor) -> "StateView":
        s = raw.float()
        e = EVENT_OFFSET
        return StateView(
            s, s[..., 0:3], s[..., 3:6], s[..., 6:9],
            _car(s, SELF_OFFSET), _car(s, OPP_OFFSET), s[..., e], s[..., e + 1],
        )
