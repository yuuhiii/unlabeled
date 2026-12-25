"""RLBot v5 ``GamePacket`` -> :class:`nexto_obs.ArenaObs` conversion.

Only reads packet attributes, never imports ``rlbot``, so tests can feed
``SimpleNamespace`` packets.
"""

from __future__ import annotations

import numpy as np

from nexto_obs import NEXTO_PAD_LOCS, ArenaObs, BallObs, CarObs, rotator_basis

AIR_STATE_ON_GROUND = 0
AIR_STATE_JUMPING = 1


def _vec(v) -> np.ndarray:
    return np.array([v.x, v.y, v.z], dtype=np.float32)


def has_flip(player) -> bool:
    """Match the sim: grounded, or airborne with an unused dodge in time.

    The game starts the dodge countdown only once the jump force ends.
    """
    if int(player.air_state) == AIR_STATE_ON_GROUND:
        return True
    if player.has_double_jumped or player.has_dodged:
        return False
    if player.has_jumped and int(player.air_state) != AIR_STATE_JUMPING:
        return player.dodge_timeout >= 0.0
    return True


def car_from_player(player) -> CarObs:
    phys = player.physics
    rot = phys.rotation
    forward, up = rotator_basis(rot.pitch, rot.yaw, rot.roll)
    return CarObs(
        pos=_vec(phys.location),
        vel=_vec(phys.velocity),
        forward=forward,
        up=up,
        ang_vel=_vec(phys.angular_velocity),
        boost=float(player.boost),
        demoed=player.demolished_timeout >= 0.0,
        on_ground=int(player.air_state) == AIR_STATE_ON_GROUND,
        has_flip=has_flip(player),
    )


def pad_order_from_field(field_pads) -> np.ndarray:
    """For each Nexto pad slot, the packet pad index nearest to it in xy."""
    locs = np.array(
        [(p.location.x, p.location.y) for p in field_pads], dtype=np.float32
    )
    if locs.shape[0] != NEXTO_PAD_LOCS.shape[0]:
        raise ValueError(f"expected 34 boost pads, field has {locs.shape[0]}")
    d = ((NEXTO_PAD_LOCS[:, None, :2] - locs[None, :, :]) ** 2).sum(-1)
    order = d.argmin(axis=1)
    if len(set(order.tolist())) != order.shape[0]:
        raise ValueError("boost pad mapping is not one-to-one")
    return order


def seat_players(packet, self_index: int) -> tuple[int, int]:
    """Packet indices of the (blue, orange) cars around ``self_index``."""
    me = packet.players[self_index]
    for i, p in enumerate(packet.players):
        if i != self_index and p.team != me.team:
            return (self_index, i) if me.team == 0 else (i, self_index)
    raise ValueError("no opponent car in packet; this bot plays 1v1 only")


def arena_from_packet(packet, self_index: int, pad_order: np.ndarray) -> ArenaObs:
    blue, orange = seat_players(packet, self_index)
    ball = packet.balls[0].physics
    active = np.array(
        [float(packet.boost_pads[j].is_active) for j in pad_order],
        dtype=np.float32,
    )
    return ArenaObs(
        cars=(
            car_from_player(packet.players[blue]),
            car_from_player(packet.players[orange]),
        ),
        ball=BallObs(
            pos=_vec(ball.location), vel=_vec(ball.velocity),
            ang_vel=_vec(ball.angular_velocity),
        ),
        pad_active=active,
    )
