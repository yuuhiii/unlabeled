"""CPU mirror of the GPU ``nexto`` observation (``make_nexto_obs_spec``).

Pure NumPy so the RLBot bot, the Colab parity check and the unit tests share
one implementation. Layout per seat: ``q[32]`` (team-mirrored self car plus
the previous 8-float action) and ``kv[37, 24]`` (blue car, orange car, ball,
34 pads in Nexto order, all yaw-local around the observing car).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Q_DIM = 32
KV_TOKENS = 37
KV_DIM = 24
POS_SCALE = 1.0 / 2300.0
ANG_SCALE = 1.0 / 5.5
SMALL_PAD_SIZE = 0.12

NEXTO_PAD_LOCS = np.array(
    [
        (0.0, -4240.0, 70.0), (-1792.0, -4184.0, 70.0),
        (1792.0, -4184.0, 70.0), (-3072.0, -4096.0, 73.0),
        (3072.0, -4096.0, 73.0), (-940.0, -3308.0, 70.0),
        (940.0, -3308.0, 70.0), (0.0, -2816.0, 70.0),
        (-3584.0, -2484.0, 70.0), (3584.0, -2484.0, 70.0),
        (-1788.0, -2300.0, 70.0), (1788.0, -2300.0, 70.0),
        (-2048.0, -1036.0, 70.0), (0.0, -1024.0, 70.0),
        (2048.0, -1036.0, 70.0), (-3584.0, 0.0, 73.0),
        (-1024.0, 0.0, 70.0), (1024.0, 0.0, 70.0),
        (3584.0, 0.0, 73.0), (-2048.0, 1036.0, 70.0),
        (0.0, 1024.0, 70.0), (2048.0, 1036.0, 70.0),
        (-1788.0, 2300.0, 70.0), (1788.0, 2300.0, 70.0),
        (-3584.0, 2484.0, 70.0), (3584.0, 2484.0, 70.0),
        (0.0, 2816.0, 70.0), (-940.0, 3308.0, 70.0),
        (940.0, 3308.0, 70.0), (-3072.0, 4096.0, 73.0),
        (3072.0, 4096.0, 73.0), (-1792.0, 4184.0, 70.0),
        (1792.0, 4184.0, 70.0), (0.0, 4240.0, 70.0),
    ],
    dtype=np.float32,
)
NEXTO_PAD_IS_BIG = NEXTO_PAD_LOCS[:, 2] > 71.0


@dataclass
class CarObs:
    pos: np.ndarray
    vel: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    ang_vel: np.ndarray
    boost: float = 0.0
    demoed: bool = False
    on_ground: bool = True
    has_flip: bool = True


@dataclass
class BallObs:
    pos: np.ndarray
    vel: np.ndarray
    ang_vel: np.ndarray


@dataclass
class ArenaObs:
    """``cars[0]`` is blue, ``cars[1]`` is orange, pads are in Nexto order."""

    cars: tuple[CarObs, CarObs]
    ball: BallObs
    pad_active: np.ndarray = field(
        default_factory=lambda: np.ones(KV_TOKENS - 3, dtype=np.float32)
    )


def rotator_basis(pitch: float, yaw: float, roll: float) -> tuple[np.ndarray, np.ndarray]:
    """RLBot Euler angles to (forward, up), same convention as RocketSim."""
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cr, sr = np.cos(roll), np.sin(roll)
    forward = np.array([cp * cy, cp * sy, sp], dtype=np.float32)
    up = np.array(
        [-cr * sp * cy - sr * sy, -cr * sp * sy + sr * cy, cp * cr],
        dtype=np.float32,
    )
    return forward, up


def _mirror(v: np.ndarray, orange: bool) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return np.array([-v[0], -v[1], v[2]], dtype=np.float32) if orange else v


class _YawFrame:
    """Mirror for orange, subtract the observer for points, rotate by yaw."""

    def __init__(self, observer: CarObs, orange: bool) -> None:
        self.orange = orange
        self.origin = _mirror(observer.pos, orange)
        fwd = _mirror(observer.forward, orange)
        theta = np.arctan2(fwd[0], fwd[1])
        self.ct = np.float32(np.cos(theta))
        self.st = np.float32(np.sin(theta))
        self.observer_z = np.float32(observer.pos[2])

    def vector(self, v: np.ndarray) -> np.ndarray:
        m = _mirror(v, self.orange)
        return self._rotate(m[0], m[1], m[2])

    def point(self, p: np.ndarray) -> np.ndarray:
        m = _mirror(p, self.orange)
        return self._rotate(
            m[0] - self.origin[0], m[1] - self.origin[1],
            np.float32(p[2]) - self.observer_z,
        )

    def _rotate(self, x: float, y: float, z: float) -> np.ndarray:
        return np.array(
            [self.ct * x - self.st * y, self.st * x + self.ct * y, z],
            dtype=np.float32,
        )


def _car_scalars(car: CarObs) -> list[float]:
    return [
        car.boost / 100.0, float(car.demoed), float(car.on_ground),
        float(car.has_flip),
    ]


def build_q(arena: ArenaObs, seat: int, prev_action: np.ndarray) -> np.ndarray:
    orange = seat == 1
    car = arena.cars[seat]
    q = np.zeros(Q_DIM, dtype=np.float32)
    q[0:2] = 1.0
    q[5:8] = _mirror(car.pos, orange) * POS_SCALE
    q[8:11] = _mirror(car.vel, orange) * POS_SCALE
    q[11:14] = _mirror(car.forward, orange)
    q[14:17] = _mirror(car.up, orange)
    q[17:20] = _mirror(car.ang_vel, orange) * ANG_SCALE
    q[20:24] = _car_scalars(car)
    q[24:32] = np.asarray(prev_action, dtype=np.float32)
    return q


def _car_token(frame: _YawFrame, car: CarObs, is_self: bool) -> np.ndarray:
    tok = np.zeros(KV_DIM, dtype=np.float32)
    tok[0] = tok[1] = float(is_self)
    tok[2] = float(not is_self)
    tok[5:8] = frame.point(car.pos) * POS_SCALE
    tok[8:11] = frame.vector(car.vel) * POS_SCALE
    tok[11:14] = frame.vector(car.forward)
    tok[14:17] = frame.vector(car.up)
    tok[17:20] = frame.vector(car.ang_vel) * ANG_SCALE
    tok[20:24] = _car_scalars(car)
    return tok


def build_kv(arena: ArenaObs, seat: int) -> np.ndarray:
    frame = _YawFrame(arena.cars[seat], seat == 1)
    kv = np.zeros((KV_TOKENS, KV_DIM), dtype=np.float32)
    kv[0] = _car_token(frame, arena.cars[0], seat == 0)
    kv[1] = _car_token(frame, arena.cars[1], seat == 1)
    ball = arena.ball
    kv[2, 3] = 1.0
    kv[2, 5:8] = frame.point(ball.pos) * POS_SCALE
    kv[2, 8:11] = frame.vector(ball.vel) * POS_SCALE
    kv[2, 17:20] = frame.vector(ball.ang_vel) * ANG_SCALE
    for k in range(KV_TOKENS - 3):
        tok = kv[3 + k]
        tok[4] = 1.0
        tok[5:8] = frame.point(NEXTO_PAD_LOCS[k]) * POS_SCALE
        tok[20] = 1.0 if NEXTO_PAD_IS_BIG[k] else SMALL_PAD_SIZE
        tok[21] = arena.pad_active[k]
    return kv


def build_obs(
    arena: ArenaObs, seat: int, prev_action: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return build_q(arena, seat, prev_action), build_kv(arena, seat)
