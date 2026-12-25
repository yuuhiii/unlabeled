"""Action table of the giga bot: Nexto's 90 rows, then finer inputs and stalls."""

from __future__ import annotations

import itertools

import numpy as np

try:
    from python.rl_arch import build_nexto_action_table
except ModuleNotFoundError:
    from rl_arch import build_nexto_action_table

SIDE_CHANNELS = (1, 3, 4)
SHALLOW_DODGE = 0.4


def _extra_rows() -> list[list[float]]:
    rows: list[list[float]] = []
    for yaw, boost in itertools.product((-1.0, 1.0), (0.0, 1.0)):
        rows.append([boost, yaw, 0.0, yaw, -yaw, 1.0, boost, 1.0])
    for side, boost in itertools.product((-1.0, 1.0), (0.0, 1.0)):
        rows.append([boost, 0.0, -1.0, 0.0, side * SHALLOW_DODGE, 1.0, boost, 0.0])
    for steer in (-0.5, 0.5):
        for throttle, boost in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 0.0)):
            rows.append([throttle, steer, 0.0, steer, 0.0, 0.0, boost, 0.0])
    rows.append([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for pitch, yaw, boost in itertools.product((-0.5, 0.5), (-0.5, 0.0, 0.5), (0.0, 1.0)):
        rows.append([boost, yaw, pitch, yaw, 0.0, 0.0, boost, 0.0])
    for roll, boost in itertools.product((-0.5, 0.5), (0.0, 1.0)):
        rows.append([boost, 0.0, 0.0, 0.0, roll, 0.0, boost, 0.0])
    return rows


def build_giga_action_table() -> np.ndarray:
    extra = np.asarray(_extra_rows(), dtype=np.float32)
    return np.concatenate((build_nexto_action_table(), extra))


def mirror_rows(table: np.ndarray) -> np.ndarray:
    """Row index of each action's left-right mirror image."""
    flipped = np.array(table, dtype=np.float32)
    flipped[:, SIDE_CHANNELS] *= -1.0
    same = (flipped[:, None, :] == np.asarray(table, dtype=np.float32)[None]).all(-1)
    if not same.any(1).all():
        raise ValueError("action table has a row without a left-right mirror image")
    return same.argmax(1)
