"""Decides for the giga bot: kickoff specialist first, then the main bot, with the trained action delay.

Never imports ``rlbot``, so tests can drive it with plain numbers.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from giga_arch import (
    DEMOED, FLIP_AGE_SCALE, JUMP_AGE_SCALE, Q_FLIP_AGE, Q_HAS_JUMPED, Q_IS_FLIPPING, Q_IS_JUMPING, Q_JUMP_AGE,
    RESPAWN_SCALE, TOKEN_SUPERSONIC, GigaNet,
)
from nexto_obs import ArenaObs, build_obs

TICK_RATE = 120
DODGE_WINDOW = 1.25
FLIP_SECONDS = 79.5 / 120
AIR_STATE_JUMPING = 1
WHEEL_CONTACT_TICKS = 6
START_WAIT_TICKS = 12
MOVING_SPEED = 10.0

Decide = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class JumpState:
    has_jumped: bool = False
    since_jump: float = 0.0
    since_flip: float = 0.0
    jumping: bool = False
    flipping: bool = False


class JumpClock:
    """Follows one car's jump by frame number.

    The game calls a car airborne on the first tick of a jump. The simulator
    waits until the wheels lose contact, and starts its jump timer only once
    the jump force ends.
    """

    def __init__(self) -> None:
        self._from_ground = False
        self._began: int | None = None
        self._last_jumping: int | None = None

    def update(self, frame: int, player: Any) -> None:
        state = int(player.air_state)
        if state == AIR_STATE_JUMPING:
            if self._began is None:
                self._began = frame
            self._last_jumping = frame
            return
        self._began = None
        self._from_ground = state == 0
        if state == 0 or not player.has_jumped:
            self._last_jumping = None

    def wheels_touch(self, frame: int) -> bool:
        return self._from_ground and self._began is not None and frame - self._began < WHEEL_CONTACT_TICKS

    def since_jump(self, frame: int, player: Any) -> float:
        if not player.has_jumped or self._began is not None:
            return 0.0
        if self._last_jumping is not None:
            return min((frame - self._last_jumping) / TICK_RATE, DODGE_WINDOW)
        left = float(player.dodge_timeout)
        return max(0.0, DODGE_WINDOW - left) if left >= 0.0 else 0.0

    def state(self, frame: int, player: Any) -> JumpState:
        """Simulator-style jump and flip timers of an RLBot player."""
        flipped = bool(player.has_dodged) and int(player.air_state) != 0
        elapsed = float(player.dodge_elapsed) if flipped else 0.0
        return JumpState(
            has_jumped=bool(player.has_jumped),
            since_jump=self.since_jump(frame, player),
            since_flip=elapsed,
            jumping=self._began is not None,
            flipping=flipped and elapsed < FLIP_SECONDS,
        )


class JumpClocks:
    """Jump clocks of the ``(blue, orange)`` cars."""

    def __init__(self) -> None:
        self.clocks = (JumpClock(), JumpClock())

    def read(
        self, frame: int, arena: ArenaObs, players: tuple[Any, Any], seat: int
    ) -> tuple[ArenaObs, JumpState]:
        """Arena with simulator-style ground contact, and the jump timers of ``seat``."""
        cars = []
        for clock, car, player in zip(self.clocks, arena.cars, players, strict=True):
            clock.update(frame, player)
            cars.append(replace(car, on_ground=car.on_ground or clock.wheels_touch(frame)))
        return replace(arena, cars=(cars[0], cars[1])), self.clocks[seat].state(frame, players[seat])


@dataclass(frozen=True)
class Danger:
    """Demo state of the ``(blue, orange)`` cars."""

    respawn: tuple[float, float] = (0.0, 0.0)
    supersonic: tuple[bool, bool] = (False, False)


def danger(blue: Any, orange: Any) -> Danger:
    cars = (blue, orange)
    respawn = tuple(max(0.0, float(c.demolished_timeout)) for c in cars)
    return Danger(respawn, tuple(bool(c.is_supersonic) for c in cars))


def build_giga_obs(
    arena: ArenaObs, seat: int, jump: JumpState, demo: Danger, prev_action: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    q, kv = build_obs(arena, seat, prev_action)
    q[Q_HAS_JUMPED] = float(jump.has_jumped)
    q[Q_JUMP_AGE] = jump.since_jump * JUMP_AGE_SCALE
    q[Q_FLIP_AGE] = jump.since_flip * FLIP_AGE_SCALE
    q[Q_IS_JUMPING] = float(jump.jumping)
    q[Q_IS_FLIPPING] = float(jump.flipping)
    kv[:2, DEMOED] = np.asarray(demo.respawn) * RESPAWN_SCALE
    kv[:2, TOKEN_SUPERSONIC] = demo.supersonic
    q[DEMOED] = kv[seat, DEMOED]
    return q, kv


class Player:
    """One exported network with the timing it was trained with."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.net = GigaNet.from_arch_config(payload["arch_config"])
        self.net.load_state_dict(payload["model_state_dict"])
        self.net.eval()
        self.table = np.asarray(payload["arch_config"]["action_table"], dtype=np.float32)
        self.ticks, self.delay = int(payload["ticks"]), int(payload["delay"])
        self.takeover_ticks = round(float(payload.get("takeover_seconds", 0.0)) * TICK_RATE)

    @torch.inference_mode()
    def act(self, q: np.ndarray, kv: np.ndarray, stochastic: bool = False) -> np.ndarray:
        obs = {"q": torch.from_numpy(q)[None], "kv": torch.from_numpy(kv)[None]}
        logits = self.net.actor_logits(obs)
        if stochastic:
            index = int(torch.distributions.Categorical(logits=logits).sample())
        else:
            index = int(logits.argmax(dim=-1))
        return self.table[index].copy()


@dataclass(frozen=True)
class Timing:
    ticks: int
    delay: int


class ActionQueue:
    """Chooses every ``ticks`` frames; a choice reaches the controls ``delay`` frames later."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.newest = np.zeros(8, dtype=np.float32)
        self.active = self.newest
        self._waiting: deque[tuple[int, np.ndarray]] = deque()
        self._next = -1

    @property
    def started(self) -> bool:
        return self._next >= 0

    def prepare(self, frame: int, timing: Timing, decide: Decide) -> np.ndarray:
        """First choice of a kickoff, already held while the countdown runs."""
        if not self.started:
            self.newest = self.active = decide(self.newest)
        self._next = frame + timing.ticks
        return self.active

    def step(self, frame: int, timing: Timing, decide: Decide) -> np.ndarray:
        if not self.started:
            return self.prepare(frame, timing, decide)
        if frame >= self._next:
            self.newest = decide(self.newest)
            self._waiting.append((frame + timing.delay, self.newest))
            late = frame - self._next
            self._next = frame + timing.ticks - (late if late < timing.ticks else 0)
        while self._waiting and self._waiting[0][0] <= frame:
            self.active = self._waiting.popleft()[1]
        return self.active


class Brain:
    def __init__(self, main: Player, kickoff: Player | None, stochastic: bool = False) -> None:
        self.main, self.kickoff, self.stochastic = main, kickoff, stochastic
        self.queue = ActionQueue()
        self._go: int | None = None
        self._start_by: int | None = None

    @classmethod
    def load(cls, path: Path, stochastic: bool = False) -> "Brain":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        kickoff = payload.get("kickoff")
        return cls(Player(payload["main"]), Player(kickoff) if kickoff else None, stochastic)

    def reset(self) -> None:
        self.queue.reset()
        self._go = self._start_by = None

    def player_at(self, frame: int) -> Player:
        if self.kickoff and self._go is not None and frame - self._go < self.kickoff.takeover_ticks:
            return self.kickoff
        return self.main

    def countdown(self, frame: int, arena: ArenaObs, seat: int, jump: JumpState, demo: Danger) -> np.ndarray:
        self._go, self._start_by = frame, frame + START_WAIT_TICKS
        return self._run(self.queue.prepare, frame, arena, seat, jump, demo)

    def _still_waiting(self, frame: int, arena: ArenaObs, seat: int) -> bool:
        """The car leaves its spot some frames after the countdown ends; the kickoff clock starts there."""
        if self._start_by is None:
            return False
        if frame < self._start_by and float(np.linalg.norm(arena.cars[seat].vel[:2])) < MOVING_SPEED:
            return True
        self._start_by = None
        return False

    def play(
        self, frame: int, arena: ArenaObs, seat: int, jump: JumpState, demo: Danger, kickoff: bool
    ) -> np.ndarray:
        if kickoff and self._go is None:
            self._go = frame
        if self._still_waiting(frame, arena, seat):
            self._go = frame
            return self._run(self.queue.prepare, frame, arena, seat, jump, demo)
        return self._run(self.queue.step, frame, arena, seat, jump, demo)

    def _run(
        self, advance: Callable[[int, Timing, Decide], np.ndarray], frame: int, arena: ArenaObs, seat: int,
        jump: JumpState, demo: Danger,
    ) -> np.ndarray:
        player = self.player_at(frame)

        def decide(previous: np.ndarray) -> np.ndarray:
            return player.act(*build_giga_obs(arena, seat, jump, demo, previous), self.stochastic)

        return advance(frame, Timing(player.ticks, player.delay), decide)
