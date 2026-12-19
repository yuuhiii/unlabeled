"""Per-step reward context: previous + current state and the events between them.

Everything is ``[N, 2]`` (arena, seat) on the GPU, and derived values are cached
so a hundred rewards that all need ``dist_to_ball`` compute it once, nyaa~
"""

from __future__ import annotations

from functools import cached_property

import torch

from python.rewards.state import StateView

FIELD_HALF_Y = 5120.0
GOAL_HALF_WIDTH = 892.755
GOAL_HEIGHT = 642.775
BALL_RADIUS = 91.25
CAR_MAX_SPEED = 2300.0
BALL_MAX_SPEED = 6000.0
SUPERSONIC_SPEED = 2200.0
TOUCH_RADIUS = 300.0  # car-centre to ball-centre at decision time (8 ticks after contact)

OPP_GOAL = (0.0, FIELD_HALF_Y, GOAL_HEIGHT / 2)
OWN_GOAL = (0.0, -FIELD_HALF_Y, GOAL_HEIGHT / 2)


def _norm(v: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(v, dim=-1)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / _norm(v).clamp_min(1e-6).unsqueeze(-1)


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=-1)


class RewardContext:
    """What a reward function sees for one decision step."""

    def __init__(
        self,
        prev: torch.Tensor,
        cur: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:
        self.prev = StateView.of(prev)
        self.cur = StateView.of(cur)
        self.terminated = terminated.bool().unsqueeze(-1).expand(-1, 2)
        self.truncated = truncated.bool().unsqueeze(-1).expand(-1, 2)

    def swapped(self) -> "RewardContext":
        """Context whose ``cur`` is the previous state (for potential shaping)."""
        ctx = RewardContext.__new__(RewardContext)
        ctx.prev, ctx.cur = self.prev, self.prev
        ctx.terminated = torch.zeros_like(self.terminated)
        ctx.truncated = torch.zeros_like(self.truncated)
        return ctx

    def zeros(self) -> torch.Tensor:
        return torch.zeros_like(self.cur.episode_step)

    def goal(self, where: tuple[float, float, float]) -> torch.Tensor:
        return self.cur.raw.new_tensor(where)

    # -- geometry -----------------------------------------------------------
    @cached_property
    def car_to_ball(self) -> torch.Tensor:
        return self.cur.ball_pos - self.cur.car.pos

    @cached_property
    def dist_to_ball(self) -> torch.Tensor:
        return _norm(self.car_to_ball)

    @cached_property
    def dir_to_ball(self) -> torch.Tensor:
        return _unit(self.car_to_ball)

    @cached_property
    def opp_dist_to_ball(self) -> torch.Tensor:
        return _norm(self.cur.ball_pos - self.cur.opp.pos)

    @cached_property
    def ball_to_opp_goal(self) -> torch.Tensor:
        return self.goal(OPP_GOAL) - self.cur.ball_pos

    @cached_property
    def ball_to_own_goal(self) -> torch.Tensor:
        return self.goal(OWN_GOAL) - self.cur.ball_pos

    @cached_property
    def car_speed(self) -> torch.Tensor:
        return _norm(self.cur.car.vel)

    @cached_property
    def ball_speed(self) -> torch.Tensor:
        return _norm(self.cur.ball_vel)

    @cached_property
    def has_possession(self) -> torch.Tensor:
        return self.dist_to_ball < self.opp_dist_to_ball

    @cached_property
    def is_kickoff(self) -> torch.Tensor:
        b = self.cur.ball_pos
        return (b[..., 0].abs() < 1.0) & (b[..., 1].abs() < 1.0) & (self.ball_speed < 1.0)

    # -- events -------------------------------------------------------------
    @cached_property
    def scored(self) -> torch.Tensor:
        return self.terminated & (self.cur.ball_pos[..., 1] > 0)

    @cached_property
    def conceded(self) -> torch.Tensor:
        return self.terminated & (self.cur.ball_pos[..., 1] < 0)

    @cached_property
    def touched(self) -> torch.Tensor:
        """Ball touched this step by this seat (nearest car, ties within 25% both count)."""
        any_touch = self.cur.steps_since_touch == 0
        d = self.dist_to_ball
        d_min = torch.minimum(d, self.opp_dist_to_ball)
        return any_touch & (d < TOUCH_RADIUS) & (d <= d_min * 1.25)

    @cached_property
    def ball_vel_change(self) -> torch.Tensor:
        return self.cur.ball_vel - self.prev.ball_vel

    @cached_property
    def boost_delta(self) -> torch.Tensor:
        return self.cur.car.boost - self.prev.car.boost

    @cached_property
    def demoed_opp(self) -> torch.Tensor:
        return (self.cur.opp.demoed > 0.5) & (self.prev.opp.demoed < 0.5)

    @cached_property
    def got_demoed(self) -> torch.Tensor:
        return (self.cur.car.demoed > 0.5) & (self.prev.car.demoed < 0.5)

    @cached_property
    def ball_heading_own_goal(self) -> torch.Tensor:
        """Ball (before this step) on a straight line into our net."""
        return _on_target(self.prev.ball_pos, self.prev.ball_vel, -FIELD_HALF_Y)

    @cached_property
    def ball_heading_opp_goal(self) -> torch.Tensor:
        return _on_target(self.cur.ball_pos, self.cur.ball_vel, FIELD_HALF_Y)


def _on_target(pos: torch.Tensor, vel: torch.Tensor, goal_y: float) -> torch.Tensor:
    vy = vel[..., 1]
    toward = (vy * goal_y) > 0
    t = (goal_y - pos[..., 1]) / torch.where(vy.abs() > 1e-3, vy, torch.ones_like(vy))
    x_hit = pos[..., 0] + vel[..., 0] * t
    z_hit = pos[..., 2] + vel[..., 2] * t - 325.0 * t * t  # gravity 650 uu/s^2
    return toward & (t > 0) & (t < 3.0) & (x_hit.abs() < GOAL_HALF_WIDTH) & (z_hit < GOAL_HEIGHT + 200)
