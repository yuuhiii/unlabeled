"""Built-in rewards and conditions (all batched ``[N, 2]`` torch, GPU-friendly).

Scales are chosen so a "good" value is about 1. Event rewards fire on the
decision step they happen; continuous ones fire every step, so give those small
weights~
"""

from __future__ import annotations

import torch

from python.rewards.context import (
    BALL_MAX_SPEED, BALL_RADIUS, CAR_MAX_SPEED, FIELD_HALF_Y, GOAL_HEIGHT,
    SUPERSONIC_SPEED, RewardContext, _dot, _norm, _on_target, _unit,
)
from python.rewards.registry import condition, reward


def _f(mask: torch.Tensor) -> torch.Tensor:
    return mask.float()


# ---------------------------------------------------------------- events
@reward("goal")
def goal(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.scored) - _f(ctx.conceded)


@reward("goal_aggressive")
def goal_aggressive(ctx: RewardContext, aggression_bias: float = 0.2) -> torch.Tensor:
    """Goal +1, concede -(1 - aggression_bias): a bot that trades goals still nets reward."""
    return _f(ctx.scored) - (1.0 - aggression_bias) * _f(ctx.conceded)


@reward("goal_scored")
def goal_scored(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.scored)


@reward("goal_conceded")
def goal_conceded(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.conceded)


@reward("goal_speed")
def goal_speed(ctx: RewardContext) -> torch.Tensor:
    """Scoring bonus scaled by how hard the ball went in."""
    return _f(ctx.scored) * (ctx.ball_speed / BALL_MAX_SPEED)


@reward("touch")
def touch(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.touched)


@reward("touch_strength")
def touch_strength(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.touched) * (_norm(ctx.ball_vel_change) / BALL_MAX_SPEED)


@reward("touch_height")
def touch_height(ctx: RewardContext, power: float = 1.0, cap: float = 2044.0) -> torch.Tensor:
    """Aerial touch: grows with ball height (0 at rest on the floor)."""
    h = ((ctx.cur.ball_pos[..., 2] - BALL_RADIUS) / (cap - BALL_RADIUS)).clamp(0, 1)
    return _f(ctx.touched) * h.pow(power)


@reward("aerial_touch")
def aerial_touch(ctx: RewardContext, max_air_time: float = 1.75, cap: float = 2044.0) -> torch.Tensor:
    """Touch scaled by min(air time, ball height): wall-pinch height alone can't farm it."""
    air = (ctx.cur.car.air_time / max_air_time).clamp(0, 1)
    h = ((ctx.cur.ball_pos[..., 2] - BALL_RADIUS) / (cap - BALL_RADIUS)).clamp(0, 1)
    return _f(ctx.touched) * torch.minimum(air, h)


@reward("touch_toward_goal")
def touch_toward_goal(ctx: RewardContext) -> torch.Tensor:
    """Touch that sends the ball toward the opponent net."""
    v = _dot(ctx.cur.ball_vel, _unit(ctx.ball_to_opp_goal)) / BALL_MAX_SPEED
    return _f(ctx.touched) * v.clamp_min(0)


@reward("shot")
def shot(ctx: RewardContext) -> torch.Tensor:
    """A touch that puts the ball on target when it was not already.

    Only the change counts: re-touching a ball that is already rolling at the net
    (a dribble toward goal) would otherwise pay every step of the carry.
    """
    was_on_target = _on_target(ctx.prev.ball_pos, ctx.prev.ball_vel, FIELD_HALF_Y)
    return _f(ctx.touched & ctx.ball_heading_opp_goal & ~was_on_target)


@reward("save")
def save(ctx: RewardContext) -> torch.Tensor:
    """Touch a ball that was on target for our net, and it no longer is."""
    still = _on_target(ctx.cur.ball_pos, ctx.cur.ball_vel, -FIELD_HALF_Y)
    return _f(ctx.touched & ctx.ball_heading_own_goal & ~still)


@reward("clear")
def clear(ctx: RewardContext) -> torch.Tensor:
    """Touch in our defensive third that moves the ball up-field."""
    deep = ctx.cur.ball_pos[..., 1] < -FIELD_HALF_Y / 3
    return _f(ctx.touched & deep) * (ctx.cur.ball_vel[..., 1] / BALL_MAX_SPEED).clamp_min(0)


@reward("flip_reset")
def flip_reset(ctx: RewardContext) -> torch.Tensor:
    """Regained the flip mid-air next to the ball."""
    regained = (ctx.cur.car.has_flip > 0.5) & (ctx.prev.car.has_flip < 0.5)
    airborne = ctx.cur.car.on_ground < 0.5
    return _f(regained & airborne & (ctx.dist_to_ball < 250))


@reward("demo")
def demo(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.demoed_opp & (_norm(ctx.cur.car.pos - ctx.cur.opp.pos) < 400))


@reward("demoed")
def demoed(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.got_demoed)


@reward("boost_pickup")
def boost_pickup(ctx: RewardContext) -> torch.Tensor:
    return ctx.boost_delta.clamp_min(0) / 100.0


@reward("boost_pickup_weighted")
def boost_pickup_weighted(ctx: RewardContext) -> torch.Tensor:
    """Pickups worth more when low on boost (sqrt curve)."""
    b0 = (ctx.prev.car.boost / 100.0).clamp(0, 1)
    b1 = (ctx.cur.car.boost / 100.0).clamp(0, 1)
    return (b1.sqrt() - b0.sqrt()).clamp_min(0)


@reward("boost_spent")
def boost_spent(ctx: RewardContext) -> torch.Tensor:
    return (-ctx.boost_delta).clamp_min(0) / 100.0


@reward("kickoff_first_touch")
def kickoff_first_touch(ctx: RewardContext) -> torch.Tensor:
    was_kickoff = (ctx.prev.ball_pos[..., :2].abs().amax(-1) < 1.0) & (_norm(ctx.prev.ball_vel) < 1.0)
    return _f(was_kickoff & ctx.touched)


@reward("kickoff_outcome")
def kickoff_outcome(ctx: RewardContext) -> torch.Tensor:
    """On the step the kickoff ball first moves: its speed toward the opponent half.

    Both seats get it in their own mirrored frame, so it is zero-sum by
    construction: winning the 50/50 forward pays one car exactly what it costs the
    other. Rewards a *good* kickoff (speedflip + hard touch), not just arriving.
    """
    was_kickoff = (ctx.prev.ball_pos[..., :2].abs().amax(-1) < 1.0) & (_norm(ctx.prev.ball_vel) < 1.0)
    moved = _norm(ctx.cur.ball_vel) > 1.0
    return _f(was_kickoff & moved) * (ctx.cur.ball_vel[..., 1] / BALL_MAX_SPEED)


# ---------------------------------------------------------------- movement
@reward("velocity_player_to_ball")
def velocity_player_to_ball(ctx: RewardContext) -> torch.Tensor:
    return _dot(ctx.cur.car.vel, ctx.dir_to_ball) / CAR_MAX_SPEED


@reward("speed_toward_ball")
def speed_toward_ball(ctx: RewardContext) -> torch.Tensor:
    return velocity_player_to_ball(ctx).clamp_min(0)


@reward("speed")
def speed(ctx: RewardContext) -> torch.Tensor:
    return ctx.car_speed / CAR_MAX_SPEED


@reward("supersonic")
def supersonic(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.car_speed >= SUPERSONIC_SPEED)


@reward("below_supersonic")
def below_supersonic(ctx: RewardContext) -> torch.Tensor:
    """How far under supersonic the car is: 1 standing still, 0 at supersonic (use a negative weight)."""
    return ((SUPERSONIC_SPEED - ctx.car_speed) / SUPERSONIC_SPEED).clamp(0, 1)


@reward("ground_supersonic_boost")
def ground_supersonic_boost(ctx: RewardContext) -> torch.Tensor:
    """Burning boost on the ground while already supersonic buys no speed, so it is waste~"""
    grounded = ctx.cur.car.on_ground > 0.5
    return _f(grounded & (ctx.car_speed >= SUPERSONIC_SPEED) & (ctx.boost_delta < 0))


@reward("face_ball")
def face_ball(ctx: RewardContext) -> torch.Tensor:
    return _dot(ctx.cur.car.forward, ctx.dir_to_ball)


@reward("aerial_approach")
def aerial_approach(ctx: RewardContext, ball_height: float = 500.0, full_height: float = 1500.0) -> torch.Tensor:
    """Airborne and closing on a high ball: rewards fast aerials, not just the touch.

    Speed toward the ball (0-1 of max car speed) while our car is off the ground and the
    ball is above ``ball_height``. Holding boost on the way up and the second jump are what
    make that speed high, so a fast aerial pays most; jump/boost inputs themselves are
    never paid (paying an input gets it spammed). Scaled by ball height (full at
    ``full_height``, a third at ``ball_height``), so the high aerials that win or clear the
    ball pay most and little pop-ups little.
    """
    z = ctx.cur.ball_pos[..., 2]
    up = (ctx.cur.car.on_ground < 0.5) & (z > ball_height)
    closing = (_dot(ctx.cur.car.vel, ctx.dir_to_ball) / CAR_MAX_SPEED).clamp(0, 1)
    return closing * (z / full_height).clamp(max=1.0) * up


@reward("aerial_clear")
def aerial_clear(ctx: RewardContext, min_height: float = 300.0) -> torch.Tensor:
    """Aerial touch in our half that sends the ball away from our net, by its speed.

    Going up to put a dangerous high ball away before the opponent can make a play.
    Wrap it zero_sum in the config: one car can lob for the other to clear.
    """
    airborne = (ctx.cur.car.on_ground < 0.5) & (ctx.cur.ball_pos[..., 2] > min_height)
    own_half = ctx.prev.ball_pos[..., 1] < 0
    away = (ctx.cur.ball_vel[..., 1] / BALL_MAX_SPEED).clamp(0, 1)
    return _f(ctx.touched & airborne & own_half) * away


@reward("in_air")
def in_air(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.cur.car.on_ground < 0.5)


@reward("on_ground")
def on_ground(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.cur.car.on_ground > 0.5)


@reward("upright")
def upright(ctx: RewardContext) -> torch.Tensor:
    return ctx.cur.car.up[..., 2]


@reward("height")
def height(ctx: RewardContext) -> torch.Tensor:
    return (ctx.cur.car.pos[..., 2] / GOAL_HEIGHT).clamp(0, 3)


@reward("save_boost")
def save_boost(ctx: RewardContext) -> torch.Tensor:
    return (ctx.cur.car.boost / 100.0).clamp(0, 1).sqrt()


@reward("boost_amount")
def boost_amount(ctx: RewardContext) -> torch.Tensor:
    return (ctx.cur.car.boost / 100.0).clamp(0, 1)


@reward("low_boost")
def low_boost(ctx: RewardContext, threshold: float = 30.0) -> torch.Tensor:
    """How far below ``threshold`` boost the car is: 0 at or above it, 1 when empty (use a negative weight)."""
    return ((threshold - ctx.cur.car.boost) / threshold).clamp(0, 1)


@reward("flipping")
def flipping(ctx: RewardContext) -> torch.Tensor:
    return ctx.cur.car.is_flipping


@reward("wavedash_land")
def wavedash_land(ctx: RewardContext) -> torch.Tensor:
    """Landed while flipping: the speed-conserving recovery."""
    landed = (ctx.cur.car.on_ground > 0.5) & (ctx.prev.car.on_ground < 0.5)
    return _f(landed & (ctx.prev.car.is_flipping > 0.5))


# ---------------------------------------------------------------- ball
@reward("ball_velocity_to_goal")
def ball_velocity_to_goal(ctx: RewardContext) -> torch.Tensor:
    return _dot(ctx.cur.ball_vel, _unit(ctx.ball_to_opp_goal)) / BALL_MAX_SPEED


@reward("ball_velocity_from_own_goal")
def ball_velocity_from_own_goal(ctx: RewardContext) -> torch.Tensor:
    return -_dot(ctx.cur.ball_vel, _unit(ctx.ball_to_own_goal)) / BALL_MAX_SPEED


@reward("ball_y")
def ball_y(ctx: RewardContext) -> torch.Tensor:
    """Ball field position: +1 at their goal line, -1 at ours."""
    return ctx.cur.ball_pos[..., 1] / FIELD_HALF_Y


@reward("liu_distance_ball_to_goal")
def liu_distance_ball_to_goal(ctx: RewardContext, dispersion: float = 1.0) -> torch.Tensor:
    d = _norm(ctx.ball_to_opp_goal) - (GOAL_HEIGHT / 2 + BALL_RADIUS)
    return torch.exp(-0.5 * d / (CAR_MAX_SPEED * dispersion))


@reward("liu_distance_player_to_ball")
def liu_distance_player_to_ball(ctx: RewardContext) -> torch.Tensor:
    d = (ctx.dist_to_ball - BALL_RADIUS).clamp_min(0)
    return torch.exp(-0.5 * d / CAR_MAX_SPEED)


@reward("ball_height")
def ball_height(ctx: RewardContext) -> torch.Tensor:
    return ((ctx.cur.ball_pos[..., 2] - BALL_RADIUS) / GOAL_HEIGHT).clamp(0, 3)


# ---------------------------------------------------------------- positioning
@reward("goal_side")
def goal_side(ctx: RewardContext) -> torch.Tensor:
    """Car between the ball and our own net."""
    return _f(ctx.cur.car.pos[..., 1] < ctx.cur.ball_pos[..., 1])


@reward("align_ball_goal")
def align_ball_goal(ctx: RewardContext, offense: float = 0.5, defense: float = 0.5) -> torch.Tensor:
    """Car-ball-goal alignment: line up shots and shadow the ball toward our net."""
    car_ball = ctx.dir_to_ball
    off = _dot(car_ball, _unit(ctx.ball_to_opp_goal))
    car_own = _unit(ctx.goal((0.0, -FIELD_HALF_Y, 0.0)) - ctx.cur.car.pos)
    deff = _dot(-car_ball, car_own)
    return offense * off + defense * deff


@reward("shadow")
def shadow(ctx: RewardContext) -> torch.Tensor:
    """Opponent has the ball: stay goal-side and facing it."""
    defending = ~ctx.has_possession
    return _f(defending & (ctx.cur.car.pos[..., 1] < ctx.cur.ball_pos[..., 1])) * face_ball(ctx).clamp_min(0)


def _opponent_aerial_threat(ctx: RewardContext, height: float, third_y: float) -> torch.Tensor:
    """Ball high in our defensive third and the opponent nearer to it: they'll go up for it."""
    ball = ctx.cur.ball_pos
    return (ball[..., 2] > height) & (ball[..., 1] < third_y) & (ctx.opp_dist_to_ball < ctx.dist_to_ball)


@reward("back_post")
def back_post(ctx: RewardContext, height: float = 300.0, third_y: float = -1700.0,
              post_x: float = 700.0, line_y: float = -4900.0, reach: float = 3000.0) -> torch.Tensor:
    """Opponent about to aerial in front of our net: be at the back post, not under the ball.

    The back post is the post away from the ball's side, just off the goal line: from there
    the car covers the shot that follows the aerial. 1 at the post, 0 beyond ``reach``;
    0 whenever there is no aerial threat. Meant as a potential (pays for moving closer, takes
    it back for moving away), so driving loops can't farm it.
    """
    threat = _opponent_aerial_threat(ctx, height, third_y)
    side = torch.where(ctx.cur.ball_pos[..., 0] >= 0, -1.0, 1.0)
    post = torch.stack([side * post_x, torch.full_like(side, line_y)], dim=-1)
    dist = _norm(ctx.cur.car.pos[..., :2] - post)
    return (1.0 - dist / reach).clamp(0, 1) * threat


@reward("possession")
def possession(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.has_possession)


@reward("closer_than_opponent")
def closer_than_opponent(ctx: RewardContext) -> torch.Tensor:
    return ((ctx.opp_dist_to_ball - ctx.dist_to_ball) / CAR_MAX_SPEED).clamp(-1, 1)


@reward("kickoff_proximity")
def kickoff_proximity(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.is_kickoff) * torch.sign(ctx.opp_dist_to_ball - ctx.dist_to_ball)


@reward("near_ball")
def near_ball(ctx: RewardContext, radius: float = 240.0) -> torch.Tensor:
    return _f(ctx.dist_to_ball < radius)


@reward("defensive_third")
def defensive_third(ctx: RewardContext) -> torch.Tensor:
    return _f(ctx.cur.car.pos[..., 1] < -FIELD_HALF_Y / 3)


# ---------------------------------------------------------------- control
@reward("dribble")
def dribble(ctx: RewardContext) -> torch.Tensor:
    """Ball balanced on the roof while driving."""
    rel = ctx.car_to_ball
    up = _dot(rel, ctx.cur.car.up)
    flat = _norm(rel - up.unsqueeze(-1) * ctx.cur.car.up)
    on_roof = (up > 100) & (up < 260) & (flat < 110)
    return _f(on_roof & (ctx.cur.car.on_ground > 0.5))


@reward("dribble_under_pressure")
def dribble_under_pressure(ctx: RewardContext, radius: float = 1200.0) -> torch.Tensor:
    """Keep the dribble alive while the opponent is challenging."""
    return dribble(ctx) * _f(ctx.opp_dist_to_ball < radius)


@reward("air_dribble")
def air_dribble(ctx: RewardContext) -> torch.Tensor:
    both_air = (ctx.cur.car.on_ground < 0.5) & (ctx.cur.ball_pos[..., 2] > 300)
    return _f(both_air & (ctx.dist_to_ball < 260)) * ball_velocity_to_goal(ctx).clamp_min(0).add(0.25)


@reward("touch_under_pressure")
def touch_under_pressure(ctx: RewardContext, radius: float = 800.0) -> torch.Tensor:
    """Take the ball off a nearby opponent: a touch right after they were nearer to it.

    An event, not a state: carrying the ball beside the opponent touches it every
    step, and paying each of those made dribbling next to them worth ~100x a goal.
    """
    prev_d = _norm(ctx.prev.car.pos - ctx.prev.ball_pos)
    prev_opp_d = _norm(ctx.prev.opp.pos - ctx.prev.ball_pos)
    return _f(ctx.touched & (ctx.opp_dist_to_ball < radius) & (prev_opp_d < prev_d))


@reward("constant")
def constant(ctx: RewardContext) -> torch.Tensor:
    return torch.ones_like(ctx.cur.episode_step)


# ---------------------------------------------------------------- conditions
@condition("airborne")
def c_airborne(ctx: RewardContext) -> torch.Tensor:
    return ctx.cur.car.on_ground < 0.5


@condition("grounded")
def c_grounded(ctx: RewardContext) -> torch.Tensor:
    return ctx.cur.car.on_ground > 0.5


@condition("ball_airborne")
def c_ball_airborne(ctx: RewardContext, height: float = 300.0) -> torch.Tensor:
    return ctx.cur.ball_pos[..., 2] > height


@condition("ball_own_half")
def c_ball_own_half(ctx: RewardContext) -> torch.Tensor:
    return ctx.cur.ball_pos[..., 1] < 0


@condition("ball_opp_half")
def c_ball_opp_half(ctx: RewardContext) -> torch.Tensor:
    return ctx.cur.ball_pos[..., 1] > 0


@condition("kickoff")
def c_kickoff(ctx: RewardContext) -> torch.Tensor:
    return ctx.is_kickoff


@condition("possession")
def c_possession(ctx: RewardContext) -> torch.Tensor:
    return ctx.has_possession


@condition("near_ball")
def c_near_ball(ctx: RewardContext, radius: float = 500.0) -> torch.Tensor:
    return ctx.dist_to_ball < radius


@condition("opponent_near_ball")
def c_opp_near_ball(ctx: RewardContext, radius: float = 800.0) -> torch.Tensor:
    return ctx.opp_dist_to_ball < radius


@condition("opponent_aerial_threat")
def c_opponent_aerial_threat(ctx: RewardContext, height: float = 300.0, third_y: float = -1700.0) -> torch.Tensor:
    return _opponent_aerial_threat(ctx, height, third_y)


@condition("boosting")
def c_boosting(ctx: RewardContext) -> torch.Tensor:
    return ctx.cur.car.is_boosting > 0.5


@condition("low_boost")
def c_low_boost(ctx: RewardContext, below: float = 30.0) -> torch.Tensor:
    return ctx.cur.car.boost < below


@condition("supersonic")
def c_supersonic(ctx: RewardContext) -> torch.Tensor:
    return ctx.car_speed >= SUPERSONIC_SPEED


@condition("touched")
def c_touched(ctx: RewardContext) -> torch.Tensor:
    return ctx.touched
