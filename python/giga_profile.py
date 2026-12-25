"""Environment of the giga bot: goals decide, a small scaffold fades out completely."""

from __future__ import annotations

from typing import Any

from python.giga_actions import build_giga_action_table
from python.giga_arch import DEMOED, FLIP_AGE_SCALE, JUMP_AGE_SCALE, NEXTO_KV_DIM, RESPAWN_SCALE, TOKEN_SUPERSONIC
from python.rewards.state import with_state_output
from python.rl_profile import TrainingProfile
from python.rl_schema import ResetScenario, ResetSpec, RewardSpec, RewardTerm, make_obs_profile

REWARD_NAMES = ("goal", "touch", "to_ball", "ball_to_goal")
SCAFFOLD_WEIGHTS = (0.1, 0.004, 0.01)
RESET_NAMES = ("kickoff", "aerial", "backboard", "slow_ball", "corner", "roof_ball")
SKILL_RESETS = (0.30, 0.20, 0.20, 0.10, 0.20)
JUMP_FIELDS = (
    ("has_jumped", 1.0), ("air_time_since_jump", JUMP_AGE_SCALE), ("flip_time", FLIP_AGE_SCALE),
    ("is_jumping", 1.0), ("is_flipping", 1.0),
)


def reward_weights(scaffold: float) -> list[float]:
    """Goals always count 1; ``scaffold`` in ``[0, 1]`` scales everything else."""
    return [1.0, *(scaffold * w for w in SCAFFOLD_WEIGHTS)]


def reset_weights(kickoff: float) -> list[float]:
    return [kickoff, *((1.0 - kickoff) * w for w in SKILL_RESETS)]


def _car_field(source: str, slot: int, name: str, scale: float) -> dict[str, Any]:
    return {"source": source, "property": name, "slot": slot, "scale": scale, "bias": 0.0, "flags": 0}


def giga_obs_spec(with_state: bool = False) -> dict[str, Any]:
    """Packed Nexto layout plus jump and flip timers, respawn countdowns and supersonic flags."""
    spec = make_obs_profile("nexto_packed")
    fields = spec["sections"][0]["fields"]
    for slot, (name, scale) in enumerate(JUMP_FIELDS):
        fields[slot] = _car_field("self_car", 0, name, scale)
    fields[DEMOED] = _car_field("self_car", 0, "respawn_timer", RESPAWN_SCALE)
    tokens = spec["sections"][2]["fields"]
    for car in (0, 1):
        tokens[car * NEXTO_KV_DIM + DEMOED] = _car_field("car_slot", car, "respawn_timer", RESPAWN_SCALE)
        tokens[car * NEXTO_KV_DIM + TOKEN_SUPERSONIC] = _car_field("car_slot", car, "is_supersonic", 1.0)
    return with_state_output(spec) if with_state else spec


def giga_reward_spec() -> RewardSpec:
    def term(kind: str, target: str, *params: float) -> RewardTerm:
        return RewardTerm(kind=kind, target=target, weight=1.0, params=[*params, *[0.0] * (8 - len(params))])

    return RewardSpec(terms=[
        term("goal_event", "zero_sum"),
        term("touch_event", "both"),
        term("player_to_ball", "both", 0.0, 2300.0),
        term("ball_velocity_to_goal", "both", 2300.0),
    ])


def giga_reset_spec(kickoff_only: bool) -> ResetSpec:
    kickoff = ResetScenario(name="kickoff", kind="kickoff", weight=1.0, params=[0.0] * 16)
    if kickoff_only:
        return ResetSpec(scenarios=[kickoff])
    skills = (("aerial", [0.55, 3750.0]), ("backboard", [3600.0]), ("slow_ball", [320.0]),
              ("corner", [0.5, 0.5]), ("roof_ball", []))
    return ResetSpec(scenarios=[kickoff, *(
        ResetScenario(name=kind, kind=kind, weight=w, params=[*p, *[0.0] * (16 - len(p))])
        for (kind, p), w in zip(skills, SKILL_RESETS))])


def build_giga_profile(
    *,
    soccar_dir: str,
    count: int,
    ticks: int = 8,
    seed: int = 42,
    kickoff_only: bool = False,
    with_state: bool = False,
    max_episode_seconds: float = 60.0,
    max_idle_seconds: float = 15.0,
) -> TrainingProfile:
    table = build_giga_action_table().tolist()
    steps_per_second = 120.0 / ticks
    return TrainingProfile.from_dict({
        "version": 1,
        "env": {
            "soccar_dir": soccar_dir, "count": int(count), "device_index": 0, "seed": int(seed),
            "ticks": int(ticks), "max_episode_steps": round(max_episode_seconds * steps_per_second),
            "max_steps_since_touch": round(max_idle_seconds * steps_per_second),
            "collect_final_obs": True,
        },
        "action": {"profile": "discrete", "table_rows": len(table), "table": table},
        "observation": {"profile": "custom", "obs_spec": giga_obs_spec(with_state)},
        "reward": {"profile": "custom", "reward_spec": giga_reward_spec().to_dict()},
        "reset": {"profile": "custom", "reset_spec": giga_reset_spec(kickoff_only).to_dict()},
        "architecture": {"type": "python.giga_arch:GigaNet", "kwargs": {}},
        "extra": {"bot_name": "Giga", "reward_term_names": list(REWARD_NAMES)},
    })
