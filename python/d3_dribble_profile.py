"""Diamond 3 1v1 training profile: ground dribbles, air dribbles, positioning & saves.

Builds a canonical :class:`python.rl_profile.TrainingProfile` and 3-stage
:class:`python.rl_profile_schedule.ProfileSchedule` using GPU-native reward
terms, reset scenarios, native packed Nexto ``(q, kvp)`` observations, 90
discrete actions, and :class:`python.rl_arch.StrikerNet`.
"""

from __future__ import annotations

from typing import Any

from python.rl_arch import ACTION_DIM_90, build_nexto_action_table
from python.rl_profile import TrainingProfile
from python.rl_profile_schedule import ProfileSchedule
from python.rewards.state import with_state_output
from python.rl_schema import ResetScenario, ResetSpec, RewardSpec, RewardTerm, make_obs_profile

__all__ = [
    "REWARD_TERM_NAMES",
    "RESET_SCENARIO_NAMES",
    "build_d3_reward_spec",
    "build_d3_reset_spec",
    "build_d3_schedule",
    "build_d3_profile",
    "OBS_PROFILE_CHOICES",
    "resolve_obs_profile",
]

REWARD_TERM_NAMES = (
    "goal_event",
    "ball_vel_to_goal",
    "aerial_dir_touch",
    "backboard_touch",
    "dribble_proximity",
    "goal_side_defense",
    "boost_pickup",
    "velocity_to_ball",
    "speed",
    "slow_ball_whiff",
)

RESET_SCENARIO_NAMES = (
    "kickoff",
    "aerial_wall_and_lift",
    "backboard_save_attack",
    "slow_ball_dribble",
    "awkward_corner_defense",
    "roof_ball_carry",
)

OBS_PROFILE_CHOICES = ("auto", "nexto_packed", "nexto")


def resolve_obs_profile(obs_profile: str = "auto") -> str:
    """Resolve ``auto`` to ``nexto_packed`` when available, else legacy ``nexto``.

    ``nexto_packed`` is an engine/schema capability contributed by the packed
    observation branch; ``nexto`` remains the explicit fallback for A/B runs.
    """
    if obs_profile not in OBS_PROFILE_CHOICES:
        raise ValueError(
            f"unknown obs profile {obs_profile!r} (expected one of {OBS_PROFILE_CHOICES})"
        )
    if obs_profile == "auto":
        try:
            make_obs_profile("nexto_packed")
        except ValueError:
            return "nexto"
        return "nexto_packed"
    if obs_profile == "nexto_packed":
        try:
            make_obs_profile("nexto_packed")
        except ValueError as exc:
            raise ValueError(
                "obs_profile='nexto_packed' needs the packed engine/schema build; "
                "use obs_profile='auto' or 'nexto' on older builds"
            ) from exc
    return obs_profile


def build_d3_reward_spec() -> RewardSpec:
    """Return the 10-term GPU-native reward spec for Diamond 3 1v1 play."""
    return RewardSpec(
        terms=[
            # 0: Zero-sum goals (+W scoring, -W conceding)
            RewardTerm(
                kind="goal_event",
                target="zero_sum",
                weight=10.0,
                params=[0.0] * 8,
            ),
            # 1: Ball velocity toward opponent goal (also rewards saves/clears!)
            RewardTerm(
                kind="ball_velocity_to_goal",
                target="both",
                weight=0.25,
                params=[2300.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            # 2: Soft base touches + strong height/direction-scaled aerial & air-dribble touches
            RewardTerm(
                kind="touch_event",
                target="both",
                weight=1.0,
                params=[220.0, 1400.0, 1.4, 0.4, 0.5, 2300.0, 0.12, 0.0],
                modifier_mask=["aerial", "direction"],
            ),
            # 3: High backboard reads & defensive backboard clears/saves
            RewardTerm(
                kind="touch_event",
                target="both",
                weight=0.4,
                params=[250.0, 1400.0, 1.2, 0.5, -3200.0, 200.0, 0.0, 0.0],
                modifier_mask=["aerial", "backboard"],
            ),
            # 4: Close-control proximity (<240 uu) — rewards ground & air dribble carries!
            RewardTerm(
                kind="distance_condition",
                target="both",
                weight=0.04,
                params=[240.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            # 5: Own-half goal-side positioning (shadow defense & back-post rotation)
            RewardTerm(
                kind="zone_position",
                target="both",
                weight=0.02,
                params=[400.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                modifier_mask=["own_half", "goal_side"],
            ),
            # 6: Boost pad pickups (pad routing & boost economy)
            RewardTerm(
                kind="boost_pickup",
                target="both",
                weight=0.10,
                params=[100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            # 7: Close on the ball fast (signed: drifting away costs reward) -> boost & pressure, nyaa
            RewardTerm(
                kind="player_to_ball",
                target="both",
                weight=0.04,
                params=[0.0, 2300.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            # 8: Small raw-speed bonus so supersonic rotations beat slow crawling :3
            RewardTerm(
                kind="player_to_ball",
                target="both",
                weight=0.01,
                params=[1.0, 2300.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            # 9: Penalize panic flips past slow controllable balls
            RewardTerm(
                kind="slow_ball_whiff",
                target="both",
                weight=-0.30,
                params=[450.0, 220.0, 350.0, 900.0, 0.0, 0.0, 0.0, 0.0],
                modifier_mask=["flip_whiff"],
            ),
        ]
    )


def build_d3_reset_spec(kickoff_only: bool = False) -> ResetSpec:
    """Return the 6-scenario GPU-native reset spec focused on 1v1 D3 skills.

    ``kickoff_only``: every episode starts at a standard kickoff (specialist training).
    """
    if kickoff_only:
        return ResetSpec(scenarios=[ResetScenario(name="kickoff", kind="kickoff", weight=1.0,
                                                  params=[0.0] * 16)])
    return ResetSpec(
        scenarios=[
            # 0: Standard 1v1 kickoffs
            ResetScenario(
                name="kickoff",
                kind="kickoff",
                weight=0.40,
                params=[0.0] * 16,
            ),
            # 1: 55% off-wall air-dribble setups + 45% mid-air aerial popups
            ResetScenario(
                name="aerial_wall_and_lift",
                kind="aerial",
                weight=0.10,
                params=[0.55, 3750.0] + [0.0] * 14,
            ),
            # 2: Backboard attack vs defender in goal (saves, reads, double-taps)
            ResetScenario(
                name="backboard_save_attack",
                kind="backboard",
                weight=0.10,
                params=[3600.0] + [0.0] * 15,
            ),
            # 3: Slow rolling ball in front of car (ground catches, carries, flicks)
            ResetScenario(
                name="slow_ball_dribble",
                kind="slow_ball",
                weight=0.15,
                params=[320.0] + [0.0] * 15,
            ),
            # 4: Awkward corner defense / clears
            ResetScenario(
                name="awkward_corner_defense",
                kind="corner",
                weight=0.10,
                params=[0.5, 0.5] + [0.0] * 14,
            ),
            # 5: Ball directly on car roof (instant ground dribble carry & flicks)
            ResetScenario(
                name="roof_ball_carry",
                kind="roof_ball",
                weight=0.15,
                params=[0.0] * 16,
            ),
        ]
    )


def build_d3_schedule(total_updates: int) -> ProfileSchedule:
    """Build the 3-stage live curriculum (mechanics -> dribble/defense -> D3 match)."""
    u1 = max(1, int(round(total_updates * 0.30)))
    u2 = max(u1 + 1, int(round(total_updates * 0.65)))
    # Weights follow REWARD_TERM_NAMES: goal, ball->goal vel, aerial touch, backboard,
    # dribble proximity, goal-side, boost pickup, velocity->ball, speed, whiff.
    stages: list[dict[str, Any]] = [
        {
            "at_update": 0,
            "name": "stage0_mechanics_foundation",
            "reward_weights": [10.0, 0.25, 1.0, 0.4, 0.04, 0.02, 0.10, 0.04, 0.010, -0.30],
            "reset": {"weights": [0.40, 0.10, 0.10, 0.15, 0.10, 0.15]},
            "lr": 3.0e-4,
        },
        {
            "at_update": u1,
            "name": "stage1_dribble_and_defense",
            "reward_weights": [15.0, 0.25, 0.8, 0.3, 0.03, 0.03, 0.08, 0.03, 0.008, -0.35],
            "reset": {"weights": [0.50, 0.08, 0.10, 0.12, 0.10, 0.10]},
            "lr": 2.2e-4,
        },
        {
            "at_update": u2,
            "name": "stage2_diamond3_1v1_match",
            "reward_weights": [20.0, 0.20, 0.5, 0.2, 0.02, 0.03, 0.06, 0.02, 0.005, -0.40],
            "reset": {"weights": [0.65, 0.06, 0.08, 0.07, 0.08, 0.06]},
            "lr": 1.5e-4,
        },
    ]
    return ProfileSchedule(stages)


def build_d3_profile(
    *,
    soccar_dir: str = "collision_meshes/soccar",
    count: int = 32768,
    rollout_steps: int = 32,
    updates: int = 600,
    epochs: int = 2,
    minibatch_size: int = 32768,
    lr: float = 3.0e-4,
    gamma: float = 0.995,
    lam: float = 0.95,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    grad_clip: float = 0.5,
    ticks: int = 8,
    max_episode_steps: int = 900,
    max_steps_since_touch: int = 225,
    seed: int = 42,
    device_index: int = 0,
    d_model: int = 256,
    d_pad: int = 96,
    n_blocks: int = 1,
    checkpoint_dir: str | None = None,
    with_state: bool = False,
    obs_profile: str = "auto",
    extra_action_rows: list[list[float]] | None = None,
    obs_transform: Any = None,
    kickoff_only: bool = False,
) -> TrainingProfile:
    """Build a validated, serializable :class:`TrainingProfile` for D3 1v1.

    ``obs_profile`` is ``"auto"`` (native ``nexto_packed`` whenever the schema
    has it, else legacy ``nexto``), ``"nexto_packed"`` or ``"nexto"``.
    ``nexto_packed`` requests the engine's native ``q [N,2,32]`` + ``kvp
    [N,2,242]`` outputs, with ``state``/``obs_transform`` sections appended to
    that packed spec. Legacy ``nexto`` keeps the full ``kv [N,2,37,24]``.
    ``extra_action_rows`` are appended after the 90 policy actions (rows only an
    opponent picks); ``obs_transform`` adds outputs to the observation spec.
    """
    action_table = build_nexto_action_table().tolist()  # shared with the Nexto opponent
    action_table += [list(map(float, r)) for r in (extra_action_rows or [])]
    profile_name = resolve_obs_profile(obs_profile)
    if profile_name == "nexto":
        obs_spec = with_state_output(make_obs_profile("nexto")) if with_state else None
        if obs_transform is not None:
            obs_spec = obs_transform(obs_spec if obs_spec is not None else make_obs_profile("nexto"))
        observation: dict[str, Any] = (
            {"profile": "custom", "obs_spec": obs_spec}
            if obs_spec is not None
            else {"profile": "nexto", "obs_spec": None}
        )
    else:
        packed_spec = make_obs_profile("nexto_packed")
        if with_state:
            packed_spec = with_state_output(packed_spec)
        if obs_transform is not None:
            packed_spec = obs_transform(packed_spec)
        # Always pass the packed schema explicitly: it carries appended
        # state/qm sections and rides the generic validated custom-spec path.
        observation = {"profile": "custom", "obs_spec": packed_spec}
    reward_spec = build_d3_reward_spec().to_dict()
    reset_spec = build_d3_reset_spec(kickoff_only).to_dict()

    profile_dict: dict[str, Any] = {
        "version": 1,
        "env": {
            "soccar_dir": soccar_dir,
            "count": int(count),
            "device_index": int(device_index),
            "seed": int(seed),
            "ticks": int(ticks),
            "max_episode_steps": int(max_episode_steps),
            "max_steps_since_touch": int(max_steps_since_touch),
            "collect_final_obs": True,
        },
        "action": {
            "profile": "discrete",
            "table_rows": len(action_table),
            "table": action_table,
        },
        "observation": observation,
        "reward": {
            "profile": "custom",
            "reward_spec": reward_spec,
        },
        "reset": {
            "profile": "custom",
            "reset_spec": reset_spec,
        },
        "architecture": {
            "type": "python.rl_arch:build_striker_net",
            "kwargs": {
                "action_dim": ACTION_DIM_90,
                "d_model": int(d_model),
                "d_pad": int(d_pad),
                "n_blocks": int(n_blocks),
            },
        },
        "train": {
            "rollout_steps": int(rollout_steps),
            "updates": int(updates),
            "epochs": int(epochs),
            "minibatch_size": int(minibatch_size),
            "hidden": int(d_model),
            "lr": float(lr),
            "gamma": float(gamma),
            "lam": float(lam),
            "clip_eps": float(clip_eps),
            "vf_coef": float(vf_coef),
            "ent_coef": float(ent_coef),
            "grad_clip": float(grad_clip),
            "device_index": int(device_index),
        },
        "checkpoint": {
            "enabled": checkpoint_dir is not None,
            "checkpoint_dir": checkpoint_dir,
            "interval": 25,
            "keep_last": 5,
            "save_optimizer": True,
        },
        "extra": {
            "bot_name": "StrikerD3",
            "focus": ["ground_dribbles", "air_dribbles", "positioning", "saves"],
            "reward_term_names": list(REWARD_TERM_NAMES),
            "reset_scenario_names": list(RESET_SCENARIO_NAMES),
        },
    }
    return TrainingProfile.from_dict(profile_dict)
