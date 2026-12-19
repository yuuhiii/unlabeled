"""QuestionMark ("?") as a batched GPU opponent in the rocketsim_cuda env.

"?" (github.com/thecosmicskye/QuestionMark, AGPL-3.0) is not vendored: point
``policy_dir`` at its ``policy/`` folder. Its single-arena ONNX program runs on torch
ops (python/onnx_torch.py) under ``torch.vmap``.

The env exposes a raw world-frame output ``qm_raw`` (see :func:`with_qm_output`); the
tables "?" reads are rebuilt from it. Its internal per-tick state tracker is replaced by
the simulator's own car state. Known approximations, small next to its 1.6T steps:
the car is the sim's Octane (it trained on the Hybrid), ball orientation is zero,
the dodge direction is rebuilt from the stick input held when a flip starts, and a
decision's 0..7 tick start delay is dropped (controls apply for the whole step).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import onnx
import torch
from onnx import numpy_helper

from python.onnx_torch import OnnxTorch

QM_OUTPUT = "qm_raw"
BALL_FIELDS = ("ball_pos_x", "ball_pos_y", "ball_pos_z", "ball_vel_x", "ball_vel_y", "ball_vel_z",
               "ball_ang_vel_x", "ball_ang_vel_y", "ball_ang_vel_z")
CAR_FIELDS = (
    "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z", "ang_vel_x", "ang_vel_y", "ang_vel_z",
    "basis_forward_x", "basis_forward_y", "basis_forward_z", "basis_up_x", "basis_up_y", "basis_up_z",
    "boost", "demoed", "on_ground", "has_jump", "has_flip", "is_flipping", "is_jumping", "is_supersonic",
    "has_jumped", "has_flipped", "has_double_jumped", "air_time", "air_time_since_jump", "jump_time",
    "flip_time", "time_spent_boosting", "is_boosting", "handbrake", "respawn_timer",
)
PAD_FIELDS = ("pad_cooldown", "pad_active", "pad_size", "pad_pos_x", "pad_pos_y")
N_PADS = 34
QM_DIM = len(BALL_FIELDS) + 2 * len(CAR_FIELDS) + N_PADS * len(PAD_FIELDS) + 1
_C = {name: k for k, name in enumerate(CAR_FIELDS)}
OCTANE_HITBOX = (120.507, 86.6994, 38.6591, 13.8757, 0.0, 20.755)
TICKS = 8
MAX_SECTION_FIELDS = 128  # rlch caps one scalar block at 128 fields


def _field(source: str, prop: str, slot: int = 0) -> dict[str, Any]:
    return {"source": source, "property": prop, "slot": slot, "scale": 1.0, "bias": 0.0, "flags": 0}


def with_qm_output(obs_spec: dict[str, Any]) -> dict[str, Any]:
    """Copy of ``obs_spec`` plus the world-frame ``qm_raw`` output [2, QM_DIM] (row 0 = blue's view)."""
    spec = copy.deepcopy(obs_spec)
    output_id = len(spec["outputs"])
    spec["outputs"].append({"name": QM_OUTPUT, "layout": "scalar_flat",
                            "shape": {"rank": 2, "sizes": [2, QM_DIM]}})
    fields = ([_field("ball", p) for p in BALL_FIELDS]
              + [_field("self_car", p) for p in CAR_FIELDS]
              + [_field("opponent_car", p) for p in CAR_FIELDS]
              + [_field("boost_pad", p, s) for s in range(N_PADS) for p in PAD_FIELDS]
              + [_field("event_context", "episode_step")])
    for lo in range(0, len(fields), MAX_SECTION_FIELDS):
        spec["sections"].append({"kind": "scalar", "output_id": output_id, "start_offset": lo,
                                 "scope": "per_player", "team_mirror": False, "frame": "world",
                                 "anchor": "ball", "fields": fields[lo:lo + MAX_SECTION_FIELDS]})
    return spec


def euler_from_basis(fwd: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """RLBot pitch, yaw, roll and the right vector (right = up x forward, as "?"'s packet reader)."""
    right = torch.cross(up, fwd, dim=-1)
    pitch = torch.asin(fwd[..., 2].clamp(-1.0, 1.0))
    yaw = torch.atan2(fwd[..., 1], fwd[..., 0])
    roll = torch.atan2(-right[..., 2], up[..., 2])
    return pitch, yaw, roll, right


def _control_table(model: onnx.ModelProto) -> torch.Tensor:
    tables = [numpy_helper.to_array(i) for i in model.graph.initializer if list(i.dims) == [624, 8]]
    if len(tables) != 1:
        raise ValueError(f"expected one [624, 8] control table in the policy, found {len(tables)}")
    return torch.from_numpy(tables[0].copy())


class QmOpponent:
    """Drives the orange car with "?"'s 1v1 policy; returns indices into the env's extended table."""

    def __init__(self, policy_dir: str | Path, device: torch.device, base_table: list[list[float]]):
        """``base_table``: the env's policy rows; "?"'s 624 rows are appended after them."""
        policy_dir = Path(policy_dir)
        manifest = json.loads((policy_dir / "manifest.json").read_text())
        if manifest.get("format") != "question_mark_policy_v2":
            raise ValueError(f"unsupported policy format {manifest.get('format')!r}")
        model = onnx.load(str(policy_dir / f"{manifest['matchups']['1v1']}.onnx"))
        self.controls = _control_table(model).to(device)            # [624, 8]
        self.net = OnnxTorch(model).to(device).eval()
        self.pad_locations = torch.tensor(manifest["pad_locations"], device=device)[:, :2]
        self.device = device
        self.action_offset = len(base_table)
        self.table = torch.cat((torch.tensor(base_table, dtype=torch.float32, device=device), self.controls))
        self.rows = torch.tensor([1], dtype=torch.int64, device=device)
        self._decide = torch.vmap(lambda p, s, b, pd, g: self.net(p, s, b, pd, g, self.rows))
        self._pad_order: torch.Tensor | None = None
        self._held: torch.Tensor | None = None        # [M, 2, 8] controls each car holds
        self._dodge: torch.Tensor | None = None       # [M, 2, 2] dodge direction
        self._was_flipping: torch.Tensor | None = None

    @staticmethod
    def extra_action_rows(policy_dir: str | Path) -> list[list[float]]:
        """The 624 controller rows to append to the env action table."""
        manifest = json.loads((Path(policy_dir) / "manifest.json").read_text())
        model = onnx.load(str(Path(policy_dir) / f"{manifest['matchups']['1v1']}.onnx"))
        return _control_table(model).tolist()

    def _ensure_state(self, m: int) -> None:
        if self._held is None or self._held.shape[0] != m:
            self._held = torch.zeros((m, 2, 8), device=self.device)
            self._dodge = torch.zeros((m, 2, 2), device=self.device)
            self._was_flipping = torch.zeros((m, 2), dtype=torch.bool, device=self.device)

    def tables(self, raw: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """qm_raw rows from blue's view [M, QM_DIM] -> players, state, ball, pads, game (batched)."""
        m = raw.shape[0]
        self._ensure_state(m)
        nb, nc = len(BALL_FIELDS), len(CAR_FIELDS)
        ball = raw[:, :nb]
        cars = raw[:, nb:nb + 2 * nc].reshape(m, 2, nc)            # car 0 blue, car 1 orange
        pads = raw[:, nb + 2 * nc:nb + 2 * nc + N_PADS * 5].reshape(m, N_PADS, 5)
        step = raw[:, -1]
        if self._pad_order is None:
            d = torch.cdist(self.pad_locations, pads[0, :, 3:5])
            self._pad_order = d.argmin(-1)
            if bool((d.min(-1).values > 5.0).any()) or self._pad_order.unique().numel() != N_PADS:
                raise ValueError("env boost pads do not match the layout the policy was trained on")
        pads = pads[:, self._pad_order]

        c = lambda name: cars[..., _C[name]]
        fwd = cars[..., [_C["basis_forward_x"], _C["basis_forward_y"], _C["basis_forward_z"]]]
        up = cars[..., [_C["basis_up_x"], _C["basis_up_y"], _C["basis_up_z"]]]
        pitch, yaw, roll, right = euler_from_basis(fwd, up)
        flipping = c("is_flipping") > 0.5
        started = flipping & ~self._was_flipping
        stick = torch.stack((-self._held[..., 2], self._held[..., 3] + self._held[..., 4]), -1)
        stick = torch.where(stick.abs() >= 0.5, stick.clamp(-1, 1), torch.zeros_like(stick))
        self._dodge = torch.where(started.unsqueeze(-1), stick, self._dodge)
        self._was_flipping = flipping
        on_ground = c("on_ground") > 0.5
        air_state = torch.full_like(c("on_ground"), 4.0)
        air_state = torch.where(c("is_jumping") > 0.5, torch.ones_like(air_state), air_state)
        air_state = torch.where(flipping, torch.full_like(air_state, 3.0), air_state)
        air_state = torch.where(on_ground, torch.zeros_like(air_state), air_state)
        demoed = c("demoed") > 0.5
        held = self._held
        team = torch.tensor([0.0, 1.0], device=self.device).expand(m, 2)
        hitbox = torch.tensor(OCTANE_HITBOX, device=self.device).expand(m, 2, 6)
        dodge_elapsed = torch.where(flipping | (c("has_flipped") > 0.5), c("flip_time"), torch.zeros_like(pitch))
        players2 = torch.cat([
            torch.ones_like(team).unsqueeze(-1), team.unsqueeze(-1),
            cars[..., 0:9],
            torch.stack((pitch, yaw, roll), -1), fwd, right, up,
            c("boost").unsqueeze(-1),
            torch.where(demoed, c("respawn_timer"), torch.full_like(pitch, -1.0)).unsqueeze(-1),
            c("is_supersonic").unsqueeze(-1), air_state.unsqueeze(-1),
            c("has_jumped").unsqueeze(-1), c("has_double_jumped").unsqueeze(-1), c("has_flipped").unsqueeze(-1),
            dodge_elapsed.unsqueeze(-1), self._dodge, hitbox, held, held,
            (1.25 - c("air_time_since_jump")).clamp_min(0.0).unsqueeze(-1),
        ], -1)                                                      # [M, 2, 56]
        torque = torch.stack((-self._dodge[..., 1], self._dodge[..., 0], torch.zeros_like(pitch)), -1)
        state2 = torch.cat([
            torch.ones_like(team).unsqueeze(-1),
            torch.stack([c(n) for n in ("has_jumped", "has_double_jumped", "has_flipped", "is_jumping",
                                        "is_flipping", "is_boosting", "on_ground", "jump_time", "air_time",
                                        "air_time_since_jump", "flip_time", "time_spent_boosting",
                                        "handbrake")], -1),
            held[..., 6:7], torque, held,
            demoed.float().unsqueeze(-1), c("respawn_timer").unsqueeze(-1), c("on_ground").unsqueeze(-1),
        ], -1)                                                      # [M, 2, 29]
        players = torch.zeros((m, 8, 56), device=self.device)
        state = torch.zeros((m, 8, 29), device=self.device)
        players[:, :2] = players2
        state[:, :2] = state2
        ball_t = torch.cat([torch.ones((m, 1), device=self.device), ball, torch.zeros((m, 3), device=self.device)], -1)
        active = pads[..., 1] > 0.5
        pads_t = torch.stack((torch.where(active, torch.zeros_like(pads[..., 0]), pads[..., 0]),
                              active.float(), (pads[..., 2] > 0.5).float()), -1)
        elapsed = step * TICKS / 120.0
        kickoff = (ball[:, 0:2].abs().amax(-1) < 1.0) & (ball[:, 3:6].norm(dim=-1) < 1.0)
        zeros = torch.zeros_like(elapsed)
        game = torch.stack((torch.where(kickoff, torch.full_like(elapsed, 2.0), torch.full_like(elapsed, 3.0)),
                            elapsed, (300.0 - elapsed).clamp_min(0.0), zeros, zeros, zeros, zeros), -1)
        return players, state, ball_t, pads_t, game

    @torch.no_grad()
    def decide(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (controls [M, 8], logits [M, 4992]) for the orange car."""
        decision, logits = self._decide(*self.tables(raw.float()))
        return decision[:, 0, 2:10], logits[:, 0]

    @torch.no_grad()
    def act_obs(self, obs: dict[str, torch.Tensor], lo: int, hi: int) -> torch.Tensor:
        controls, _ = self.decide(obs[QM_OUTPUT][lo:hi, 0])
        idx = (controls.unsqueeze(1) - self.controls.unsqueeze(0)).abs().sum(-1).argmin(-1)
        return idx + self.action_offset

    def observe(self, act_2d: torch.Tensor) -> None:
        """Record what both cars hold this step (indices into the env's full action table)."""
        self._ensure_state(act_2d.shape[0])
        self._held = self.table[act_2d.long()]

    def eval(self) -> "QmOpponent":
        return self

    def reset_where(self, done: torch.Tensor) -> None:
        if self._held is None:
            return
        keep = (~done.bool()).view(-1, 1, 1)
        self._held = self._held * keep
        self._dodge = self._dodge * keep
        self._was_flipping = self._was_flipping & keep.view(-1, 1)
