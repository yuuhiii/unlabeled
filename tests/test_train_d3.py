"""CPU tests for tools/train_d3_1v1.py rollout bootstrapping (no CUDA needed)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import torch

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_d3_1v1 as td  # noqa: E402

N = 3


def obs_for(step: int, salt: float = 0.0, *, legacy: bool = False) -> dict[str, torch.Tensor]:
    q = torch.full((N, 2, td.NEXTO_Q_DIM), float(step) + salt)
    q[:, 1] += 0.5
    q += torch.arange(N, dtype=torch.float32).view(N, 1, 1)
    pattern = torch.linspace(-1.0, 1.0, td.PACKED_KV_DIM)
    kvp = pattern.expand(N, 2, -1).clone() * (float(step) + salt + 1.0)
    kvp += torch.arange(N, dtype=torch.float32).view(N, 1, 1) * 0.125
    if legacy:
        from python.rl_arch import unpack_kv
        return {"q": q, "kv": unpack_kv(kvp)}
    return {"q": q, "kvp": kvp}


class FakeEnv:
    def __init__(self, truncate_at: dict[int, list[int]], *, legacy: bool = False) -> None:
        self.count = N
        self.collect_final_obs = True
        self.t = 0
        self.truncate_at = truncate_at
        self.legacy = legacy
        self.obs = obs_for(0, legacy=legacy)
        self.terminal_obs = obs_for(0, salt=100.0, legacy=legacy)

    def step(self, actions):
        self.t += 1
        trunc = torch.zeros(N, dtype=torch.uint8)
        for i in self.truncate_at.get(self.t, []):
            trunc[i] = 1
        self.terminal_obs = obs_for(self.t, salt=100.0, legacy=self.legacy)
        self.obs = obs_for(self.t, legacy=self.legacy)
        return NS(obs=self.obs, rewards=torch.zeros((N, 2)),
                  terminated=torch.zeros(N, dtype=torch.uint8), truncated=trunc)


class FakeModel:
    def eval(self):
        return self

    def value(self, obs):
        return obs["q"][:, 0] * 2.0

    def act_and_value(self, obs):
        v = self.value(obs)
        return torch.zeros(v.shape[0], dtype=torch.int64), torch.zeros_like(v), v


class FakeFastModel(FakeModel):
    """FakeModel with the critic-only packed value path used by the fast rollout."""

    def __init__(self):
        self.value_calls = 0
        self.forward_value_calls = 0
        self.value_shapes = []
        self.kvp_shapes = []

    def value(self, obs):
        self.value_calls += 1
        return super().value(obs)

    def forward_value(self, obs):
        self.forward_value_calls += 1
        self.value_shapes.append(tuple(obs["q"].shape))
        self.kvp_shapes.append(tuple(obs["kvp"].shape))
        return obs["q"][:, 0] * 2.0 + obs["kvp"][:, 0] * 7.0

    def act_and_value(self, obs):
        v = obs["q"][:, 0] * 2.0 + obs["kvp"][:, 0] * 7.0
        return torch.zeros(v.shape[0], dtype=torch.int64), torch.zeros_like(v), v


def fast_reference_value(obs: dict[str, torch.Tensor]) -> torch.Tensor:
    seat = td._seat_obs(obs)
    kvp = seat["kvp"] if "kvp" in seat else td.pack_kv(seat["kv"])
    return seat["q"][:, 0] * 2.0 + kvp[:, 0] * 7.0


class NoTerminalEnv(FakeEnv):
    def step(self, actions):
        out = super().step(actions)
        self.terminal_obs = None
        return out


class DropTerminalKeysEnv(FakeEnv):
    def __init__(self, truncate_at, keep, *, legacy: bool = False):
        super().__init__(truncate_at, legacy=legacy)
        self.keep = keep

    def step(self, actions):
        out = super().step(actions)
        full = obs_for(self.t, salt=100.0, legacy=self.legacy)
        self.terminal_obs = {k: full[k] for k in self.keep}
        return out


class RolloutBootstrapTest(unittest.TestCase):
    def test_next_values_match_reference_three_forward_rule(self):
        t_steps = 5
        model = FakeModel()
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                env = FakeEnv({2: [1], 5: [0, 2]}, legacy=legacy)
                buf = td.RolloutStorage(t_steps, N, torch.device("cpu"))
                td.collect_rollout_fast(env, model, buf, None)
                for t in range(t_steps):
                    v_next = model.value(td._seat_obs(obs_for(t + 1, legacy=legacy))).reshape(N, 2)
                    v_term = model.value(td._seat_obs(obs_for(t + 1, 100.0, legacy=legacy))).reshape(N, 2)
                    trunc = buf.truncated[t].bool().unsqueeze(-1)
                    expected = torch.where(trunc, v_term, v_next)
                    torch.testing.assert_close(buf.next_values[t], expected)
                self.assertEqual(int(buf.truncated.sum()), 3)

    def test_rollout_stores_packed_obs_fp16_for_native_and_legacy(self):
        t_steps = 4
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                buf = td.RolloutStorage(t_steps, N, torch.device("cpu"))
                self.assertEqual(buf.kvp.dtype, td.OBS_DTYPE)
                self.assertEqual(buf.q.dtype, td.OBS_DTYPE)
                td.collect_rollout_fast(FakeEnv({}, legacy=legacy), FakeModel(), buf, None)
                for t in range(t_steps):
                    ref = obs_for(t)
                    torch.testing.assert_close(buf.q[t], ref["q"].to(td.OBS_DTYPE), atol=0, rtol=0)
                    torch.testing.assert_close(buf.kvp[t], ref["kvp"].to(td.OBS_DTYPE), atol=0, rtol=0)

    def test_fast_critic_only_path_matches_reference(self):
        t_steps = 5
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                env = FakeEnv({2: [1], 5: [0, 2]}, legacy=legacy)
                model = FakeFastModel()
                buf = td.RolloutStorage(t_steps, N, torch.device("cpu"))
                td.collect_rollout_fast(env, model, buf, None)
                self.assertEqual(model.value_calls, 0)
                self.assertEqual(model.forward_value_calls, t_steps + 1)
                self.assertTrue(all(shape[-1] == td.PACKED_KV_DIM for shape in model.kvp_shapes))
                for t in range(t_steps):
                    v_next = fast_reference_value(obs_for(t + 1, legacy=legacy)).reshape(N, 2)
                    v_term = fast_reference_value(
                        obs_for(t + 1, 100.0, legacy=legacy)
                    ).reshape(N, 2)
                    trunc = buf.truncated[t].bool().unsqueeze(-1)
                    expected = torch.where(trunc, v_term, v_next)
                    torch.testing.assert_close(buf.next_values[t], expected)
                    torch.testing.assert_close(buf.terminal_covered[t], trunc.expand(N, 2))
                self.assertEqual(int(buf.truncated.sum()), 3)
                self.assertEqual(int(buf.terminal_overflow), 0)

    def test_fixed_capacity_overflow_falls_back_to_shifted_value(self):
        old_cap = td.TERMINAL_BOOTSTRAP_CAP
        td.TERMINAL_BOOTSTRAP_CAP = 2
        t_steps = 4
        try:
            for legacy in (False, True):
                with self.subTest(legacy=legacy):
                    # both seats of 2 arenas = 4 truncated rows > K=2
                    env = FakeEnv({1: [0, 2]}, legacy=legacy)
                    model = FakeFastModel()
                    buf = td.RolloutStorage(t_steps, N, torch.device("cpu"))
                    td.collect_rollout_fast(env, model, buf, None)
                    self.assertEqual(int(buf.terminal_covered.sum()), 2)
                    self.assertEqual(int(buf.terminal_overflow), 2)
                    trunc = buf.truncated.bool().unsqueeze(-1)
                    self.assertTrue(bool((buf.terminal_covered <= trunc).all()))
                    self.assertEqual(model.value_shapes[1], (2, td.NEXTO_Q_DIM))
                    self.assertEqual(model.kvp_shapes[1], (2, td.PACKED_KV_DIM))
                    for t in range(t_steps):
                        v_next = fast_reference_value(
                            obs_for(t + 1, legacy=legacy)
                        ).reshape(N, 2)
                        v_term = fast_reference_value(
                            obs_for(t + 1, 100.0, legacy=legacy)
                        ).reshape(N, 2)
                        covered = buf.terminal_covered[t]
                        expected = torch.where(trunc[t] & covered, v_term, v_next)
                        torch.testing.assert_close(buf.next_values[t], expected)
                        # Overflow rows (truncated but uncovered) take shifted.
                        overflow = trunc[t] & ~covered
                        if bool(overflow.any()):
                            torch.testing.assert_close(buf.next_values[t][overflow], v_next[overflow])
        finally:
            td.TERMINAL_BOOTSTRAP_CAP = old_cap

    def test_collect_final_false_and_missing_terminal_use_shifted(self):
        t_steps = 3
        for legacy in (False, True):
            kv_key = "kv" if legacy else "kvp"
            with self.subTest(legacy=legacy):
                expected = torch.stack([
                    fast_reference_value(
                        td._rounded(obs_for(t + 1, legacy=legacy))
                    ).reshape(N, 2)
                    for t in range(t_steps)
                ])
                for collect_final, missing in ((False, False), (True, True)):
                    env = NoTerminalEnv({1: [0]}) if missing else FakeEnv({1: [0]})
                    env.collect_final_obs = collect_final
                    model = FakeFastModel()
                    buf = td.RolloutStorage(t_steps, N, torch.device("cpu"))
                    td.collect_rollout_fast(env, model, buf, None)
                    torch.testing.assert_close(buf.next_values, expected)
                    self.assertEqual(int(buf.terminal_covered.sum()), 0)
                    self.assertEqual(int(buf.terminal_overflow), 0)
                for keep in ((), ("q",), (kv_key,)):
                    env = DropTerminalKeysEnv({1: [0]}, keep, legacy=legacy)
                    model = FakeFastModel()
                    buf = td.RolloutStorage(t_steps, N, torch.device("cpu"))
                    td.collect_rollout_fast(env, model, buf, None)
                    torch.testing.assert_close(buf.next_values, expected)
                    self.assertEqual(int(buf.terminal_covered.sum()), 0)
                    self.assertEqual(int(buf.terminal_overflow), 0)
                for keep_key, drop_key in (("q", kv_key), (kv_key, "q")):
                    env = DropTerminalKeysEnv({1: [0]}, (keep_key,))
                    out_full = obs_for(0, salt=100.0, legacy=legacy)
                    env.terminal_obs = {keep_key: out_full[keep_key], drop_key: None}
                    model = FakeFastModel()
                    buf = td.RolloutStorage(t_steps, N, torch.device("cpu"))

                    def step(actions, env=env, out_full=out_full, drop_key=drop_key):
                        out = FakeEnv.step(env, actions)
                        env.terminal_obs = {keep_key: out_full[keep_key], drop_key: None}
                        return out

                    env.step = step
                    td.collect_rollout_fast(env, model, buf, None)
                    torch.testing.assert_close(buf.next_values, expected)
                self.assertEqual(int(buf.terminal_covered.sum()), 0)
                self.assertEqual(int(buf.terminal_overflow), 0)

    def test_packed_and_legacy_obs_with_state_and_qm_outputs(self):
        t_steps = 4

        class AppendedEnv(FakeEnv):
            def _aug(self, obs, salt):
                kvp = obs["kvp"] if "kvp" in obs else td.pack_kv(obs["kv"])
                return {
                    **obs,
                    "state": obs["q"][..., :4].clone() + salt,
                    "qm_raw": kvp[..., :4].clone() + salt,
                }

            def __init__(self, truncate_at, *, legacy=False):
                super().__init__(truncate_at, legacy=legacy)
                self.obs = self._aug(self.obs, 0.0)
                self.terminal_obs = self._aug(self.terminal_obs, 100.0)

            def step(self, actions):
                out = super().step(actions)
                self.obs = self._aug(self.obs, 0.0)
                self.terminal_obs = self._aug(self.terminal_obs, 100.0)
                out.obs = self.obs
                return out

        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                env = AppendedEnv({2: [1], 3: [0, 2]}, legacy=legacy)
                self.assertIn("state", env.obs)
                self.assertIn("qm_raw", env.terminal_obs)
                model = FakeFastModel()
                buf = td.RolloutStorage(t_steps, N, torch.device("cpu"))
                td.collect_rollout_fast(env, model, buf, None)
                self.assertEqual(model.value_calls, 0)
                self.assertEqual(model.forward_value_calls, t_steps + 1)
                self.assertTrue(all(s[-1] == td.PACKED_KV_DIM for s in model.kvp_shapes))
                for t in range(t_steps):
                    v_next = fast_reference_value(
                        td._rounded(obs_for(t + 1, legacy=legacy))
                    ).reshape(N, 2)
                    v_term = fast_reference_value(
                        obs_for(t + 1, 100.0, legacy=legacy)
                    ).reshape(N, 2)
                    trunc = buf.truncated[t].bool().unsqueeze(-1)
                    expected = torch.where(trunc, v_term, v_next)
                    torch.testing.assert_close(buf.next_values[t], expected)
                    torch.testing.assert_close(buf.terminal_covered[t], trunc.expand(N, 2))
                self.assertEqual(int(buf.truncated.sum()), 3)
                self.assertEqual(int(buf.terminal_overflow), 0)


class ValueForwardTest(unittest.TestCase):
    def test_forward_value_matches_value_for_shared_and_split_critic(self):
        torch.manual_seed(0)
        q = torch.randn(4, td.NEXTO_Q_DIM)
        kv = torch.randn(4, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM)
        for critic_d_model in (0, 64):
            net = td.StrikerNet(
                d_model=32, d_pad=16, n_blocks=1, critic_d_model=critic_d_model, critic_blocks=1
            ).eval()
            full = {"q": q, "kv": kv}
            expected = net.value(full)
            torch.testing.assert_close(net.forward_value(full), expected)
            packed = {"q": q, "kvp": td.pack_kv(kv)}
            torch.testing.assert_close(net.forward_value(packed), expected)



class GoalEnv(FakeEnv):
    """Arena 0: ball in orange's half then a goal (blue scores); arena 1: blue's half then a goal."""

    def _with_state(self, obs):
        state = torch.zeros((N, 2, 4))
        state[0, :, 1], state[1, :, 1] = 5000.0, -5000.0
        return {**obs, "state": state}

    def __init__(self):
        super().__init__({})
        self.obs = self._with_state(self.obs)

    def step(self, actions):
        out = super().step(actions)
        self.obs = self._with_state(self.obs)
        term = torch.zeros(N, dtype=torch.uint8)
        if self.t == 2:
            term[0] = term[1] = 1
        return NS(obs=self.obs, rewards=out.rewards, terminated=term, truncated=out.truncated)


class LiveGoalTest(unittest.TestCase):
    def test_rollout_records_scoring_side_and_counts_per_group(self):
        buf = td.RolloutStorage(3, N, torch.device("cpu"))
        td.collect_rollout_fast(GoalEnv(), FakeModel(), buf, None)
        self.assertEqual(buf.goal_side[1, :2].tolist(), [1, -1])
        self.assertEqual(int(buf.goal_side.abs().sum()), 2)
        live = td.live_goal_counts(buf.goal_side, {"nexto": (0, 1), "qm": (1, 2), "pool": (2, 2)})
        self.assertEqual(live["live_for_vs_nexto"], 1.0)
        self.assertEqual(live["live_share_vs_nexto"], 1.0)
        self.assertEqual(live["live_against_vs_qm"], 1.0)
        self.assertEqual(live["live_share_vs_qm"], 0.0)
        self.assertNotIn("live_for_vs_pool", live)


class InPlaceStateEnv(FakeEnv):
    """Like the real simulator: every step rewrites one persistent state buffer in place."""

    def __init__(self):
        super().__init__({})
        self.state = torch.zeros((N, 2, 4))
        self.obs = {**self.obs, "state": self.state}

    def step(self, actions):
        out = super().step(actions)
        self.state.add_(1.0)
        self.obs = {**self.obs, "state": self.state}
        done = torch.zeros(N, dtype=torch.uint8)
        return NS(obs=self.obs, rewards=out.rewards, terminated=done, truncated=out.truncated, done=done)


class RecordingSlide:
    def __init__(self):
        self.seen = []

    def bonus(self, actions, prev, cur, done):
        self.seen.append((prev[0, 0, 0].item(), cur[0, 0, 0].item()))
        return torch.zeros(actions.shape)


class SlideStateTest(unittest.TestCase):
    def test_bonus_sees_the_state_before_the_step_not_the_live_buffer(self):
        slide = RecordingSlide()
        td.collect_rollout_fast(InPlaceStateEnv(), FakeModel(), td.RolloutStorage(3, N, torch.device("cpu")),
                                None, slide=slide)
        self.assertEqual(slide.seen, [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)])


class CudaGraphFlagTest(unittest.TestCase):
    def test_on_by_default_and_can_be_disabled(self):
        self.assertTrue(td.parse_args([]).cudagraphs)
        self.assertFalse(td.parse_args(["--no-cudagraphs"]).cudagraphs)


class HighVramFlagTest(unittest.TestCase):
    def test_presets_and_explicit_override(self):
        a = td.parse_args([])
        self.assertEqual((a.rollout_steps, a.pool_size), (32, 8))
        self.assertEqual(a.obs_profile, "auto")
        b = td.parse_args(["--high-vram"])
        self.assertEqual((b.rollout_steps, b.pool_size), (64, 32))
        c = td.parse_args(["--high-vram", "--rollout-steps", "48"])
        self.assertEqual((c.rollout_steps, c.pool_size), (48, 32))
        self.assertEqual(td.parse_args(["--obs-profile", "nexto"]).obs_profile, "nexto")
        self.assertEqual(td.parse_args(["--obs-profile", "nexto_packed"]).obs_profile, "nexto_packed")


class PackedObsHelpersTest(unittest.TestCase):
    def test_obs_kvp_returns_native_view_and_packs_legacy(self):
        native = obs_for(3)
        self.assertIs(td._obs_kvp(native), native["kvp"])
        legacy = obs_for(3, legacy=True)
        torch.testing.assert_close(td._obs_kvp(legacy), native["kvp"], atol=0, rtol=0)

    def test_seat_obs_accepts_packed_and_legacy_obs(self):
        native = obs_for(2)
        seat = td._seat_obs(native)
        self.assertEqual(set(seat), {"q", "kvp"})
        self.assertEqual(tuple(seat["kvp"].shape), (N * 2, td.PACKED_KV_DIM))
        torch.testing.assert_close(seat["kvp"], native["kvp"].reshape(N * 2, -1))
        legacy = obs_for(2, legacy=True)
        old = td._seat_obs(legacy)
        self.assertEqual(set(old), {"q", "kv"})
        self.assertEqual(tuple(old["kv"].shape), (N * 2, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM))
        torch.testing.assert_close(td.pack_kv(old["kv"]), seat["kvp"], atol=0, rtol=0)

    def test_extract_kinematics_matches_for_packed_and_full_kv(self):
        torch.manual_seed(7)
        q = torch.randn(N, 2, td.NEXTO_Q_DIM)
        q[..., 20] = torch.rand(N, 2)
        kv = torch.randn(N, 2, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM)
        packed = td._extract_nexto_kinematics(q, td.pack_kv(kv))
        full = td._extract_nexto_kinematics(q, kv)
        for a, b in zip(packed, full):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_snapshot_actor_reads_packed_or_full_kv(self):
        q = torch.randn(6, td.NEXTO_Q_DIM)
        kv = torch.randn(6, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM)
        kvp = td.pack_kv(kv)

        class Recorder:
            def __init__(self) -> None:
                self.obs = None

            def act_and_value(self, obs):
                self.obs = obs
                b = obs["q"].shape[0]
                return torch.zeros(b, dtype=torch.int64), None, None

        for kv_in, key in ((kvp, "kvp"), (kv, "kv")):
            rec = Recorder()
            with torch.no_grad():
                td.SnapshotActor(rec, None).act(q, kv_in)
            self.assertEqual(set(rec.obs), {"q", key})
            expected = (6, td.PACKED_KV_DIM) if key == "kvp" else (6, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM)
            self.assertEqual(tuple(rec.obs[key].shape), expected)

    def test_nexto_opponent_unpacks_packed_obs_for_torchscript(self):
        torch.manual_seed(12)
        from python.rl_arch import PAD_FIELDS
        q = torch.randn(5, td.NEXTO_Q_DIM)
        kv = torch.zeros(5, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM)
        kv[:, :3] = torch.randn(5, 3, td.NEXTO_KV_DIM)
        kv[:, 3:, 4] = 1.0
        for field in PAD_FIELDS:
            kv[:, 3:, field] = torch.randn(5, 34)
        kvp = td.pack_kv(kv)
        seen: dict[str, torch.Tensor] = {}

        class Actor:
            def __call__(self, inputs):
                q_in, kv_in, _mask = inputs
                seen["q"], seen["kv"] = q_in, kv_in
                return torch.zeros(q_in.shape[0], 90), None

        opp = td.NextoOpponent.__new__(td.NextoOpponent)
        opp.actor = Actor()
        opp.deterministic = True
        acts = opp.act(q, kvp)
        self.assertEqual(acts.shape, (5,))
        self.assertEqual(tuple(seen["kv"].shape), (5, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM))
        torch.testing.assert_close(seen["kv"], kv, atol=0, rtol=0)


class ProfileRolloutTest(unittest.TestCase):
    def test_copy_rollout_obs_handles_native_packed_and_legacy(self):
        import profile_rollout as pr

        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                buf = td.RolloutStorage(1, N, torch.device("cpu"))
                pr._copy_rollout_obs(buf, 0, obs_for(5, legacy=legacy))
                ref = obs_for(5)
                torch.testing.assert_close(buf.q[0], ref["q"].to(td.OBS_DTYPE), atol=0, rtol=0)
                torch.testing.assert_close(buf.kvp[0], ref["kvp"].to(td.OBS_DTYPE), atol=0, rtol=0)

    def test_packed_train_batch_feeds_striker_net(self):
        import profile_rollout as pr

        torch.manual_seed(13)
        q, kvp, act = pr._packed_train_batch(8, "cpu")
        self.assertEqual(tuple(q.shape), (8, td.NEXTO_Q_DIM))
        self.assertEqual(tuple(kvp.shape), (8, td.PACKED_KV_DIM))
        self.assertEqual(tuple(act.shape), (8,))
        self.assertTrue(bool((kvp[:, 0] == 1.0).all()))
        model = td.StrikerNet(d_model=32, d_pad=16, n_blocks=1)
        logp, ent, val = model.evaluate_actions_and_value({"q": q, "kvp": kvp}, act)
        self.assertEqual(tuple(logp.shape), (8,))
        self.assertEqual(tuple(val.shape), (8,))
        self.assertTrue(bool(torch.isfinite(logp).all() and torch.isfinite(ent).all() and torch.isfinite(val).all()))


class ProfileObsSelectionTest(unittest.TestCase):
    def test_resolve_auto_prefers_packed_when_schema_provides_it(self):
        from python import d3_dribble_profile as d3p
        from python.rl_schema import make_obs_profile

        try:
            make_obs_profile("nexto_packed")
        except ValueError:
            available = False
        else:
            available = True
        self.assertEqual(d3p.resolve_obs_profile("auto"), "nexto_packed" if available else "nexto")
        self.assertEqual(d3p.resolve_obs_profile("nexto"), "nexto")
        if available:
            self.assertEqual(d3p.resolve_obs_profile("nexto_packed"), "nexto_packed")
            for with_state, names in ((False, ["q", "kvp"]), (True, ["q", "kvp", "state"])):
                profile = td.build_d3_profile(
                    count=2, rollout_steps=2, updates=1, soccar_dir="unused", with_state=with_state
                )
                obs = profile.to_dict()["observation"]
                self.assertEqual(obs["profile"], "custom")
                self.assertEqual([o["name"] for o in obs["obs_spec"]["outputs"]], names)
        else:
            with self.assertRaises(ValueError):
                d3p.resolve_obs_profile("nexto_packed")

    def test_legacy_nexto_profile_is_unchanged(self):
        profile = td.build_d3_profile(
            count=2, rollout_steps=2, updates=1, soccar_dir="unused", obs_profile="nexto"
        )
        self.assertEqual(profile.to_dict()["observation"], {"profile": "nexto", "obs_spec": None})
        state = td.build_d3_profile(
            count=2, rollout_steps=2, updates=1, soccar_dir="unused",
            with_state=True, obs_profile="nexto",
        )
        names = [o["name"] for o in state.to_dict()["observation"]["obs_spec"]["outputs"]]
        self.assertEqual(names, ["q", "kv", "state"])

    def test_packed_branch_appends_state_on_packed_spec(self):
        from python import d3_dribble_profile as d3p
        from python.rewards import with_state_output
        from python.rl_schema import make_obs_profile

        try:
            make_obs_profile("nexto_packed")
        except ValueError:
            pass
        else:
            self.skipTest("real nexto_packed schema is present")
        real_make = d3p.make_obs_profile
        seen: list[str] = []

        def stub(name: str) -> dict:
            seen.append(name)
            return real_make("nexto") if name == "nexto_packed" else real_make(name)

        # Stub the missing engine schema: the branch must still ask for the
        # packed spec first, then append the state output onto that spec.
        with mock.patch.object(d3p, "make_obs_profile", side_effect=stub):
            profile = td.build_d3_profile(
                count=2, rollout_steps=2, updates=1, soccar_dir="unused",
                with_state=True, obs_profile="nexto_packed",
            )
        self.assertEqual(seen[0], "nexto_packed")
        obs = profile.to_dict()["observation"]
        self.assertEqual(obs["profile"], "custom")
        self.assertEqual([o["name"] for o in obs["obs_spec"]["outputs"]], ["q", "kv", "state"])
        self.assertEqual(obs["obs_spec"], with_state_output(real_make("nexto")))


class OpponentMaskTest(unittest.TestCase):
    def test_exclude_orange_drops_only_opponent_seats(self):
        buf = td.RolloutStorage(3, 4, torch.device("cpu"))
        buf.exclude_orange(2)
        keep = torch.zeros(3 * 4 * 2, dtype=torch.bool)
        keep[buf.valid_idx] = True
        keep = keep.view(3, 4, 2)
        self.assertFalse(bool(keep[:, :2, 1].any()))
        self.assertTrue(bool(keep[:, :2, 0].all()) and bool(keep[:, 2:, :].all()))
        self.assertEqual(int(buf.valid_idx.numel()), 3 * (4 * 2 - 2))

    def test_ppo_update_trains_on_valid_samples_only(self):
        torch.manual_seed(0)
        buf = td.RolloutStorage(4, 8, torch.device("cpu"))
        for name in ("q", "kvp", "logp", "values", "rewards", "next_values"):
            getattr(buf, name).normal_()
        buf.actions.random_(0, 90)
        buf.terminated.zero_()
        buf.truncated.zero_()
        buf.exclude_orange(4)
        model = td.StrikerNet()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        stats = td.ppo_update_fast(model, opt, buf, epochs=1, minibatch_size=16, gamma=0.99, lam=0.95,
                                   clip_eps=0.2, vf_coef=0.5, ent_coef=0.01, grad_clip=0.5, amp_dtype=None)
        self.assertTrue(all(torch.isfinite(torch.tensor(stats))))

    def test_advantage_filter_trains_on_the_kept_valid_rows(self):
        torch.manual_seed(0)
        buf = td.RolloutStorage(4, 8, torch.device("cpu"))
        for name in ("q", "kvp", "logp", "values", "rewards", "next_values"):
            getattr(buf, name).normal_()
        buf.actions.random_(0, 90)
        buf.terminated.zero_()
        buf.truncated.zero_()
        buf.exclude_orange(4)
        rows = td.AdvantageFilter(0.3)
        kept = td.AdvantageFilter(0.3).select(
            td.compute_gae(buf.rewards, buf.values, buf.terminated, buf.truncated, buf.next_values,
                           gamma=0.99, lam=0.95)[0].reshape(-1), buf.valid_idx, 8)
        model = td.StrikerNet()
        seen = []
        loss = td.ppo_minibatch_loss
        with mock.patch.object(td, "ppo_minibatch_loss",
                               side_effect=lambda *a: (seen.append(a[7]), loss(*a))[1]):
            td.ppo_update_fast(model, torch.optim.AdamW(model.parameters(), lr=1e-3), buf, epochs=1,
                               minibatch_size=8, gamma=0.99, lam=0.95, clip_eps=0.2, vf_coef=0.5,
                               ent_coef=0.01, grad_clip=0.5, amp_dtype=None, adv_filter=rows)
        self.assertLess(rows.kept_share, 1.0)
        self.assertEqual(len(seen), kept.numel() // 8)
        self.assertTrue(set(torch.cat(seen).tolist()) <= set(kept.tolist()))


class FakeSnapshotModel(FakeModel):
    def __init__(self):
        self.actor_logits_calls = 0
        self.act_and_value_calls = 0
        self.last_packed = False
        self.last_kvp = None

    def actor_logits(self, obs):
        self.actor_logits_calls += 1
        self.last_packed = (
            "kvp" in obs
            and tuple(obs["q"].shape[1:]) == (td.NEXTO_Q_DIM,)
            and tuple(obs["kvp"].shape[1:]) == (td.PACKED_KV_DIM,)
        )
        self.last_kvp = obs["kvp"].clone() if "kvp" in obs else None
        return torch.zeros(obs["q"].shape[0], td.ACTION_DIM_90)

    def act_and_value(self, obs):
        self.act_and_value_calls += 1
        v = self.value(obs)
        return torch.zeros(v.shape[0], dtype=torch.int64), torch.zeros_like(v), v


class SnapshotActorTest(unittest.TestCase):
    def test_compiled_ready_packed_actor_logits_path_avoids_full_forward(self):
        q = torch.zeros(5, td.NEXTO_Q_DIM)
        kv = torch.zeros(5, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM)
        kvp = td.pack_kv(kv)
        for kv_in in (kv, kvp):
            with self.subTest(kv_input="packed" if kv_in.shape[-1] == td.PACKED_KV_DIM else "full"):
                model = FakeSnapshotModel()
                actor = td.SnapshotActor(model, None, compile=False)
                pack_calls = []
                original_pack = td.pack_kv

                def tracking_pack(t):
                    pack_calls.append(tuple(t.shape))
                    return original_pack(t)

                td.pack_kv = tracking_pack
                try:
                    actions = actor.act(q, kv_in)
                finally:
                    td.pack_kv = original_pack
                self.assertEqual(model.actor_logits_calls, 1)
                self.assertEqual(model.act_and_value_calls, 0)
                self.assertTrue(model.last_packed)
                self.assertTrue(torch.equal(model.last_kvp, kvp))
                self.assertEqual(pack_calls, [] if kv_in.shape[-1] == td.PACKED_KV_DIM else [(5, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM)])
                self.assertTrue(bool(((actions >= 0) & (actions < td.ACTION_DIM_90)).all()))

    def test_fallback_without_actor_logits_uses_existing_full_forward(self):
        model = FakeModel()
        actor = td.SnapshotActor(model, None, compile=True)
        q = torch.zeros(3, td.NEXTO_Q_DIM)
        kv = torch.zeros(3, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM)
        actions = actor.act(q, kv)
        self.assertEqual(tuple(actions.shape), (3,))
        self.assertTrue(bool((actions == 0).all()))

    def test_snapshot_and_act_only_match_act_and_value_same_rng_and_deterministic(self):
        torch.manual_seed(1)
        net = td.StrikerNet(
            d_model=32, d_pad=16, n_blocks=1, critic_d_model=64, critic_blocks=1
        ).eval()
        q = torch.randn(6, td.NEXTO_Q_DIM)
        kv = torch.randn(6, td.NEXTO_KV_TOKENS, td.NEXTO_KV_DIM)
        full = {"q": q, "kv": kv}
        packed = {"q": q, "kvp": td.pack_kv(kv)}
        torch.manual_seed(123)
        expected = net.act_and_value(full)[0]
        state_full = torch.get_rng_state().clone()
        actor = td.SnapshotActor(net, None, compile=False)
        torch.manual_seed(123)
        got = actor.act(q, kv)
        self.assertTrue(torch.equal(got, expected))
        self.assertTrue(torch.equal(torch.get_rng_state(), state_full))
        torch.manual_seed(123)
        got_packed_input = actor.act(q, td.pack_kv(kv))
        self.assertTrue(torch.equal(got_packed_input, expected))
        self.assertTrue(torch.equal(torch.get_rng_state(), state_full))
        torch.manual_seed(123)
        got_only = net.act_only(packed)
        self.assertTrue(torch.equal(got_only, expected))
        torch.testing.assert_close(
            net.actor_logits(packed), net.forward_all(full)[0]
        )
        self.assertTrue(torch.equal(
            net.act_only(packed, deterministic=True),
            net.act_and_value(full, deterministic=True)[0],
        ))
        eager_compiled = torch.compile(net.actor_logits, dynamic=False, backend="eager")
        torch.testing.assert_close(eager_compiled(packed), net.actor_logits(packed))


if __name__ == "__main__":
    unittest.main()
