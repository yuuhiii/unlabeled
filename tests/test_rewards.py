"""CPU tests for the Python reward stack (synthetic state tensors, no simulator)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.rewards import REWARDS, RewardContext, RewardStack  # noqa: E402
from python.rewards.state import (  # noqa: E402
    EVENT_OFFSET, OPP_OFFSET, SELF_OFFSET, STATE_DIM, with_state_output,
)


def blank(n: int = 1) -> torch.Tensor:
    s = torch.zeros(n, 2, STATE_DIM)
    s[..., SELF_OFFSET + 11] = 1.0  # up = +z
    s[..., OPP_OFFSET + 11] = 1.0
    s[..., EVENT_OFFSET + 1] = 5.0  # no touch this step
    return s


def ctx(prev: torch.Tensor, cur: torch.Tensor, term: bool = False) -> RewardContext:
    n = cur.shape[0]
    return RewardContext(prev, cur, torch.full((n,), term), torch.zeros(n, dtype=torch.bool))


class LibraryTest(unittest.TestCase):
    def test_every_reward_runs_and_is_finite(self):
        c = ctx(blank(4), blank(4) + torch.randn(4, 2, STATE_DIM) * 0.1)
        for name, fn in REWARDS.items():
            out = fn(c).float()
            self.assertEqual(tuple(out.shape), (4, 2), name)
            self.assertTrue(bool(torch.isfinite(out).all()), name)
        self.assertGreaterEqual(len(REWARDS), 50)

    def test_velocity_player_to_ball(self):
        cur = blank()
        cur[0, 0, 1] = 1000.0                   # ball y (seat 0 view)
        cur[0, 0, SELF_OFFSET + 4] = 2300.0     # car vel y toward ball
        cur[0, 1, 1] = -1000.0                  # seat 1: ball behind
        cur[0, 1, SELF_OFFSET + 4] = 1150.0
        r = REWARDS["velocity_player_to_ball"](ctx(blank(), cur))
        torch.testing.assert_close(r, torch.tensor([[1.0, -0.5]]))

    def test_goal_sign_follows_mirrored_ball(self):
        cur = blank()
        cur[0, 0, 1] = 5200.0    # blue view: ball in opponent net
        cur[0, 1, 1] = -5200.0   # orange view (mirrored): in own net
        r = REWARDS["goal"](ctx(blank(), cur, term=True))
        torch.testing.assert_close(r, torch.tensor([[1.0, -1.0]]))
        r0 = REWARDS["goal"](ctx(blank(), cur, term=False))
        torch.testing.assert_close(r0, torch.zeros(1, 2))

    def test_touch_goes_to_nearest_car(self):
        cur = blank()
        cur[..., EVENT_OFFSET + 1] = 0.0           # someone touched
        cur[0, :, 1] = 200.0                       # ball 200 uu ahead of self (both seats)
        cur[0, 0, OPP_OFFSET + 1] = 2000.0         # seat 0's opponent far away
        cur[0, 1, OPP_OFFSET + 1] = 0.0
        cur[0, 1, SELF_OFFSET + 1] = -2000.0       # seat 1 is the far car
        r = REWARDS["touch"](ctx(blank(), cur))
        torch.testing.assert_close(r, torch.tensor([[1.0, 0.0]]))

    def test_save_needs_on_target_ball_and_redirect(self):
        prev, cur = blank(), blank()
        prev[0, 0, 1], prev[0, 0, 4] = -4000.0, -3000.0   # heading into own net
        cur[0, 0, 1], cur[0, 0, 4] = -4100.0, 2000.0      # cleared
        cur[0, 0, SELF_OFFSET + 1] = -4250.0
        cur[..., EVENT_OFFSET + 1] = 0.0
        cur[0, 0, OPP_OFFSET + 1] = 3000.0
        r = REWARDS["save"](ctx(prev, cur))
        self.assertEqual(float(r[0, 0]), 1.0)


class StackTest(unittest.TestCase):
    def _stack(self, terms, **extra):
        return RewardStack({"term": terms, **extra})

    def test_weighted_sum_and_breakdown(self):
        s = self._stack([{"reward": "constant", "weight": 2.0},
                         {"reward": "constant", "label": "c2", "weight": -0.5}])
        r = s(ctx(blank(3), blank(3)))
        torch.testing.assert_close(r, torch.full((3, 2), 1.5))
        self.assertEqual(s.pop_breakdown(), {"constant": 2.0, "c2": -0.5})
        self.assertEqual(s.pop_breakdown(), {})

    def test_wraps(self):
        cur = blank()
        cur[0, 0, SELF_OFFSET + 16] = 1.0   # seat 0 on ground, seat 1 airborne
        s = self._stack([
            {"reward": "constant", "label": "air", "wrap": [{"op": "when", "cond": "airborne"}]},
            {"reward": "constant", "label": "gnd", "wrap": [{"op": "unless", "cond": "airborne"},
                                                            {"op": "scale", "k": 3.0}]},
        ])
        raw = s.raw_values(ctx(blank(), cur))
        torch.testing.assert_close(raw[0], torch.tensor([[0.0, 1.0]]))
        torch.testing.assert_close(raw[1], torch.tensor([[3.0, 0.0]]))

    def test_zero_sum_and_potential(self):
        prev, cur = blank(), blank()
        cur[0, 0, 1], cur[0, 1, 1] = 2560.0, -2560.0      # ball_y: +0.5 / -0.5
        s = self._stack([
            {"reward": "ball_y", "label": "zs", "wrap": [{"op": "zero_sum"}]},
            {"reward": "ball_y", "label": "pot", "potential": 1.0},
        ])
        raw = s.raw_values(ctx(prev, cur))
        torch.testing.assert_close(raw[0], torch.tensor([[1.0, -1.0]]))
        torch.testing.assert_close(raw[1], torch.tensor([[0.5, -0.5]]))  # phi(prev)=0

    def test_stage_overrides_and_validation(self):
        s = self._stack([{"reward": "constant", "weight": 1.0}],
                        stage={"late": {"constant": 4.0}})
        self.assertTrue(s.set_stage("late"))
        self.assertFalse(s.set_stage("nope"))
        torch.testing.assert_close(s(ctx(blank(), blank())), torch.full((1, 2), 4.0))
        with self.assertRaises(ValueError):
            self._stack([{"reward": "constant"}], stage={"x": {"missing": 1.0}})
        with self.assertRaises(KeyError):
            self._stack([{"reward": "no_such_reward"}])
        with self.assertRaises(ValueError):
            self._stack([{"reward": "constant"}, {"reward": "constant"}])

    def test_step_matches_call(self):
        s = RewardStack.from_toml(ROOT / "configs" / "rewards_d3.toml")
        prev, cur = blank(6), blank(6) + torch.randn(6, 2, STATE_DIM) * 50
        term, trunc = torch.tensor([1, 0, 0, 1, 0, 0]), torch.zeros(6, dtype=torch.bool)
        a = s(RewardContext(prev, cur, term, trunc))
        b = s.step(prev, cur, term, trunc)
        torch.testing.assert_close(a, b)

    def test_pruned_matches_full_evaluation_across_stages_and_breakdown(self):
        s = RewardStack.from_toml(ROOT / "configs" / "rewards_d3.toml")
        torch.manual_seed(1)
        prev, cur = blank(24), blank(24) + torch.randn(24, 2, STATE_DIM) * 50
        term = torch.zeros(24)
        term[3] = 1.0
        trunc = torch.zeros(24, dtype=torch.bool)
        for stage in (None, "score", "outplay"):
            if stage is not None:
                self.assertTrue(s.set_stage(stage))
            c = RewardContext(prev, cur, term, trunc)
            raw = s.raw_values(c)
            weighted_ref = raw * s.weights.view(-1, 1, 1)
            total_ref = weighted_ref.sum(dim=0)
            means_ref = weighted_ref.mean(dim=(1, 2))
            total = s.step(prev, cur, term, trunc)
            torch.testing.assert_close(total, total_ref)
            parts = s.pop_breakdown()
            self.assertEqual(list(parts.keys()), s.labels)
            for label, got, want, w in zip(s.labels, parts.values(), means_ref.tolist(), s.weights.tolist()):
                self.assertEqual(got, want if w != 0.0 else 0.0, label)
            call_total = s(c)
            torch.testing.assert_close(call_total, total_ref)
            self.assertEqual(s.pop_breakdown(), parts)

    def test_zero_weight_terms_are_not_evaluated_and_weight_edits_are_live(self):
        s = self._stack([{"reward": "constant", "weight": 2.0},
                         {"reward": "constant", "label": "off", "weight": 0.0}])
        self.assertEqual(s.active_mask, (True, False))

        def boom(_ctx):
            raise AssertionError("zero-weight term was evaluated")

        s.terms[1].value = boom
        torch.testing.assert_close(s(ctx(blank(3), blank(3))), torch.full((3, 2), 2.0))
        torch.testing.assert_close(
            s.step(blank(3), blank(3), torch.zeros(3), torch.zeros(3, dtype=torch.bool)),
            torch.full((3, 2), 2.0),
        )
        self.assertEqual(s.pop_breakdown(), {"constant": 2.0, "off": 0.0})

        s.stages["on"] = {"off": 1.0}
        self.assertTrue(s.set_stage("on"))
        self.assertEqual(s.active_mask, (True, True))
        with self.assertRaises(AssertionError):
            s(ctx(blank(3), blank(3)))
        s.terms[1].value = lambda _ctx: torch.full((3, 2), 5.0)
        torch.testing.assert_close(s(ctx(blank(3), blank(3))), torch.full((3, 2), 7.0))
        s.pop_breakdown()

        s.weights[0] = 0.0
        # Direct tensor mutations also refresh the host mask on the next step/call.
        torch.testing.assert_close(s(ctx(blank(3), blank(3))), torch.full((3, 2), 5.0))
        self.assertEqual(s.active_mask, (False, True))
        s.weights[0] = 2.0
        s.weights[1] = 0.0
        torch.testing.assert_close(s(ctx(blank(3), blank(3))), torch.full((3, 2), 2.0))
        self.assertEqual(s.active_mask, (True, False))

    def test_all_zero_weights_short_circuit_without_evaluating_terms(self):
        s = self._stack([{"reward": "constant", "weight": 0.0},
                         {"reward": "constant", "label": "c2", "weight": 0.0}])

        def boom(_ctx):
            raise AssertionError("zero-weight term was evaluated")

        s.terms[0].value = boom
        s.terms[1].value = boom
        r = s(ctx(blank(4), blank(4)))
        torch.testing.assert_close(r, torch.zeros(4, 2))
        self.assertEqual(s.pop_breakdown(), {"constant": 0.0, "c2": 0.0})
        r2 = s.step(blank(4), blank(4), torch.zeros(4), torch.zeros(4, dtype=torch.bool))
        torch.testing.assert_close(r2, torch.zeros(4, 2))
        self.assertEqual(s.pop_breakdown(), {"constant": 0.0, "c2": 0.0})

    def test_low_precision_weights_keep_breakdown_dtype(self):
        for dtype in (torch.float16, torch.bfloat16):
            s = self._stack([{"reward": "constant", "weight": 2.0},
                             {"reward": "constant", "label": "off", "weight": 0.0}])
            s.weights = s.weights.to(dtype)
            r = s.step(blank(3), blank(3), torch.zeros(3), torch.zeros(3, dtype=torch.bool))
            torch.testing.assert_close(r, torch.full((3, 2), 2.0))
            parts = s.pop_breakdown()
            self.assertEqual(list(parts.keys()), ["constant", "off"])
            self.assertAlmostEqual(parts["constant"], 2.0, places=2)
            self.assertEqual(parts["off"], 0.0)
            r2 = s(ctx(blank(3), blank(3)))
            torch.testing.assert_close(r2, torch.full((3, 2), 2.0))
            parts2 = s.pop_breakdown()
            self.assertAlmostEqual(parts2["constant"], 2.0, places=2)

    def test_replacing_term_entries_rebuilds_cached_closures(self):
        from python.rewards.stack import Term as StackTerm

        s = self._stack([{"reward": "constant", "weight": 2.0}])
        torch.testing.assert_close(s(ctx(blank(2), blank(2))), torch.full((2, 2), 2.0))
        s.pop_breakdown()
        s.terms[0] = StackTerm(
            label="constant", reward="constant", weight=2.0, params={},
            ops=[lambda r, _ctx: r * 5.0], potential=None,
        )
        self.assertEqual(s.active_mask, (True,))
        torch.testing.assert_close(s(ctx(blank(2), blank(2))), torch.full((2, 2), 10.0))
        self.assertAlmostEqual(s.pop_breakdown()["constant"], 10.0)
        r = s.step(blank(2), blank(2), torch.zeros(2), torch.zeros(2, dtype=torch.bool))
        torch.testing.assert_close(r, torch.full((2, 2), 10.0))
        self.assertAlmostEqual(s.pop_breakdown()["constant"], 10.0)

    def test_shipped_config_loads(self):
        s = RewardStack.from_toml(ROOT / "configs" / "rewards_d3.toml")
        self.assertFalse(s.device_rewards)
        goal = s.labels.index("goal")
        self.assertEqual(float(s.weights[goal]), 0.0)
        self.assertTrue(s.set_stage("score"))
        self.assertTrue(s.set_stage("outplay"))
        self.assertGreater(float(s.weights[goal]), 0.0)
        r = s(ctx(blank(8), blank(8) + torch.randn(8, 2, STATE_DIM)))
        self.assertTrue(bool(torch.isfinite(r).all()))

    def test_shot_save_and_hit_terms_cannot_be_farmed_together(self):
        s = RewardStack.from_toml(ROOT / "configs" / "rewards_d3.toml")
        s.set_stage("score")
        s.set_stage("outplay")
        torch.manual_seed(0)
        prev, cur = blank(64), blank(64)
        cur[..., 0:3] = torch.randn(64, 2, 3) * 30           # ball beside both cars ...
        cur[..., 3:6] = torch.randn(64, 2, 3) * 2000         # ... moving any which way
        prev[..., 3:6] = torch.randn(64, 2, 3) * 2000
        cur[..., EVENT_OFFSET + 1] = 0.0                     # ... and both cars touch it
        c = RewardContext(prev, cur, torch.zeros(64), torch.zeros(64, dtype=torch.bool))
        self.assertGreater(float(REWARDS["touch_strength"](c).abs().sum()), 0.0)
        s(c)
        parts = s.pop_breakdown()
        for name in ("touch_strength", "shot", "save"):
            self.assertAlmostEqual(parts[name], 0.0, places=5, msg=name)

    def test_low_boost_ramps_below_thirty_and_outplay_penalizes_it(self):
        cur = blank(4)
        cur[:, 0, SELF_OFFSET + 15] = torch.tensor([0.0, 15.0, 30.0, 80.0])
        c = RewardContext(blank(4), cur, torch.zeros(4), torch.zeros(4, dtype=torch.bool))
        torch.testing.assert_close(REWARDS["low_boost"](c)[:, 0], torch.tensor([1.0, 0.5, 0.0, 0.0]))
        s = RewardStack.from_toml(ROOT / "configs" / "rewards_d3.toml")
        s.set_stage("score")
        s.set_stage("outplay")
        self.assertLess(float(s.weights[s.labels.index("low_boost")]), 0.0)
        self.assertEqual(float(s.weights[s.labels.index("save_boost")]), 0.0)

    def test_back_post_only_when_the_opponent_is_about_to_aerial_in_front_of_our_net(self):
        def scene(car_xy, ball=(500.0, -3500.0, 800.0), opp_xy=(400.0, -2800.0)):
            s = blank()
            s[0, 0, 0:3] = torch.tensor(ball)
            s[0, 0, SELF_OFFSET:SELF_OFFSET + 2] = torch.tensor(car_xy)
            s[0, 0, OPP_OFFSET:OPP_OFFSET + 2] = torch.tensor(opp_xy)
            return REWARDS["back_post"](ctx(blank(), s))[0, 0].item()
        at_post, under_ball = scene((-700.0, -4900.0)), scene((450.0, -3400.0))
        self.assertAlmostEqual(at_post, 1.0, places=4)          # ball on +x: back post is -x
        self.assertLess(under_ball, 0.5)
        self.assertEqual(scene((-700.0, -4900.0), ball=(500.0, -3500.0, 120.0)), 0.0)  # ball low
        self.assertEqual(scene((-700.0, -4900.0), ball=(500.0, 1000.0, 800.0)), 0.0)   # their half
        self.assertEqual(scene((-700.0, -4900.0), opp_xy=(400.0, 3000.0)), 0.0)       # we're nearer

    def test_outplay_stops_paying_the_race_under_a_threatened_high_ball(self):
        s = RewardStack.from_toml(ROOT / "configs" / "rewards_d3.toml")
        s.set_stage("score")
        s.set_stage("outplay")
        self.assertGreater(float(s.weights[s.labels.index("back_post")]), 0.0)
        prev, cur = blank(), blank()
        for st in (prev, cur):
            st[0, 0, 0:3] = torch.tensor([500.0, -3500.0, 800.0])
            st[0, 0, OPP_OFFSET:OPP_OFFSET + 2] = torch.tensor([400.0, -2800.0])
            st[0, 0, SELF_OFFSET:SELF_OFFSET + 2] = torch.tensor([300.0, -1500.0])
        cur[0, 0, SELF_OFFSET + 3:SELF_OFFSET + 5] = torch.tensor([200.0, -2000.0])  # racing at the ball
        k = s.labels.index("speed_toward_ball")
        self.assertEqual(s.raw_values(ctx(prev, cur))[k, 0, 0].item(), 0.0)
        cur[0, 0, OPP_OFFSET:OPP_OFFSET + 2] = torch.tensor([400.0, 3000.0])  # no threat: race pays
        self.assertGreater(s.raw_values(ctx(prev, cur))[k, 0, 0].item(), 0.0)

    def test_below_supersonic_ramps_to_zero_and_outplay_penalizes_it(self):
        cur = blank(3)
        cur[:, 0, SELF_OFFSET + 4] = torch.tensor([0.0, 1100.0, 2300.0])
        out = REWARDS["below_supersonic"](ctx(blank(3), cur))[:, 0]
        self.assertAlmostEqual(out[0].item(), 1.0, places=5)
        self.assertGreater(out[1].item(), 0.4)
        self.assertEqual(out[2].item(), 0.0)
        s = RewardStack.from_toml(ROOT / "configs" / "rewards_d3.toml")
        s.set_stage("score")
        s.set_stage("outplay")
        self.assertLess(float(s.weights[s.labels.index("below_supersonic")]), 0.0)
        self.assertLess(float(s.weights[s.labels.index("ground_supersonic_boost")]), 0.0)

    def test_simple_config_pays_outcomes_with_goal_on_top(self):
        s = RewardStack.from_toml(ROOT / "configs" / "rewards_simple.toml")
        w = dict(zip(s.labels, (float(x) for x in s.weights)))
        self.assertEqual(max(w, key=w.get), "goal")
        self.assertTrue(all(v > 0 for v in w.values()))
        self.assertLessEqual(len(w), 12)

    def test_scratch_config_learns_touch_then_plays_for_goals(self):
        s = RewardStack.from_toml(ROOT / "configs" / "rewards_scratch.toml")
        w = lambda: dict(zip(s.labels, (float(x) for x in s.weights)))  # noqa: E731
        self.assertGreater(w()["touch"], 0.0)
        s.set_stage("play")
        self.assertEqual(w()["touch"], 0.0)
        self.assertEqual(max(w(), key=w().get), "goal")
        self.assertTrue(all(v >= 0 for v in w().values()))

    def test_ground_supersonic_boost_flags_wasted_boost_only(self):
        def scene(speed=2300.0, ground=1.0, boost_prev=50.0, boost_cur=48.0):
            prev, cur = blank(), blank()
            prev[0, 0, SELF_OFFSET + 15] = boost_prev
            cur[0, 0, SELF_OFFSET + 15] = boost_cur
            cur[0, 0, SELF_OFFSET + 4] = speed
            cur[0, 0, SELF_OFFSET + 16] = ground
            return REWARDS["ground_supersonic_boost"](ctx(prev, cur))[0, 0].item()
        self.assertEqual(scene(), 1.0)
        self.assertEqual(scene(speed=1800.0), 0.0)        # still accelerating
        self.assertEqual(scene(ground=0.0), 0.0)          # boosting in the air is fine
        self.assertEqual(scene(boost_cur=50.0), 0.0)      # not boosting

    def test_aerial_approach_pays_flying_at_a_high_ball_only(self):
        def scene(ball_z=900.0, ground=0.0, vel=(0.0, 1500.0, 1200.0)):
            s = blank()
            s[0, 0, 0:3] = torch.tensor([0.0, 1000.0, ball_z])
            s[0, 0, SELF_OFFSET:SELF_OFFSET + 3] = torch.tensor([0.0, 0.0, 300.0])
            s[0, 0, SELF_OFFSET + 3:SELF_OFFSET + 6] = torch.tensor(vel)
            s[0, 0, SELF_OFFSET + 16] = ground
            return REWARDS["aerial_approach"](ctx(blank(), s))[0, 0].item()
        fast, slow = scene(), scene(vel=(0.0, 600.0, 300.0))
        self.assertGreater(scene(ball_z=1600.0), scene(ball_z=600.0) * 2)  # high balls pay most
        self.assertGreater(fast, 0.45)
        self.assertGreater(fast, slow * 2)
        self.assertEqual(scene(ground=1.0), 0.0)                    # still on the ground
        self.assertEqual(scene(ball_z=200.0), 0.0)                  # ball not high
        self.assertEqual(scene(vel=(0.0, -1500.0, 0.0)), 0.0)       # flying away from it
        st = RewardStack.from_toml(ROOT / "configs" / "rewards_d3.toml")
        st.set_stage("score")
        st.set_stage("outplay")
        self.assertGreater(float(st.weights[st.labels.index("aerial_approach")]), 0.0)

    def test_aerial_clear_pays_putting_a_high_ball_away_from_our_net(self):
        def scene(ball_y=-3000.0, vy=3000.0, ground=0.0, touched=True):
            prev, cur = blank(), blank()
            for st in (prev, cur):
                st[0, 0, 0:3] = torch.tensor([0.0, ball_y, 900.0])
            cur[0, 0, 4] = vy
            cur[0, 0, SELF_OFFSET:SELF_OFFSET + 3] = torch.tensor([0.0, ball_y - 150.0, 800.0])  # at the ball
            cur[0, 0, SELF_OFFSET + 16] = ground
            cur[0, 0, EVENT_OFFSET + 1] = 0.0 if touched else 5.0
            return REWARDS["aerial_clear"](ctx(prev, cur))[0, 0].item()
        self.assertAlmostEqual(scene(), 0.5, places=4)
        self.assertEqual(scene(vy=-3000.0), 0.0)            # knocked toward our own net
        self.assertEqual(scene(ball_y=2000.0), 0.0)         # their half: not a clear
        self.assertEqual(scene(ground=1.0), 0.0)            # not an aerial
        self.assertEqual(scene(touched=False), 0.0)

    def test_kickoff_outcome_is_zero_sum(self):
        prev, cur = blank(4), blank(4)
        cur[..., 3:6] = torch.randn(4, 1, 3) * 1000          # same world ball velocity ...
        cur[:, 1, 3:5] = -cur[:, 1, 3:5]                     # ... seen mirrored by the other seat
        c = RewardContext(prev, cur, torch.zeros(4), torch.zeros(4, dtype=torch.bool))
        k = REWARDS["kickoff_outcome"](c)
        torch.testing.assert_close(k[:, 0], -k[:, 1])
        self.assertTrue(bool((k.abs() > 0).all()))

    def test_touch_under_pressure_pays_only_on_winning_the_ball(self):
        cur = blank(2)
        cur[..., EVENT_OFFSET + 1] = 0.0           # seat 0 touches this step ...
        cur[:, 0, 1] = 150.0                       # ... ball 150 uu ahead
        cur[:, 0, OPP_OFFSET + 1] = 500.0          # opponent 350 uu from the ball
        prev = blank(2)
        prev[:, 0, 1] = 150.0
        prev[0, 0, OPP_OFFSET + 1] = 500.0         # arena 0: we already had it (carry)
        prev[1, 0, OPP_OFFSET + 1] = 200.0         # arena 1: opponent was nearer (steal)
        r = REWARDS["touch_under_pressure"](ctx(prev, cur))[:, 0]
        torch.testing.assert_close(r, torch.tensor([0.0, 1.0]))

    def test_shot_pays_once_not_every_dribble_touch(self):
        cur = blank(2)
        cur[..., EVENT_OFFSET + 1] = 0.0                 # seat 0 touches ...
        cur[:, 0, 1] = 4000.0                            # ... ball near their net
        cur[:, 0, SELF_OFFSET + 1] = 3900.0
        cur[:, 0, 4] = 1500.0                            # rolling at the goal
        cur[:, 0, OPP_OFFSET + 1] = -3000.0
        prev = blank(2)
        prev[:, 0, 1] = 3950.0
        prev[0, 0, 4] = 1500.0                           # arena 0: already on target (dribble)
        prev[1, 0, 3] = 800.0                            # arena 1: rolling sideways before
        r = REWARDS["shot"](ctx(prev, cur))[:, 0]
        torch.testing.assert_close(r, torch.tensor([0.0, 1.0]))

    def test_goal_aggressive_and_aerial_touch(self):
        prev, cur = blank(2), blank(2)
        c = RewardContext(prev, cur, torch.tensor([1, 0]), torch.zeros(2, dtype=torch.bool))
        g = REWARDS["goal_aggressive"](c, aggression_bias=0.25)
        self.assertTrue(bool(((g == 0) | (g == 1) | (g == -0.75)).all()))
        a = REWARDS["aerial_touch"](c)
        self.assertTrue(bool(((a >= 0) & (a <= 1)).all()))


class StateSpecTest(unittest.TestCase):
    def test_state_output_validates_and_keeps_policy_outputs(self):
        from python.rl_schema import ObsSpec, make_obs_profile
        base = make_obs_profile("nexto")
        spec = with_state_output(base)
        ObsSpec.from_dict(spec)
        self.assertEqual([o["name"] for o in spec["outputs"]], ["q", "kv", "state"])
        self.assertEqual(spec["outputs"][2]["shape"]["sizes"], [2, STATE_DIM])
        self.assertEqual(len(base["outputs"]), 2)
        sec = spec["sections"][-1]
        self.assertTrue(sec["team_mirror"])
        self.assertEqual(sec["frame"], "team_mirror")  # lowering rejects world+mirror

    def test_state_output_augments_packed_profile_when_available(self):
        from python.rl_schema import ObsSpec, make_obs_profile
        try:
            base = make_obs_profile("nexto_packed")
        except ValueError:
            self.skipTest("nexto_packed built-in obs profile not in this schema build")
        spec = with_state_output(base)
        ObsSpec.from_dict(spec)
        self.assertEqual([o["name"] for o in spec["outputs"]], ["q", "kvp", "state"])
        self.assertEqual(len(base["outputs"]), 2)
        self.assertEqual(spec["outputs"][0], base["outputs"][0])
        self.assertEqual(spec["outputs"][1], base["outputs"][1])
        self.assertEqual(spec["outputs"][2]["shape"]["sizes"], [2, STATE_DIM])
        sec = spec["sections"][-1]
        self.assertTrue(sec["team_mirror"])
        self.assertEqual(sec["frame"], "team_mirror")


if __name__ == "__main__":
    unittest.main()
