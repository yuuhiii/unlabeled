"""CPU tests for the rlbot_d3_bot package (no rlbot or CUDA extension needed)."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "rlbot_d3_bot", _ROOT / "python", _ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import export_d3_bot  # noqa: E402
import nexto_obs as no  # noqa: E402
import packet_adapter as pa  # noqa: E402
from policy import Policy  # noqa: E402


def rand_car(rng: np.random.Generator) -> no.CarObs:
    fwd, up = no.rotator_basis(*rng.uniform(-1.5, 1.5, 3))
    return no.CarObs(
        pos=rng.uniform(-3000, 3000, 3).astype(np.float32),
        vel=rng.uniform(-2000, 2000, 3).astype(np.float32),
        forward=fwd, up=up,
        ang_vel=rng.uniform(-5, 5, 3).astype(np.float32),
        boost=float(rng.uniform(0, 100)), demoed=bool(rng.integers(2)),
        on_ground=bool(rng.integers(2)), has_flip=bool(rng.integers(2)),
    )


def rand_arena(rng: np.random.Generator) -> no.ArenaObs:
    return no.ArenaObs(
        cars=(rand_car(rng), rand_car(rng)),
        ball=no.BallObs(
            pos=rng.uniform(-3000, 3000, 3).astype(np.float32),
            vel=rng.uniform(-3000, 3000, 3).astype(np.float32),
            ang_vel=rng.uniform(-6, 6, 3).astype(np.float32),
        ),
        pad_active=rng.integers(0, 2, 34).astype(np.float32),
    )


def mirror_vec(v: np.ndarray) -> np.ndarray:
    return np.array([-v[0], -v[1], v[2]], dtype=np.float32)


def mirror_car(c: no.CarObs) -> no.CarObs:
    return no.CarObs(
        pos=mirror_vec(c.pos), vel=mirror_vec(c.vel),
        forward=mirror_vec(c.forward), up=mirror_vec(c.up),
        ang_vel=mirror_vec(c.ang_vel), boost=c.boost, demoed=c.demoed,
        on_ground=c.on_ground, has_flip=c.has_flip,
    )


def mirror_arena(a: no.ArenaObs) -> no.ArenaObs:
    b = a.ball
    return no.ArenaObs(
        cars=(mirror_car(a.cars[1]), mirror_car(a.cars[0])),
        ball=no.BallObs(mirror_vec(b.pos), mirror_vec(b.vel), mirror_vec(b.ang_vel)),
        pad_active=a.pad_active[::-1].copy(),
    )


def upright_car(x: float, y: float, yaw: float) -> no.CarObs:
    fwd, up = no.rotator_basis(0.0, yaw, 0.0)
    z3 = np.zeros(3, dtype=np.float32)
    return no.CarObs(
        pos=np.array([x, y, 17.0], dtype=np.float32), vel=z3.copy(),
        forward=fwd, up=up, ang_vel=z3.copy(),
    )


class NextoObsTest(unittest.TestCase):
    def test_pad_table_is_point_symmetric(self):
        locs = no.NEXTO_PAD_LOCS
        np.testing.assert_allclose(locs[::-1, :2], -locs[:, :2])
        self.assertEqual(int(no.NEXTO_PAD_IS_BIG.sum()), 6)

    def test_orange_seat_matches_mirrored_blue_seat(self):
        rng = np.random.default_rng(3)
        prev = rng.uniform(-1, 1, 8).astype(np.float32)
        for _ in range(50):
            a = rand_arena(rng)
            m = mirror_arena(a)
            q_b, kv_b = no.build_obs(a, 0, prev)
            q_o, kv_o = no.build_obs(m, 1, prev)
            np.testing.assert_allclose(q_b, q_o, atol=1e-6)
            np.testing.assert_allclose(kv_b[0], kv_o[1], atol=1e-5)
            np.testing.assert_allclose(kv_b[1], kv_o[0], atol=1e-5)
            np.testing.assert_allclose(kv_b[2], kv_o[2], atol=1e-5)
            np.testing.assert_allclose(kv_b[3:], kv_o[3:][::-1], atol=1e-5)

    def test_ball_ahead_is_plus_y_for_any_heading(self):
        for yaw in (0.0, 0.7, math.pi / 2, -2.5):
            car = upright_car(100.0, -200.0, yaw)
            ahead = car.pos + 1000.0 * car.forward
            for seat in (0, 1):
                cars = (car, upright_car(0, 3000, 0)) if seat == 0 else (
                    upright_car(0, -3000, 0), car)
                arena = no.ArenaObs(
                    cars=cars,
                    ball=no.BallObs(ahead, np.zeros(3), np.zeros(3)),
                )
                kv = no.build_kv(arena, seat)
                np.testing.assert_allclose(
                    kv[2, 5:8] * 2300.0, [0.0, 1000.0, 0.0], atol=1e-2)
                np.testing.assert_allclose(kv[seat, 5:8], 0.0, atol=1e-6)
                np.testing.assert_allclose(kv[seat, 11:14], [0, 1, 0], atol=1e-6)

    def test_token_tags(self):
        arena = rand_arena(np.random.default_rng(0))
        q, kv = no.build_obs(arena, 1, np.zeros(8, np.float32))
        self.assertEqual(q.shape, (32,))
        self.assertEqual(kv.shape, (37, 24))
        np.testing.assert_array_equal(kv[0, :5], [0, 0, 1, 0, 0])
        np.testing.assert_array_equal(kv[1, :5], [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(kv[2, :5], [0, 0, 0, 1, 0])
        np.testing.assert_array_equal(kv[3:, 4], 1.0)
        np.testing.assert_array_equal(kv[3:, 21], arena.pad_active)


def player(team: int, *, air: int = 0, jumped=False, dj=False, dodged=False,
           timeout=-1.0, demo=-1.0) -> NS:
    v = NS(x=0.0, y=0.0, z=17.0)
    return NS(
        team=team, air_state=air, has_jumped=jumped, has_double_jumped=dj,
        has_dodged=dodged, dodge_timeout=timeout, demolished_timeout=demo,
        boost=33.0,
        physics=NS(location=v, velocity=v, angular_velocity=v,
                   rotation=NS(pitch=0.0, yaw=0.0, roll=0.0)),
    )


class PacketAdapterTest(unittest.TestCase):
    def test_has_flip_cases(self):
        self.assertTrue(pa.has_flip(player(0)))
        self.assertTrue(pa.has_flip(player(0, air=4)))
        self.assertTrue(pa.has_flip(player(0, air=4, jumped=True, timeout=0.5)))
        self.assertFalse(pa.has_flip(player(0, air=4, jumped=True)))
        self.assertFalse(pa.has_flip(player(0, air=4, dj=True)))
        self.assertFalse(pa.has_flip(player(0, air=3, jumped=True, dodged=True)))

    def test_car_flags(self):
        car = pa.car_from_player(player(1, air=4, demo=2.0))
        self.assertTrue(car.demoed)
        self.assertFalse(car.on_ground)
        self.assertAlmostEqual(car.boost, 33.0)

    def test_pad_order_and_seats(self):
        rng = np.random.default_rng(1)
        perm = rng.permutation(34)
        pads = [NS(location=NS(x=float(no.NEXTO_PAD_LOCS[k, 0]),
                               y=float(no.NEXTO_PAD_LOCS[k, 1]), z=70.0))
                for k in perm]
        order = pa.pad_order_from_field(pads)
        np.testing.assert_array_equal(perm[order], np.arange(34))
        packet = NS(players=[player(1), player(0)])
        self.assertEqual(pa.seat_players(packet, 0), (1, 0))
        self.assertEqual(pa.seat_players(packet, 1), (1, 0))


class PadAttentionTest(unittest.TestCase):
    def test_einsum_attention_matches_sdpa_reference(self):
        import torch
        import torch.nn.functional as F
        from rl_arch import StrikerNet

        torch.manual_seed(0)
        net = StrikerNet().eval()
        b = 16
        core = torch.randn(b, net.d_model)
        pads = torch.randn(b, 34, 24)
        q = net.pad_q(core).view(b, 1, net.n_heads, net.head_dim).transpose(1, 2)
        kvp = net.pad_kv(pads).view(b, 34, 2, net.n_heads, net.head_dim)
        ref = F.scaled_dot_product_attention(
            q, kvp[:, :, 0].transpose(1, 2), kvp[:, :, 1].transpose(1, 2))
        ref = ref.transpose(1, 2).reshape(b, net.d_pad)
        qe = net.pad_q(core).view(b, net.n_heads, net.head_dim)
        s = torch.einsum("bhd,bthd->bht", qe, kvp[:, :, 0]) * net.head_dim ** -0.5
        out = torch.einsum("bht,bthd->bhd", torch.softmax(s, -1), kvp[:, :, 1])
        torch.testing.assert_close(out.reshape(b, net.d_pad), ref, atol=1e-5, rtol=1e-5)

    def test_forward_is_deterministic_and_finite(self):
        import torch
        from rl_arch import StrikerNet

        torch.manual_seed(1)
        net = StrikerNet().eval()
        obs = {"q": torch.randn(8, 32), "kv": torch.randn(8, 37, 24)}
        logits, value = net.forward_all(obs)
        self.assertEqual(tuple(logits.shape), (8, 90))
        self.assertEqual(tuple(value.shape), (8,))
        self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(value).all())


class PolicyExportTest(unittest.TestCase):
    def test_random_export_round_trip_acts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = export_d3_bot.export(export_d3_bot.random_payload(0), Path(tmp))
            self.assertTrue((Path(tmp) / "rl_arch.py").exists())
            pol = Policy(out)
            self.assertEqual(pol.ticks, 8)
            q, kv = no.build_obs(rand_arena(np.random.default_rng(2)), 0,
                                 np.zeros(8, np.float32))
            a = pol.act(q, kv)
            self.assertEqual(a.shape, (8,))
            self.assertTrue(any(np.array_equal(a, r) for r in pol.table))


if __name__ == "__main__":
    unittest.main()
