"""QmOpponent table building and batched decisions.

Needs onnx + onnxruntime and a QuestionMark checkout (QM_POLICY_DIR, default
../QuestionMark/policy next to this repo); skipped without them.
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import onnxruntime as ort
    from python.qm_opponent import (BALL_FIELDS, CAR_FIELDS, N_PADS, QM_DIM, QmOpponent,
                                    euler_from_basis)
except ImportError:  # pragma: no cover - optional tool dependency
    ort = None

POLICY = Path(os.environ.get("QM_POLICY_DIR", ROOT.parent / "QuestionMark" / "policy"))


def _basis(pitch, yaw, roll):
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    forward = np.stack((cp * cy, cp * sy, sp), -1)
    up = np.stack((-cr * sp * cy - sr * sy, -cr * sp * sy + sr * cy, cp * cr), -1)
    return forward, up


@unittest.skipIf(ort is None, "onnx/onnxruntime not installed")
class EulerTest(unittest.TestCase):
    def test_round_trips_questionmark_basis(self):
        rng = np.random.default_rng(0)
        ang = np.stack((rng.uniform(-1.5, 1.5, 64), rng.uniform(-3.1, 3.1, 64), rng.uniform(-3.1, 3.1, 64)), -1)
        fwd, up = _basis(*ang.T)
        p, y, r, _ = euler_from_basis(torch.tensor(fwd, dtype=torch.float32), torch.tensor(up, dtype=torch.float32))
        np.testing.assert_allclose(torch.stack((p, y, r), -1).numpy(), ang, atol=1e-4)


@unittest.skipIf(ort is None, "onnx/onnxruntime not installed")
class SpecTest(unittest.TestCase):
    def test_qm_output_fits_rlch_section_limit_and_covers_every_column(self):
        from python.qm_opponent import MAX_SECTION_FIELDS, with_qm_output
        spec = with_qm_output({"outputs": [], "sections": []})
        covered = []
        for s in spec["sections"]:
            self.assertLessEqual(len(s["fields"]), MAX_SECTION_FIELDS)
            covered += range(s["start_offset"], s["start_offset"] + len(s["fields"]))
        self.assertEqual(covered, list(range(QM_DIM)))


def _raw(m, pad_locs, rng):
    nb, nc = len(BALL_FIELDS), len(CAR_FIELDS)
    raw = np.zeros((m, QM_DIM), np.float32)
    raw[:, :3] = rng.normal(size=(m, 3)) * [2000, 3000, 200] + [0, 0, 300]
    raw[:, 3:6] = rng.normal(size=(m, 3)) * 800
    for car in range(2):
        o = nb + car * nc
        raw[:, o:o + 3] = rng.normal(size=(m, 3)) * [2000, 3000, 0] + [0, (-1) ** (car + 1) * 2000, 17]
        ang = np.stack((np.zeros(m), rng.uniform(-3, 3, m), np.zeros(m)), -1)
        fwd, up = _basis(*ang.T)
        raw[:, o + 9:o + 12], raw[:, o + 12:o + 15] = fwd, up
        raw[:, o + CAR_FIELDS.index("boost")] = rng.uniform(0, 100, m)
        raw[:, o + CAR_FIELDS.index("on_ground")] = 1
        raw[:, o + CAR_FIELDS.index("has_jump")] = 1
        raw[:, o + CAR_FIELDS.index("has_flip")] = 1
    pads = raw[:, nb + 2 * nc:nb + 2 * nc + N_PADS * 5].reshape(m, N_PADS, 5)
    perm = rng.permutation(N_PADS)                       # engine order differs from "?"'s
    pads[:, :, 1] = 1
    pads[:, :, 2] = 0.12
    pads[:, :, 3:5] = pad_locs[perm]
    pads[:, perm >= 28, 2] = 1.0                         # its last six pads are the big ones
    return raw


@unittest.skipIf(ort is None or not POLICY.exists(), "QuestionMark policy not available")
class DecisionTest(unittest.TestCase):
    def test_batched_decision_matches_onnxruntime(self):
        qm = QmOpponent(POLICY, torch.device("cpu"), base_table=[[0.0] * 8] * 90)
        rng = np.random.default_rng(1)
        raw = torch.from_numpy(_raw(16, qm.pad_locations.numpy(), rng))
        players, state, ball, pads, game = qm.tables(raw)
        self.assertTrue(bool((pads[..., 2].sum(-1) == 6).all()))
        np.testing.assert_array_equal(pads[0, :, 2].numpy(), (np.arange(34) >= 28).astype(np.float32))
        sess = ort.InferenceSession(str(POLICY / "1v1.onnx"), providers=["CPUExecutionProvider"])
        controls, logits = qm.decide(raw)
        for i in range(16):
            feed = {"players": players[i].numpy(), "state": state[i].numpy(), "ball": ball[i].numpy(),
                    "pads": pads[i].numpy(), "game": game[i].numpy(), "rows": np.array([1], np.int64)}
            ref_dec, ref_logits = sess.run(None, feed)
            np.testing.assert_array_equal(controls[i].numpy(), ref_dec[0, 2:10])
            np.testing.assert_allclose(logits[i].numpy(), ref_logits[0], atol=2e-3)
        idx = qm.act_obs({"qm_raw": raw.unsqueeze(1).expand(16, 2, QM_DIM)}, 0, 16)
        self.assertTrue(bool(((idx >= 90) & (idx < 90 + 624)).all()))
        np.testing.assert_array_equal(qm.controls[idx - 90].numpy(), controls.numpy())


if __name__ == "__main__":
    unittest.main()
