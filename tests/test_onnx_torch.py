"""OnnxTorch must match onnxruntime on a small graph and batch under torch.vmap.

Needs the tool-only packages onnx and onnxruntime; skipped without them.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

try:
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
    from onnx_torch import OnnxTorch
except ImportError:  # pragma: no cover - optional tool dependency
    onnx = None


def _graph():
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.normal(size=(6, 4)).astype(np.float32), "w")
    b = numpy_helper.from_array(rng.normal(size=4).astype(np.float32), "b")
    g = numpy_helper.from_array(np.ones(4, np.float32), "g")
    zero = numpy_helper.from_array(np.zeros(4, np.float32), "z")
    s0 = numpy_helper.from_array(np.array([1], np.int64), "s0")
    s1 = numpy_helper.from_array(np.array([3], np.int64), "s1")
    ax = numpy_helper.from_array(np.array([0], np.int64), "ax")
    nodes = [
        helper.make_node("Gemm", ["x", "w", "b"], ["h"]),
        helper.make_node("LayerNormalization", ["h", "g", "z"], ["n"], epsilon=1e-5),
        helper.make_node("Gelu", ["n"], ["a"]),
        helper.make_node("Slice", ["a", "s0", "s1", "ax"], ["sl"]),
        helper.make_node("Gather", ["a", "rows"], ["ga"], axis=0),
        helper.make_node("ReduceMax", ["ga", "ax"], ["mx"], keepdims=1),
        helper.make_node("Concat", ["sl", "mx"], ["c"], axis=0),
        helper.make_node("Softmax", ["c"], ["y"], axis=-1),
        helper.make_node("ArgMax", ["y"], ["k"], axis=-1, keepdims=0),
    ]
    graph = helper.make_graph(
        nodes, "t",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [5, 6]),
         helper.make_tensor_value_info("rows", TensorProto.INT64, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, 4]),
         helper.make_tensor_value_info("k", TensorProto.INT64, [3])],
        [w, b, g, zero, s0, s1, ax])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])


@unittest.skipIf(onnx is None, "onnx/onnxruntime not installed")
class OnnxTorchTest(unittest.TestCase):
    def test_matches_onnxruntime_and_vmaps(self):
        model = _graph()
        sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        net = OnnxTorch(model)
        rows = np.array([4, 1], np.int64)
        xs = np.random.default_rng(1).normal(size=(8, 5, 6)).astype(np.float32)
        ref = np.stack([sess.run(None, {"x": x, "rows": rows})[0] for x in xs])
        batched = torch.vmap(lambda x: net(x, torch.from_numpy(rows))[0])(torch.from_numpy(xs))
        np.testing.assert_allclose(batched.numpy(), ref, atol=1e-5)
        k = net(torch.from_numpy(xs[0]), torch.from_numpy(rows))[1]
        np.testing.assert_array_equal(k.numpy(), sess.run(None, {"x": xs[0], "rows": rows})[1])


if __name__ == "__main__":
    unittest.main()
