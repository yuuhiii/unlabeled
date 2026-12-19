"""Run a static ONNX graph with PyTorch ops, so torch.vmap can batch a single-sample policy.

Covers the operators the QuestionMark ("?") policy programs use (opset 20). Shape-like
inputs (slice bounds, axes, reshape targets) must be graph constants or come from Shape,
never from batched data: under vmap they are read with ``.tolist()``.
"""
from __future__ import annotations

import onnx
import torch
from onnx import numpy_helper

_DTYPES = {
    onnx.TensorProto.FLOAT: torch.float32, onnx.TensorProto.DOUBLE: torch.float64,
    onnx.TensorProto.INT64: torch.int64, onnx.TensorProto.INT32: torch.int32,
    onnx.TensorProto.BOOL: torch.bool, onnx.TensorProto.FLOAT16: torch.float16,
    onnx.TensorProto.BFLOAT16: torch.bfloat16,
}


def _ints(t) -> list[int]:
    return [int(v) for v in (t.tolist() if isinstance(t, torch.Tensor) else t)]


def _axis(a: int, rank: int) -> int:
    return a + rank if a < 0 else a


def _slice(x, starts, ends, axes=None, steps=None):
    starts, ends = _ints(starts), _ints(ends)
    axes = _ints(axes) if axes is not None else list(range(len(starts)))
    steps = _ints(steps) if steps is not None else [1] * len(starts)
    for s, e, a, st in zip(starts, ends, axes, steps):
        a = _axis(a, x.dim())
        n = x.shape[a]
        if st > 0:
            s = max(0, min(n, s + n if s < 0 else s))
            e = max(0, min(n, e + n if e < 0 else e))
            x = x.narrow(a, s, max(0, e - s))[(slice(None),) * a + (slice(None, None, st),)]
        else:
            s = max(-1, min(n - 1, s + n if s < 0 else s))
            e = max(-1, min(n - 1, e + n if e < 0 else e))
            idx = torch.arange(s, e, st, device=x.device)
            x = x.index_select(a, idx)
    return x


def _gather_nd(data, indices, batch_dims=0):
    if batch_dims != 0:
        raise NotImplementedError("GatherND batch_dims != 0")
    k = indices.shape[-1]
    flat = indices.reshape(-1, k)
    sizes = torch.tensor(data.shape[:k], device=data.device)
    flat = torch.where(flat < 0, flat + sizes, flat)
    out = data[tuple(flat[:, j] for j in range(k))]
    return out.reshape(*indices.shape[:-1], *data.shape[k:])


def _reduce(fn, x, axes, keepdims, noop):
    if axes is None or (isinstance(axes, torch.Tensor) and axes.numel() == 0):
        if noop:
            return x
        axes = list(range(x.dim()))
    for a in sorted((_axis(a, x.dim()) for a in _ints(axes)), reverse=True):
        x = fn(x, dim=a, keepdim=bool(keepdims))
    return x


class OnnxTorch(torch.nn.Module):
    def __init__(self, path_or_model):
        super().__init__()
        m = onnx.load(path_or_model) if isinstance(path_or_model, str) else path_or_model
        g = m.graph
        self.inputs = [i.name for i in g.input]
        self.outputs = [o.name for o in g.output]
        self.nodes = [(n.op_type, list(n.input), list(n.output),
                       {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}) for n in g.node]
        for k, init in enumerate(g.initializer):
            self.register_buffer(f"c{k}", torch.from_numpy(numpy_helper.to_array(init).copy()), persistent=False)
        self._init_names = {init.name: f"c{k}" for k, init in enumerate(g.initializer)}
        for _, _, _, attrs in self.nodes:
            if "value" in attrs and isinstance(attrs["value"], onnx.TensorProto):
                attrs["value"] = torch.from_numpy(numpy_helper.to_array(attrs["value"]).copy())

    def forward(self, *args):
        env = {n: getattr(self, b) for n, b in self._init_names.items()}
        env.update(zip(self.inputs, args))
        env[""] = None
        for op, ins, outs, at in self.nodes:
            x = [env[i] for i in ins]
            r = getattr(self, "_" + op)(x, at)
            for name, val in zip(outs, r if isinstance(r, tuple) else (r,)):
                env[name] = val
        return tuple(env[o] for o in self.outputs)

    # ---- elementwise -------------------------------------------------------
    def _Add(self, x, a): return x[0] + x[1]
    def _Sub(self, x, a): return x[0] - x[1]
    def _Mul(self, x, a): return x[0] * x[1]
    def _Div(self, x, a):
        if not x[0].is_floating_point():
            return torch.div(x[0], x[1], rounding_mode="trunc")
        return x[0] / x[1]
    def _Abs(self, x, a): return x[0].abs()
    def _Neg(self, x, a): return -x[0]
    def _Max(self, x, a):
        out = x[0]
        for y in x[1:]:
            out = torch.maximum(out, y)
        return out
    def _Mod(self, x, a):
        return torch.fmod(x[0], x[1]) if a.get("fmod", 0) else torch.remainder(x[0], x[1])
    def _Equal(self, x, a): return x[0] == x[1]
    def _Less(self, x, a): return x[0] < x[1]
    def _LessOrEqual(self, x, a): return x[0] <= x[1]
    def _Greater(self, x, a): return x[0] > x[1]
    def _GreaterOrEqual(self, x, a): return x[0] >= x[1]
    def _Not(self, x, a): return ~x[0]
    def _And(self, x, a): return x[0] & x[1]
    def _Or(self, x, a): return x[0] | x[1]
    def _IsNaN(self, x, a): return torch.isnan(x[0])
    def _Where(self, x, a): return torch.where(x[0], x[1], x[2])
    def _Cast(self, x, a): return x[0].to(_DTYPES[a["to"]])
    def _Clip(self, x, a):
        lo = x[1] if len(x) > 1 else None
        hi = x[2] if len(x) > 2 else None
        return torch.clamp(x[0], min=lo, max=hi)
    def _Gelu(self, x, a):
        return torch.nn.functional.gelu(x[0], approximate=a.get("approximate", b"none").decode()
                                        if isinstance(a.get("approximate"), bytes) else a.get("approximate", "none"))

    # ---- shape -------------------------------------------------------------
    def _Shape(self, x, a):
        s = list(x[0].shape)[a.get("start", 0):a.get("end", None)]
        return torch.tensor(s, dtype=torch.int64, device=x[0].device)
    def _Reshape(self, x, a):
        shape = _ints(x[1])
        if not a.get("allowzero", 0):
            shape = [x[0].shape[i] if d == 0 else d for i, d in enumerate(shape)]
        return x[0].reshape(shape)
    def _Squeeze(self, x, a):
        if len(x) < 2 or x[1] is None:
            return x[0].squeeze()
        out = x[0]
        for ax in sorted((_axis(v, out.dim()) for v in _ints(x[1])), reverse=True):
            out = out.squeeze(ax)
        return out
    def _Unsqueeze(self, x, a):
        axes = _ints(x[1])
        rank = x[0].dim() + len(axes)
        out = x[0]
        for ax in sorted(_axis(v, rank) for v in axes):
            out = out.unsqueeze(ax)
        return out
    def _Concat(self, x, a): return torch.cat(x, dim=a["axis"])
    def _Transpose(self, x, a):
        perm = a.get("perm", list(range(x[0].dim()))[::-1])
        return x[0].permute(*perm)
    def _Expand(self, x, a):
        shape = _ints(x[1])
        rank = max(len(shape), x[0].dim())
        src = [1] * (rank - x[0].dim()) + list(x[0].shape)
        tgt = [1] * (rank - len(shape)) + shape
        out_shape = [max(s, t) if 1 in (s, t) else t for s, t in zip(src, tgt)]
        return x[0].reshape(src).expand(out_shape)
    def _Slice(self, x, a): return _slice(*x)

    # ---- indexing ----------------------------------------------------------
    def _Gather(self, x, a):
        ax = _axis(a.get("axis", 0), x[0].dim())
        idx = torch.where(x[1] < 0, x[1] + x[0].shape[ax], x[1])
        out = x[0].index_select(ax, idx.reshape(-1))
        return out.reshape(*x[0].shape[:ax], *idx.shape, *x[0].shape[ax + 1:])
    def _GatherElements(self, x, a):
        ax = _axis(a.get("axis", 0), x[0].dim())
        idx = torch.where(x[1] < 0, x[1] + x[0].shape[ax], x[1])
        return torch.gather(x[0], ax, idx)
    def _GatherND(self, x, a): return _gather_nd(x[0], x[1], a.get("batch_dims", 0))
    def _ScatterElements(self, x, a):
        ax = _axis(a.get("axis", 0), x[0].dim())
        red = a.get("reduction", b"none")
        red = red.decode() if isinstance(red, bytes) else red
        idx = torch.where(x[1] < 0, x[1] + x[0].shape[ax], x[1])
        if red == "none":
            return x[0].scatter(ax, idx, x[2])
        return x[0].scatter_reduce(ax, idx, x[2], reduce={"add": "sum", "mul": "prod"}.get(red, red))
    def _CumSum(self, x, a):
        ax = _axis(int(x[1].reshape(-1)[0]), x[0].dim())
        v = x[0].flip(ax) if a.get("reverse", 0) else x[0]
        out = v.cumsum(ax)
        if a.get("exclusive", 0):
            out = out - v
        return out.flip(ax) if a.get("reverse", 0) else out
    def _ArgMax(self, x, a):
        ax = _axis(a.get("axis", 0), x[0].dim())
        v = x[0].flip(ax) if a.get("select_last_index", 0) else x[0]
        out = v.argmax(dim=ax, keepdim=bool(a.get("keepdims", 1)))
        return (x[0].shape[ax] - 1 - out) if a.get("select_last_index", 0) else out
    def _ReduceMin(self, x, a):
        return _reduce(torch.amin, x[0], x[1] if len(x) > 1 else a.get("axes"), a.get("keepdims", 1),
                       a.get("noop_with_empty_axes", 0))
    def _ReduceMax(self, x, a):
        return _reduce(torch.amax, x[0], x[1] if len(x) > 1 else a.get("axes"), a.get("keepdims", 1),
                       a.get("noop_with_empty_axes", 0))

    # ---- dense -------------------------------------------------------------
    def _MatMul(self, x, a): return torch.matmul(x[0], x[1])
    def _Gemm(self, x, a):
        A = x[0].transpose(-1, -2) if a.get("transA", 0) else x[0]
        B = x[1].transpose(-1, -2) if a.get("transB", 0) else x[1]
        out = a.get("alpha", 1.0) * (A @ B)
        if len(x) > 2 and x[2] is not None:
            out = out + a.get("beta", 1.0) * x[2]
        return out
    def _LayerNormalization(self, x, a):
        ax = _axis(a.get("axis", -1), x[0].dim())
        shape = x[0].shape[ax:]
        bias = x[2] if len(x) > 2 else None
        return torch.nn.functional.layer_norm(x[0], shape, x[1], bias, a.get("epsilon", 1e-5))
    def _Softmax(self, x, a): return torch.softmax(x[0], dim=a.get("axis", -1))
