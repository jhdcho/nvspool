"""Small-size checks against the stock mlx-lm modules (no checkpoint, little memory).

1. Adapter (qwen_softmax): wanted equals the stock pick; weights equal the stock weights
   when used == wanted; adapter path output equals the stock block output.
2. PooledSwitchGLU paths A, B, C against stock SwitchGLU on the same quantized experts.
"""

import numpy as np
import mlx.core as mx
import mlx.nn as nn
try:
    from mlx_lm.models.qwen3_next.layers import Qwen3NextSparseMoeBlock
except ImportError:
    from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock
try:
    from mlx_lm.layers.moe import SwitchGLU
except ImportError:
    from mlx_lm.models.switch_layers import SwitchGLU

from nvspool.adapters import QwenSoftmax
from nvspool.pooled import PooledSwitchGLU


class Args:
    hidden_size = 256
    moe_intermediate_size = 128
    shared_expert_intermediate_size = 128
    norm_topk_prob = True
    num_experts = 32
    num_experts_per_tok = 8


def stock_block():
    mx.random.seed(0)
    b = Qwen3NextSparseMoeBlock(Args)
    nn.quantize(b, group_size=64, bits=4,
                class_predicate=lambda p, m: {"group_size": 64, "bits": 8} if p.endswith("gate") else hasattr(m, "to_quantized"))
    mx.eval(b.parameters())
    return b


def stacked_of(sw):
    out = {}
    for name in ("gate_proj", "up_proj", "down_proj"):
        p = getattr(sw, name)
        for s in ("weight", "scales", "biases"):
            out[f"{name}.{s}"] = p[s]
    return out


def test_adapter():
    b = stock_block()
    a = QwenSoftmax()
    x = mx.random.normal((1, 5, Args.hidden_size)).astype(mx.bfloat16)
    ref = b(x)
    raw, gates = a.scores(b, x)
    want = a.wanted(b, gates)
    stock_inds = mx.argpartition(mx.softmax(b.gate(x), axis=-1, precise=True), kth=-8, axis=-1)[..., -8:]
    assert mx.array_equal(mx.sort(want, -1), mx.sort(stock_inds, -1)).item()
    w = a.weights(b, gates, want)
    y = b.switch_mlp(x, want)
    out = a.combine(b, x, y, w)
    diff = mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)).max().item()
    assert diff == 0.0, diff
    return diff


def test_paths():
    b = stock_block()
    sw = b.switch_mlp
    st = stacked_of(sw)
    x = mx.random.normal((1, 1, Args.hidden_size)).astype(mx.bfloat16)
    ids = np.array([[[3, 17, 5, 30, 0, 9, 22, 11]]], dtype=np.uint32)
    ref = sw(x, mx.array(ids)).astype(mx.float32)
    meta = {"layer": 0}
    results = {}
    for path in "ABC":
        p = PooledSwitchGLU(sw, meta, bits=4, group_size=64, cap=Args.num_experts, path=path)
        p.load_stacked(dict(st))
        got = p.compute(x, ids).astype(mx.float32)
        rel = (mx.abs(got - ref).max() / mx.abs(ref).max()).item()
        results[path] = rel
        assert rel < 2e-2, (path, rel)
        # multi-token
        x5 = mx.random.normal((1, 5, Args.hidden_size)).astype(mx.bfloat16)
        ids5 = np.stack([np.random.default_rng(i).choice(32, 8, replace=False) for i in range(5)])[None].astype(np.uint32)
        r5 = sw(x5, mx.array(ids5)).astype(mx.float32)
        g5 = p.compute(x5, ids5).astype(mx.float32)
        rel5 = (mx.abs(g5 - r5).max() / mx.abs(r5).max()).item()
        assert rel5 < 2e-2, (path, rel5)
        results[path + "-multi"] = rel5
    # C with a partial pool: slots filled by fetch order, not expert id
    p = PooledSwitchGLU(sw, meta, bits=4, group_size=64, cap=10, path="C")
    p.add({e: {k: v[e] for k, v in st.items()} for e in [22, 3, 17, 5, 30, 0, 9, 11]})
    p.drop(30)
    p.add({31: {k: v[31] for k, v in st.items()}})
    ids2 = np.array([[[3, 17, 5, 31, 0, 9, 22, 11]]], dtype=np.uint32)
    got = p.compute(x, ids2).astype(mx.float32)
    ref2 = sw(x, mx.array(ids2)).astype(mx.float32)
    results["C-partial"] = (mx.abs(got - ref2).max() / mx.abs(ref2).max()).item()
    assert results["C-partial"] < 2e-2
    try:
        p.compute(x, np.array([[[30, 3, 17, 5, 0, 9, 22, 11]]], dtype=np.uint32))
        raise AssertionError("non-resident expert was computed")
    except RuntimeError:
        pass
    return results


if __name__ == "__main__":
    print("adapter max diff", test_adapter())
    print("paths rel err", test_paths())
    print("OK")
