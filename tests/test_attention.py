"""Bounded prefill attention (src/nvspool/attention.py) against stock.

    python -m tests.test_attention

1. The function on its own: end-aligned causal, square causal, an array mask, rows not a
   multiple of the block. Same output up to bf16 rounding, less peak memory.
2. A Qwen3NextAttention layer at head_dim 256 (as in Qwen3.6-35B-A3B) with a KV cache:
   a prompt prefilled in chunks then one decode step, patched vs stock.
3. Tiny Gemma 4 and GLM-4.7-Flash models (stock mlx-lm classes): a prompt prefilled in chunks
   then decode steps, patched vs stock. Blocking must happen after the first chunk, logits
   stay close, and the first chunk's logits are bit-identical (it always goes to stock).
"""

import mlx.core as mx
from mlx_lm.models import qwen3_next
try:
    from mlx_lm.layers.attention import create_attention_mask
except ImportError:
    from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache

from nvspool import attention as A

H, KV, D = 16, 2, 256


def _fn(Lq, Lk, budget_mb, mask="causal"):
    mx.random.seed(0)
    q = mx.random.normal((1, H, Lq, D)).astype(mx.bfloat16)
    k = mx.random.normal((1, KV, Lk, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, KV, Lk, D)).astype(mx.bfloat16)
    mx.eval(q, k, v)
    out = {}
    for name, b in (("stock", None), ("blocked", budget_mb)):
        A.install(b)
        mx.clear_cache()
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        o = A._QWEN_MOD.scaled_dot_product_attention(q, k, v, cache=None, scale=D ** -0.5, mask=mask)
        mx.eval(o)
        out[name] = (o, mx.get_peak_memory() - base)
    A.install(None)
    diff = mx.abs(out["stock"][0].astype(mx.float32) - out["blocked"][0].astype(mx.float32)).max().item()
    return diff, out["stock"][1], out["blocked"][1]


def test_function():
    rows = []
    for Lq, Lk, b in ((2048, 12000, 64), (2048, 2048, 16), (1000, 9000, 32)):
        diff, ms, mb = _fn(Lq, Lk, b)
        assert diff < 2e-3, diff
        assert mb < ms, (mb, ms)
        rows.append((Lq, Lk, round(ms / 1e6), round(mb / 1e6), diff))
    Lq, Lk = 512, 3000
    m = mx.arange(Lk)[None, :] <= (mx.arange(Lq)[:, None] + Lk - Lq)
    diff, ms, mb = _fn(Lq, Lk, 4, mask=m)
    assert diff < 2e-3, diff
    rows.append((Lq, Lk, round(ms / 1e6), round(mb / 1e6), diff))
    return rows


def _layer():
    args = qwen3_next.ModelArgs(
        model_type="qwen3_next", hidden_size=512, num_hidden_layers=1, intermediate_size=256,
        num_attention_heads=H, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=64,
        linear_value_head_dim=64, linear_conv_kernel_dim=4, num_experts=8, num_experts_per_tok=2,
        decoder_sparse_step=1, shared_expert_intermediate_size=64, mlp_only_layers=[],
        moe_intermediate_size=64, rms_norm_eps=1e-6, vocab_size=64, num_key_value_heads=KV,
        rope_theta=10000.0, partial_rotary_factor=0.25, max_position_embeddings=65536, head_dim=D,
        norm_topk_prob=True, full_attention_interval=1)
    mx.random.seed(1)
    layer = A._QWEN_MOD.Qwen3NextAttention(args)       # float32: differences are the blocking's alone
    mx.eval(layer.parameters())
    return layer


def _prefill(layer, x, chunk):
    cache = KVCache()
    outs = []
    for i in range(0, x.shape[1], chunk):
        h = x[:, i:i + chunk]
        mask = create_attention_mask(h, cache)
        o = layer(h, mask=mask, cache=cache)
        mx.eval(o)
        outs.append(o)
    step = layer(x[:, -1:], mask=None, cache=cache)       # one decode token after the prompt
    return mx.concatenate(outs, axis=1), step


def test_layer():
    layer = _layer()
    mx.random.seed(2)
    x = (mx.random.normal((1, 3000, 512)) * 0.5).astype(mx.float32)
    A.install(None)
    ref, ref_step = _prefill(layer, x, 1024)
    A.install(1)                                           # 1 MB: forces many blocks per call
    got, got_step = _prefill(layer, x, 1024)
    st = A.stats()
    A.install(None)
    d = mx.abs(ref - got).max().item() / (mx.abs(ref).max().item() + 1e-9)
    ds = mx.abs(ref_step - got_step).max().item() / (mx.abs(ref_step).max().item() + 1e-9)
    assert st["blocked_calls"] >= 2 and st["blocks"] > st["blocked_calls"], st
    assert d < 1e-3 and ds < 1e-3, (d, ds)
    return {"rel_diff_prefill": d, "rel_diff_decode_step": ds, "blocked_calls": st["blocked_calls"],
            "blocks": st["blocks"]}


def _model_run(m, ids, chunk, steps=3):
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(m)
    first, last = None, None
    for i in range(0, ids.shape[1], chunk):
        lg = m(ids[:, i:i + chunk], cache=cache)
        mx.eval(lg)
        first = lg if first is None else first
        last = lg[:, -1:]
    outs = [last]
    tok = mx.argmax(last, axis=-1)
    for _ in range(steps):
        lg = m(tok, cache=cache)
        mx.eval(lg)
        outs.append(lg)
        tok = mx.argmax(lg[:, -1:], axis=-1)
    return first, mx.concatenate(outs, axis=1)


def test_families():
    from tests.test_families import tiny_gemma, tiny_glm
    res = {}
    for name, build in (("gemma4", tiny_gemma), ("glm", tiny_glm)):
        m = build()
        mx.random.seed(3)
        ids = mx.random.randint(0, 256, (1, 300))
        A.install(None)
        f0, ref = _model_run(m, ids, 64)
        A.install(0.01)                                    # ~10 KB: blocks every call after chunk 1
        A.STATE.update(calls=0, blocked_calls=0, blocks=0)
        f1, got = _model_run(m, ids, 64)
        st = A.stats()
        A.install(None)
        d = (mx.abs(ref - got).max() / (mx.abs(ref).max() + 1e-9)).item()
        same_first = bool(mx.array_equal(f0, f1).item())
        assert st["blocked_calls"] >= 4 and st["blocks"] > st["blocked_calls"], (name, st)
        assert same_first, name
        assert d < 1e-3, (name, d)
        res[name] = {"rel_diff": d, "first_chunk_identical": same_first, **st}
    return res


if __name__ == "__main__":
    print("function (Lq, Lk, stock MB, blocked MB, max diff):", test_function())
    print("layer", test_layer())
    print("families", test_families())
    print("OK")
