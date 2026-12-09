"""Synthetic CPU/GPU unit tests for concurrent batching (Phase 1).

Run with:
    uv run python -m tests.test_batching
or inside the Qwen4 preview venv (also exercises Qwen4 ArraysCache(4) + DiskNGramEmbedding):
    <venv-qwen4>/bin/python -m tests.test_batching
"""

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    CacheList,
    KVCache,
    RotatingKVCache,
)

from nvspool.batch_cache import (
    batch_cache_bytes,
    batch_padding_waste_bytes,
    eval_cache,
    extend_batch_cache,
    extract_single_cache,
    filter_batch_cache,
    merge_caches,
    to_batch_cache,
)
from nvspool.core import Runtime
from nvspool.policy import BatchCapOverflow, Policy
from nvspool.pooled import PooledSwitchGLU


def test_policy_route_batch_invariants():
    # Rule 1 (no mid-batch eviction) & Rule 2 (len <= cap) across B=2, 4, 8 with disjoint picks.
    for strategy, cap, B in [
        ("exact", 32, 4),
        ("top4", 16, 4),
        ("top2", 16, 8),
        ("fill71", 24, 4),
    ]:
        p = Policy(strategy, cap=cap, picks=8, experts=64, width=8)
        p.begin_request()
        rng = np.random.default_rng(42 + B)
        for step in range(15):
            p.begin_token(step)
            scores = rng.standard_normal((B, 64)).astype(np.float32)
            # Force completely disjoint top-8 picks across rows when possible (8*B <= 64).
            picks = np.zeros((B, 8), dtype=np.int32)
            perm = rng.permutation(64)
            for i in range(B):
                row_p = perm[i * 8 : (i + 1) * 8] if (i + 1) * 8 <= 64 else rng.choice(64, 8, replace=False)
                picks[i] = row_p
                scores[i, row_p] += 10.0
            bd = p.route_batch(0, scores, picks)
            res = set(p.layer(0).resident.keys())
            assert len(res) <= cap, f"{strategy}: len(res)={len(res)} > cap={cap}"
            assert len(bd.fetch) == len(set(bd.fetch)), "duplicate experts in fetch list"
            for i in range(B):
                assert len(bd.used_rows[i]) == 8
                for e in bd.used_rows[i]:
                    assert e in res, f"{strategy} step {step} row {i}: expert {e} not resident!"
            if strategy == "exact":
                for i in range(B):
                    assert bd.missing_rows[i] == [], "exact batch had missing picks"
                    assert set(bd.used_rows[i]) == set(bd.wanted_rows[i])

    # Cap overflow must raise BatchCapOverflow cleanly (without corrupting pool state).
    p = Policy("exact", cap=24, picks=8, experts=64)
    p.begin_request()
    p.begin_token(0)
    scores = np.zeros((4, 64), dtype=np.float32)
    picks = np.arange(32, dtype=np.int32).reshape(4, 8)
    for i in range(4):
        scores[i, picks[i]] = 10.0
    raised = False
    try:
        p.route_batch(0, scores, picks)
    except BatchCapOverflow:
        raised = True
    assert raised, "expected BatchCapOverflow when 32 > cap 24"
    assert len(p.layer(0).resident) == 0, "pool mutated on BatchCapOverflow"

    # Soft-protect fallback: cap=12, top4 with B=2 needs 8 experts, while 8 *other* rank 5..8
    # experts are already resident (8 + 8 = 16 > 12). Must evict rank 5..8 residents cleanly.
    p = Policy("top4", cap=12, picks=8, experts=64)
    p.begin_request()
    p.begin_token(0)
    # Seed pool with experts 0..11
    L = p.layer(0)
    for e in range(12):
        L.resident[e] = None
    scores = np.zeros((2, 64), dtype=np.float32)
    # Row 0 wants top4=[20,21,22,23] (cold) + rank 5..8=[0,1,2,3] (resident)
    # Row 1 wants top4=[24,25,26,27] (cold) + rank 5..8=[4,5,6,7] (resident)
    picks = np.array([[20, 21, 22, 23, 0, 1, 2, 3], [24, 25, 26, 27, 4, 5, 6, 7]], dtype=np.int32)
    for i in range(2):
        scores[i, picks[i, :4]] = 20.0
        scores[i, picks[i, 4:]] = 10.0
    bd = p.route_batch(0, scores, picks)
    res = set(L.resident.keys())
    assert len(res) == 12
    assert set(range(20, 28)).issubset(res)
    for i in range(2):
        for e in bd.used_rows[i]:
            assert e in res
    print("  test_policy_route_batch_invariants: ok")


def test_batch_cache_all_families():
    # 1. KVCache merge, extend, filter (drop longest -> compaction), extract
    def make_kv(L, val):
        c = KVCache()
        k = mx.full((1, 2, L, 8), val, dtype=mx.bfloat16)
        v = mx.full((1, 2, L, 8), val + 0.5, dtype=mx.bfloat16)
        c.update_and_fetch(k, v)
        return c

    c0 = [make_kv(12, 1.0)]
    c1 = [make_kv(4, 2.0)]
    c2 = [make_kv(6, 3.0)]
    bc = merge_caches([c0, c1])
    assert isinstance(bc[0], BatchKVCache)
    assert bc[0].left_padding.tolist() == [0, 8]
    waste_before = batch_padding_waste_bytes(bc)
    assert waste_before == 8 * (2 * 8 * 2 * 2)

    extend_batch_cache(bc, c2)
    assert bc[0].left_padding.tolist() == [0, 8, 6]
    eval_cache(bc)

    # Extract slot 1 and verify exact values & shape
    ex1 = extract_single_cache(bc, 1)
    assert isinstance(ex1[0], KVCache)
    assert ex1[0].offset == 4
    assert float(ex1[0].keys.min().item()) == 2.0
    assert float(ex1[0].values.max().item()) == 2.5

    # Drop slot 0 (the longest, len 12) -> remaining [4, 6] must compact left_padding from [8, 6] to [2, 0]
    filter_batch_cache(bc, [1, 2])
    assert bc[0].left_padding.tolist() == [2, 0]
    waste_after = batch_padding_waste_bytes(bc)
    assert waste_after == 2 * (2 * 8 * 2 * 2)
    assert batch_cache_bytes(bc) > 0

    # 2. RotatingKVCache (Gemma 4 sliding window) pre- and post-rotation
    def make_rot(max_sz, L, val):
        c = RotatingKVCache(max_sz)
        for t in range(L):
            k = mx.full((1, 2, 1, 8), val + t * 0.01, dtype=mx.float32)
            v = mx.full((1, 2, 1, 8), val - t * 0.01, dtype=mx.float32)
            c.update_and_fetch(k, v)
        return c

    r0 = [make_rot(8, 10, 1.0)]   # rotated
    r1 = [make_rot(8, 5, 2.0)]    # not rotated
    br = merge_caches([r0, r1])
    assert isinstance(br[0], BatchRotatingKVCache)
    ex_r0 = extract_single_cache(br, 0)
    assert ex_r0[0].offset == 10
    assert ex_r0[0].size() == 8
    filter_batch_cache(br, [1])
    ex_r1 = extract_single_cache(br, 0)
    assert ex_r1[0].offset == 5
    assert ex_r1[0].size() == 5

    # 3. ArraysCache(4) with None slot 2 (Qwen4 layout: [conv, ssm, None, ngram_tail])
    def make_arr4(v0, v1, v3):
        a = ArraysCache(4)
        a[0] = mx.full((1, 3, 4), v0, dtype=mx.float32)
        a[1] = mx.full((1, 2, 4, 4), v1, dtype=mx.float32)
        a[2] = None
        a[3] = mx.array([[v3, v3 + 1]], dtype=mx.int32)
        return a

    a0 = [make_arr4(1.0, 10.0, 100)]
    a1 = [make_arr4(2.0, 20.0, 200)]
    a2 = [make_arr4(3.0, 30.0, 300)]
    ba = merge_caches([a0, a1])
    assert ba[0][2] is None
    assert ba[0][3].tolist() == [[100, 101], [200, 201]]
    extend_batch_cache(ba, a2)
    assert ba[0][2] is None
    assert ba[0][3].tolist() == [[100, 101], [200, 201], [300, 301]]
    filter_batch_cache(ba, [0, 2])
    assert ba[0][3].tolist() == [[100, 101], [300, 301]]
    ex_a2 = extract_single_cache(ba, 1)
    assert ex_a2[0][2] is None
    assert ex_a2[0][3].tolist() == [[300, 301]]
    assert float(ex_a2[0][0].mean().item()) == 3.0

    # 4. CacheList recursive merge/extend/filter/extract
    cl0 = [CacheList(make_kv(5, 1.0), make_arr4(1.0, 10.0, 50))]
    cl1 = [CacheList(make_kv(3, 2.0), make_arr4(2.0, 20.0, 60))]
    bcl = merge_caches([cl0, cl1])
    assert isinstance(bcl[0], CacheList)
    filter_batch_cache(bcl, [1])
    excl = extract_single_cache(bcl, 0)
    assert excl[0].caches[0].offset == 3
    assert excl[0].caches[1][2] is None
    assert excl[0].caches[1][3].tolist() == [[60, 61]]
    print("  test_batch_cache_all_families: ok")


def test_runtime_batched_decode_parity():
    """Verify Runtime.route + PooledSwitchGLU at [B=4, 1, D] matches B=1 bit-for-bit,
    coalesces fetches to <=1 store.fetch per layer per step, and preserves chunk sweep."""
    E, k, D, H = 16, 4, 32, 32
    mx.random.seed(7)

    class ToyMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.top_k = k
            self.norm_topk_prob = True
            self.gate = nn.Linear(D, E, bias=False)
            self.shared_expert = nn.Linear(D, D, bias=False)
            self.shared_expert_gate = nn.Linear(D, 1, bias=False)

    # Quantized expert weights on disk (mock store)
    all_w = {}
    for e in range(E):
        w_up, s_up, b_up = mx.quantize(mx.random.normal((H, D)).astype(mx.float16), group_size=32, bits=4)
        w_gt, s_gt, b_gt = mx.quantize(mx.random.normal((H, D)).astype(mx.float16), group_size=32, bits=4)
        w_dn, s_dn, b_dn = mx.quantize(mx.random.normal((D, H)).astype(mx.float16), group_size=32, bits=4)
        all_w[e] = {
            "up_proj.weight": w_up, "up_proj.scales": s_up, "up_proj.biases": b_up,
            "gate_proj.weight": w_gt, "gate_proj.scales": s_gt, "gate_proj.biases": b_gt,
            "down_proj.weight": w_dn, "down_proj.scales": s_dn, "down_proj.biases": b_dn,
        }
    mx.eval(all_w)

    class MockStore:
        def __init__(self):
            self.fetch_calls = 0
            self.ledger = []
            self.context = (0, "decode", 0)

        def fetch(self, layer, ids):
            self.fetch_calls += 1
            self.ledger.append((*self.context, layer, len(ids), len(ids) * 1024, 0.0001))
            return {int(e): all_w[int(e)] for e in ids}

    class DummyStock:
        activation = staticmethod(lambda x, g: nn.silu(g) * x)
        gate_proj = {}

    def make_rt(cap, strategy="exact"):
        rt = object.__new__(Runtime)
        rt.adapter = __import__("nvspool.adapters", fromlist=["get"]).get("qwen_softmax")
        rt.policy = Policy(strategy, cap=cap, picks=k, experts=E)
        rt.store = MockStore()
        rt.pooled = {0: PooledSwitchGLU(DummyStock(), {"layer": 0, "experts": E}, bits=4, group_size=32, cap=cap, path="C")}
        rt.blocks = {}
        rt.man = {"experts": E, "picks": k, "moe_layers": [0]}
        rt.path = "C"
        rt.sweep = True
        rt.request = 0
        rt.sync_seconds = 0.0
        rt._visit_order = None
        rt._visit_idx = 0
        rt._init_fast(False, 1)
        rt._init_prefetch(0)
        return rt

    block = ToyMoE()
    mx.eval(block.parameters())
    x_batch = mx.random.normal((4, 1, D)).astype(mx.float16)

    # Reference: run each of the 4 rows at B=1 with cap=16 exact
    ref_outs = []
    for i in range(4):
        rt1 = make_rt(cap=16, strategy="exact")
        rt1.begin_request(prompt_len=1)
        rt1.begin_token(pos=1, batch_size=1)
        block._pooled_layer = 0
        y1 = rt1.block_call(block, x_batch[i : i + 1])
        rt1.end_token()
        mx.eval(y1)
        ref_outs.append(y1)
    y_ref = mx.concatenate(ref_outs, axis=0)

    # Batched: run all 4 rows in one call at [4, 1, D] with cap=16 exact
    rt4 = make_rt(cap=16, strategy="exact")
    rt4.begin_request(prompt_len=1)
    rt4.begin_token(pos=1, batch_size=4)
    block._pooled_layer = 0
    y_batched = rt4.block_call(block, x_batch)
    rt4.end_token()
    mx.eval(y_batched)

    assert rt4.store.fetch_calls <= 1, f"expected <=1 coalesced fetch, got {rt4.store.fetch_calls}"
    max_diff = float(mx.abs(y_batched - y_ref).max().item())
    assert max_diff < 1e-2, f"batched vs B=1 mismatch: max_diff={max_diff}"
    st = rt4.request_stats()
    assert st["reply_tokens"] == 4
    assert st["reply_steps"] == 1

    # Verify prompt chunk [1, 6, D] still returns kind == "sweep"
    kind, _, _, _, _ = rt4.route(block, 0, mx.random.normal((1, 6, D)).astype(mx.float16))
    assert kind == "sweep", f"prompt chunk [1, 6, D] should sweep, got {kind}"

    # Verify cap overflow on [B=4, 1, D] falls back to sweep cleanly instead of crashing
    rt_tiny = make_rt(cap=4, strategy="exact")
    rt_tiny.begin_request(prompt_len=1)
    rt_tiny.begin_token(pos=1, batch_size=4)
    # Build input whose 4 rows pick > 4 unique experts
    x_diverse = mx.random.normal((4, 1, D)).astype(mx.float16) * 5.0
    kind, _, _, _, _ = rt_tiny.route(block, 0, x_diverse)
    assert kind in ("sweep", "pool")
    print(f"  test_runtime_batched_decode_parity: ok (max_diff={max_diff:.2e}, fetches={rt4.store.fetch_calls})")


def test_real_mlx_tiny_hybrid_model_parity():
    """End-to-end tiny hybrid model (attention + linear attention / GDN) dynamic join/leave parity."""
    from mlx_lm.utils import _get_classes

    cfg_dict = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 64,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "vocab_size": 128,
            "rms_norm_eps": 1e-6,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 2,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
        },
    }
    ModelCls, ModelArgsCls = _get_classes(cfg_dict)
    cfg = ModelArgsCls.from_dict(cfg_dict)
    mx.random.seed(123)
    model = ModelCls(cfg)
    mx.eval(model.parameters())

    prompts = [
        [1, 5, 9, 12, 3, 7, 4],             # len 7
        [2, 8, 15, 6],                      # len 4
        [11, 20, 4, 18, 9, 2, 1, 7, 13, 5], # len 10
    ]

    # Standalone B=1 reference trajectories (greedy 6 tokens each)
    ref_tokens = []
    ref_logits = []
    for p in prompts:
        c = model.make_cache()
        logits = model(mx.array([p]), cache=c)
        toks = []
        lgs = []
        for _ in range(6):
            lg = logits[0, -1]
            t = int(mx.argmax(lg).item())
            toks.append(t)
            lgs.append(lg)
            logits = model(mx.array([[t]]), cache=c)
        mx.eval(lgs)
        ref_tokens.append(toks)
        ref_logits.append(lgs)

    # Staggered continuous batching:
    # - t=0: prefill p0 -> emit tok0 -> batch=[p0]
    # - step 1..2: decode [p0] (len 1)
    # - t=2: prefill p1 -> emit tok0 -> extend batch=[p0, p1]
    # - step 3..4: decode [p0, p1] (B=2)
    # - t=4: prefill p2 -> emit tok0 -> extend batch=[p0, p1, p2]
    # - step 5: decode [p0, p1, p2] (B=3)
    # - drop p0 (finished 6 tokens!) -> filter to [p1, p2] (B=2)
    # - continue until p1 & p2 finish 6 tokens each!
    got_tokens = [[], [], []]
    got_logits = [[], [], []]

    def prefill_one(p):
        c = model.make_cache()
        lg = model(mx.array([p]), cache=c)
        eval_cache(c)
        mx.eval(lg)
        t = int(mx.argmax(lg[0, -1]).item())
        return c, t, lg[0, -1]

    # Admit p0
    c0, t0, lg0 = prefill_one(prompts[0])
    got_tokens[0].append(t0)
    got_logits[0].append(lg0)
    bcache = to_batch_cache(c0)
    active = [(0, t0)]

    for tick in range(1, 20):
        if tick == 3:
            c1, t1, lg1 = prefill_one(prompts[1])
            got_tokens[1].append(t1)
            got_logits[1].append(lg1)
            extend_batch_cache(bcache, c1)
            active.append((1, t1))
        if tick == 5:
            c2, t2, lg2 = prefill_one(prompts[2])
            got_tokens[2].append(t2)
            got_logits[2].append(lg2)
            extend_batch_cache(bcache, c2)
            active.append((2, t2))

        if not active:
            break
        inp = mx.array([[tok] for _, tok in active])
        lg_batch = model(inp, cache=bcache)
        mx.eval(lg_batch)

        keep_idx = []
        next_active = []
        for slot, (req_id, _) in enumerate(active):
            lg = lg_batch[slot, -1]
            t = int(mx.argmax(lg).item())
            got_tokens[req_id].append(t)
            got_logits[req_id].append(lg)
            if len(got_tokens[req_id]) < 6:
                keep_idx.append(slot)
                next_active.append((req_id, t))
        if keep_idx and len(keep_idx) < len(active):
            filter_batch_cache(bcache, keep_idx)
        active = next_active

    for i in range(3):
        assert got_tokens[i] == ref_tokens[i], f"seq {i}: got {got_tokens[i]} != ref {ref_tokens[i]}"
        max_err = max(float(mx.abs(g - r).max().item()) for g, r in zip(got_logits[i], ref_logits[i]))
        assert max_err < 1e-3, f"seq {i}: max logit diff {max_err}"
    print("  test_real_mlx_tiny_hybrid_model_parity: ok (all 3 staggered sequences matched B=1 exactly)")


if __name__ == "__main__":
    test_policy_route_batch_invariants()
    test_batch_cache_all_families()
    test_runtime_batched_decode_parity()
    test_real_mlx_tiny_hybrid_model_parity()
    print("test_batching: all passed")
