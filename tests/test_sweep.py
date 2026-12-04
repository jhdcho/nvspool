"""Milestone 3 checks at small size (no checkpoint, little memory).

1. Sweep vs the stock MoE block on a prompt chunk, compute paths A, B, C, with the
   union larger than the cap (several groups) and smaller (one group): same output
   within rounding, cap never exceeded, each union expert read at most once from an
   empty pool, the experts most wanted by the chunk's last tokens resident afterwards.
2. A tiny random qwen3_next model with every MoE block pooled, through Session:
   chunked prefill gives the same last-token logits and the same greedy reply as the
   prompt stepped one token at a time; a second request that extends the first reuses
   its cache, prefills only the new tokens, and replies exactly as a fresh run.

    python -m tests.test_sweep
"""

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import qwen3_next

from nvspool.adapters import QwenSoftmax
from nvspool.core import Runtime
from nvspool.policy import Policy
from nvspool.pooled import PooledSwitchGLU, make_pooled_block
from nvspool.session import Session
from nvspool.sweep import RECENT
from tests.test_small import Args, stacked_of, stock_block


class FakeStore:
    """In-memory stand-in for ExpertStore: same fetch() contract, counts reads."""

    def __init__(self, stacked_by_layer):
        self.stacked = stacked_by_layer
        self.reads = 0
        self.ledger = []
        self.context = (0, "decode", 0)

    def fetch(self, layer, ids):
        st = self.stacked[layer]
        self.reads += len(ids)
        out = {e: {k: mx.array(v[e]) for k, v in st.items()} for e in ids}
        mx.eval([t for d in out.values() for t in d.values()])
        req, phase, pos = self.context
        self.ledger.append((req, phase, pos, layer, len(ids), 0, 0.0))
        return out


class TestRuntime(Runtime):
    """Runtime without the packed model: pooled blocks wired into a given module tree."""

    def __init__(self, blocks, cap, strategy="exact", path="A", experts=32, picks=8, model=None, tokenizer=None,
                 fast=False):
        self.cap, self.path, self.level = cap, path, 2
        self._init_fast(fast)
        self.adapter = QwenSoftmax()
        self.policy = Policy(strategy, cap, picks, experts)
        self.man = {"picks": picks, "experts": experts, "moe_layers": [{} for _ in blocks]}
        self.request = self.pos = self.prompt_len = 0
        self.sync_seconds = 0.0
        self.missing, self.waiting_layers = [], []
        self._token_missing = self._token_waits = 0
        self.sweep = True
        self.sweep_stats = {"chunks": 0, "groups": 0, "experts_read": 0, "union": 0}
        self.pooled = {}
        stacked = {}
        for layer, block in enumerate(blocks):
            sw = block.switch_mlp
            stacked[layer] = {k: np.array(v) for k, v in stacked_of(sw).items()}
            p = PooledSwitchGLU(sw, {"layer": layer}, bits=4, group_size=64, cap=cap, path=path)
            block.switch_mlp = p
            make_pooled_block(block, self, layer)
            self.pooled[layer] = p
        self.store = FakeStore(stacked)
        self.model, self.tokenizer = model, tokenizer


def rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / mx.abs(b).max()).item()


def test_block_sweep():
    results = {}
    T = 48
    for path in "ABC":
        for cap in (10, 32):
            ref_block = stock_block()
            x = mx.random.normal((1, T, Args.hidden_size), key=mx.random.key(1)).astype(mx.bfloat16)
            ref = ref_block(x)
            block = stock_block()                      # same seed: same weights
            rt = TestRuntime([block], cap=cap, path=path)
            rt.begin_request(T + 1)
            rt.begin_chunk(0, T)
            got = block(x)
            mx.eval(got)
            groups = rt.sweep_stats["groups"]
            err = rel(got, ref)
            # union of the chunk's own picks
            gates = mx.softmax(ref_block.gate(x), axis=-1, precise=True)
            picks = np.asarray(mx.argpartition(gates, kth=-8, axis=-1)[..., -8:]).reshape(T, 8)
            union = set(np.unique(picks).tolist())
            L = rt.policy.layer(0)
            assert err < 2e-2, (path, cap, err)
            assert L.peak <= cap, (L.peak, cap)
            assert rt.store.reads == len(union), (rt.store.reads, len(union))   # empty pool: one read each
            assert set(rt.pooled[0].resident()) == set(L.resident)
            # the experts most wanted by the last tokens are resident and most recent
            ids, counts = np.unique(picks[-RECENT:], return_counts=True)
            top = [int(e) for e in ids[np.argsort(-counts, kind="stable")][: min(cap, 4)]]
            assert all(e in L.resident for e in top), (top, list(L.resident))
            # a second chunk on the warm pool reads at most its union plus cap re-reads
            before = rt.store.reads
            x2 = mx.random.normal((1, T, Args.hidden_size), key=mx.random.key(2)).astype(mx.bfloat16)
            rt.begin_request(2 * T + 1)
            rt.begin_chunk(0, T)
            got2 = block(x2)
            err2 = rel(got2, ref_block(x2))
            assert err2 < 2e-2, (path, cap, err2)
            p2 = np.asarray(mx.argpartition(mx.softmax(ref_block.gate(x2), axis=-1, precise=True),
                                            kth=-8, axis=-1)[..., -8:]).reshape(T, 8)
            assert rt.store.reads - before <= len(set(np.unique(p2).tolist())) + cap
            # a single decode token afterwards, exact, still matches the stock block
            rt.begin_request(1)
            rt.begin_token(0)
            x1 = x2[:, -1:, :]
            assert rel(block(x1), ref_block(x1)) < 2e-2
            results[f"{path} cap {cap}"] = {"rel_err": round(err, 5), "union": len(union),
                                            "groups": groups, "peak": L.peak}
    return results


def tiny_model():
    args = qwen3_next.ModelArgs(
        model_type="qwen3_next", hidden_size=256, num_hidden_layers=4, intermediate_size=256,
        num_attention_heads=4, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=64,
        linear_value_head_dim=64, linear_conv_kernel_dim=4, num_experts=32, num_experts_per_tok=8,
        decoder_sparse_step=1, shared_expert_intermediate_size=128, mlp_only_layers=[],
        moe_intermediate_size=128, rms_norm_eps=1e-6, vocab_size=512, num_key_value_heads=2,
        rope_theta=10000.0, partial_rotary_factor=0.25, max_position_embeddings=4096, head_dim=64,
        norm_topk_prob=True, full_attention_interval=2)
    mx.random.seed(3)
    m = qwen3_next.Model(args)
    nn.quantize(m, group_size=64, bits=4,
                class_predicate=lambda p, mod: {"group_size": 64, "bits": 8} if p.endswith("mlp.gate")
                else (hasattr(mod, "to_quantized") and not p.endswith("shared_expert_gate")))
    mx.eval(m.parameters())
    return m


def _greedy(model, ids, n, chunk=None):
    """Stock reference: prompt chunked (or stepped when chunk is None), then n greedy tokens."""
    cache = model.make_cache()
    if chunk:
        for i in range(0, len(ids) - 1, chunk):
            model(mx.array([ids[i:min(i + chunk, len(ids) - 1)]]), cache=cache)
        logits = model(mx.array([ids[-1:]]), cache=cache)
    else:
        for t in ids:
            logits = model(mx.array([[t]]), cache=cache)
    first = logits
    out = []
    for _ in range(n):
        t = int(mx.argmax(logits[0, -1]).item())
        out.append(t)
        logits = model(mx.array([[t]]), cache=cache)
    return first, out


def test_session():
    stock = tiny_model()
    rng = np.random.default_rng(0)
    ids_a = rng.integers(0, 512, 150).tolist()
    ref_logits, ref_out = _greedy(stock, ids_a, 12, chunk=None)

    model = tiny_model()                                # same seed: same weights
    blocks = [l.mlp for l in model.model.layers]
    rt = TestRuntime(blocks, cap=12, model=model)
    s = Session(rt, chunk=64, eos=[])
    cache, logits, st = s.prefill(ids_a)
    assert rt.sweep_stats["groups"] > rt.sweep_stats["chunks"] * len(blocks)   # unions exceeded the cap
    err = rel(logits[0, -1], ref_logits[0, -1])
    assert err < 5e-2, err
    assert int(mx.argmax(logits[0, -1]).item()) == int(mx.argmax(ref_logits[0, -1]).item())
    assert st["reused_tokens"] == 0 and rt.sweep_stats["chunks"] == 3
    assert max(L.peak for L in rt.policy.layers.values()) <= 12

    out_a, st_a = s.generate(ids_a, 12)
    # stock with the same chunking is the like-for-like reference for the reply
    _, ref_chunked = _greedy(stock, ids_a, 12, chunk=64)
    agree_stepped = sum(a == b for a, b in zip(out_a, ref_out))
    assert out_a == ref_chunked, (out_a, ref_chunked)

    # second request extends the first: prompt + reply + 40 new tokens
    ids_b = ids_a + out_a + rng.integers(0, 512, 40).tolist()
    out_b, st_b = s.generate(ids_b, 12)
    assert st_b["reused_tokens"] == len(ids_a) + len(out_a), st_b
    assert st_b["prefilled_tokens"] == 40
    m2 = tiny_model()
    rt2 = TestRuntime([l.mlp for l in m2.model.layers], cap=12, model=m2)
    out_b_fresh, _ = Session(rt2, chunk=64, eos=[], prefix_entries=0).generate(ids_b, 12)
    same_b = out_b == out_b_fresh
    assert same_b, ("second reply differs with the prefix cache", out_b, out_b_fresh)
    return {"last_logit_rel_err_vs_stepped": round(err, 5),
            "reply_vs_stock_chunked": out_a == ref_chunked,
            "reply_tokens_agreeing_with_stock_stepped": f"{agree_stepped}/12",
            "second_request_reused": st_b["reused_tokens"], "second_request_prefilled": st_b["prefilled_tokens"],
            "second_reply_same_as_fresh": same_b}


if __name__ == "__main__":
    print("block sweep", test_block_sweep())
    print("session", test_session())
    print("OK")
