"""Gemma 4 and GLM-4.7-Flash through the runtime, at small size (FAMILIES.md section 5a, T1).

    python -m tests.test_families          # PF_CPU=1 to keep it off the GPU

Tiny random models built from mlx-lm's own gemma4_text and glm4_moe_lite classes, experts
quantized 4-bit g64 (Gemma's router 8-bit, as in the real checkpoint), the rest float32.

1. Adapters against the stock routers, prompt rows and single rows: wanted equals the stock
   picks (as sets); weights for wanted equal the stock weights; the adapter's block output
   equals the stock block (GLM) or experts output (Gemma).
2. `exact` at a cap below the expert count, chunked prompt (the sweep) then greedy decode:
   the same tokens as the stock model, logits within float rounding. Pool within the cap,
   pool and policy agree. Paths A, C and fast C.
3. Decode prefetch under `exact` (k = 2, 4): identical tokens and bit-identical logits to
   prefetch off; prefetches issued.
4. the lossy default (Gemma `top4`: 4 of 8; GLM `top2`: 2 of 4): runs, the pool stays within the cap at every layer
   (checked every token), some picks are missing. With prefetch k2 too.
5. The real path: tiny checkpoint saved, packed, verified, opened by core.Runtime (ExpertStore
   reads); `exact` gives the stock tokens. Writes only to a temporary directory.
7. Layer-major prefill (2026-11-18): multi-chunk prompts, with and without the blind first-group
   read and deterministic sums: the stock tokens, logits within float rounding, the pool within
   the cap, each expert of a layer's union read about once per prompt (not once per chunk).
6. Stock arithmetic (2026-11-18): path C fast, `exact`, one-chunk prompts on both sides of
   MLX's gather_qmm kernel switch (sorted from 64 picks, batched kernel from 4 rows per
   expert): logits bit-identical to stock, prompt and reply.
Writes nothing outside a temporary directory.
"""

import os

import numpy as np
import mlx.core as mx
import mlx.nn as nn

if os.environ.get("PF_CPU"):
    mx.set_default_device(mx.cpu)

from nvspool import adapters
from nvspool.core import Runtime
from nvspool.policy import Policy
from nvspool.pooled import PooledSwitchGLU, make_pooled_block, make_split_hooks
from nvspool.session import Session
from tests.test_prefetch import PrefetchStore
from tests.test_small import stacked_of

NEW = 20


TINY_CFG = {}   # family -> the config dict its tiny model was built from


# ----- tiny models -------------------------------------------------------------------
def _quantize(m, router_8bit):
    def pred(p, mod):
        if not hasattr(mod, "to_quantized"):
            return False
        if "switch_glu" in p or "switch_mlp" in p:
            return True
        if router_8bit and p.endswith("router.proj"):
            return {"group_size": 64, "bits": 8}
        return False
    nn.quantize(m, group_size=64, bits=4, class_predicate=pred)


def tiny_gemma(seed=0):
    from mlx_lm.models import gemma4_text as G
    lt = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"]
    args = G.ModelArgs.from_dict(cfg := {
        "model_type": "gemma4_text", "hidden_size": 128, "intermediate_size": 96, "moe_intermediate_size": 64,
        "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 1, "head_dim": 32,
        "global_head_dim": 64, "num_hidden_layers": 4, "layer_types": lt, "num_experts": 32, "top_k_experts": 8,
        "enable_moe_block": True, "vocab_size": 256, "vocab_size_per_layer_input": 256,
        "hidden_size_per_layer_input": 0, "sliding_window": 16, "attention_k_eq_v": True, "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0, "tie_word_embeddings": True, "num_kv_shared_layers": 0,
        "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
                            "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}}})
    mx.random.seed(seed)
    m = G.Model(args)
    try:
        from mlx_lm.models.gemma4_text.layers import Router as GemmaRouter
    except ImportError:
        GemmaRouter = G.Router
    for _, r in [(n, x) for n, x in m.named_modules() if isinstance(x, GemmaRouter)]:
        r.scale = mx.random.normal(r.scale.shape) * 0.5 + 1.0
        r.per_expert_scale = mx.random.uniform(0.5, 1.5, r.per_expert_scale.shape)
        r.proj.weight = mx.random.normal(r.proj.weight.shape) * 0.5
    TINY_CFG["gemma4"] = cfg
    _quantize(m, router_8bit=True)
    mx.eval(m.parameters())
    return m


def tiny_glm(seed=0):
    from mlx_lm.models import glm4_moe_lite as Z
    args = Z.ModelArgs.from_dict(cfg := {
        "model_type": "glm4_moe_lite", "hidden_size": 128, "intermediate_size": 192, "moe_intermediate_size": 64,
        "num_attention_heads": 4, "num_key_value_heads": 4, "num_hidden_layers": 5, "first_k_dense_replace": 1,
        "n_routed_experts": 16, "num_experts_per_tok": 4, "n_shared_experts": 1, "n_group": 1, "topk_group": 1,
        "kv_lora_rank": 16, "q_lora_rank": 24, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8,
        "routed_scaling_factor": 1.8, "norm_topk_prob": True, "topk_method": "noaux_tc", "vocab_size": 256,
        "rms_norm_eps": 1e-5, "rope_theta": 1e6, "max_position_embeddings": 4096, "partial_rotary_factor": 1.0,
        "tie_word_embeddings": False, "attention_bias": False})
    mx.random.seed(seed)
    m = Z.Model(args)
    try:
        from mlx_lm.models.glm4_moe_lite.layers import Glm4MoeLiteMoE as GlmMoE
    except ImportError:
        GlmMoE = Z.Glm4MoeLiteMoE
    for n, x in m.named_modules():
        if isinstance(x, GlmMoE):
            x.gate.weight = mx.random.normal(x.gate.weight.shape) * 0.3
            x.gate.e_score_correction_bias = mx.random.normal(x.gate.e_score_correction_bias.shape) * 0.05
    TINY_CFG["glm"] = cfg
    _quantize(m, router_8bit=False)
    mx.eval(m.parameters())
    return m


FAMS = {
    # name: (builder, adapter, experts, picks, cap, lossy strategy)
    "gemma4": (tiny_gemma, "gemma4_router", 32, 8, 12, "top4"),
    "glm": (tiny_glm, "glm_sigmoid", 16, 4, 6, "top2"),
}


def moe_parts(name, m):
    """[(layer index, block-or-experts module, attr, router)] in layer order."""
    out = []
    for i, lay in enumerate(m.model.layers if name == "glm" else m.model.layers):
        if name == "gemma4":
            out.append((i, lay.experts, "switch_glu", lay.router))
        elif hasattr(lay.mlp, "switch_mlp"):
            out.append((i, lay.mlp, "switch_mlp", lay.mlp))
    return out


class FamRuntime(Runtime):
    """Runtime without a packed model: pooled modules wired into a tiny model's tree, the way
    core.Runtime._build wires them (split hooks for Gemma, the pooled block for GLM)."""

    def __init__(self, name, model, strategy="exact", path="C", fast=True, prefetch=0):
        _, adapter, experts, picks, cap, _ = FAMS[name]
        self.cap, self.path, self.level = cap, path, 2
        self._init_fast(fast, check_every=1)
        self.adapter = adapters.get(adapter)
        self.policy = Policy(strategy, cap, picks, experts)
        parts = moe_parts(name, model)
        self.man = {"picks": picks, "experts": experts, "moe_layers": [{} for _ in parts]}
        self.request = self.pos = self.prompt_len = 0
        self.sync_seconds = 0.0
        self.missing, self.waiting_layers = [], []
        self._token_missing = self._token_waits = 0
        self.sweep = True
        self.stock_sweep = path == "C"     # as core.Runtime for Gemma 4 and GLM
        self.sweep_stats = {"chunks": 0, "groups": 0, "experts_read": 0, "union": 0}
        self.pooled, self.blocks, self._split = {}, {}, {}
        stacked = {}
        for layer, (_, block, attr, router) in enumerate(parts):
            sw = getattr(block, attr)
            stacked[layer] = {k: np.array(v) for k, v in stacked_of(sw).items()}
            p = PooledSwitchGLU(sw, {"layer": layer, "experts": experts}, bits=4, group_size=64, cap=cap, path=path)
            setattr(block, attr, p)
            self.pooled[layer] = p
            if self.adapter.split:
                make_split_hooks(router, block, self, layer)
                self.blocks[layer] = router
            else:
                make_pooled_block(block, self, layer)
                self.blocks[layer] = block
        self.store = PrefetchStore(stacked)
        self.model, self.tokenizer = model, None
        self._init_prefetch(prefetch)


def stock_greedy(model, ids, n, chunk):
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    for i in range(0, len(ids) - 1, chunk):
        model(mx.array([ids[i:min(i + chunk, len(ids) - 1)]]), cache=cache)
    logits = model(mx.array([ids[-1:]]), cache=cache)
    out, steps = [], []
    tok = int(mx.argmax(logits[0, -1]).item())
    for _ in range(n):
        out.append(tok)
        logits = model(mx.array([[tok]]), cache=cache)
        steps.append(np.array(logits[0, -1].astype(mx.float32)))
        tok = int(mx.argmax(logits[0, -1]).item())
    return out, steps


def rt_greedy(rt, ids, n, chunk, session=None):
    """Same schedule as stock_greedy through Session.prefill (or the given session) and
    per-token begin/end."""
    m = rt.model
    s = session or Session(rt, chunk=chunk, eos=[], prefix_entries=0)
    cache, logits, _ = s.prefill(ids)
    out, steps = [], []
    tok = int(mx.argmax(logits[0, -1]).item())
    for i in range(n):
        out.append(tok)
        rt.begin_token(len(ids) + i)
        logits = m(mx.array([[tok]]), cache=cache)
        rt.end_token()
        mx.eval(logits)
        steps.append(np.array(logits[0, -1].astype(mx.float32)))
        tok = int(mx.argmax(logits[0, -1]).item())
    rt.end_request()
    return out, steps


def peak(rt):
    return max(L.peak for L in rt.policy.layers.values())


# ----- 1. adapters against the stock routers ------------------------------------------
def test_adapters(name):
    builder, adapter, experts, picks, _, _ = FAMS[name]
    m = builder()
    a = adapters.get(adapter)
    worst = 0.0
    for rows in (7, 1):
        for li, block, attr, router in moe_parts(name, m):
            x = mx.random.normal((1, rows, m.args.hidden_size), key=mx.random.key(li + rows))
            if name == "gemma4":
                s_idx, s_w = router(x)
            else:
                s_idx, s_w = block.gate(x)
            _, gates = a.scores(router, x)
            want = a.wanted(router, gates)
            mx.eval(s_idx, s_w, want)
            S, W = np.asarray(s_idx).reshape(-1, picks), np.asarray(want).reshape(-1, picks)
            for r in range(S.shape[0]):
                assert set(S[r].tolist()) == set(W[r].tolist()), (name, li, rows, r, S[r], W[r])
            # weights in the stock order: equal to the stock weights
            mine = a.weights(router, gates, s_idx)
            assert np.allclose(np.asarray(mine), np.asarray(s_w), rtol=1e-5, atol=1e-6), (name, li)
            # block output through the adapter, stock indices on the stock experts
            sw = getattr(block, attr)
            y = sw(x if name == "glm" else x, s_idx)
            if name == "gemma4":
                ref = type(block).__call__(block, x, s_idx, s_w)
                got = a.combine(block, x, y, mine)
            else:
                ref = type(block).__call__(block, x)
                got = a.combine(block, x, y, mine)
            err = (mx.abs(got - ref).max() / mx.abs(ref).max()).item()
            worst = max(worst, err)
            assert err < 1e-5, (name, li, rows, err)
    return {"layers": len(moe_parts(name, m)), "max_rel_err_block": worst}


# ----- 2. exact through the runtime = stock ------------------------------------------
def test_exact(name):
    builder = FAMS[name][0]
    rng = np.random.default_rng(7)
    ids = rng.integers(0, 256, 90).tolist()
    ref, ref_logits = stock_greedy(builder(), ids, NEW, chunk=32)
    res = {}
    for path, fast in (("A", False), ("C", False), ("C", True)):
        m = builder()
        rt = FamRuntime(name, m, "exact", path=path, fast=fast)
        out, logits = rt_greedy(rt, ids, NEW, chunk=32)
        err = max(float(np.abs(a - b).max() / np.abs(b).max()) for a, b in zip(logits, ref_logits))
        assert out == ref, (name, path, fast, out, ref)
        assert err < 1e-4, (name, path, fast, err)
        assert peak(rt) <= rt.cap, (peak(rt), rt.cap)
        rt.check_pools()
        assert rt.sweep_stats["chunks"] > 0 and rt.sweep_stats["union"] > 0
        assert sum(rt.missing) == 0
        res[f"{path}{'-fast' if fast else ''}"] = {"same_tokens": True, "max_rel_logit_err": err,
                                                  "peak": peak(rt), "sweep_groups": rt.sweep_stats["groups"]}
    res["tokens"] = len(ref)
    return res


def test_stock_bitwise(name):
    builder = FAMS[name][0]
    rng = np.random.default_rng(11)
    res = {}
    for n in (6, 12, 20, 40, 70):
        ids = rng.integers(0, 256, n).tolist()
        ref, ref_logits = stock_greedy(builder(), ids, 8, chunk=4096)
        rt = FamRuntime(name, builder(), "exact", path="C", fast=True)
        out, logits = rt_greedy(rt, ids, 8, chunk=4096)
        diff = max(float(np.abs(a - b).max()) for a, b in zip(logits, ref_logits))
        assert out == ref and diff == 0.0, (name, n, diff)
        res[n] = {"picks": (n - 1) * FAMS[name][3], "groups": rt.sweep_stats["groups"]}
    return res


def test_layer_major(name):
    from nvspool import layermajor as LM
    builder = FAMS[name][0]
    rng = np.random.default_rng(5)
    ids = rng.integers(0, 256, 150).tolist()
    ref, ref_logits = stock_greedy(builder(), ids, NEW, chunk=32)
    res = {}
    for pmin, det in ((10**9, False), (64, False), (64, True)):
        rt = FamRuntime(name, builder(), "exact", path="C", fast=True)
        s = LM.LayerMajorSession(rt, chunk=32, eos=[], prefix_entries=0, prefetch_min=pmin, deterministic=det)
        out, logits = rt_greedy(rt, ids, NEW, chunk=32, session=s)
        err = max(float(np.abs(a - b).max() / np.abs(b).max()) for a, b in zip(logits, ref_logits))
        lm = s.last_lm_stats
        assert lm is not None and lm["layers"] == len(rt.pooled), lm
        assert out == ref, (name, pmin, det, out, ref)
        assert err < 1e-4, (name, pmin, det, err)
        assert peak(rt) <= rt.cap and lm["peak_live"] <= rt.cap, (peak(rt), lm["peak_live"], rt.cap)
        rt.check_pools()
        # read once per prompt: at most the union plus prefetch waste and warm re-reads
        assert lm["experts_read"] <= lm["union"] + lm["prefetch_wasted"] + lm["prefetch_rereads"] + 0, lm
        res[f"pmin{pmin}-det{det}"] = {"same_tokens": True, "max_rel_logit_err": err,
                                      "experts_read": lm["experts_read"], "union": lm["union"],
                                      "chunks": -(-(len(ids) - 1) // 32)}
    return res


# ----- 3. prefetch under exact: bit-identical ----------------------------------------
def test_prefetch_exact(name):
    builder = FAMS[name][0]
    ids = np.random.default_rng(11).integers(0, 256, 80).tolist()
    off, off_logits = rt_greedy(FamRuntime(name, builder(), "exact", prefetch=0), ids, NEW, chunk=32)
    res = {}
    for k in (2, 4):
        rt = FamRuntime(name, builder(), "exact", prefetch=k)
        out, logits = rt_greedy(rt, ids, NEW, chunk=32)
        assert out == off, (name, k)
        assert all(np.array_equal(a, b) for a, b in zip(logits, off_logits)), f"{name} k={k}: logits differ"
        assert rt.prefetch_stats["issued"] > 0
        assert peak(rt) <= rt.cap
        res[f"k{k}"] = dict(rt.prefetch_stats)
    return res


# ----- 4. the lossy strategy runs under the cap ----------------------------------------------------
def test_lossy(name):
    builder, strat = FAMS[name][0], FAMS[name][5]
    ids = np.random.default_rng(13).integers(0, 256, 80).tolist()
    res = {}
    for k in (0, 2):
        rt = FamRuntime(name, builder(), strat, prefetch=k)
        out, _ = rt_greedy(rt, ids, NEW, chunk=32)
        assert len(out) == NEW
        assert peak(rt) <= rt.cap
        rt.check_pools()
        res[f"k{k}"] = {"picks_missing_per_token": float(np.mean(rt.missing)), "peak": peak(rt),
                        "kept_per_layer": rt.policy.r}
    assert res["k0"]["picks_missing_per_token"] > 0, "the lossy strategy never dropped a pick: the test does not test it"
    return res


# ----- 5. the real pack, store and loader: exact = stock ----------------------------
def test_packed(name):
    """Saves the tiny model as a checkpoint, runs inspect + pack + verify, opens it with the
    real Runtime (ExpertStore reads, core.safetensors, Runtime._build) and checks `exact`
    gives the stock tokens. Catches layer-numbering bugs the in-memory store cannot: GLM's
    MoE layers start at 1."""
    import json as _json
    import tempfile
    from pathlib import Path
    from mlx.utils import tree_flatten
    from nvspool import core
    from nvspool.store import pack, verify
    builder, _, _, _, cap, _ = FAMS[name]
    m = builder()
    ids = np.random.default_rng(17).integers(0, 256, 90).tolist()
    ref, _ = stock_greedy(m, ids, NEW, chunk=32)
    with tempfile.TemporaryDirectory() as d:
        ck, out = Path(d) / "ck", Path(d) / "packed"
        ck.mkdir()
        weights = dict(tree_flatten(m.parameters()))
        mx.save_safetensors(str(ck / "model.safetensors"), weights)
        (ck / "model.safetensors.index.json").write_text(
            _json.dumps({"metadata": {}, "weight_map": {k: "model.safetensors" for k in weights}}))
        quant = {"group_size": 64, "bits": 4}
        for k in weights:
            if k.endswith("router.proj.scales"):
                quant[k[:-len(".scales")]] = {"group_size": 64, "bits": 8}
        (ck / "config.json").write_text(_json.dumps(dict(TINY_CFG[name], quantization=quant)))
        pack(ck, out, log=lambda *_: None)
        assert verify(out, log=lambda *_: None)["passed"]
        man = _json.loads((out / "manifest.json").read_text())
        orig = core.load_tokenizer
        core.load_tokenizer = lambda *a, **k: None
        try:
            rt = core.Runtime(out, cap=cap, strategy="exact", path="C", fast=True)
        finally:
            core.load_tokenizer = orig
        got, _ = rt_greedy(rt, ids, NEW, chunk=32)
        rt.store.close()
    assert got == ref, (name, got, ref)
    assert peak(rt) <= cap and sum(rt.missing) == 0
    return {"moe_layer_ids": [L["layer"] for L in man["moe_layers"]], "same_tokens": True, "peak": peak(rt)}


if __name__ == "__main__":
    import json
    out = {}
    for name in FAMS:
        for t in (test_adapters, test_exact, test_stock_bitwise, test_layer_major, test_prefetch_exact, test_lossy, test_packed):
            out[f"{name}.{t.__name__}"] = t(name)
            print(name, t.__name__, "ok", flush=True)
    print(json.dumps(out, indent=1))
    print("test_families: all passed")
