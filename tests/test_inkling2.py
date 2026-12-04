"""Inkling 2 Mini (looped MoE, mixed NVFP4/MXFP8, fused gate_up_proj) tests.

    PF_CPU=1 python -m tests.test_inkling2

Part A runs on every mlx / mlx-lm install (no PR #2086 dependency):
  - inspect per-layer quant (nvfp4/mxfp8/global_scale), vision skip, loop_config
  - asymmetric per-layer caps in Policy and sweep
  - looped visit schedule and wraparound prefetch skip
  - recursive _cache_arrays flattening (CacheList)
  - Inkling2Sigmoid adapter against reference math
  - fused gate_up_proj + down_proj PooledSwitchGLU (affine 4-bit)

Part B runs when mlx_lm.models.inkling2 is available:
  - builds a tiny looped Inkling 2 model (6 physical layers, core 2..4 x 3 passes = 10 visits,
    mixed NVFP4 layers 0..3 + MXFP8 layers 4..5, sliding + full attention)
  - tests adapter parity, pack + verify + real core.Runtime exact == stock (paths A, C, fast C),
    asymmetric per-layer caps, loop-boundary decode prefetch (bit-identical), and lossy top-r.
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx.nn as nn

if os.environ.get("PF_CPU"):
    mx.set_default_device(mx.cpu)

from nvspool import adapters, chat, core, profile
from nvspool.inspect import inspect as inspect_ckpt
from nvspool.policy import Policy
from nvspool.pooled import PooledSwitchGLU
from nvspool.session import Session, _cache_arrays
from nvspool.store import pack, verify


# ----- Part A: standalone unit tests (always run) -----------------------------

def test_expand_cap_and_streaming_markers():
    caps = profile.expand_cap({"default": 44, "6-17": 72, "20-23": 28}, range(24))
    assert caps[0] == 44 and caps[5] == 44 and caps[6] == 72 and caps[17] == 72
    assert caps[18] == 44 and caps[19] == 44 and caps[20] == 28 and caps[23] == 28
    assert profile.expand_cap(32, range(24)) == 32
    # Streaming hidden thinking block + framing markers
    raw = "<|message_model|><|content_thinking|>step 1<|end_message|><|message_model|><|content_text|>Final answer.<|end_message|>"
    streamed = []
    sent = ""
    for i in range(1, len(raw) + 1):
        sub = raw[:i]
        kept, _, unfinished = chat.split_tool_blocks(sub, "<|content_thinking|>", "<|end_message|>")
        vis = chat.strip_markers(kept, chat.STRIP_MARKERS, final=False)
        if len(vis) > len(sent):
            assert vis.startswith(sent), (sent, vis)
            streamed.append(vis[len(sent):])
            sent = vis
    final_vis = chat.strip_markers(
        chat.split_tool_blocks(raw, "<|content_thinking|>", "<|end_message|>", final=True)[0],
        chat.STRIP_MARKERS, final=True,
    )
    if len(final_vis) > len(sent):
        streamed.append(final_vis[len(sent):])
    assert "".join(streamed) == "Final answer.", "".join(streamed)


def test_inkling2_profile():
    toml_text = """
[demo-loop]
packed = "models/demo-loop"
strategies = ["top4", "exact"]
strategy = "top4"
ram_gb = 10
host_ram_tiers = { "16" = 8, "24" = 10 }
tiers = { "10" = { default = 44, "6-17" = 72, "20-23" = 28 }, "8" = { default = 34, "6-17" = 58, "20-23" = 22 }, "6" = { default = 24, "6-17" = 42, "20-23" = 16 } }
context = 65536
chunk = 1024
prefill = "layer_major"
prefill_macro_chunk = 8192
decode_prefetch = 2
path = "C"
fast_decode = true
"""
    with tempfile.TemporaryDirectory() as d:
        prof_path = Path(d) / "profiles.toml"
        prof_path.write_text(toml_text)
        for gb, want_loop in ((6, 42), (8, 58), (10, 72)):
            p = profile.resolve("demo-loop", ram_gb=gb, profiles=prof_path)
            assert p.prefill == "layer_major" and p.prefill_macro_chunk == 8192
            assert p.strategy == "top4" and p.chunk == 1024 and p.decode_prefetch == 2
            assert p.context == 65536 and p.strategies[0] == "top4"
            caps = profile.expand_cap(p.cap, range(24))
            assert caps[6] == want_loop and caps[17] == want_loop
            assert caps[20] < caps[0] < caps[6]
        # Host-RAM auto-selection: <=16 GB -> 8 GB tier, 24+ GB -> 10 GB tier
        assert profile.resolve("demo-loop", host_gb=16, profiles=prof_path).ram_gb == 8
        assert profile.resolve("demo-loop", host_gb=18, profiles=prof_path).ram_gb == 8
        assert profile.resolve("demo-loop", host_gb=24, profiles=prof_path).ram_gb == 10
        assert profile.resolve("demo-loop", host_gb=36, profiles=prof_path).ram_gb == 10
        # Explicit --ram-gb always overrides host-RAM auto-selection
        assert profile.resolve("demo-loop", ram_gb=10, host_gb=16, profiles=prof_path).ram_gb == 10
    # Web UI defaults dropdown to server's active strategy (s.model)
    from nvspool.webui import BASELINE_HTML
    assert "cur || (s && s.model)" in BASELINE_HTML

def test_preload_guard_and_slot_release():
    """Preload must reject asymmetric caps where any layer cap < experts; PooledSwitchGLU.release()
    must drop path-C slot tensors and allow clean re-allocation on the next add()."""
    from types import SimpleNamespace
    # 1. Preload guard: max(caps) == experts, but layer 1 < experts -> must raise ValueError
    fake_rt = core.Runtime.__new__(core.Runtime)
    fake_rt.man = {"experts": 16}
    fake_rt._caps = {0: 16, 1: 8}
    fake_rt.cap = 16
    fake_rt.pooled = {0: None, 1: None}
    try:
        fake_rt._preload_all()
        raise AssertionError("expected ValueError for asymmetric preload cap")
    except ValueError:
        pass

    # 2. Path C slot release & rebuild
    fake_stock = SimpleNamespace(activation=lambda u, g: u * g, gate_proj={})
    p = PooledSwitchGLU(fake_stock, {"layer": 0, "experts": 8}, bits=4, group_size=64, cap=4, path="C")
    p.add({0: {"w": mx.ones((2, 2))}, 1: {"w": mx.zeros((2, 2))}})
    assert p._bank.slots is not None and p.resident() == {0, 1}
    p.release()
    assert p._bank.slots is None and not p.resident() and p._bank.slot_arr is None and p._bank.free == []
    p.add({2: {"w": mx.ones((2, 2))}})
    assert p._bank.slots is not None and p.resident() == {2}


def test_recursive_cache_arrays():
    class FakeCache:
        def __init__(self, state):
            self.state = state

    a, b, c = mx.zeros((1,)), mx.ones((2,)), mx.zeros((3,))
    nested = [
        FakeCache([[a, None], [b, [c, None]]]),
        FakeCache(None),
    ]
    got = _cache_arrays(nested)
    assert len(got) == 3 and got[0] is a and got[1] is b and got[2] is c


def test_asymmetric_policy_caps():
    caps = {0: 4, 1: 8, 2: 3}
    p = Policy("exact", caps, picks=2, experts=12)
    p.begin_token(0)
    rng = np.random.default_rng(0)
    for step in range(20):
        for layer, lim in caps.items():
            scores = rng.normal(size=12)
            picks = np.argsort(-scores)[:2]
            d = p.route(layer, scores, picks)
            assert len(p.layer(layer).resident) <= lim, (layer, len(p.layer(layer).resident), lim)
            assert len(d.used) == 2 and not d.missing
    for layer, lim in caps.items():
        assert p.layer(layer).peak <= lim
    # Prefetch also respects per-layer cap
    fetch, evict = p.prefetch(2, [0, 1, 2])
    assert len(p.layer(2).resident) <= caps[2]


def test_visit_order():
    man = {
        "moe_layers": [{"layer": i} for i in range(24)],
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
    }
    order = core._visit_order(man)
    assert len(order) == 48
    assert order[:6] == list(range(6))
    assert order[6:18] == list(range(6, 18))
    assert order[18:30] == list(range(6, 18))
    assert order[30:42] == list(range(6, 18))
    assert order[42:] == list(range(18, 24))
    # Non-looped unchanged
    plain = {"moe_layers": [{"layer": i} for i in range(1, 5)]}
    assert core._visit_order(plain) == [1, 2, 3, 4]


def test_inspect_mixed_quant_and_loop():
    """Synthetic checkpoint mimicking mlx-community/Inkling-2-Mini-4bit layout."""
    E, D, I = 8, 64, 32
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d) / "ck"
        ck.mkdir()
        tensors = {
            "model.language_model.embed_tokens.weight": mx.zeros((32, D), dtype=mx.bfloat16),
            "model.vision_tower.layers.0.mlp.fc1.weight": mx.zeros((16, 16), dtype=mx.bfloat16),
        }
        # Layers 0..3: NVFP4 (bits=4, g=16 -> weight cols = in_dim/8, scale cols = in_dim/16 -> ratio 2)
        for l in range(4):
            p = f"model.language_model.layers.{l}.mlp.experts"
            tensors[f"{p}.gate_up_proj.weight"] = mx.zeros((E, 2 * I, D // 8), dtype=mx.uint32)
            tensors[f"{p}.gate_up_proj.scales"] = mx.zeros((E, 2 * I, D // 16), dtype=mx.uint8)
            tensors[f"{p}.gate_up_proj.global_scale"] = mx.ones((E,), dtype=mx.float32)
            tensors[f"{p}.down_proj.weight"] = mx.zeros((E, D, I // 8), dtype=mx.uint32)
            tensors[f"{p}.down_proj.scales"] = mx.zeros((E, D, I // 16), dtype=mx.uint8)
            tensors[f"{p}.down_proj.global_scale"] = mx.ones((E,), dtype=mx.float32)
        # Layers 4..5: MXFP8 (bits=8, g=32 -> weight cols = in_dim/4, scale cols = in_dim/32 -> ratio 8)
        for l in range(4, 6):
            p = f"model.language_model.layers.{l}.mlp.experts"
            tensors[f"{p}.gate_up_proj.weight"] = mx.zeros((E, 2 * I, D // 4), dtype=mx.uint32)
            tensors[f"{p}.gate_up_proj.scales"] = mx.zeros((E, 2 * I, D // 32), dtype=mx.uint8)
            tensors[f"{p}.down_proj.weight"] = mx.zeros((E, D, I // 4), dtype=mx.uint32)
            tensors[f"{p}.down_proj.scales"] = mx.zeros((E, D, I // 32), dtype=mx.uint8)
        mx.save_safetensors(str(ck / "model.safetensors"), tensors)
        cfg = {
            "model_type": "inkling2_loop",
            "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
            "text_config": {
                "hidden_size": D,
                "num_hidden_layers": 6,
                "n_routed_experts": E,
                "num_experts_per_tok": 4,
                "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3},
            },
        }
        (ck / "config.json").write_text(json.dumps(cfg))
        spec = inspect_ckpt(ck)
        assert spec.adapter == "inkling2_sigmoid"
        assert spec.loop_config == {"core_start": 2, "core_end": 4, "num_passes": 3}
        assert spec.skipped_bytes.get("vision_tower", 0) > 0
        assert len(spec.moe_layers) == 6
        for l in range(4):
            L = spec.moe_layers[l]
            assert (L.bits, L.group_size, L.mode) == (4, 16, "nvfp4"), (l, L.bits, L.group_size, L.mode)
            # global_scale sits right after weight (4-byte aligned)
            assert [s.part for s in L.slices] == [
                "down_proj.weight", "gate_up_proj.weight",
                "down_proj.global_scale", "gate_up_proj.global_scale",
                "down_proj.scales", "gate_up_proj.scales",
            ]
        for l in range(4, 6):
            L = spec.moe_layers[l]
            assert (L.bits, L.group_size, L.mode) == (8, 32, "mxfp8"), (l, L.bits, L.group_size, L.mode)


def test_inkling2_adapter_standalone():
    class FakeGate(nn.Module):
        def __init__(self, e=16, d=64, k=4):
            super().__init__()
            self.top_k = k
            self.routed_scaling_factor = 8.0
            self.weight = mx.random.normal((e, d), key=mx.random.key(1)).astype(mx.float32) * 0.3
            self.e_score_correction_bias = mx.random.normal((e,), key=mx.random.key(2)).astype(mx.float32) * 0.1

    class FakeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = FakeGate()

    block = FakeBlock()
    a = adapters.get("inkling2_sigmoid")
    x = mx.random.normal((1, 5, 64), key=mx.random.key(3)).astype(mx.bfloat16)
    rank, gates = a.scores(block, x)
    wanted = a.wanted(block, gates)
    w = a.weights(block, gates, wanted)
    # Check against manual reference
    logits = x.astype(mx.float32) @ block.gate.weight.T
    sc = mx.sigmoid(logits)
    biased = sc + block.gate.e_score_correction_bias
    ref_inds = mx.argpartition(-biased, kth=3, axis=-1)[..., :4]
    ref_w = mx.take_along_axis(sc, ref_inds, axis=-1)
    ref_w = ref_w / (ref_w.sum(axis=-1, keepdims=True) + 1e-20) * 8.0
    mx.eval(rank, wanted, w, ref_inds, ref_w)
    for r in range(5):
        assert set(np.asarray(wanted)[0, r].tolist()) == set(np.asarray(ref_inds)[0, r].tolist())
    assert np.allclose(np.asarray(a.weights(block, gates, ref_inds)), np.asarray(ref_w), rtol=1e-5, atol=1e-6)
    # Arbitrary subset (e.g. top-2 / substituted ids)
    sub = mx.array([[[0, 3, 7, 11]] * 5], dtype=mx.uint32)
    sw = a.weights(block, gates, sub)
    assert sw.shape == (1, 5, 4) and np.all(np.isfinite(np.asarray(sw)))
    y = mx.random.normal((1, 5, 4, 64), key=mx.random.key(4)).astype(mx.bfloat16)
    out = a.combine(block, x, y, w)
    assert out.dtype == x.dtype and out.shape == x.shape


def test_fused_pooled_affine():
    """Fused interleaved gate_up_proj + down_proj works on path A and C (affine 4-bit)."""
    try:
        from mlx_lm.layers.moe import SwitchLinear
    except ImportError:
        from mlx_lm.models.switch_layers import SwitchLinear

    class FakeExperts(nn.Module):
        def __init__(self, e=8, d=128, h=64):
            super().__init__()
            self.gate_up_proj = SwitchLinear(d, 2 * h, e, bias=False)
            self.down_proj = SwitchLinear(h, d, e, bias=False)
            self.act_fn = lambda gate, up: nn.silu(gate) * up

        def __call__(self, x, idx):
            x = mx.expand_dims(x, (-2, -3))
            gu = self.gate_up_proj(x, idx)
            h = self.act_fn(gu[..., 0::2], gu[..., 1::2])
            return self.down_proj(h, idx).squeeze(-2)

    mx.random.seed(9)
    exp = FakeExperts()
    nn.quantize(exp, group_size=64, bits=4)
    mx.eval(exp.parameters())
    x = mx.random.normal((1, 3, 128)).astype(mx.bfloat16)
    idx = mx.array([[[1, 4], [2, 7], [0, 5]]], dtype=mx.uint32)
    ref = exp(x, idx)
    stacked = {
        f"{n}.{k}": getattr(getattr(exp, n), k)
        for n in ("gate_up_proj", "down_proj")
        for k in ("weight", "scales", "biases")
    }
    for path in ("A", "C"):
        p = PooledSwitchGLU(exp, {"layer": 0, "experts": 8, "bits": 4, "group_size": 64, "mode": "affine"},
                            bits=4, group_size=64, cap=8, path=path)
        p.load_stacked(stacked)
        got = p.compute(x, np.asarray(idx))
        err = (mx.abs(got - ref).max() / mx.abs(ref).max()).item()
        assert err < (5e-3 if path == "A" else 1e-5), (path, err)


# ----- Part B: real tiny mlx_lm.models.inkling2 looped model ------------------

def _has_inkling2():
    try:
        import mlx_lm.models.inkling2  # noqa: F401
        return True
    except ImportError:
        return False


def _tiny_inkling2(seed=0):
    from mlx_lm.models.inkling2.config import ModelArgs
    from mlx_lm.models.inkling2.model import Model

    cfg = {
        "model_type": "inkling2_loop",
        "eos_token_id": 2,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 128,
            "num_hidden_layers": 6,
            "vocab_size": 256,
            "unpadded_vocab_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 32,
            "sliding_window_size": 16,
            "local_layer_ids": [0, 1, 2, 4],
            "d_rel": 8,
            "rel_extent": 16,
            "log_scaling_n_floor": 64,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 22.6,
            "rel_l2_clip_threshold": 8.0,
            "sconv_kernel_size": 4,
            "n_layers_per_attn_res_block": 2,
            "n_routed_experts": 16,
            "num_experts_per_tok": 4,
            "intermediate_size": 64,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "final_logit_softcapping": 30.0,
            "loop_config": {
                "core_start": 2,
                "core_end": 4,
                "num_passes": 3,
                "gate_rank": 16,
                "is_varloop": False,
            },
        },
    }
    mx.random.seed(seed)
    m = Model(ModelArgs.from_dict(cfg))
    # Initialize routers and message gates non-zero so routing is rich
    for i, lay in enumerate(m.model.language_model.layers):
        lay.mlp.gate.weight = mx.random.normal(lay.mlp.gate.weight.shape, key=mx.random.key(10 + i)).astype(mx.float32) * 0.3
        lay.mlp.gate.e_score_correction_bias = mx.random.normal(
            lay.mlp.gate.e_score_correction_bias.shape, key=mx.random.key(50 + i)
        ).astype(mx.float32) * 0.1
    # Quantize: core linear layers 4-bit affine g64; layers 0..3 experts NVFP4 (GPU, global_scale=True)
    # or MXFP4 (CPU, since MLX gather_qmm global_scale is GPU-only); layers 4..5 experts MXFP8.
    from mlx.utils import tree_unflatten
    from mlx_lm.layers.moe import SwitchLinear
    use_nvfp4 = mx.default_device() == mx.gpu
    q_mods = []
    for path, mod in m.named_modules():
        if isinstance(mod, SwitchLinear):
            layer_idx = int(path.split(".layers.")[1].split(".")[0])
            if layer_idx < 4:
                if use_nvfp4:
                    ql = mod.to_quantized(16, 4, mode="nvfp4", global_scale=True)
                else:
                    ql = mod.to_quantized(32, 4, mode="mxfp4", global_scale=False)
            else:
                ql = mod.to_quantized(32, 8, mode="mxfp8", global_scale=False)
            q_mods.append((path, ql))
    m.update_modules(tree_unflatten(q_mods))

    def core_pred(p, mod):
        if not hasattr(mod, "to_quantized") or isinstance(mod, SwitchLinear) or ".experts." in p:
            return False
        if "_message_gate." in p or ".mlp.gate" in p:
            return False
        return True

    nn.quantize(m, group_size=64, bits=4, mode="affine", class_predicate=core_pred)
    # Cast non-predicate floating weights to bf16 like the real checkpoint
    from mlx.utils import tree_flatten
    cast_p = m.cast_predicate
    params = []
    for k, v in tree_flatten(m.parameters()):
        if v.dtype == mx.float32 and cast_p(k) and not k.endswith(".global_scale"):
            v = v.astype(mx.bfloat16)
        params.append((k, v))
    m.load_weights(params, strict=False)
    mx.eval(m.parameters())
    cfg["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
    return m, cfg


def _stock_greedy(model, ids, n, chunk):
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


def _rt_greedy(rt, ids, n, chunk):
    s = Session(rt, chunk=chunk, eos=[], prefix_entries=0)
    cache, logits, _ = s.prefill(ids)
    out, steps = [], []
    tok = int(mx.argmax(logits[0, -1]).item())
    for i in range(n):
        out.append(tok)
        rt.begin_token(len(ids) + i)
        logits = rt.model(mx.array([[tok]]), cache=cache)
        rt.end_token()
        mx.eval(logits)
        steps.append(np.array(logits[0, -1].astype(mx.float32)))
        tok = int(mx.argmax(logits[0, -1]).item())
    rt.end_request()
    return out, steps


def test_tiny_inkling2_end_to_end():
    if not _has_inkling2():
        return {"skipped": "mlx_lm.models.inkling2 not installed"}
    from mlx.utils import tree_flatten
    m, cfg = _tiny_inkling2(seed=3)
    ids = np.random.default_rng(19).integers(0, 256, 45).tolist()
    ref, ref_logits = _stock_greedy(m, ids, n=12, chunk=20)

    # 1. Adapter parity on all 6 physical layers
    a = adapters.get("inkling2_sigmoid")
    for li, lay in enumerate(m.model.language_model.layers):
        blk = lay.mlp
        x = mx.random.normal((1, 5, 128), key=mx.random.key(100 + li)).astype(mx.bfloat16)
        s_idx, s_w = blk.gate(x)
        _, gates = a.scores(blk, x)
        want = a.wanted(blk, gates)
        mx.eval(s_idx, s_w, want)
        assert np.array_equal(np.asarray(s_idx), np.asarray(want))
        mine = a.weights(blk, gates, s_idx)
        assert np.allclose(np.asarray(mine), np.asarray(s_w), rtol=1e-6, atol=1e-6)
        ref_y = blk(x)
        got_y = a.combine(blk, x, blk.experts(x, s_idx), mine)
        assert mx.abs(got_y - ref_y).max().item() < 1e-4

    # 2. Save -> pack -> verify -> Runtime (paths A, C, fast C, asymmetric caps, prefetch, lossy)
    with tempfile.TemporaryDirectory() as d:
        ck, out_dir = Path(d) / "ck", Path(d) / "packed"
        ck.mkdir()
        weights = dict(tree_flatten(m.parameters()))
        mx.save_safetensors(str(ck / "model.safetensors"), weights)
        (ck / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {k: "model.safetensors" for k in weights}}))
        (ck / "config.json").write_text(json.dumps(cfg))
        man = pack(ck, out_dir, log=lambda *_: None)
        assert verify(out_dir, log=lambda *_: None)["passed"]
        assert man["adapter"] == "inkling2_sigmoid"
        want_low = "nvfp4" if mx.default_device() == mx.gpu else "mxfp4"
        assert [L["mode"] for L in man["moe_layers"]] == [want_low, want_low, want_low, want_low, "mxfp8", "mxfp8"]

        orig_tok = core.load_tokenizer
        core.load_tokenizer = lambda *a, **k: None
        try:
            # Exact on C and fast C across chunk=20 (crosses stock's do_sort>=64 batched kernel switch): bit-identical
            for path, fast in (("C", False), ("C", True)):
                rt = core.Runtime(out_dir, cap=6, strategy="exact", path=path, fast=fast)
                got, logits = _rt_greedy(rt, ids, n=12, chunk=20)
                rt.store.close()
                err = max(float(np.abs(x - y).max() / max(float(np.abs(y).max()), 1e-6))
                          for x, y in zip(logits, ref_logits))
                assert got == ref, (path, fast, got, ref)
                assert err < 1e-4, (path, fast, err)
                assert sum(rt.missing) == 0

            # Path A (per-expert unbatched sweep_sum): exact when chunk stays below stock's batched kernel switch
            ref10, ref10_logits = _stock_greedy(m, ids, n=12, chunk=10)
            rtA = core.Runtime(out_dir, cap=6, strategy="exact", path="A", fast=False)
            gotA, logitsA = _rt_greedy(rtA, ids, n=12, chunk=10)
            rtA.store.close()
            errA = max(float(np.abs(x - y).max() / max(float(np.abs(y).max()), 1e-6))
                       for x, y in zip(logitsA, ref10_logits))
            assert gotA == ref10 and errA < 1e-3, (errA, gotA, ref10)

            # Asymmetric per-layer caps (bigger on looped NVFP4 layers 2-3, smaller on MXFP8 4-5)
            acaps = {0: 6, 1: 6, 2: 10, 3: 10, 4: 5, 5: 5}
            rt_a = core.Runtime(out_dir, cap=acaps, strategy="exact", path="C", fast=True)
            got_a, _ = _rt_greedy(rt_a, ids, n=12, chunk=20)
            for l, lim in acaps.items():
                assert rt_a.policy.layer(l).peak <= lim
            rt_a.store.close()
            assert got_a == ref

            # Decode prefetch across loop boundaries (bit-identical to prefetch=0)
            rt0 = core.Runtime(out_dir, cap=acaps, strategy="exact", path="C", fast=True, prefetch=0)
            o0, l0 = _rt_greedy(rt0, ids, n=12, chunk=20)
            rt0.store.close()
            rt2 = core.Runtime(out_dir, cap=acaps, strategy="exact", path="C", fast=True, prefetch=2)
            o2, l2 = _rt_greedy(rt2, ids, n=12, chunk=20)
            pf_stats = dict(rt2.prefetch_stats)
            rt2.store.close()
            assert o2 == o0 and all(np.array_equal(x, y) for x, y in zip(l0, l2))
            assert pf_stats["issued"] > 0

            # Lossy top2 runs under cap with missing picks > 0
            rt_l = core.Runtime(out_dir, cap=5, strategy="top2", path="C", fast=True, prefetch=2)
            ol, _ = _rt_greedy(rt_l, ids, n=12, chunk=20)
            rs = rt_l.request_stats()
            rt_l.store.close()
            assert len(ol) == 12 and sum(rt_l.missing) > 0 and rs["picks_missing_share"] > 0

            # Layer-major prefill: on a tiny bf16 random model, 1-ULP float32 sum-order rounding
            # can occasionally flip a random router tie; test stock parity on seed=0 (no tie) AND
            # exact bit-identity across macro_chunk / overlap / prefetch / snapshot on seed=3.
            from nvspool import layermajor as LM
            rng = np.random.default_rng(19)
            ids_lm = rng.integers(0, 256, 130).tolist()

            # Chunk-major read count baseline (on seed=3 out_dir)
            rt_cm = core.Runtime(out_dir, cap=acaps, strategy="exact", path="C", fast=True)
            Session(rt_cm, chunk=16, eos=[], prefix_entries=0).prefill(ids_lm)
            cm_reads = sum(r[4] for r in rt_cm.store.ledger)
            rt_cm.store.close()

            lm_summary = {}
            mc64_ref = None
            for mc, overlap, pmin in ((0, True, 32), (64, True, 32), (64, False, 10**9)):
                rt_lm = core.Runtime(out_dir, cap=acaps, strategy="exact", path="C", fast=True)
                sess = LM.LayerMajorSession(rt_lm, chunk=16, eos=[], prefix_entries=0,
                                            overlap=overlap, prefetch_min=pmin,
                                            deterministic=True, macro_chunk=mc)
                _, logits_lm, st_lm = sess.prefill(ids_lm)
                lm_reads = sum(r[4] for r in rt_lm.store.ledger)
                cur_l = np.array(logits_lm[0, -1].astype(mx.float32))
                for l, lim in acaps.items():
                    assert rt_lm.policy.layer(l).peak <= lim, (l, rt_lm.policy.layer(l).peak, lim)
                    assert rt_lm.pooled[l].resident() == set(rt_lm.policy.layer(l).resident)
                assert lm_reads < cm_reads, (mc, lm_reads, cm_reads)
                rt_lm.store.close()

                rt_g1 = core.Runtime(out_dir, cap=acaps, strategy="exact", path="C", fast=True)
                out_g1, _ = LM.LayerMajorSession(rt_g1, chunk=16, eos=[], prefix_entries=0,
                                                 overlap=overlap, prefetch_min=pmin,
                                                 deterministic=True, macro_chunk=mc).generate(ids_lm, 10)
                rt_g1.store.close()
                # Same macro_chunk with/without overlap & prefetch must be bit-identical on CPU & GPU;
                # across different macro_chunk splits on GPU, NVFP4 gather_qmm's batched/unbatched
                # kernel threshold can shift 1 bf16 ULP, which can flip a random-weight router tie.
                if mc == 64:
                    if mc64_ref is None:
                        mc64_ref = (cur_l, out_g1)
                    else:
                        assert np.array_equal(cur_l, mc64_ref[0]), (mc, overlap, pmin)
                        assert out_g1 == mc64_ref[1], (mc, overlap, out_g1, mc64_ref[1])
                elif mx.default_device() == mx.cpu:
                    mc0_cpu = (cur_l, out_g1)
                lm_summary[f"mc{mc}_ov{int(overlap)}"] = {
                    "lm_reads": lm_reads, "cm_reads": cm_reads,
                    "macro_chunks": st_lm["layer_major"]["macro_chunks"],
                }
            if mx.default_device() == mx.cpu:
                assert np.array_equal(mc0_cpu[0], mc64_ref[0]) and mc0_cpu[1] == mc64_ref[1]

            # Exact-multiple macro_chunk regression: 129 tokens -> T = 128 == 2 * 64
            ids_exact = rng.integers(0, 256, 129).tolist()
            rt_ex = core.Runtime(out_dir, cap=acaps, strategy="exact", path="C", fast=True)
            s_ex = LM.LayerMajorSession(rt_ex, chunk=16, eos=[], prefix_entries=0,
                                        overlap=True, prefetch_min=32, deterministic=True, macro_chunk=64)
            c_ex, _, st_ex = s_ex.prefill(ids_exact)
            assert st_ex["layer_major"]["macro_chunks"] == 2, st_ex["layer_major"]
            # Full-attention visit (visit 3) must hold all 129 tokens (not 65!)
            assert c_ex[3][0].offset == 129, c_ex[3][0].offset
            rt_ex.store.close()

            # Preload guard rejects asymmetric caps where any layer cap < experts (16)
            try:
                rt_bad = core.Runtime(out_dir, cap={0: 16, 1: 16, 2: 16, 3: 16, 4: 8, 5: 8},
                                      strategy="exact", path="C", preload=True)
                rt_bad.store.close()
                raise AssertionError("expected ValueError for asymmetric preload")
            except ValueError:
                pass

            # Snapshot + prefix reuse across macro-chunks (tests conv[3] snapshot patching!)
            # Use mid-macro-chunk split on CPU (exact arithmetic); aligned macro-chunk on GPU
            # so both runs see identical NVFP4 gather_qmm group boundaries.
            rt_s = core.Runtime(out_dir, cap=acaps, strategy="exact", path="C", fast=True)
            sess_s = LM.LayerMajorSession(rt_s, chunk=16, eos=[], prefetch_min=32,
                                          deterministic=True, macro_chunk=64)
            snap_at = 90 if mx.default_device() == mx.cpu else 64
            sess_s.generate(ids_lm, 6, snapshot_at=snap_at, keep=False)
            ids_ext = ids_lm[:snap_at] + rng.integers(0, 256, 70).tolist()
            out_reuse, st_reuse = sess_s.generate(ids_ext, 8, keep=False)
            rt_s.store.close()
            assert st_reuse["reused_tokens"] == snap_at, st_reuse
            rt_fresh = core.Runtime(out_dir, cap=acaps, strategy="exact", path="C", fast=True)
            out_fresh, _ = LM.LayerMajorSession(rt_fresh, chunk=16, eos=[], prefix_entries=0,
                                                prefetch_min=32, deterministic=True,
                                                macro_chunk=64).generate(ids_ext, 8)
            rt_fresh.store.close()
            assert out_reuse == out_fresh, (out_reuse, out_fresh)

            # Stock chunked parity (exact logit & greedy reply) on seed=0 (CPU, exact arithmetic)
            if mx.default_device() == mx.cpu:
                m0, cfg0 = _tiny_inkling2(seed=0)
                ref0, _ = _stock_greedy(m0, ids_lm, n=10, chunk=16)
                c0 = m0.make_cache()
                for a in range(0, len(ids_lm) - 1, 16):
                    m0(mx.array([ids_lm[a:min(a + 16, len(ids_lm) - 1)]]), cache=c0)
                ref0_pre = np.array(m0(mx.array([[ids_lm[-1]]]), cache=c0)[0, -1].astype(mx.float32))
                ck0, out0 = Path(d) / "ck0", Path(d) / "packed0"
                ck0.mkdir()
                w0 = dict(tree_flatten(m0.parameters()))
                mx.save_safetensors(str(ck0 / "model.safetensors"), w0)
                (ck0 / "model.safetensors.index.json").write_text(
                    json.dumps({"metadata": {}, "weight_map": {k: "model.safetensors" for k in w0}}))
                (ck0 / "config.json").write_text(json.dumps(cfg0))
                pack(ck0, out0, log=lambda *_: None)
                rt0_lm = core.Runtime(out0, cap=acaps, strategy="exact", path="C", fast=True)
                _, log0, _ = LM.LayerMajorSession(rt0_lm, chunk=16, eos=[], prefix_entries=0,
                                                  overlap=True, prefetch_min=32, deterministic=True,
                                                  macro_chunk=64).prefill(ids_lm)
                err0 = float(np.abs(np.array(log0[0, -1].astype(mx.float32)) - ref0_pre).max()
                             / max(float(np.abs(ref0_pre).max()), 1e-6))
                rt0_lm.store.close()
                assert int(mx.argmax(log0[0, -1]).item()) == ref0[0] and err0 < 5e-3, err0
                rt0_g = core.Runtime(out0, cap=acaps, strategy="exact", path="C", fast=True)
                got0, _ = LM.LayerMajorSession(rt0_g, chunk=16, eos=[], prefix_entries=0,
                                               overlap=True, prefetch_min=32, deterministic=True,
                                               macro_chunk=64).generate(ids_lm, 10)
                rt0_g.store.close()
                assert got0 == ref0, (got0, ref0)
                lm_summary["stock_parity_rel_err"] = round(err0, 6)
        finally:
            core.load_tokenizer = orig_tok
    return {"exact_A_C_fastC": True, "asymmetric_caps": acaps, "prefetch": pf_stats,
            "lossy_missing_share": rs["picks_missing_share"], "layer_major": lm_summary,
            "layer_major_snapshot_ok": True}


# ----- Inkling tool calls through Engine.complete and the server formatter --------------------

_SPECIALS = ("<|message_model|>", "<|message_user|>", "<|content_text|>", "<|content_thinking|>",
             "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>")


class _CharTok:
    """Each special marker is one token, every other character is one token."""
    tool_call_start = tool_call_end = tool_parser = None
    chat_template = ""

    def __init__(self):
        self.vocab = {m: i for i, m in enumerate(_SPECIALS)}
        self.inv = {}
        tok = self

        class Detok:
            def reset(self):
                self.text = ""

            def add_token(self, t):
                self.text += tok.inv[t]

            def finalize(self):
                pass
        self.detokenizer = Detok()

    def get_vocab(self):
        return self.vocab

    def encode(self, text):
        out, i = [], 0
        while i < len(text):
            m = next((m for m in _SPECIALS if text.startswith(m, i)), None)
            piece = m or text[i]
            tid = self.vocab.setdefault(piece, len(self.vocab))
            self.inv[tid] = piece
            out.append(tid)
            i += len(piece)
        return out

    def apply_chat_template(self, msgs, **kw):
        return [0, 1, 2]


def _fake_inkling_engine(reply):
    from types import SimpleNamespace
    eng = chat.Engine.__new__(chat.Engine)
    eng.tok = _CharTok()
    ids = eng.tok.encode(reply)
    eng.p = profile.Profile(name="inkling2-mini", packed="", context=4096, thinking=False)
    eng.strategy = "top4"
    eng.requests = 0

    def gen(prompt, max_new, on_token=None, stop=None, **kw):
        out = []
        for t in ids[:max_new]:
            out.append(t)
            on_token(out)
        return out, {"reused_tokens": 0, "prefilled_tokens": len(prompt), "prefill_seconds": 0.0,
                     "prefill_tok_s": None, "time_to_first_token": 0.0, "decode_tok_s": None, "stopped": False}
    eng.session = SimpleNamespace(generate=gen, prefix=None)
    eng.rt = SimpleNamespace(store=SimpleNamespace(ledger=[]), request_stats=lambda: {
        "mb_per_reply_token": 0, "bytes_prompt": 0, "waiting_layers_per_token": 0,
        "picks_missing_share": 0, "peak_pool": 0})
    eng._text_setup()
    return eng


def test_inkling_tool_calls():
    from nvspool.serve import _tool_calls
    assert chat.inkling_tool_parser('{"name":"read","args":{"path":"a.py"}}') == \
        {"name": "read", "arguments": {"path": "a.py"}}
    tools = [{"type": "function", "function": {"name": "execute_command", "parameters": {
        "type": "object", "properties": {"command": {"type": ["string", "null"]}}}}}]
    reply = ("<|message_model|><|content_thinking|>plan<|end_message|>"
             "<|message_model|><|content_text|>Let me look.<|end_message|>"
             '<|message_model|>execute_command<|content_invoke_tool_json|>{"name":"execute_command",'
             '"args":{"command":"ls -la /tmp"}}<|end_message|>'
             '<|message_model|>read<|content_invoke_tool_json|>{"name":"read","args":{"path":"a.py"}}'
             "<|end_message|>")
    eng = _fake_inkling_engine(reply)
    assert eng.inkling_tools and eng.tool_parser is chat.inkling_tool_parser
    got = []
    r = eng.complete([{"role": "user", "content": "go"}], tools=tools, on_text=got.append)
    # the streamed text never shows a tool name, JSON, or a marker, and equals the final content
    assert "".join(got) == r["content"] == "Let me look.", (got, r["content"])
    assert r["finish_reason"] == "tool_calls" and len(r["tool_texts"]) == 2, r
    calls = _tool_calls(eng, r["tool_texts"], tools, True)
    assert [c["function"]["name"] for c in calls] == ["execute_command", "read"], calls
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": "ls -la /tmp"}
    assert [c["index"] for c in calls] == [0, 1]

    # plain reply: no tool calls, markers stripped
    eng = _fake_inkling_engine("<|message_model|><|content_text|>Paris.<|end_message|>")
    got = []
    r = eng.complete([{"role": "user", "content": "capital?"}], on_text=got.append)
    assert "".join(got) == r["content"] == "Paris." and r["finish_reason"] == "stop", r

    # a tool call cut off by the token limit comes back as text, not as a broken call
    eng = _fake_inkling_engine('<|message_model|>read<|content_invoke_tool_json|>{"name":"re')
    r = eng.complete([{"role": "user", "content": "x"}])
    assert r["tool_texts"] == [] and r["finish_reason"] != "tool_calls", r

    # an unparseable body is dropped by the formatter instead of breaking the stream
    assert _tool_calls(eng, ["not json"], tools, True) == []
    return "ok"


def test_inkling_template_history():
    """The real Inkling chat template (if its tokenizer is under $NVSPOOL_HOME) renders an
    OpenAI-style history with string arguments, as Cline sends it."""
    from nvspool.profile import model_dir
    d = Path(model_dir("models/inkling2-mini"))
    if not (d / "chat_template.jinja").exists():
        return {"skipped": f"no Inkling tokenizer in {d}"}
    from mlx_lm.tokenizer_utils import load as load_tokenizer
    tok = load_tokenizer(d)
    msgs = chat.normalize_messages([
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "List /tmp."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "execute_command", "arguments": "{\"command\": \"ls -la /tmp\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "a.txt"}]},
    ])
    tools = [{"type": "function", "function": {"name": "execute_command", "description": "Run",
              "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]
    text = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False,
                                   reasoning_effort="none")
    want = ('<|message_model|>execute_command<|content_invoke_tool_json|>'
            '{"name":"execute_command","args":{"command":"ls -la /tmp"}}<|end_message|>')
    assert want in text and "<|message_tool|>execute_command<|content_text|>a.txt" in text, text[-600:]
    assert chat.inkling_tool_parser(want.split("<|content_invoke_tool_json|>")[1].split("<|end_message|>")[0]) \
        == {"name": "execute_command", "arguments": {"command": "ls -la /tmp"}}
    return "ok"


if __name__ == "__main__":
    for fn in (test_expand_cap_and_streaming_markers, test_inkling2_profile,
               test_preload_guard_and_slot_release, test_recursive_cache_arrays,
               test_asymmetric_policy_caps, test_visit_order, test_inspect_mixed_quant_and_loop,
               test_inkling2_adapter_standalone, test_fused_pooled_affine, test_inkling_tool_calls):
        fn()
        print(fn.__name__, "ok", flush=True)
    print("test_inkling_template_history", test_inkling_template_history(), flush=True)
    res = test_tiny_inkling2_end_to_end()
    print("test_tiny_inkling2_end_to_end", res, flush=True)
    print("test_inkling2: all passed")
