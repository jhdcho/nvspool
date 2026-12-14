"""Offline CPU tests for generalized MoE :turbo (Resident-Bypass, GDN fusion, Q4 KV, RotatingKVCache).

Verifies:
1. ``fuse_qwen35_gdn`` exact parity vs stock ``qwen3_5.GatedDeltaNet`` on prefill + decode.
2. Split-router ``install_resident_bypass`` on synthetic Gemma 4 (0 host syncs, sorted ``gather_qmm``,
   exact token parity vs stock ``gemma4_text``, clean uninstall).
3. Non-split ``MoETurboRuntime`` end-to-end on synthetic GLM-4.7-Flash (exact parity, untied
   ``DiskEmbedTokens``, NVMe ``PrefixStateCache`` round-trip).
4. ``Qwen4PrefixStateCache`` exact round-trip of ``RotatingKVCache`` both before and after wrap,
   plus ``QuantizedKVCache`` global-layer upgrade on Gemma 4.
5. ``unified_serve`` / ``__main__`` Default vs ``:turbo`` routing across MoE families.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("PF_CPU", "1")

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, QuantizedKVCache, RotatingKVCache, make_prompt_cache

from nvspool import __main__ as nv_main
from nvspool.profile import format_models_help, resolve
from nvspool.qwen4_fast.prefix_cache import Qwen4PrefixStateCache
from nvspool.qwen4_fast.resident_bypass import bypass_stats, uninstall_resident_bypass
from nvspool.store import pack
from nvspool.turbo import MoETurboRuntime, _collect_mx_arrays, _is_standard_kv_cache, fuse_qwen35_gdn
from nvspool.unified_serve import backend_for, discover_unified_catalog


class _FakeTokenizer:
    eos_token_id = 1
    eos_token_ids = {1}
    has_tool_calling = False
    chat_template = ""

    def encode(self, s, add_special_tokens=False):
        return [10, 11]

    def decode(self, ids):
        return "ok"


def _make_packed_gemma4(root: Path):
    from mlx_lm.models import gemma4_text

    cfg = {
        "model_type": "gemma4_text",
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "global_head_dim": 128,
        "num_global_key_value_heads": 2,
        "vocab_size": 256,
        "enable_moe_block": True,
        "num_experts": 8,
        "top_k_experts": 2,
        "moe_intermediate_size": 128,
        "sliding_window": 8,
        "layer_types": ["sliding_attention", "full_attention"],
        "attention_k_eq_v": True,
        "num_kv_shared_layers": 0,
        "hidden_size_per_layer_input": 0,
        "tie_word_embeddings": True,
        "final_logit_softcapping": 30.0,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    }
    mx.random.seed(7)
    stock = gemma4_text.Model(gemma4_text.ModelArgs.from_dict(cfg))
    nn.quantize(stock, group_size=64, bits=4, mode="affine")
    mx.eval(stock.parameters())

    src = root / "src_gemma4"
    src.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(stock.parameters()))
    mx.save_safetensors(str(src / "model.safetensors"), weights)
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in weights}}),
        encoding="utf-8",
    )
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    out = root / "packed_gemma4"
    pack(str(src), str(out))
    return stock, out


def _make_packed_glm(root: Path):
    from mlx_lm.models import glm4_moe_lite

    cfg = {
        "model_type": "glm4_moe_lite",
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "intermediate_size": 256,
        "moe_intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 0,
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": True,
        "kv_lora_rank": 64,
        "q_lora_rank": 64,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 32,
        "v_head_dim": 64,
        "vocab_size": 256,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    }
    mx.random.seed(11)
    stock = glm4_moe_lite.Model(glm4_moe_lite.ModelArgs.from_dict(cfg))
    nn.quantize(stock, group_size=64, bits=4, mode="affine")
    mx.eval(stock.parameters())

    src = root / "src_glm"
    src.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(stock.parameters()))
    mx.save_safetensors(str(src / "model.safetensors"), weights)
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in weights}}),
        encoding="utf-8",
    )
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    out = root / "packed_glm"
    pack(str(src), str(out))
    return stock, out


class TestMoETurbo(unittest.TestCase):
    def setUp(self) -> None:
        mx.set_default_device(mx.cpu)

    def test_fuse_qwen35_gdn_exact_parity(self) -> None:
        import importlib
        from mlx_lm.models import qwen3_5

        try:
            q35_layers = importlib.import_module("mlx_lm.models.qwen3_5.layers")
            TextModelArgs = q35_layers.TextModelArgs
            GatedDeltaNet = q35_layers.GatedDeltaNet
        except ImportError:
            TextModelArgs = qwen3_5.TextModelArgs
            GatedDeltaNet = qwen3_5.GatedDeltaNet

        args = TextModelArgs(
            model_type="qwen3_5",
            hidden_size=128,
            num_hidden_layers=1,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=256,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            rms_norm_eps=1e-6,
        )
        mx.random.seed(3)
        gdn_ref = GatedDeltaNet(args)
        nn.quantize(gdn_ref, group_size=64, bits=4, mode="affine")
        mx.eval(gdn_ref.parameters())

        gdn_fused = GatedDeltaNet(args)
        nn.quantize(gdn_fused, group_size=64, bits=4, mode="affine")
        gdn_fused.load_weights(list(tree_flatten(gdn_ref.parameters())))
        mx.eval(gdn_fused.parameters())

        fake_model = type("M", (), {"model": type("Inner", (), {"layers": [type("L", (), {"linear_attn": gdn_fused})()]})()})()
        info = fuse_qwen35_gdn(fake_model)
        self.assertEqual(info["layers_fused"], 1)
        self.assertTrue(hasattr(gdn_fused, "in_proj_fused"))
        self.assertFalse(hasattr(gdn_fused, "in_proj_qkv"))

        x_pre = mx.random.normal((1, 12, 128)).astype(mx.bfloat16)
        x_dec = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
        c_ref = ArraysCache(size=2)
        c_fus = ArraysCache(size=2)

        y_ref_pre = gdn_ref(x_pre, cache=c_ref)
        y_fus_pre = gdn_fused(x_pre, cache=c_fus)
        mx.eval(y_ref_pre, y_fus_pre)
        diff_pre = float(mx.max(mx.abs(y_ref_pre.astype(mx.float32) - y_fus_pre.astype(mx.float32))).item())
        self.assertLessEqual(diff_pre, 1e-3, f"prefill diff too large: {diff_pre}")

        y_ref_dec = gdn_ref(x_dec, cache=c_ref)
        y_fus_dec = gdn_fused(x_dec, cache=c_fus)
        mx.eval(y_ref_dec, y_fus_dec)
        diff_dec = float(mx.max(mx.abs(y_ref_dec.astype(mx.float32) - y_fus_dec.astype(mx.float32))).item())
        self.assertLessEqual(diff_dec, 1e-3, f"decode diff too large: {diff_dec}")

    def test_rotating_kv_prefix_cache_roundtrip_before_and_after_wrap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            psc = Qwen4PrefixStateCache(Path(td) / "pc", model_fingerprint="test-rot-v1")

            for n_steps in (5, 13):  # max_size=8 -> before wrap (5) and after wrap (13)
                rot = RotatingKVCache(max_size=8, keep=0)
                kv = KVCache()
                qkv = QuantizedKVCache(group_size=64, bits=4)
                mx.random.seed(n_steps)
                for _ in range(n_steps):
                    k = mx.random.normal((1, 2, 1, 64)).astype(mx.bfloat16)
                    v = mx.random.normal((1, 2, 1, 64)).astype(mx.bfloat16)
                    rot.update_and_fetch(k, v)
                    kv.update_and_fetch(k, v)
                    qkv.update_and_fetch(k, v)
                mx.eval(rot.keys, rot.values, kv.keys, kv.values, *qkv.keys, *qkv.values)

                toks = list(range(10, 10 + n_steps))
                info = psc.save(toks, [rot, kv, qkv], async_write=False)

                rot2 = RotatingKVCache(max_size=8, keep=0)
                kv2 = KVCache()
                qkv2 = QuantizedKVCache(group_size=64, bits=4)
                res = psc.restore(info["prefix_hash"], [rot2, kv2, qkv2])
                self.assertEqual(res["prefix_len"], n_steps)
                self.assertEqual(rot2.offset, rot.offset)
                self.assertEqual(rot2._idx, rot._idx)
                self.assertEqual(rot2.max_size, rot.max_size)
                self.assertEqual(rot2.keep, rot.keep)
                self.assertEqual(
                    float(mx.max(mx.abs(rot2.keys.astype(mx.float32) - rot.keys[:, :, : rot2.keys.shape[2]].astype(mx.float32))).item()),
                    0.0,
                )
                self.assertEqual(kv2.offset, kv.offset)
                self.assertEqual(qkv2.offset, qkv.offset)

            # Inkling 2 CacheList(RotatingKVCache|KVCache, ArraysCache(4)) exact round-trip
            rot_i = RotatingKVCache(max_size=8, keep=0)
            arr_i = ArraysCache(4)
            kv_i = KVCache()
            arr_j = ArraysCache(4)
            mx.random.seed(99)
            for _ in range(11):
                k = mx.random.normal((1, 2, 1, 64)).astype(mx.bfloat16)
                v = mx.random.normal((1, 2, 1, 64)).astype(mx.bfloat16)
                rot_i.update_and_fetch(k, v)
                kv_i.update_and_fetch(k, v)
            arr_i[0] = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
            arr_i[2] = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
            arr_j[1] = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
            mx.eval(rot_i.keys, rot_i.values, kv_i.keys, kv_i.values, arr_i[0], arr_i[2], arr_j[1])
            info_ink = psc.save(list(range(100, 111)), [CacheList(rot_i, arr_i), CacheList(kv_i, arr_j)], async_write=False)

            t_cache = [CacheList(RotatingKVCache(max_size=8, keep=0), ArraysCache(4)), CacheList(KVCache(), ArraysCache(4))]
            res_ink = psc.restore(info_ink["prefix_hash"], t_cache)
            self.assertEqual(res_ink["prefix_len"], 11)
            self.assertEqual(t_cache[0].caches[0].offset, rot_i.offset)
            self.assertEqual(t_cache[0].caches[0]._idx, rot_i._idx)
            self.assertEqual(
                float(mx.max(mx.abs(t_cache[0].caches[1][0].astype(mx.float32) - arr_i[0].astype(mx.float32))).item()),
                0.0,
            )
            self.assertIsNone(t_cache[0].caches[1][1])
            self.assertEqual(
                float(mx.max(mx.abs(t_cache[1].caches[1][1].astype(mx.float32) - arr_j[1].astype(mx.float32))).item()),
                0.0,
            )
            # Verify recursive cache-state collector handles 3-level CacheList.state
            collected: list[mx.array] = []
            _collect_mx_arrays(t_cache[0].state, collected)
            self.assertGreaterEqual(len(collected), 4)
            psc.close()

    def test_gemma4_split_bypass_and_q4_global_kv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stock, packed = _make_packed_gemma4(root)
            prompt = [5, 11, 17, 23, 31, 40, 9, 14, 27, 35, 41, 12, 19, 25, 33, 44,
                      6, 12, 18, 24, 32, 41, 10, 15, 28, 36, 42, 13, 20, 26, 34, 45,
                      7, 13, 19, 25]  # 36 tokens -> idx.size = 72 >= 64 -> triggers sorted_indices=True

            # 1. Exact bf16 parity against stock Gemma 4
            c_stock = make_prompt_cache(stock)
            lg_stock = stock(mx.array([prompt], dtype=mx.int32), cache=c_stock)
            mx.eval(lg_stock)
            stock_tokens = [int(mx.argmax(lg_stock[0, -1]).item())]
            for _ in range(3):
                lg = stock(mx.array([[stock_tokens[-1]]], dtype=mx.int32), cache=c_stock)
                mx.eval(lg)
                stock_tokens.append(int(mx.argmax(lg[0, -1]).item()))

            with mock.patch("nvspool.core.load_tokenizer", return_value=_FakeTokenizer()):
                rt = MoETurboRuntime(
                    packed,
                    auto_kv_bits=False,
                    kv_bits=None,
                    prefill_chunk=64,
                    enable_prefix_cache=True,
                    prefix_cache_dir=root / "pc_g4",
                    threads=2,
                )
                try:
                    self.assertTrue(rt.tied_embeddings)
                    self.assertFalse(rt.embed_info["installed"])
                    self.assertEqual(bypass_stats(rt)["layers_bypassed"], 2)

                    out_ids, st = rt.generate_tokens(prompt, max_tokens=4, temperature=0.0, stop_ids={999999})
                    self.assertEqual(out_ids, stock_tokens)
                    self.assertGreater(bypass_stats(rt)["sorted_calls"], 0)
                    self.assertGreater(bypass_stats(rt)["host_syncs_avoided"], 0)

                    # Clean uninstall restores classes
                    uninstall_resident_bypass(rt)
                    self.assertFalse(bypass_stats(rt)["installed"])
                finally:
                    rt.close()

            # 2. Auto kv_bits=8 upgrades ONLY the global KVCache layer, leaving RotatingKVCache untouched
            with mock.patch("nvspool.core.load_tokenizer", return_value=_FakeTokenizer()):
                rt_q8 = MoETurboRuntime(
                    packed,
                    auto_kv_bits=True,
                    prefill_chunk=64,
                    enable_prefix_cache=True,
                    prefix_cache_dir=root / "pc_g4_q8",
                    threads=2,
                )
                try:
                    self.assertEqual(rt_q8.kv_bits, 8)
                    cache = rt_q8.make_cache()
                    self.assertTrue(hasattr(cache[0], "max_size") and not hasattr(cache[0], "bits"))
                    self.assertTrue(hasattr(cache[1], "bits") and cache[1].bits == 8)
                    out_q8, _ = rt_q8.generate_tokens(prompt, max_tokens=3, temperature=0.0, stop_ids={999999})
                    self.assertEqual(len(out_q8), 3)
                finally:
                    rt_q8.close()

    def test_glm47_turbo_exact_parity_disk_embed_and_prefix_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stock, packed = _make_packed_glm(root)
            prompt = list(range(10, 82))  # 72 tokens -> triggers prefix save (>= 64) and sorted gather_qmm

            c_stock = make_prompt_cache(stock)
            lg_stock = stock(mx.array([prompt], dtype=mx.int32), cache=c_stock)
            mx.eval(lg_stock)
            stock_tokens = [int(mx.argmax(lg_stock[0, -1]).item())]
            for _ in range(3):
                lg = stock(mx.array([[stock_tokens[-1]]], dtype=mx.int32), cache=c_stock)
                mx.eval(lg)
                stock_tokens.append(int(mx.argmax(lg[0, -1]).item()))

            with mock.patch("nvspool.core.load_tokenizer", return_value=_FakeTokenizer()):
                rt = MoETurboRuntime(
                    packed,
                    prefill_chunk=40,
                    enable_prefix_cache=True,
                    prefix_cache_dir=root / "pc_glm",
                    threads=2,
                )
                try:
                    # Default turbo keeps embed_tokens resident for mx.async_eval GPU pipelining
                    self.assertIsNone(rt.kv_bits)
                    self.assertFalse(rt.embed_info["installed"])
                    out1, st1 = rt.generate_tokens(prompt, max_tokens=4, temperature=0.0, stop_ids={999999})
                    self.assertEqual(out1, stock_tokens)
                    self.assertEqual(st1["reused_tokens"], 0)
                    self.assertGreater(st1["bypass"]["sorted_calls"], 0)

                    # Follow-up turn extending prompt reuses NVMe prefix cache
                    out2, st2 = rt.generate_tokens(
                        [*prompt, 55, 56], max_tokens=2, temperature=0.0, stop_ids={999999}
                    )
                    self.assertEqual(len(out2), 2)
                    self.assertEqual(st2["reused_tokens"], len(prompt))
                    self.assertEqual(st2["prefilled_tokens"], 2)
                finally:
                    rt.close()

            # Opt-in DiskEmbedTokens also matches stock tokens bit-for-bit
            with mock.patch("nvspool.core.load_tokenizer", return_value=_FakeTokenizer()):
                rt_de = MoETurboRuntime(
                    packed,
                    enable_disk_embed=True,
                    prefill_chunk=40,
                    enable_prefix_cache=False,
                    threads=2,
                )
                try:
                    self.assertTrue(rt_de.embed_info["installed"])
                    out_de, _ = rt_de.generate_tokens(prompt, max_tokens=4, temperature=0.0, stop_ids={999999})
                    self.assertEqual(out_de, stock_tokens)
                finally:
                    rt_de.close()

    def test_profile_and_cli_turbo_routing(self) -> None:
        for name in ("qwen36-35b", "gemma4-26b", "glm47-flash", "inkling2-mini", "qwen4-35b"):
            p = resolve(name)
            self.assertIn("turbo", p.accelerated_strategies)
        self.assertEqual(backend_for("qwen36-35b", "turbo"), "moe_turbo")
        self.assertEqual(backend_for("gemma4-26b", "turbo"), "moe_turbo")
        self.assertEqual(backend_for("glm47-flash", "turbo"), "moe_turbo")
        self.assertEqual(backend_for("inkling2-mini", "turbo"), "moe_turbo")
        self.assertEqual(backend_for("qwen4-35b", "turbo"), "qwen4_fast")

        short_help = format_models_help(show_all=False)
        for mid in (
            "qwen36-35b:turbo",
            "gemma4-26b:turbo",
            "glm47-flash:turbo",
            "inkling2-mini:turbo",
            "qwen4-35b:turbo",
        ):
            self.assertIn(mid, short_help)

        # `nvspool run <model>:turbo` fails fast with actionable message
        with self.assertRaises(SystemExit) as ctx:
            nv_main.main(["run", "gemma4-26b:turbo"])
        self.assertIn("nvspool app gemma4-26b:turbo", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
