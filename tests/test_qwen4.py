"""Offline CPU tests for Qwen4 MoE (qwen4_moe / qwen4_exp) with disk-streamed PLE n-gram tables.

Runs on synthetic tiny 4-bit quantized qwen4_moe checkpoints (3 GatedDeltaNet + 1 QSA layer,
layer 1 with 16-head PLE n-gram tables, 4-stream GatedResidual hyper-connections, 16 routed
experts + 1 shared expert, plus a skipped vision_tower tensor).

Skipped cleanly when the installed mlx-lm does not yet include qwen4_moe (upstream PR #2140).
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("PF_CPU", "1")

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.utils import _get_classes

from nvspool.core import Runtime
from nvspool.inspect import inspect as inspect_ckpt
from nvspool.layermajor import LayerMajorSession
from nvspool.profile import resolve
from nvspool.session import Session
from nvspool.store import index, pack, verify


def _has_qwen4():
    try:
        _get_classes({"model_type": "qwen4_moe"})
        return True
    except Exception:
        return False


def _make_qwen4_config():
    return {
        "model_type": "qwen4_moe",
        "eos_token_id": [2, 1],
        "tie_word_embeddings": False,
        "quantization": {"group_size": 32, "bits": 4, "mode": "affine"},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 128,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
            "eos_token_id": 2,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": 16,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 32,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "heads_per_ngram": 4,
            "ngram_vocab_size_base": 64,
            "ple_embed_dim": 256,
            "ple_layer_ids": [2],
            "ple_conv_kernel_size": 4,
            "seed": 1234,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "output_gate_type": "sigmoid",
            "hidden_act": "silu",
            "tie_word_embeddings": False,
        },
    }


def _build_synthetic_checkpoint(root: Path, seed: int = 7):
    mx.random.seed(seed)
    config = _make_qwen4_config()
    model_cls, args_cls = _get_classes(config)
    model = model_cls(args_cls.from_dict(config))
    # Give every parameter deterministic small bf16 values before quantizing
    params = []
    for k, v in tree_flatten(model.parameters()):
        if mx.issubdtype(v.dtype, mx.floating):
            v = (mx.random.normal(v.shape) * 0.05).astype(mx.bfloat16)
        params.append((k, v))
    model.load_weights(params)
    q = config["quantization"]
    base_pred = model.quant_predicate

    def pred(p, m):
        return (
            hasattr(m, "to_quantized")
            and hasattr(m, "weight")
            and m.weight.shape[-1] % q["group_size"] == 0
            and base_pred(p, m)
        )

    nn.quantize(
        model,
        group_size=q["group_size"],
        bits=q["bits"],
        mode=q["mode"],
        class_predicate=pred,
    )
    mx.eval(model.parameters())
    model.eval()

    weights = dict(tree_flatten(model.parameters()))
    # Add a dummy vision tower tensor to ensure SKIP_PREFIXES drops it cleanly
    weights["model.vision_tower.dummy.weight"] = mx.zeros((8, 8), dtype=mx.bfloat16)
    shard = "model-00001-of-00001.safetensors"
    mx.save_safetensors(str(root / shard), weights)
    (root / "config.json").write_text(json.dumps(config, indent=2))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard for k in weights}})
    )
    return model, config


class _FakeTokenizer:
    eos_token_id = 2
    eos_token_ids = {2, 1}


@unittest.skipUnless(_has_qwen4(), "mlx-lm does not yet include qwen4_moe (PR #2140)")
class TestQwen4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.set_default_device(mx.cpu)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.ckpt = cls.root / "ckpt"
        cls.ckpt.mkdir()
        cls.stock, cls.config = _build_synthetic_checkpoint(cls.ckpt)
        cls.packed_dir = cls.root / "packed"
        cls.indexed_dir = cls.root / "indexed"
        pack(cls.ckpt, cls.packed_dir, log=lambda *a: None)
        index(cls.ckpt, cls.indexed_dir, log=lambda *a: None)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _open_rt(self, store_dir, cap=8, strategy="exact", fast=True, prefetch=0):
        # Monkey-patch load_tokenizer so we do not need a real HF tokenizer on disk
        from unittest.mock import patch
        with patch("nvspool.core.load_tokenizer", return_value=_FakeTokenizer()):
            return Runtime(store_dir, cap=cap, strategy=strategy, path="C",
                           fast=fast, prefetch=prefetch, threads=2)

    def test_profile_resolves(self):
        p = resolve("qwen4-35b:top4", host_gb=36)
        self.assertEqual(p.name, "qwen4-35b")
        self.assertEqual(p.strategy, "top4")
        self.assertEqual(p.ram_gb, 10)
        self.assertEqual(p.cap, 71)
        self.assertEqual(p.prefill, "layer_major")
        self.assertEqual(p.prefill_macro_chunk, 8192)
        p16 = resolve("qwen4-35b:top4", host_gb=16)
        self.assertEqual(p16.ram_gb, 6)
        self.assertEqual(p16.cap, 35)
        p6 = resolve("qwen4-35b:top4", ram_gb=6)
        self.assertEqual(p6.cap, 35)
        p15 = resolve("qwen4-35b:exact", ram_gb=15)
        self.assertEqual(p15.cap, 136)
        p2 = resolve("qwen4-35b:top2")
        self.assertEqual(p2.strategy, "top2")

    def test_qwen4_reasoning_effort_mapping(self):
        """Qwen4 chat template uses off/low/high/xhigh rather than none/medium."""
        from nvspool.chat import Engine

        seen = []

        class _Qwen4Tok:
            eos_token_id = 2
            chat_template = "{% if reasoning_effort not in ('xhigh', 'high', 'low', 'off') %}{% endif %}"
            def get_vocab(self):
                return {"<think>": 1, "</think>": 2}
            def apply_chat_template(self, msgs, **kw):
                seen.append(dict(kw))
                return [1, 2, 3] if kw.get("add_generation_prompt") else [1, 2]

        class _FakeRT:
            tokenizer = _Qwen4Tok()
            def __init__(self):
                class _Pol:
                    def set_strategy(self, s): pass
                self.policy = _Pol()
                self.adapter = type("A", (), {"name": "qwen4_softmax"})()
                self.model = None

        eng = Engine(_FakeRT(), resolve("qwen4-35b:top4"))
        eng.render([{"role": "user", "content": "hi"}], thinking=False)
        self.assertEqual(seen[-2]["reasoning_effort"], "off")
        eng.render([{"role": "user", "content": "hi"}], thinking=True)
        self.assertEqual(seen[-2]["reasoning_effort"], "high")
        eng.render([{"role": "user", "content": "hi"}], thinking=True, reasoning_effort="medium")
        self.assertEqual(seen[-2]["reasoning_effort"], "high")
        eng.render([{"role": "user", "content": "hi"}], thinking=True, reasoning_effort="minimal")
        self.assertEqual(seen[-2]["reasoning_effort"], "low")
        eng.render([{"role": "user", "content": "hi"}], thinking=True, reasoning_effort="max")
        self.assertEqual(seen[-2]["reasoning_effort"], "xhigh")
        eng.render([{"role": "user", "content": "hi"}], reasoning_effort="off")
        self.assertEqual(seen[-2]["reasoning_effort"], "off")

    def test_ple_stats_reset_per_request_keeping_cache(self):
        """begin_request() resets per-request PLE counters without dropping the LRU row cache."""
        prompt = [5, 11, 17, 23, 31, 40, 9, 14, 27]
        rt = self._open_rt(self.packed_dir, cap=8, strategy="exact", fast=True)
        try:
            sess = Session(rt, chunk=4, eos={2})
            sess.generate(prompt, max_new=3, temp=0.0, keep=False)
            s1 = rt.request_stats()["ple"]
            self.assertGreater(s1["misses"], 0)
            sess.generate(prompt, max_new=3, temp=0.0, keep=False)
            s2 = rt.request_stats()["ple"]
            self.assertEqual(s2["lookups"], s1["lookups"])
            self.assertGreater(s2["hits"], 0)
            self.assertEqual(s2["misses"], 0)
        finally:
            rt.close()

    def test_inspect_and_verify_both_layouts(self):
        spec = inspect_ckpt(self.ckpt)
        self.assertEqual(spec.model_type, "qwen4_moe")
        self.assertEqual(spec.adapter, "qwen4_softmax")
        self.assertEqual(len(spec.moe_layers), 4)
        self.assertEqual(len(spec.ple_layers), 1)
        self.assertEqual(spec.ple_layers[0].layer, 1)
        self.assertEqual(len(spec.ple_layers[0].heads), 8)
        self.assertGreater(spec.ple_bytes, 0)
        self.assertIn("vision_tower", spec.skipped_bytes)
        self.assertEqual(
            spec.core_bytes + spec.routed_bytes + spec.ple_bytes + sum(spec.skipped_bytes.values()),
            spec.total_bytes,
        )
        for d in (self.packed_dir, self.indexed_dir):
            rep = verify(d, n=12, seed=3, log=lambda *a: None)
            self.assertTrue(rep["passed"], f"verify failed for {d}: {rep}")
            self.assertEqual(rep["ple_rows_checked"], 12)
            self.assertEqual(rep["ple_rows_matching"], 12)

    def test_disk_ngram_embedding_bit_exact(self):
        """DiskNGramEmbedding matches stock NGramEmbedding bit-for-bit on prefill + decode."""
        from mlx_lm.models.cache import ArraysCache

        prompt = mx.array([[5, 11, 2, 17, 23, 5, 11, 31, 40, 2, 9]])
        step1 = mx.array([[42]])
        step2 = mx.array([[5]])
        stock_ple = self.stock.model.layers[1].ple.ple_embedding

        for d in (self.packed_dir, self.indexed_dir):
            rt = self._open_rt(d, cap=8, strategy="exact")
            try:
                disk_ple = rt.model.model.layers[1].ple.ple_embedding
                # DiskNGramEmbedding must hold zero MLX parameters
                self.assertEqual(dict(tree_flatten(disk_ple.parameters())), {})
                c_stock = ArraysCache(4)
                c_disk = ArraysCache(4)
                for seq in (prompt, step1, step2):
                    y_ref = stock_ple(seq, c_stock)
                    y_got = disk_ple(seq, c_disk)
                    mx.eval(y_ref, y_got, c_stock[3], c_disk[3])
                    self.assertTrue(mx.array_equal(y_ref, y_got).item(),
                                    f"PLE embedding mismatch on {d.name}")
                    self.assertTrue(mx.array_equal(c_stock[3], c_disk[3]).item(),
                                    f"PLE cache[3] mismatch on {d.name}")
                self.assertGreater(rt.ple_store.stats["lookups"], 0)
            finally:
                rt.close()

    def test_chunk_major_exact_parity_both_layouts(self):
        """Chunk-major prefill + fast decode + prefetch matches stock mlx-lm closely."""
        prompt = [5, 11, 17, 23, 31, 40, 9, 14, 27, 3, 19, 44]
        # Stock greedy rollout
        c_ref = self.stock.make_cache()
        logits_ref = self.stock(mx.array([prompt]), cache=c_ref)
        mx.eval(logits_ref)
        ref_out = []
        for _ in range(6):
            tok = int(mx.argmax(logits_ref[0, -1]).item())
            ref_out.append(tok)
            logits_ref = self.stock(mx.array([[tok]]), cache=c_ref)
            mx.eval(logits_ref)

        for d in (self.packed_dir, self.indexed_dir):
            rt = self._open_rt(d, cap=8, strategy="exact", fast=True, prefetch=2)
            try:
                sess = Session(rt, chunk=4, eos={2})
                cache, logits, _ = sess.prefill(prompt)
                # Compare prefill last-token logits against fresh stock prefill
                c0 = self.stock.make_cache()
                ref_last = self.stock(mx.array([prompt]), cache=c0)[:, -1:, :]
                mx.eval(logits, ref_last)
                diff = float(mx.abs(logits.astype(mx.float32) - ref_last.astype(mx.float32)).max().item())
                self.assertLess(diff, 2e-2, f"{d.name} prefill logit max diff={diff}")
                out, _ = sess.generate(prompt, max_new=6, temp=0.0)
                self.assertEqual(out, ref_out, f"{d.name} greedy tokens diverged: {out} vs {ref_out}")
            finally:
                rt.close()

    def test_layer_major_prefill_macro_chunk_and_snapshot(self):
        """LayerMajorSession (with macro_chunk + snapshot + QSA > indexer_budget) matches stock."""
        # Length 17 > indexer_budget (8) so QSA sparse/masked path activates!
        prompt = [5, 11, 17, 23, 31, 40, 9, 14, 27, 3, 19, 44, 51, 60, 7, 13, 29]
        c_ref = self.stock.make_cache()
        ref_logits = self.stock(mx.array([prompt]), cache=c_ref)[:, -1:, :]
        mx.eval(ref_logits)
        ref_out = []
        lg = ref_logits
        for _ in range(5):
            tok = int(mx.argmax(lg[0, -1]).item())
            ref_out.append(tok)
            lg = self.stock(mx.array([[tok]]), cache=c_ref)
            mx.eval(lg)

        rt = self._open_rt(self.packed_dir, cap=8, strategy="exact", fast=True, prefetch=2)
        try:
            sess = LayerMajorSession(rt, chunk=4, macro_chunk=8, deterministic=True, eos={2})
            cache, logits, st = sess.prefill(prompt, snapshot_at=8)
            mx.eval(logits)
            self.assertEqual(st["layer_major"]["macro_chunks"], 2)
            diff = float(mx.abs(logits.astype(mx.float32) - ref_logits.astype(mx.float32)).max().item())
            self.assertLess(diff, 3e-2, f"layer-major logit max diff={diff}")

            # Verify prefix reuse from snapshot_at=8 on an extended prompt
            ext = prompt[:8] + [61, 62, 63, 64, 65]
            c_ext_ref = self.stock.make_cache()
            ref_ext = self.stock(mx.array([ext]), cache=c_ext_ref)[:, -1:, :]
            _, got_ext, st_ext = sess.prefill(ext)
            mx.eval(ref_ext, got_ext)
            self.assertEqual(st_ext["reused_tokens"], 8)
            ext_diff = float(mx.abs(got_ext.astype(mx.float32) - ref_ext.astype(mx.float32)).max().item())
            self.assertLess(ext_diff, 3e-2, f"reused prefix logit max diff={ext_diff}")

            # Verify greedy generation matches stock
            sess.clear_prefix()
            out, _ = sess.generate(prompt, max_new=5, temp=0.0)
            self.assertEqual(out, ref_out)
        finally:
            rt.close()

    def test_lossy_top2_strategy_and_stats(self):
        """Lossy strategy (top2 on 4 picks) executes cleanly and reports PLE + missing stats."""
        prompt = [5, 11, 17, 23, 31, 40, 9, 14, 27]
        rt = self._open_rt(self.packed_dir, cap=6, strategy="top2", fast=True, prefetch=2)
        try:
            sess = LayerMajorSession(rt, chunk=4, deterministic=True, eos={2})
            out, _ = sess.generate(prompt, max_new=6, temp=0.0)
            self.assertEqual(len(out), 6)
            stats = rt.request_stats()
            self.assertIn("ple", stats)
            self.assertGreater(stats["ple"]["lookups"], 0)
            self.assertLessEqual(stats["peak_pool"], 6)
        finally:
            rt.close()


if __name__ == "__main__":
    unittest.main()
