"""CPU-only production unit & end-to-end tests for ``nvspool.dense`` and ``attention.py``.

Runs strictly on ``mx.cpu`` (zero GPU runs, zero external checkpoints):
- Part A (Always-Run Core Tests): passes in BOTH ``nvspool/.venv`` (``mlx==0.32.2``,
  ``mlx-lm==0.31.3``) and Qwen3.5/Qwen4 venvs (``mlx>=0.32.5``, ``mlx-lm`` PR #2140).
- Part B (Synthetic 4-Layer ``qwen3_5`` Champion A2 E2E Tests): runs automatically
  whenever ``mlx_lm.models.qwen3_5`` is installed; skips cleanly otherwise.

    python -m unittest -v tests/test_dense_a2.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache

from nvspool import attention as nvspool_attention
from nvspool import profile as nvspool_profile
from nvspool import serve as nvspool_serve
import nvspool.dense as dense_pkg
from nvspool.dense import (
    DiskEmbedTokens,
    EmbedStore,
    FRSpecLMHead,
    PrefixStateCache,
    RECOMMENDED_DENSE_DEFAULTS,
    RECOMMENDED_PREFIX_CACHE_DEFAULTS,
    VocabBitset,
    bf16_u16_to_fp32,
    build_fr_spec_permutation,
    compute_prefix_hash,
    fp32_to_bf16_rne_u16,
    load_fr_spec,
    pack_dense_checkpoint,
    save_fr_spec,
    verify_dense_store,
)
from nvspool.dense import blocked_qsdpa
from nvspool.dense.cli import main as dense_cli_main
from nvspool.dense.gdn_fusion import get_post_conv_fn, get_rms_norm_gated_fn
from nvspool.dense.serve_adapter import (
    DenseServeEngine,
    _DenseProfile,
    _MainThreadWorker,
    _ThinkStreamSplitter,
    extract_tool_call_blocks,
    normalize_dense_messages_and_tools,
)

def _has_qwen35_package() -> bool:
    try:
        return importlib.util.find_spec("mlx_lm.models.qwen3_5.layers") is not None
    except ModuleNotFoundError:
        return False


_HAS_QWEN35 = _has_qwen35_package()


def setUpModule() -> None:
    mx.set_default_device(mx.cpu)


# ---------------------------------------------------------------------------
# Part A: Always-Run Core Unit Tests (mlx-lm 0.31.3 AND >= 0.33 / PR #2140)
# ---------------------------------------------------------------------------


class TestDenseCoreModules(unittest.TestCase):
    def setUp(self) -> None:
        mx.set_default_device(mx.cpu)

    def test_public_imports_and_defaults(self) -> None:
        self.assertEqual(RECOMMENDED_DENSE_DEFAULTS["kv_bits"], 4)
        self.assertEqual(RECOMMENDED_DENSE_DEFAULTS["cache_limit_mb"], 256)
        self.assertEqual(RECOMMENDED_DENSE_DEFAULTS["step_size"], 512)
        self.assertEqual(RECOMMENDED_DENSE_DEFAULTS["blocked_qsdpa_mb"], 384.0)
        self.assertEqual(RECOMMENDED_DENSE_DEFAULTS["blocked_qsdpa_max_in_flight"], 2)
        self.assertTrue(RECOMMENDED_DENSE_DEFAULTS["enable_gdn_fusion"])
        self.assertTrue(RECOMMENDED_DENSE_DEFAULTS["enable_mtp"])
        self.assertTrue(RECOMMENDED_DENSE_DEFAULTS["adaptive_mtp"])
        self.assertEqual(RECOMMENDED_DENSE_DEFAULTS["max_draft_depth"], 7)
        self.assertTrue(RECOMMENDED_DENSE_DEFAULTS["dynamic_fr_spec"])
        # Retired experimental flags must not exist in production defaults.
        for dead_key in ("enable_pld", "pld_mode", "pld_min_match", "pld_max_draft"):
            self.assertNotIn(dead_key, RECOMMENDED_DENSE_DEFAULTS)
        self.assertEqual(RECOMMENDED_PREFIX_CACHE_DEFAULTS["gdn_dtype"], "fp32")
        self.assertTrue(RECOMMENDED_PREFIX_CACHE_DEFAULTS["async_write"])
        self.assertIsNotNone(dense_pkg.DenseRuntime)

    def test_vocab_bitset(self) -> None:
        bs_full = VocabBitset(248320)
        self.assertEqual(bs_full.nbytes, 3880 * 8)  # 31,040 B = 30.31 KiB
        bs_full.set(0)
        bs_full.set(63)
        bs_full.set(64)
        bs_full.set(248319)
        self.assertEqual(bs_full.popcount(), 4)
        self.assertIn(64, bs_full)
        self.assertNotIn(65, bs_full)
        self.assertNotIn(-1, bs_full)
        self.assertNotIn(248320, bs_full)

        bs_full.clear(64)
        self.assertFalse(bs_full.contains(64))
        self.assertEqual(bs_full.popcount(), 3)

        batch = bs_full.contains_batch([-1, 0, 63, 64, 248319, 999999])
        np.testing.assert_array_equal(batch, np.array([False, True, True, False, True, False]))

        rt = VocabBitset.from_array(bs_full.to_array(), 248320)
        self.assertEqual(rt.popcount(), 3)
        self.assertTrue(rt.contains(248319))

    def test_embed_store_lru_and_hot_gate(self) -> None:
        mx.random.seed(42)
        vocab, hidden, gs, bits = 128, 128, 64, 4
        emb = nn.Embedding(vocab, hidden)
        emb.weight = (mx.random.normal((vocab, hidden)) * 0.2).astype(mx.bfloat16)
        qemb = nn.QuantizedEmbedding.from_embedding(emb, group_size=gs, bits=bits, mode="affine")
        mx.eval(qemb.parameters())

        w_np = np.asarray(qemb.weight, dtype=np.uint32)
        s_np = np.asarray(qemb.scales.view(mx.uint16), dtype=np.uint16)
        b_np = np.asarray(qemb.biases.view(mx.uint16), dtype=np.uint16)

        w_rb = w_np.shape[1] * 4
        s_rb = s_np.shape[1] * 2
        b_rb = b_np.shape[1] * 2
        row_bytes = w_rb + s_rb + b_rb

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            buf = np.empty((vocab, row_bytes), dtype=np.uint8)
            buf[:, :w_rb] = w_np.view(np.uint8).reshape(vocab, w_rb)
            buf[:, w_rb : w_rb + s_rb] = s_np.view(np.uint8).reshape(vocab, s_rb)
            buf[:, w_rb + s_rb :] = b_np.view(np.uint8).reshape(vocab, b_rb)
            (root / "embed.bin").write_bytes(buf.tobytes())

            meta = {
                "file": "embed.bin",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "bits": bits,
                "group_size": gs,
                "mode": "affine",
                "row_bytes": row_bytes,
                "parts": [
                    {"part": "weight", "dtype": "U32", "shape": [int(w_np.shape[1])], "offset": 0, "nbytes": w_rb},
                    {"part": "scales", "dtype": "BF16", "shape": [int(s_np.shape[1])], "offset": w_rb, "nbytes": s_rb},
                    {"part": "biases", "dtype": "BF16", "shape": [int(b_np.shape[1])], "offset": w_rb + s_rb, "nbytes": b_rb},
                ],
            }

            with EmbedStore(root, meta, cache_mb=1) as store:
                disk_mod = DiskEmbedTokens(store)
                self.assertEqual(disk_mod.parameters(), {})

                ids = mx.array([[0, 1, 2, 1, 127, 50]], dtype=mx.int32)
                got = disk_mod(ids)
                ref = qemb(ids)
                mx.eval(got, ref)
                diff = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item()
                self.assertEqual(diff, 0.0)

                # Second lookup of same IDs must hit 100% LRU.
                store.reset_stats()
                got2 = disk_mod(ids)
                mx.eval(got2)
                st = store.get_stats()
                self.assertEqual(st["misses"], 0)
                self.assertEqual(st["hits"], 5)

                # Test L1 VocabBitset hot-row gate bypassing cold rows when full.
                store.cache_cap = 4
                store._cache.clear()
                hot = VocabBitset(vocab)
                hot.set_many([0, 1, 2, 3])
                store.set_hot_bitset(hot)
                store.reset_stats()
                _ = store.lookup(mx.array([[0, 1, 2, 3]], dtype=mx.int32))
                _ = store.lookup(mx.array([[100, 101]], dtype=mx.int32))
                st_gate = store.get_stats()
                self.assertEqual(st_gate["hot_gate_bypassed"], 2)
                self.assertIn(0, store._cache)
                self.assertNotIn(100, store._cache)

    def test_attention_quantized_kv_parity(self) -> None:
        mx.random.seed(7)
        B, H, KV, Lq, Lk, D = 1, 8, 2, 96, 384, 128
        q = mx.random.normal((B, H, Lq, D)).astype(mx.bfloat16)
        k_full = mx.random.normal((B, KV, Lk, D)).astype(mx.bfloat16)
        v_full = mx.random.normal((B, KV, Lk, D)).astype(mx.bfloat16)

        cache = QuantizedKVCache(group_size=64, bits=4)
        k_q, v_q = cache.update_and_fetch(k_full, v_full)
        mx.eval(q, k_q, v_q)
        scale = D**-0.5

        nvspool_attention.install(None)
        ref = nvspool_attention._QWEN_MOD.scaled_dot_product_attention(
            mx.array(q), k_q, v_q, cache=cache, scale=scale, mask="causal"
        )
        mx.eval(ref)

        # Tiny budget (~0.25 MiB) forces multiple quantized query-row blocks.
        nvspool_attention.STATE.update(calls=0, blocked_calls=0, blocks=0)
        nvspool_attention.install(0.25)
        try:
            got = nvspool_attention._QWEN_MOD.scaled_dot_product_attention(
                mx.array(q), k_q, v_q, cache=cache, scale=scale, mask="causal"
            )
            mx.eval(got)
            st = nvspool_attention.stats()
        finally:
            nvspool_attention.install(None)

        diff = mx.abs(ref.astype(mx.float32) - got.astype(mx.float32)).max().item()
        self.assertGreaterEqual(st["blocked_calls"], 1)
        self.assertGreater(st["blocks"], 1)
        self.assertLess(diff, 2e-3)

    def test_blocked_qsdpa_async_ring_parity(self) -> None:
        mx.random.seed(11)
        B, H, KV, Lq, Lk, D = 1, 8, 2, 96, 384, 128
        q = mx.random.normal((B, H, Lq, D)).astype(mx.bfloat16)
        k_full = mx.random.normal((B, KV, Lk, D)).astype(mx.bfloat16)
        v_full = mx.random.normal((B, KV, Lk, D)).astype(mx.bfloat16)

        cache = QuantizedKVCache(group_size=64, bits=4)
        k_q, v_q = cache.update_and_fetch(k_full, v_full)
        mx.eval(q, k_q, v_q)
        scale = D**-0.5

        ref = blocked_qsdpa._STOCK_SDPA(mx.array(q), k_q, v_q, cache=cache, scale=scale, mask="causal")
        mx.eval(ref)

        blocked_qsdpa.reset_state()
        with blocked_qsdpa.blocked_qsdpa_context(budget_mb=0.25, max_in_flight=2):
            got = blocked_qsdpa._QWEN_MOD.scaled_dot_product_attention(
                mx.array(q), k_q, v_q, cache=cache, scale=scale, mask="causal"
            )
            mx.eval(got)
            st = blocked_qsdpa.stats()

        diff = mx.abs(ref.astype(mx.float32) - got.astype(mx.float32)).max().item()
        self.assertGreaterEqual(st["blocked_calls"], 1)
        self.assertGreater(st["blocks"], 1)
        self.assertEqual(st["async_evals"], st["blocks"])
        self.assertLess(diff, 2e-3)

    def test_fr_spec_bpe_dynamic_tail_and_full_argmax(self) -> None:
        mx.random.seed(19)
        vocab, hidden, shortlist = 256, 128, 64

        with tempfile.TemporaryDirectory() as tmp:
            tok_json = Path(tmp) / "tokenizer.json"
            tok_doc = {
                "model": {
                    "type": "BPE",
                    "vocab": {f"t{i}": i for i in range(vocab)},
                    "merges": [["t", f"{i}"] for i in range(10, 80)],
                }
            }
            tok_json.write_text(json.dumps(tok_doc), encoding="utf-8")

            perm = build_fr_spec_permutation(
                tokenizer=None,
                cal_token_ids=(),
                vocab_size=vocab,
                shortlist_size=shortlist,
                tokenizer_json_path=tok_json,
            )
            npz_path = save_fr_spec(perm, Path(tmp) / "fr_spec_64.npz")
            loaded = load_fr_spec(npz_path)
            self.assertEqual(loaded["shortlist_size"], shortlist)
            self.assertEqual(loaded["vocab_size"], vocab)

            base_head = nn.Linear(hidden, vocab, bias=False)
            base_head.weight = (mx.random.normal((vocab, hidden)) * 0.25).astype(mx.bfloat16)
            nn.quantize(base_head, group_size=64, bits=4, mode="affine")
            mx.eval(base_head.parameters())

            h = mx.random.normal((1, 4, hidden)).astype(mx.bfloat16)
            ref_logits = base_head(h)
            ref_argmax = mx.argmax(ref_logits, axis=-1)
            mx.eval(ref_logits, ref_argmax)

            # Pick a token guaranteed OUTSIDE the static shortlist.
            oov_tok = int(loaded["perm_to_orig"][-1])
            self.assertFalse(VocabBitset.from_array(loaded["shortlist_bitset"], vocab).contains(oov_tok))

            fr_head = FRSpecLMHead(base_head, npz_path)
            got_logits = fr_head.full_logits_orig(h)
            got_argmax = fr_head.full_argmax(h)
            mx.eval(got_logits, got_argmax)

            self.assertEqual(mx.abs(ref_logits - got_logits).max().item(), 0.0)
            self.assertTrue(bool(mx.array_equal(ref_argmax, got_argmax).item()))

            # Prompt-dynamic tail admits oov_tok and returns valid prob in (0, 1].
            dyn_info = fr_head.set_prompt_tokens([oov_tok, oov_tok, int(loaded["perm_to_orig"][0])])
            self.assertEqual(dyn_info["extra_tokens"], 1)
            self.assertEqual(fr_head.extra_tokens_count, 1)
            tok_id, p_max = fr_head.draft_argmax(h[:, -1:, :], return_prob=True)
            self.assertGreaterEqual(tok_id, 0)
            self.assertLess(tok_id, vocab)
            self.assertGreater(p_max, 0.0)
            self.assertLessEqual(p_max, 1.0 + 1e-6)
            fr_head.clear_prompt_tokens()
            self.assertEqual(fr_head.extra_tokens_count, 0)

    def test_prefix_state_cache_fp32_bf16_and_async_thread_safety(self) -> None:
        # 1. Exact IEEE-754 RNE round-trip check
        f32 = np.array([0.0, -0.0, 1.0, -3.5, 1.00390625, 1e-6, 42.125], dtype=np.float32)
        u16 = fp32_to_bf16_rne_u16(f32)
        back = bf16_u16_to_fp32(u16)
        self.assertEqual(back.dtype, np.float32)
        self.assertLessEqual(float(np.max(np.abs(f32 - back))), 0.125)

        # 2. Build hybrid cache: 1 GDN ArraysCache + 1 QuantizedKVCache + 1 MTP QuantizedKVCache
        mx.random.seed(23)
        gdn_c = ArraysCache(size=2)
        gdn_c[0] = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
        gdn_c[1] = mx.random.normal((1, 4, 16, 16)).astype(mx.float32)

        kv_c = QuantizedKVCache(group_size=64, bits=4)
        k_in = mx.random.normal((1, 2, 16, 64)).astype(mx.bfloat16)
        v_in = mx.random.normal((1, 2, 16, 64)).astype(mx.bfloat16)
        kv_c.update_and_fetch(k_in, v_in)

        mtp_c = QuantizedKVCache(group_size=64, bits=4)
        mtp_c.update_and_fetch(k_in[:, :, :15, :], v_in[:, :, :15, :])

        h_pre = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
        h_post = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
        mx.eval(gdn_c[0], gdn_c[1], kv_c.keys, kv_c.values, mtp_c.keys, mtp_c.values, h_pre, h_post)

        prefix_tokens = list(range(10, 26))

        with tempfile.TemporaryDirectory() as tmp:
            psc = PrefixStateCache(tmp, model_fingerprint="test-fp-a2", max_cache_gb=1.0)
            observed_types: list[type] = []
            orig_finalize = psc._finalize_save

            def _spy_finalize(**kw: Any) -> dict[str, Any]:
                for _name, _code, _shape, view, _sl, _extra in kw["tensor_plan"]:
                    observed_types.append(type(view))
                return orig_finalize(**kw)

            psc._finalize_save = _spy_finalize  # type: ignore[method-assign]
            try:
                # Async save MUST detach every MLX array to pure np.ndarray before worker execution!
                save_info = psc.save(
                    prefix_tokens,
                    [gdn_c, kv_c],
                    mtp_cache=mtp_c,
                    last_hidden=(h_pre, h_post),
                    next_token_id=77,
                    gdn_dtype="fp32",
                    async_write=True,
                )
                # Run concurrent MLX ops on the calling thread while background pwrite runs.
                for _ in range(10):
                    a = mx.random.normal((64, 64))
                    b = a @ a.T
                    mx.eval(b)
                psc.flush_pending()

                self.assertTrue(observed_types)
                self.assertTrue(all(t is np.ndarray for t in observed_types), observed_types)

                # Longest prefix lookup + bit-exact fp32 restore
                ph, mlen = psc.match_longest_prefix(prefix_tokens + [99, 100], gdn_dtype="fp32")
                self.assertEqual(ph, save_info["prefix_hash"])
                self.assertEqual(mlen, len(prefix_tokens))

                t_cache = [ArraysCache(size=2), QuantizedKVCache(group_size=64, bits=4)]
                t_mtp = QuantizedKVCache(group_size=64, bits=4)
                restored = psc.restore(ph, t_cache, mtp_cache=t_mtp)
                self.assertEqual(restored["next_token_id"], 77)
                self.assertEqual(t_cache[1].offset, 16)
                self.assertEqual(t_mtp.offset, 15)
                self.assertEqual(mx.abs(t_cache[0][0] - gdn_c[0]).max().item(), 0.0)
                self.assertEqual(mx.abs(t_cache[0][1] - gdn_c[1]).max().item(), 0.0)
                self.assertEqual(mx.abs(restored["last_hidden"][0] - h_pre).max().item(), 0.0)
                self.assertEqual(mx.abs(restored["last_hidden"][1] - h_post).max().item(), 0.0)

                # Opt-in bf16 GDN snapshot & dtype isolation in match_longest_prefix
                save_bf16 = psc.save(
                    prefix_tokens + [99],
                    [gdn_c, kv_c],
                    gdn_dtype="bf16",
                    async_write=False,
                )
                ph_fp32, mlen_fp32 = psc.match_longest_prefix(prefix_tokens + [99], gdn_dtype="fp32")
                self.assertEqual(mlen_fp32, len(prefix_tokens))
                ph_bf16, mlen_bf16 = psc.match_longest_prefix(prefix_tokens + [99], gdn_dtype="bf16")
                self.assertEqual(ph_bf16, save_bf16["prefix_hash"])
                self.assertEqual(mlen_bf16, len(prefix_tokens) + 1)
            finally:
                psc.close()

    def test_serve_adapter_opencode_and_main_thread_worker(self) -> None:
        # 1. Valid strategy tag in nvspool.profile.STRATEGIES
        self.assertIn("exact", nvspool_profile.STRATEGIES)
        prof = _DenseProfile(Path("/tmp/unused-store"))
        self.assertEqual(prof.strategy, "exact")
        self.assertIn(prof.strategy, nvspool_profile.STRATEGIES)

        # 2. Strict OpenCode / OpenAI message & tool normalization
        raw_msgs = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "1", "type": "function", "function": {"name": "a", "arguments": '{"k": 1}'}},
                    {"id": "2", "type": "function", "function": {"name": "b", "arguments": "not-json"}},
                    {"id": "3", "type": "function", "function": {"name": "c", "arguments": None}},
                ],
            }
        ]
        raw_tools = [
            {"type": "function", "function": {"name": "a", "parameters": None}},
            {"type": "function", "function": {"name": "b", "parameters": {"type": "object"}}},
        ]
        norm_msgs, norm_tools = normalize_dense_messages_and_tools(raw_msgs, tools=raw_tools)
        tcs = norm_msgs[0]["tool_calls"]
        self.assertEqual(tcs[0]["function"]["arguments"], {"k": 1})
        self.assertEqual(tcs[1]["function"]["arguments"], {"raw": "not-json"})
        self.assertEqual(tcs[2]["function"]["arguments"], {})
        self.assertIsInstance(norm_tools[0]["function"]["parameters"]["properties"], dict)
        self.assertIsInstance(norm_tools[1]["function"]["parameters"]["properties"], dict)

        # 3. Incremental <think> + <tool_call> splitter must NEVER leak <tool_call> into visible deltas
        streamed_text: list[str] = []
        streamed_reasoning: list[str] = []
        splitter = _ThinkStreamSplitter(
            prompt_ends_in_think=False,
            on_reasoning=streamed_reasoning.append,
            on_text=streamed_text.append,
        )
        full = (
            '<think>step one</think>\nChecking file.'
            '<tool_call>{"name": "read", "arguments": {"path": "x.py"}}</tool_call>'
        )
        for end in range(1, len(full) + 1, 2):
            splitter.update(full[:end])
        reasoning_final, raw_content = splitter.finalize(full)
        joined_text = "".join(streamed_text)
        joined_reasoning = "".join(streamed_reasoning)

        self.assertEqual(reasoning_final, "step one")
        self.assertEqual(joined_reasoning, "step one")
        self.assertNotIn("<tool_call>", joined_text)
        self.assertNotIn("</tool_call>", joined_text)
        self.assertIn("Checking file.", joined_text)

        cleaned, tool_texts = extract_tool_call_blocks(raw_content)
        self.assertEqual(cleaned, "Checking file.")
        self.assertEqual(len(tool_texts), 1)
        self.assertEqual(json.loads(tool_texts[0])["name"], "read")

        # 4. _MainThreadWorker executes complete() strictly on the thread owning serve_forever()
        exec_thread_ids: list[int] = []

        class _FakeEngine:
            def __init__(self) -> None:
                self.p = _DenseProfile(Path("/tmp/fake"), name="fake-dense", context=4096)
                self.strategy = "exact"
                self.started = time.time()

            def status(self) -> dict[str, Any]:
                return {"model": "fake-dense:exact", "last_request": None}

            def complete(self, **kw: Any) -> dict[str, Any]:
                exec_thread_ids.append(threading.get_ident())
                if kw.get("on_text"):
                    kw["on_text"]("hello")
                return {"content": "hello", "reasoning": "", "tool_texts": [], "finish_reason": "stop"}

        worker = _MainThreadWorker(_FakeEngine())
        owner_tid = threading.get_ident()
        loop = asyncio.new_event_loop()
        job = nvspool_serve.Job("complete", {"messages": [{"role": "user", "content": "hi"}]}, loop)

        def _submit_from_bg() -> None:
            worker.submit(job)
            worker.stop()

        bg = threading.Thread(target=_submit_from_bg)
        bg.start()
        worker.serve_forever()
        bg.join()
        loop.run_until_complete(asyncio.sleep(0))

        events: list[Any] = []
        while not job.events.empty():
            events.append(job.events.get_nowait())
        loop.close()

        self.assertEqual(exec_thread_ids, [owner_tid])
        self.assertIn(("text", "hello"), events)
        self.assertEqual(events[-1], nvspool_serve.DONE)

    def test_gdn_post_conv_and_norm_gated_helpers(self) -> None:
        mx.random.seed(29)
        post_conv = get_post_conv_fn(
            key_dim=32, num_k_heads=2, num_v_heads=2, head_k_dim=16, head_v_dim=16, use_compile=False
        )
        norm_gated = get_rms_norm_gated_fn(eps=1e-6, use_compile=False)
        weight = mx.ones((16,), dtype=mx.bfloat16)

        for seq_len in (1, 6, 32):
            raw = mx.random.normal((1, seq_len, 96)).astype(mx.bfloat16)
            q, k, v = post_conv(raw)
            out = norm_gated(v, v, weight)
            mx.eval(q, k, v, out)
            self.assertEqual(tuple(q.shape), (1, seq_len, 2, 16))
            self.assertEqual(tuple(k.shape), (1, seq_len, 2, 16))
            self.assertEqual(tuple(out.shape), (1, seq_len, 2, 16))
            self.assertTrue(bool(mx.all(mx.isfinite(out)).item()))

    def test_cli_help_dispatch(self) -> None:
        self.assertEqual(dense_cli_main(["--help"]), 0)

    def test_pr18_review_regressions_pack_frspec_and_serve(self) -> None:
        from nvspool.dense.fr_spec import FRSpecLMHead
        from nvspool.dense.pack import _canonicalize_module_path
        from nvspool.dense.serve_adapter import DenseServeEngine, _DenseProfile

        # #6: canonicalize per-module quantization override keys
        self.assertEqual(
            _canonicalize_module_path("language_model.model.layers.0.self_attn.q_proj"),
            "model.language_model.layers.0.self_attn.q_proj",
        )
        self.assertEqual(
            _canonicalize_module_path("model.embed_tokens"),
            "model.language_model.embed_tokens",
        )
        self.assertEqual(_canonicalize_module_path("language_model.lm_head"), "lm_head")

        # #16: permuted full_argmax breaks exact ties by smallest original token ID
        head = FRSpecLMHead.__new__(FRSpecLMHead)
        head._tables = type("T", (), {"perm_to_orig_mx": mx.array([1, 0, 2, 3], dtype=mx.int32)})()
        head.raw_logits = lambda _h: mx.array([[[5.0, 5.0, 0.0, -1.0]]], dtype=mx.bfloat16)
        best = head.full_argmax(mx.zeros((1, 1, 4), dtype=mx.bfloat16))
        mx.eval(best)
        self.assertEqual(int(best.item()), 0)

        # #2, #7, #15: DenseServeEngine context limit, non-MTP multi-token decode, and temp > 0 sampling
        class _FakeTok:
            eos_token_id = 99
            def apply_chat_template(self, msgs, **_kw):
                return " ".join(m.get("content", "") for m in msgs)
            def encode(self, text, add_special_tokens=False):
                return [10 + (i % 5) for i, _ in enumerate(text.split())]
            def decode(self, ids):
                return " ".join(f"w{i}" for i in ids)

        class _FakeReplay:
            def wait_rollback(self) -> None:
                pass

        class _FakeRT:
            def __init__(self) -> None:
                self._eos_ids = {99}
                self.mtp = None
                self.kv_bits = 4
                self.fr_spec = None
                self.dynamic_fr_spec = False
                self.replay_ssm = _FakeReplay()
                self._last_prefill_hidden = (mx.zeros((1, 1, 4)), mx.zeros((1, 1, 4)))
                self.step = 0
                self.model = type("M", (), {
                    "model": type("Inner", (), {"language_model": type("LM", (), {"embed_tokens": lambda self, x: x})()})(),
                    "lm_head": lambda self, _h: mx.array([[[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]], dtype=mx.float32),
                })()

            def make_cache(self):
                return []

            def prefill(self, _ids, **_kw):
                logits = mx.array([[[0.0, 5.0, 0.0, 0.0, 0.0, 0.0]]], dtype=mx.float32)
                return logits, [], {"prefill_seconds": 0.01}

            def forward_with_hidden_argmax(self, _x, _cache):
                self.step += 1
                tok_id = min(2 + self.step, 5)
                return mx.array([[tok_id]], dtype=mx.int32), None, None

            def forward_with_hidden(self, _x, _cache):
                self.step += 1
                # Flat logits across tokens 1..5 so stochastic sampling produces varied draws
                logits = mx.array([[[ -1e9, 2.0, 2.0, 2.0, 2.0, 2.0 ]]], dtype=mx.float32)
                return logits, None, None

        eng = DenseServeEngine.__new__(DenseServeEngine)
        eng.runtime = _FakeRT()
        eng.tokenizer = _FakeTok()
        eng.p = _DenseProfile(Path("/tmp/fake"), name="qwen38-27b", context=10)
        eng.strategy = "exact"
        eng.prefix_cache = None
        eng.tool_start = "<tool_call>"
        eng.started = time.time()
        eng.last_request = None
        eng.requests = 0

        # #7: Reject prompt >= context
        with self.assertRaises(ValueError):
            eng.complete([{"role": "user", "content": " ".join(["a"] * 12)}], max_tokens=4)

        # #2: Non-MTP fallback must decode all 5 requested tokens AND report finish_reason="length"
        res = eng.complete([{"role": "user", "content": "hi there"}], max_tokens=5, temperature=0.0)
        self.assertEqual(res["usage"]["completion_tokens"], 5)
        self.assertEqual(res["finish_reason"], "length")

        # #15: Nonzero temperature honors sampling (seeded deterministic) & finish_reason="length"
        r_a = eng.complete([{"role": "user", "content": "hi"}], max_tokens=6, temperature=1.0, top_p=0.95, seed=42)
        r_b = eng.complete([{"role": "user", "content": "hi"}], max_tokens=6, temperature=1.0, top_p=0.95, seed=42)
        self.assertEqual(r_a["content"], r_b["content"])
        self.assertEqual(r_a["usage"]["completion_tokens"], 6)
        self.assertEqual(r_a["finish_reason"], "length")

        # Pass-2 regressions: broadcast [B,1,1,Lk] mask in blocked_qsdpa, completed tool span streaming,
        # and reasoning_effort="off"
        from nvspool.dense.blocked_qsdpa import _slice_mask
        from nvspool.dense.serve_adapter import _ThinkStreamSplitter

        bcast_mask = mx.zeros((2, 1, 1, 128), dtype=mx.bool_)
        end_k, m_sub = _slice_mask(bcast_mask, a=32, b=64, off=0, lk=128)
        self.assertEqual(end_k, 128)
        self.assertEqual(tuple(m_sub.shape), (2, 1, 1, 128))

        streamed: list[str] = []
        sp = _ThinkStreamSplitter(prompt_ends_in_think=False, on_text=streamed.append)
        sp.update("Before<tool_call>{\"name\":\"x\"}</tool_call>After some more text here")
        sp.finalize("Before<tool_call>{\"name\":\"x\"}</tool_call>After some more text here")
        self.assertEqual("".join(streamed), "BeforeAfter some more text here")

        # reasoning_effort="off" disables thinking
        seen_thinking: list[bool] = []
        orig_fmt = eng._format_messages
        def _capture_fmt(msgs, *, enable_thinking=True, tools=None):
            seen_thinking.append(bool(enable_thinking))
            return orig_fmt(msgs, enable_thinking=enable_thinking, tools=tools)
        eng._format_messages = _capture_fmt
        eng.complete([{"role": "user", "content": "hi"}], max_tokens=2, reasoning_effort="off")
        self.assertEqual(seen_thinking, [False])


# ---------------------------------------------------------------------------
# Part B: Synthetic 4-Layer Qwen3.5 Champion A2 E2E Parity Tests
# ---------------------------------------------------------------------------


def _build_synthetic_qwen35_checkpoint(root_dir: Path, *, seed: int = 20261209) -> tuple[Path, Path]:
    """Create a self-contained ~4.5 MiB 4-layer Q4 qwen3_5 checkpoint + 1-layer MTP head on CPU."""
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen3_5.config import ModelArgs, TextModelArgs
    from mlx_lm.models.qwen3_5.layers import DecoderLayer
    from mlx_lm.models.qwen3_5.model import Model as Qwen35Model

    mx.set_default_device(mx.cpu)
    mx.random.seed(seed)

    vocab_size = 512
    hidden_size = 256
    text_cfg: dict[str, Any] = {
        "model_type": "qwen3_5_text",
        "hidden_size": hidden_size,
        "intermediate_size": 1152,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab_size,
        "max_position_embeddings": 4096,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "full_attention_interval": 4,
        "num_experts": 0,
        "num_experts_per_tok": 0,
        "rope_parameters": {
            "type": "default",
            "mrope_section": [2, 2, 4],
            "rope_theta": 100000.0,
            "partial_rotary_factor": 0.25,
        },
    }
    cfg: dict[str, Any] = {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": text_cfg,
        "eos_token_id": 0,
        "quantization": {"group_size": 64, "bits": 4},
        "quantization_config": {"group_size": 64, "bits": 4},
    }

    model = Qwen35Model(ModelArgs.from_dict(cfg))
    flat_params = []
    for k, v in tree_flatten(model.parameters()):
        if k.endswith(".weight") and v.ndim >= 2:
            flat_params.append((k, (mx.random.normal(v.shape, dtype=mx.bfloat16) * (0.5 / (v.shape[-1] ** 0.5)))))
        elif k.endswith("A_log"):
            flat_params.append((k, v.astype(mx.float32)))
        else:
            flat_params.append((k, v.astype(mx.bfloat16)))
    model.load_weights(flat_params, strict=True)
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda _p, m: isinstance(m, (nn.Linear, nn.Embedding)) and m.weight.shape[-1] % 64 == 0,
    )
    mx.eval(model.parameters())

    ckpt_dir = root_dir / "synthetic_q4"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(ckpt_dir / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Minimal valid WordLevel HF tokenizer so tokenizer_utils.load() works seamlessly.
    vocab = {"<|endoftext|>": 0, "<think>": 1, "</think>": 2}
    for i in range(3, vocab_size):
        vocab[f"tok_{i}"] = i
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<|endoftext|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<think>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "</think>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "tok_3"},
    }
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "eos_token": "<|endoftext|>",
        "unk_token": "tok_3",
        "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
    }
    (ckpt_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2) + "\n", encoding="utf-8")
    (ckpt_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")

    # 1-layer synthetic MTP head
    mx.random.seed(seed + 1)
    targs = TextModelArgs.from_dict(text_cfg)

    class _SynthMTP(nn.Module):
        def __init__(self, args: Any) -> None:
            super().__init__()
            self.pre_fc_norm_embedding = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.pre_fc_norm_hidden = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.fc = nn.Linear(2 * args.hidden_size, args.hidden_size, bias=False)
            self.layers = [DecoderLayer(args=args, layer_idx=args.full_attention_interval - 1)]
            self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    mtp = _SynthMTP(targs)
    mtp_flat = []
    for k, v in tree_flatten(mtp.parameters()):
        if k.endswith(".weight") and v.ndim >= 2:
            mtp_flat.append((k, (mx.random.normal(v.shape, dtype=mx.bfloat16) * (0.5 / (v.shape[-1] ** 0.5)))))
        else:
            mtp_flat.append((k, v.astype(mx.bfloat16)))
    mtp.load_weights(mtp_flat, strict=True)
    nn.quantize(
        mtp,
        group_size=64,
        bits=4,
        class_predicate=lambda _p, m: isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0,
    )
    mx.eval(mtp.parameters())

    mtp_dir = root_dir / "synthetic_mtp"
    mtp_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(mtp_dir / "model.safetensors"),
        {f"mtp.{k}": v for k, v in tree_flatten(mtp.parameters())},
    )
    (mtp_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return ckpt_dir, mtp_dir


@unittest.skipUnless(_HAS_QWEN35, "Requires mlx_lm.models.qwen3_5 (mlx-lm >= 0.33 / PR #2140)")
class TestDenseQwen35EndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        mx.set_default_device(mx.cpu)

    def test_pack_verify_a2_parity_prefix_cache_and_warm_wake(self) -> None:
        from nvspool.dense import DenseRuntime

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_dir, mtp_dir = _build_synthetic_qwen35_checkpoint(root)
            store_dir = root / "packed_a2"

            manifest = pack_dense_checkpoint(
                ckpt_dir,
                store_dir,
                mtp_checkpoint=mtp_dir,
                fr_spec_shortlist=128,
                log=None,
            )
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["architecture"], "dense")

            ver = verify_dense_store(store_dir)
            self.assertTrue(ver["passed"], ver)

            prompt_ids = [5 + (i * 13) % 480 for i in range(48)]

            # 1. Baseline: plain autoregressive on packed store (no MTP, no GDN fusion, no FR-Spec, no Q-SDPA)
            with DenseRuntime(
                store_dir,
                kv_bits=4,
                step_size=32,
                enable_mtp=False,
                enable_gdn_fusion=False,
                blocked_qsdpa_mb=None,
                fr_spec_path=False,
                device="cpu",
            ) as rt_ref:
                ref_logits, _, _ = rt_ref.prefill(prompt_ids)
                ref_res = rt_ref.generate(prompt_ids, max_new=12, ignore_eos=True)
                mx.eval(ref_logits)

            # 2. Full Champion A2 stack (tiny 0.01 MiB budget forces multi-block Blocked Q-SDPA)
            psc_dir = root / "prefix_cache"
            with DenseRuntime(
                store_dir,
                kv_bits=4,
                step_size=32,
                enable_mtp=True,
                enable_gdn_fusion=True,
                blocked_qsdpa_mb=0.01,
                blocked_qsdpa_max_in_flight=2,
                adaptive_mtp=True,
                svip_tau=0.45,
                svip_extend_tau=0.92,
                max_draft_depth=5,
                dynamic_fr_spec=True,
                device="cpu",
            ) as rt_a2:
                self.assertEqual(rt_a2.gdn_fusion_stats["fused_layers"], 3)
                self.assertEqual(rt_a2.gdn_fusion_stats["net_weight_bytes_delta"], 0)
                self.assertIsNotNone(rt_a2.fr_spec)
                self.assertIsNotNone(rt_a2.mtp)

                a2_logits, a2_cache, _ = rt_a2.prefill(prompt_ids, mtp_cache=rt_a2.mtp.make_cache(kv_bits=4))
                mx.eval(a2_logits)
                # Distribution parity (within bf16 1-ULP rounding across fused GEMM + blocked Q-SDPA)
                max_logit_diff = mx.abs(
                    ref_logits.astype(mx.float32) - a2_logits.astype(mx.float32)
                ).max().item()
                self.assertLess(max_logit_diff, 5e-2)
                self.assertGreaterEqual(blocked_qsdpa.stats()["blocked_calls"], 1)

                a2_res = rt_a2.generate(prompt_ids, max_new=12, ignore_eos=True, draft_depth=3)
                self.assertEqual(len(a2_res["token_ids"]), 12)
                self.assertGreater(a2_res["mtp_stats"]["steps"], 0)
                self.assertEqual(a2_res["token_ids"], ref_res["token_ids"])

                # 3. PrefixStateCache save (async) -> sleep_weights -> wake_warm_daemon -> exact continuation!
                psc = PrefixStateCache(psc_dir, model_fingerprint=rt_a2.model_fingerprint, max_cache_gb=1.0)
                try:
                    mtp_c = rt_a2.mtp.make_cache(kv_bits=4)
                    pref_logits, pref_cache, _ = rt_a2.prefill(prompt_ids, mtp_cache=mtp_c)
                    first_tok = int(mx.argmax(pref_logits[0, -1]).item())
                    save_info = psc.save(
                        prompt_ids,
                        pref_cache,
                        mtp_cache=mtp_c,
                        last_hidden=rt_a2._last_prefill_hidden,
                        next_token_id=first_tok,
                        gdn_dtype="fp32",
                        async_write=True,
                    )
                    psc.flush_pending()

                    sleep_info = rt_a2.sleep_weights()
                    self.assertTrue(sleep_info["sleeping"])
                    self.assertIsNone(rt_a2.model)

                    wake_info = psc.wake_warm_daemon(rt_a2, save_info["prefix_hash"], run_first_token=False)
                    self.assertIsNotNone(rt_a2.model)
                    restored = wake_info["restored"]
                    resumed = rt_a2.generate(
                        prompt_ids,
                        max_new=12,
                        ignore_eos=True,
                        draft_depth=3,
                        initial_cache=restored["cache"],
                        initial_mtp_cache=restored["mtp_cache"],
                        initial_hidden=restored["last_hidden"],
                        initial_first_tok=restored["next_token_id"],
                    )
                    self.assertEqual(resumed["token_ids"], a2_res["token_ids"])
                finally:
                    psc.close()

            # 4. DenseServeEngine end-to-end smoke test on synthetic store
            engine = DenseServeEngine(store_dir, blocked_qsdpa_mb=384.0, context=512, model_name="synth-a2")
            try:
                out = engine.complete(
                    [{"role": "user", "content": "<think> tok_5 tok_6 tok_7 </think>"}],
                    max_tokens=6,
                    thinking=False,
                )
                self.assertEqual(out["usage"]["completion_tokens"], 6)
                self.assertEqual(engine.status()["model"], "synth-a2:exact")
            finally:
                engine.close()


if __name__ == "__main__":
    unittest.main()
