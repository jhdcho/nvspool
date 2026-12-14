"""CPU-only production test suite for ``nvspool.qwen4_fast`` and ``nvspool pull --with-mtp``.

Strictly CPU-only (``mx.set_default_device(mx.cpu)``) — safe to run while a GPU process is live.
Part A runs in any ``nvspool`` environment (including ``mlx-lm==0.31.3`` without ``qwen4_exp``).
Part B runs full synthetic 4-layer ``qwen4_exp`` GDN fusion, ``Qwen4ReplaySSM``, and Fixed-D=5
MTP speculative decode parity tests when ``mlx_lm.models.qwen4_exp`` is installed.
"""

from __future__ import annotations

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten


def _has_qwen4_exp() -> bool:
    try:
        return (
            importlib.util.find_spec("mlx_lm.models.qwen4_exp.model") is not None
            and importlib.util.find_spec("mlx_lm.layers.recurrent") is not None
        )
    except ModuleNotFoundError:
        return False


_HAS_QWEN4_EXP = _has_qwen4_exp()


def _make_minimal_raw_mtp_tensors(hidden: int = 128, hc: int = 2, experts: int = 4) -> dict[str, mx.array]:
    """Build a minimal raw HF ``mtp.*`` BF16 tensor dict matching ``sanitize_and_quantize_mtp`` rules."""
    mx.random.seed(42)
    hc_dim = hc * hidden
    lowrank = 32
    raw: dict[str, mx.array] = {
        "mtp.pre_fc_norm_embedding.weight": (mx.random.normal((hidden,)) * 0.05).astype(mx.bfloat16),
        "mtp.pre_fc_norm_hidden.weight": (mx.random.normal((hc_dim,)) * 0.05).astype(mx.bfloat16),
        "mtp.fc_embedding.weight": (mx.random.normal((hidden, hidden)) * 0.05).astype(mx.bfloat16),
        "mtp.fc_hidden.weight": (mx.random.normal((hidden, hidden)) * 0.05).astype(mx.bfloat16),
        "mtp.layers.0.self_attn.q_proj.weight": (mx.random.normal((hidden, hidden)) * 0.05).astype(mx.bfloat16),
        "mtp.layers.0.self_attn.q_norm.weight": (mx.random.normal((64,)) * 0.05).astype(mx.bfloat16),
        "mtp.layers.0.mlp.gate.weight": (mx.random.normal((experts, hidden)) * 0.05).astype(mx.bfloat16),
        "mtp.layers.0.mlp.experts.gate_up_proj": (mx.random.normal((experts, hidden, hidden)) * 0.05).astype(mx.bfloat16),
        "mtp.layers.0.mlp.experts.down_proj": (mx.random.normal((experts, hidden, hidden // 2)) * 0.05).astype(mx.bfloat16),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (mx.random.normal((lowrank, hc_dim)) * 0.05).astype(mx.bfloat16),
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": (mx.random.normal((hc, hc_dim)) * 0.05).astype(mx.bfloat16),
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight": (mx.random.normal((hidden,)) * 0.05).astype(mx.bfloat16),
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": (mx.random.normal((lowrank, hc_dim)) * 0.05).astype(mx.bfloat16),
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": (mx.random.normal((hc, hc_dim)) * 0.05).astype(mx.bfloat16),
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": (mx.random.normal((hidden,)) * 0.05).astype(mx.bfloat16),
    }
    mx.eval(list(raw.values()))
    return raw


class TestQwen4FastPortable(unittest.TestCase):
    """Part A: Runs cleanly in both ``nvspool/.venv`` (mlx-lm 0.31.3) and ``venv-qwen4``."""

    def setUp(self) -> None:
        mx.set_default_device(mx.cpu)

    def test_lazy_imports_and_preset_invariants(self) -> None:
        import nvspool.qwen4_fast as q4f
        from nvspool.qwen4_fast import DEFAULT_PRESET, PRESET_ORDER, PRESETS, canonicalize_preset

        self.assertEqual(DEFAULT_PRESET, "turbo")
        self.assertEqual(PRESET_ORDER, ("turbo", "top4fast", "top4"))
        self.assertEqual(canonicalize_preset("default"), "top4fast")
        self.assertEqual(canonicalize_preset("exactfast-mtp"), "turbo")
        self.assertEqual(canonicalize_preset("turbo"), "turbo")

        hero = PRESETS["turbo"]
        self.assertEqual(hero, PRESETS["exactfast-mtp"])
        self.assertEqual(hero["cap"], 256)
        self.assertEqual(hero["strategy"], "exact")
        rk = hero["runtime_kwargs"]
        self.assertTrue(rk["enable_mtp"])
        self.assertEqual(rk["mtp_draft_depth"], 5)
        self.assertEqual(rk["mtp_max_draft_depth"], 5)
        self.assertFalse(rk["enable_svip"])
        self.assertFalse(rk["enable_fr_spec"])
        self.assertEqual(rk["mtp_hidden_norm_group_size"], 2048)
        self.assertEqual(rk["mtp_pre_fc_norm_offset"], 0.0)
        self.assertEqual(rk["kv_bits"], 4)
        self.assertTrue(rk["enable_quantized_qsa"])
        self.assertTrue(rk["enable_compact_qsa_indexer"])
        self.assertTrue(rk["enforce_qsa_active"])

        t4f = PRESETS["top4fast"]
        self.assertEqual(t4f["cap"], 90)
        self.assertFalse(t4f["runtime_kwargs"]["enable_mtp"])
        self.assertFalse(t4f["runtime_kwargs"]["enable_svip"])
        self.assertFalse(t4f["runtime_kwargs"]["enable_fr_spec"])
        self.assertEqual(t4f["runtime_kwargs"]["kv_bits"], 4)
        self.assertTrue(t4f["runtime_kwargs"]["enable_quantized_qsa"])
        self.assertTrue(t4f["runtime_kwargs"]["enable_compact_qsa_indexer"])
        self.assertIsNone(PRESETS["top4"]["runtime_kwargs"]["kv_bits"])
        self.assertTrue(hasattr(q4f, "Qwen4FastRuntime"))

    def test_profiles_default_top4_untouched_and_strategies_registered(self) -> None:
        from nvspool.profile import ACCELERATED_STRATEGIES, STRATEGIES, format_models_help, resolve

        std_q4_tags = ("exact", "top6", "top4", "top2", "fill71")
        accel_q4_tags = ("turbo", "top4fast", "exactfast", "exactfast-mtp")
        for tag in std_q4_tags:
            self.assertIn(tag, STRATEGIES)
        for tag in accel_q4_tags:
            self.assertIn(tag, ACCELERATED_STRATEGIES)
            self.assertNotIn(tag, STRATEGIES)

        # Default qwen4-35b profile MUST remain top4 @ 10 GB (cap=71) on 24+ GB hosts,
        # and auto-select the verified 6 GB tier (cap=35) on 16 GB hosts (#20).
        p_def = resolve("qwen4-35b", host_gb=36)
        self.assertEqual(p_def.strategy, "top4")
        self.assertEqual(p_def.ram_gb, 10)
        self.assertEqual(p_def.cap, 71)
        self.assertFalse(p_def.thinking)
        self.assertEqual(p_def.strategies, std_q4_tags)
        self.assertEqual(p_def.accelerated_strategies, accel_q4_tags)
        self.assertEqual(sorted(p_def.tiers), [6, 10, 15])

        p_16 = resolve("qwen4-35b", host_gb=16)
        self.assertEqual(p_16.strategy, "top4")
        self.assertEqual(p_16.ram_gb, 6)
        self.assertEqual(p_16.cap, 35)

        p_16_override = resolve("qwen4-35b", ram_gb=10, host_gb=16)
        self.assertEqual(p_16_override.ram_gb, 10)
        self.assertEqual(p_16_override.cap, 71)

        for tag in std_q4_tags:
            p_tag = resolve(f"qwen4-35b:{tag}")
            self.assertEqual(p_tag.strategy, tag)

        # Standard profile resolve rejects accelerated-only tags (prevents Policy crash),
        # while split_name still parses them so qwen4-fast's /v1/models & /v1/chat/completions work.
        from nvspool.profile import split_name

        for tag in accel_q4_tags:
            self.assertEqual(split_name(f"qwen4-35b:{tag}"), ("qwen4-35b", tag))
            with self.assertRaises(SystemExit):
                resolve(f"qwen4-35b:{tag}")

        short_help = format_models_help(show_all=False)
        self.assertIn("qwen4-35b:turbo", short_help)
        self.assertIn("qwen38-27b", short_help)
        self.assertNotIn("fill71", short_help)

        full_help = format_models_help(show_all=True)
        self.assertIn("fill71", full_help)
        self.assertIn("exactfast-mtp", full_help)
        self.assertIn("turbo", full_help)

    def test_pull_with_mtp_existing_store_and_guard(self) -> None:
        from nvspool import pull as nv_pull

        with tempfile.TemporaryDirectory() as td:
            store_dir = Path(td) / "qwen4-35b"
            store_dir.mkdir(parents=True)
            # Mark as existing fast store (manifest.json + core.safetensors + experts.bin)
            (store_dir / "manifest.json").write_text(json.dumps({"experts": 256}), encoding="utf-8")
            (store_dir / "core.safetensors").write_bytes(b"\x00" * 64)
            (store_dir / "experts.bin").write_bytes(b"\x00" * 64)

            called: list[Path] = []

            def _mock_fetch_mtp(out_dir, *, log=print):
                called.append(Path(out_dir))
                return {"file": "mtp_q4.safetensors", "skipped": False}

            def _no_download(*_a, **_kw):
                raise AssertionError("network download_fn must never be called in unit tests")

            out = nv_pull.pull(
                "qwen4-35b",
                store_dir=str(store_dir),
                with_mtp=True,
                search_roots=[],
                download_fn=_no_download,
                fetch_mtp_fn=_mock_fetch_mtp,
                log=lambda _msg: None,
            )
            self.assertEqual(Path(out), store_dir)
            self.assertEqual(called, [store_dir])

            # Non-qwen4-35b profile must reject --with-mtp cleanly
            with self.assertRaises(SystemExit):
                nv_pull.pull(
                    "qwen36-35b",
                    store_dir=str(store_dir),
                    with_mtp=True,
                    search_roots=[],
                    download_fn=_no_download,
                    fetch_mtp_fn=_mock_fetch_mtp,
                    log=lambda _msg: None,
                )

            # CLI parser forwards --with-mtp cleanly
            with mock.patch.object(nv_pull, "pull", return_value=str(store_dir)) as m_pull:
                nv_pull.main(["qwen4-35b", "--with-mtp", "--store-dir", str(store_dir)])
                m_pull.assert_called_once()
                self.assertTrue(m_pull.call_args.kwargs["with_mtp"])

    def test_mtp_fetch_sanitize_and_quantize_rules(self) -> None:
        from nvspool.qwen4_fast.mtp_fetch import fetch_and_quantize_qwen4_mtp

        raw = _make_minimal_raw_mtp_tensors(hidden=128, hc=2, experts=4)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "store"
            calls = {"n": 0}

            def _fake_fetch(_repo: str):
                calls["n"] += 1
                return raw, {"repo": _repo, "downloaded_bytes": 1234}

            man = fetch_and_quantize_qwen4_mtp(
                out_dir,
                fetch_fn=_fake_fetch,
                log=lambda _m: None,
            )
            self.assertEqual(calls["n"], 1)
            self.assertFalse(man["skipped"])
            out_file = out_dir / "mtp_q4.safetensors"
            self.assertTrue(out_file.is_file())
            self.assertTrue((out_dir / "mtp_manifest.json").is_file())

            loaded = mx.load(str(out_file))
            # mlp.gate.weight MUST stay BF16 (no scales)
            self.assertIn("layers.0.mlp.gate.weight", loaded)
            self.assertNotIn("layers.0.mlp.gate.scales", loaded)
            self.assertEqual(loaded["layers.0.mlp.gate.weight"].dtype, mx.bfloat16)

            # switch_mlp projections MUST be split & Q4-quantized
            for proj in ("gate_proj", "up_proj", "down_proj"):
                self.assertIn(f"layers.0.mlp.switch_mlp.{proj}.weight", loaded)
                self.assertIn(f"layers.0.mlp.switch_mlp.{proj}.scales", loaded)
                self.assertIn(f"layers.0.mlp.switch_mlp.{proj}.biases", loaded)

            # block_inject_weight merged into input_mix_weight_down (32 + 2 = 34 rows)
            self.assertNotIn("layers.0.attn_hyper_connection.block_inject_weight.weight", loaded)
            self.assertEqual(
                int(loaded["layers.0.attn_hyper_connection.input_mix_weight_down.weight"].shape[0]),
                34,
            )

            # (1+w) fold applied to pre_fc_norm_* and hc_norm/q_norm (means move from ~0.0 to ~1.0)
            for k in (
                "pre_fc_norm_embedding.weight",
                "pre_fc_norm_hidden.weight",
                "layers.0.self_attn.q_norm.weight",
                "layers.0.attn_hyper_connection.hc_norm.weight",
            ):
                mean_v = float(mx.mean(loaded[k].astype(mx.float32)).item())
                self.assertGreater(mean_v, 0.7, f"expected 1+w fold for {k}, got mean={mean_v}")

            # Second call with overwrite=False skips download cleanly
            man2 = fetch_and_quantize_qwen4_mtp(
                out_dir,
                fetch_fn=_fake_fetch,
                overwrite=False,
                log=lambda _m: None,
            )
            self.assertEqual(calls["n"], 1)
            self.assertTrue(man2["skipped"])

    def test_runtime_guards_kv_bits_and_cap_lt_experts(self) -> None:
        from nvspool.qwen4_fast.runtime import Qwen4FastRuntime

        with tempfile.TemporaryDirectory() as td:
            store = Path(td)
            (store / "manifest.json").write_text(json.dumps({"experts": 256}), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "kv_bits"):
                Qwen4FastRuntime(store, cap=71, kv_bits=4, enforce_qsa_active=True)

            with self.assertRaisesRegex(ValueError, "all experts resident"):
                Qwen4FastRuntime(store, cap=90, enable_mtp=True)

    def test_prefix_cache_detach_thread_safety_and_roundtrip(self) -> None:
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
        from nvspool.qwen4_fast.prefix_cache import Qwen4PrefixStateCache

        # Build heterogeneous 3-layer cache matching qwen4_exp:
        #   L0: ArraysCache(2) [bf16 conv, fp32 recurrent]
        #   L1: ArraysCache(4) [bf16 conv, fp32 recurrent, bf16 PLE short_conv, int64 NGram history]
        #   L2: CacheList(KVCache(), KVCache()) [main bf16 KV, indexer bf16 KV]
        c0 = ArraysCache(size=2)
        c0[0] = mx.random.normal((1, 3, 16)).astype(mx.bfloat16)
        c0[1] = mx.random.normal((1, 2, 8, 8)).astype(mx.float32)

        c1 = ArraysCache(size=4)
        c1[0] = mx.random.normal((1, 3, 16)).astype(mx.bfloat16)
        c1[1] = mx.random.normal((1, 2, 8, 8)).astype(mx.float32)
        c1[2] = mx.random.normal((1, 5, 16)).astype(mx.bfloat16)
        c1[3] = mx.array([[101, 202]], dtype=mx.int64)

        k_main = mx.random.normal((1, 2, 6, 16)).astype(mx.bfloat16)
        v_main = mx.random.normal((1, 2, 6, 16)).astype(mx.bfloat16)
        k_idx = mx.random.normal((1, 1, 6, 16)).astype(mx.bfloat16)
        v_idx = mx.random.normal((1, 1, 6, 16)).astype(mx.bfloat16)
        c2 = CacheList(KVCache(), KVCache())
        c2.caches[0].update_and_fetch(k_main, v_main)
        c2.caches[1].update_and_fetch(k_idx, v_idx)
        mx.eval(c0[0], c0[1], c1[0], c1[1], c1[2], c1[3], c2.caches[0].keys, c2.caches[1].keys)
        cache = [c0, c1, c2]

        with tempfile.TemporaryDirectory() as td:
            psc = Qwen4PrefixStateCache(td, model_fingerprint="testfp1234", max_cache_gb=1.0)
            seen_types: list[type] = []
            orig_finalize = psc._finalize_save

            def _spy_finalize(**kwargs: Any) -> dict[str, Any]:
                for entry in kwargs["detached_plan"]:
                    seen_types.append(type(entry[3]))
                return orig_finalize(**kwargs)

            psc._finalize_save = _spy_finalize  # type: ignore[method-assign]
            try:
                toks = [11, 22, 33, 44, 55, 66]
                info = psc.save(toks, cache, next_token_id=77, gdn_dtype="fp32", async_write=True)
                self.assertTrue(info["async_write"])
                # Concurrent main-thread MLX work while background thread writes state.bin
                for _ in range(16):
                    a = mx.random.normal((32, 32))
                    mx.eval(a @ a)
                psc.flush_pending()

                self.assertTrue(seen_types)
                self.assertTrue(all(t is np.ndarray for t in seen_types), f"non-NumPy off-thread: {seen_types}")

                ph, matched = psc.match_longest_prefix(toks + [88, 99])
                self.assertEqual(ph, info["prefix_hash"])
                self.assertEqual(matched, len(toks))

                template = [ArraysCache(size=2), ArraysCache(size=4), CacheList(KVCache(), KVCache())]
                restored = psc.restore(info["prefix_hash"], template)
                self.assertEqual(restored["next_token_id"], 77)
                self.assertEqual(restored["prefix_len"], len(toks))

                # 0.0 bit-exact round-trip across all 3 heterogeneous layers
                for li in (0, 1):
                    for si in range(len(cache[li].cache)):
                        diff = float(
                            mx.max(
                                mx.abs(
                                    cache[li][si].astype(mx.float32)
                                    - template[li][si].astype(mx.float32)
                                )
                            ).item()
                        )
                        self.assertEqual(diff, 0.0, f"mismatch at L{li} slot {si}")
                self.assertEqual(template[1][3].dtype, mx.int64)
                for sub_i in (0, 1):
                    orig_sub = cache[2].caches[sub_i]
                    rest_sub = template[2].caches[sub_i]
                    self.assertEqual(rest_sub.offset, orig_sub.offset)
                    k_diff = float(
                        mx.max(
                            mx.abs(
                                orig_sub.keys[:, :, : orig_sub.offset, :].astype(mx.float32)
                                - rest_sub.keys[:, :, : rest_sub.offset, :].astype(mx.float32)
                            )
                        ).item()
                    )
                    self.assertEqual(k_diff, 0.0)
            finally:
                psc.close()

    def test_cli_dry_run_and_ux_fixes(self) -> None:
        from nvspool.qwen4_fast.cli import (
            _IncrementalTextDecoder,
            main as qwen4_fast_main,
            resolve_thinking_and_effort,
        )

        # 1. Dry-run builds native nvspool FastAPI app with simplified primary presets + aliases
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = qwen4_fast_main(["--dry-run"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["dry_run"], "PASS")
        self.assertEqual(doc["default_model"], "qwen4-35b:turbo")
        self.assertEqual(
            doc["models"],
            [
                "qwen4-35b:turbo",
                "qwen4-35b:top4fast",
                "qwen4-35b:top4",
            ],
        )

        # --preset default -> top4fast; --preset exactfast-mtp -> turbo
        buf_def = io.StringIO()
        with redirect_stdout(buf_def):
            rc_def = qwen4_fast_main(["--dry-run", "--preset", "default"])
        self.assertEqual(rc_def, 0)
        self.assertEqual(json.loads(buf_def.getvalue())["default_model"], "qwen4-35b:top4fast")

        buf_leg = io.StringIO()
        with redirect_stdout(buf_leg):
            rc_leg = qwen4_fast_main(["--dry-run", "--preset", "exactfast-mtp"])
        self.assertEqual(rc_leg, 0)
        self.assertEqual(json.loads(buf_leg.getvalue())["default_model"], "qwen4-35b:turbo")

        # 2. reasoning_effort mapping + default thinking=False
        self.assertEqual(resolve_thinking_and_effort(None, None), (False, "off"))
        self.assertEqual(resolve_thinking_and_effort(False, None), (False, "off"))
        self.assertEqual(resolve_thinking_and_effort(True, None), (True, "low"))
        self.assertEqual(resolve_thinking_and_effort(True, "none"), (False, "off"))
        self.assertEqual(resolve_thinking_and_effort(True, "off"), (False, "off"))
        self.assertEqual(resolve_thinking_and_effort(None, "minimal"), (True, "low"))
        self.assertEqual(resolve_thinking_and_effort(None, "low"), (True, "low"))
        self.assertEqual(resolve_thinking_and_effort(None, "medium"), (True, "high"))
        self.assertEqual(resolve_thinking_and_effort(None, "high"), (True, "high"))
        self.assertEqual(resolve_thinking_and_effort(None, "max"), (True, "xhigh"))
        self.assertEqual(resolve_thinking_and_effort(None, "xhigh"), (True, "xhigh"))

        # 3. O(1) incremental detokenizer uses detokenizer.add_token (never O(N^2) tok.decode)
        class _FakeDetok:
            def __init__(self) -> None:
                self.last_segment = ""
                self.added: list[int] = []
                self.finalized = False

            def reset(self) -> None:
                self.last_segment = ""
                self.added.clear()

            def add_token(self, tid: int) -> None:
                self.added.append(tid)
                self.last_segment = f"t{tid} "

            def finalize(self) -> None:
                self.finalized = True
                self.last_segment = "!"

        class _FakeTok:
            def __init__(self) -> None:
                self.detokenizer = _FakeDetok()

            def decode(self, _ids: list[int]) -> str:
                raise AssertionError("O(N^2) tok.decode should not be called when detokenizer exists")

        tok = _FakeTok()
        dec = _IncrementalTextDecoder(tok)
        self.assertEqual(dec.add_token(1), "t1 ")
        self.assertEqual(dec.add_tokens([2, 3]), "t1 t2 t3 ")
        self.assertEqual(dec.finalize(), "t1 t2 t3 !")
        self.assertEqual(tok.detokenizer.added, [1, 2, 3])
        self.assertTrue(tok.detokenizer.finalized)

    def test_top_p_probs_and_repetition_penalty_helpers(self) -> None:
        from nvspool.qwen4_fast.mtp_decode import (
            apply_repetition_penalty,
            sample_from_logits,
            top_p_probs,
        )

        rng = np.random.default_rng(12345)
        logits = rng.standard_normal(4096).astype(np.float32) * 3.0
        probs = top_p_probs(logits, temperature=0.6, top_p=0.95)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertTrue(np.all(probs >= 0.0))

        # Repetition penalty reduces positive logit and amplifies negative logit
        z_test = np.array([2.0, -2.0, 1.0], dtype=np.float32)
        z_pen = apply_repetition_penalty(z_test, [0, 1], repetition_penalty=2.0, presence_penalty=0.5)
        self.assertAlmostEqual(float(z_pen[0]), 0.5, places=5)
        self.assertAlmostEqual(float(z_pen[1]), -4.5, places=5)
        self.assertAlmostEqual(float(z_pen[2]), 1.0, places=5)

        # Seeded sampling determinism & greedy equivalence at temp=0.0
        t1 = sample_from_logits(logits, temperature=0.6, top_p=0.95, rng=np.random.default_rng(7))
        t2 = sample_from_logits(logits, temperature=0.6, top_p=0.95, rng=np.random.default_rng(7))
        self.assertEqual(t1, t2)
        self.assertEqual(sample_from_logits(logits, temperature=0.0), int(np.argmax(logits)))

    def test_pr18_review_regressions_qwen4_and_routing(self) -> None:
        import nvspool.__main__ as nv_main
        from nvspool.qwen4_fast.cli import (
            ALL_PRESET_CHOICES,
            Qwen4WebEngine,
            _inject_omitted_thinking_defaults,
            _MainThreadWorker,
        )
        from nvspool.qwen4_fast.mtp_fetch import _http_range
        from nvspool.qwen4_fast.prefix_cache import compute_model_fingerprint
        from nvspool.qwen4_fast.runtime import Qwen4FastRuntime

        # #1: Qwen4FastRuntime.begin_token(pos, batch_size=6) works against 1-arg Runtime.begin_token
        seen_pos: list[int] = []
        with mock.patch("nvspool.core.Runtime.begin_token", new=lambda _self, pos: seen_pos.append(pos)):
            Qwen4FastRuntime._SUPER_BEGIN_TOKEN_ACCEPTS_BATCH_SIZE = None
            dummy_rt = Qwen4FastRuntime.__new__(Qwen4FastRuntime)
            dummy_rt.begin_token(42, batch_size=6)
            self.assertEqual(seen_pos, [42])
            Qwen4FastRuntime._SUPER_BEGIN_TOKEN_ACCEPTS_BATCH_SIZE = None

        # #4: Range download rejects HTTP 200 and bad Content-Range, accepts HTTP 206
        class _FakeResp:
            def __init__(self, status: int, content_range: str, data: bytes) -> None:
                self.status = status
                self.headers = {"Content-Range": content_range}
                self._data = data
                self._pos = 0
            def read(self, n: int) -> bytes:
                out = self._data[self._pos : self._pos + n]
                self._pos += len(out)
                return out
            def __enter__(self):
                return self
            def __exit__(self, *_a):
                return False

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp(200, "", b"abcd")):
            with self.assertRaises(IOError):
                _http_range("https://example.invalid/x", 10, 13, retries=1, log=lambda _m: None)
        with mock.patch("urllib.request.urlopen", return_value=_FakeResp(206, "bytes 0-3/100", b"abcd")):
            with self.assertRaises(IOError):
                _http_range("https://example.invalid/x", 10, 13, retries=1, log=lambda _m: None)
        with mock.patch("urllib.request.urlopen", return_value=_FakeResp(206, "bytes 10-13/100", b"abcd")):
            self.assertEqual(_http_range("https://example.invalid/x", 10, 13, retries=1, log=lambda _m: None), b"abcd")

        # #5: Prefix-cache fingerprint includes manifest checksums (different checkpoints never collide)
        with tempfile.TemporaryDirectory() as td:
            d1, d2 = Path(td) / "s1", Path(td) / "s2"
            d1.mkdir(); d2.mkdir()
            (d1 / "config.json").write_text('{"model_type":"qwen4_exp"}', encoding="utf-8")
            (d2 / "config.json").write_text('{"model_type":"qwen4_exp"}', encoding="utf-8")
            (d1 / "manifest.json").write_text('{"sha256":"aaa"}', encoding="utf-8")
            (d2 / "manifest.json").write_text('{"sha256":"bbb"}', encoding="utf-8")
            self.assertNotEqual(compute_model_fingerprint(d1), compute_model_fingerprint(d2))

        # #9 & #10: Routing forwards --help and resolves --storage shared
        self.assertEqual(nv_main._route_app_or_serve("app", ["qwen4-35b:turbo", "--help"]), ("qwen4-fast", ["--help"]))
        self.assertEqual(nv_main._route_app_or_serve("serve", ["qwen38-27b", "-h"]), ("dense", ["serve", "--help"]))
        routed_shared = nv_main._route_app_or_serve("serve", ["qwen4-35b:turbo", "--storage", "shared"])
        self.assertIsNotNone(routed_shared)
        assert routed_shared is not None
        self.assertEqual(routed_shared[0], "qwen4-fast")
        self.assertIn("--store-dir", routed_shared[1])
        sd_idx = routed_shared[1].index("--store-dir")
        self.assertTrue(routed_shared[1][sd_idx + 1].endswith("-shared"))

        # #11: nvspool run qwen4-35b:turbo exits with actionable message instead of Policy crash
        with self.assertRaises(SystemExit) as ctx_run:
            nv_main.main(["run", "qwen4-35b:turbo"])
        self.assertIn("nvspool app qwen4-35b:turbo", str(ctx_run.exception))

        # #12 & #13 & Pass-2: available() exposes API-accepted aliases (excluding "default"),
        # explicit temperature=0 stays greedy, unsupported routing flags rejected, SKIP_FILES includes mtp_q4
        from nvspool.inspect import SKIP_FILES
        from nvspool.profile import split_name
        from nvspool.qwen4_fast.cli import _ThinkStreamSplitter as _Q4Splitter

        self.assertIn("mtp_q4.safetensors", SKIP_FILES)
        eng = Qwen4WebEngine(
            store_dir=Path("/tmp/nonexistent-store"),
            mtp_weights_path=None,
            initial_preset="turbo",
            context=16,
            lazy_load=True,
        )
        worker = _MainThreadWorker(eng)
        avail = worker.available()["qwen4-35b"]
        self.assertNotIn("default", avail["strategies"])
        for alias in avail["strategies"]:
            self.assertEqual(split_name(f"qwen4-35b:{alias}"), ("qwen4-35b", alias))
        for expected in ("turbo", "top4fast", "top4", "exactfast", "exactfast-mtp"):
            self.assertIn(expected, avail["strategies"])
        self.assertEqual(_inject_omitted_thinking_defaults({"thinking": True, "temperature": 0}, eng)["temperature"], 0)
        self.assertAlmostEqual(
            _inject_omitted_thinking_defaults({"thinking": True}, eng)["temperature"],
            eng.thinking_temp,
        )
        # Pass-2: unsupported memory overrides rejected on accelerated & dense routes
        with self.assertRaises(SystemExit):
            nv_main._route_app_or_serve("app", ["qwen4-35b:turbo", "--ram-gb", "10"])
        with self.assertRaises(SystemExit):
            nv_main._route_app_or_serve("app", ["qwen38-27b", "--ram-gb", "8"])
        # Pass-2: completed tool_call span streaming preserves trailing visible text
        q4_stream: list[str] = []
        q4_sp = _Q4Splitter(prompt_ends_in_think=False, on_reasoning=None, on_text=q4_stream.append)
        q4_sp.update("Before<tool_call>{\"name\":\"x\"}</tool_call>After text")
        q4_sp.finalize("Before<tool_call>{\"name\":\"x\"}</tool_call>After text")
        self.assertEqual("".join(q4_stream), "BeforeAfter text")
        # Pass-2: nvspool run qwen38-27b --store-dir forwards store path as positional arg
        captured_dense: list[list[str]] = []
        with mock.patch("nvspool.dense.cli.main", side_effect=lambda argv: (captured_dense.append(argv), 0)[1]):
            with self.assertRaises(SystemExit) as ctx_d:
                nv_main.main(["run", "qwen38-27b", "--store-dir", "/tmp/custom-dense", "--max-tokens", "16"])
            self.assertEqual(ctx_d.exception.code, 0)
        self.assertEqual(captured_dense, [["run", "/tmp/custom-dense", "--max-tokens", "16"]])

    def test_main_routing_and_models_all_flag(self) -> None:
        from nvspool import __main__ as nv_main
        from nvspool.profile import home

        # 1. qwen4-35b:turbo and fast aliases route to qwen4-fast
        self.assertEqual(
            nv_main._route_app_or_serve("app", ["qwen4-35b:turbo", "--port", "11555", "--context", "65536"]),
            ("qwen4-fast", ["--preset", "turbo", "--port", "11555", "--context", "65536", "--open-browser"]),
        )
        self.assertEqual(
            nv_main._route_app_or_serve(
                "serve",
                ["--host", "0.0.0.0", "qwen4-35b:exactfast-mtp", "--store-dir", "/tmp/q4", "--mtp-weights", "/tmp/m"],
            ),
            ("qwen4-fast", ["--preset", "exactfast-mtp", "--host", "0.0.0.0", "--mtp-weights", "/tmp/m", "--store-dir", "/tmp/q4"]),
        )
        self.assertEqual(
            nv_main._route_app_or_serve("app", ["qwen4-35b:top4fast", "--dry-run"]),
            ("qwen4-fast", ["--preset", "top4fast", "--dry-run"]),
        )

        # 2. qwen38-27b routes cleanly to nvspool.dense
        self.assertEqual(
            nv_main._route_app_or_serve("app", ["qwen38-27b", "--store-dir", "/tmp/d38", "--port", "11566"]),
            ("dense", ["app", "/tmp/d38", "--port", "11566"]),
        )
        self.assertEqual(
            nv_main._route_app_or_serve("serve", ["qwen38-27b", "--context", "65536"]),
            ("dense", ["serve", str(home() / "models" / "qwen38-27b"), "--context", "65536"]),
        )

        # 3. Bare qwen4-35b and standard MoE profiles stay on untouched default path
        self.assertIsNone(nv_main._route_app_or_serve("app", ["qwen4-35b"]))
        self.assertIsNone(nv_main._route_app_or_serve("serve", ["qwen4-35b:top4"]))
        self.assertIsNone(nv_main._route_app_or_serve("app", ["qwen36-35b"]))
        self.assertIsNone(nv_main._route_app_or_serve("serve", ["gemma4-26b", "--ram-gb", "6"]))

        # 4. nvspool models vs nvspool models --all
        buf_default = io.StringIO()
        with redirect_stdout(buf_default):
            nv_main._models_main([])
        out_default = buf_default.getvalue()
        self.assertIn("qwen4-35b:turbo", out_default)
        self.assertIn("qwen38-27b", out_default)
        self.assertNotIn("fill71", out_default)
        self.assertIn("nvspool models --all", out_default)

        buf_all = io.StringIO()
        with redirect_stdout(buf_all):
            nv_main._models_main(["--all"])
        out_all = buf_all.getvalue()
        for legacy in ("fill71", "top6", "top2", "exactfast", "exactfast-mtp", "turbo"):
            self.assertIn(legacy, out_all)


def _synthetic_qwen4_config() -> dict[str, Any]:
    return {
        "model_type": "qwen4_exp",
        "quantization": {"group_size": 64, "bits": 4},
        "eos_token_id": 0,
        "text_config": {
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 512,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 100000.0, "partial_rotary_factor": 0.25},
            "eos_token_id": 0,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "hc_count": 2,
            "hc_lowrank": 32,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 64,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 256,
            "ple_embed_dim": 256,
            "ple_layer_ids": [2],
            "full_attention_interval": 4,
            "sparse_attention": True,
            "sparse_prefill_min_context": 64,
            "sparse_prefill_fused": False,
        },
    }


def _build_synthetic_qwen4(*, seed: int = 20261211) -> tuple[Any, dict[str, Any]]:
    from mlx_lm.models.qwen4_exp.config import ModelArgs as Qwen4ModelArgs
    from mlx_lm.models.qwen4_exp.model import Model as Qwen4Model

    mx.set_default_device(mx.cpu)
    mx.random.seed(seed)
    cfg = _synthetic_qwen4_config()
    model = Qwen4Model(Qwen4ModelArgs.from_dict(cfg))
    flat_params = []
    for k, v in tree_flatten(model.parameters()):
        if k.endswith(".weight") and v.ndim >= 2:
            w = mx.random.normal(v.shape, dtype=mx.float32) * (0.4 / (v.shape[-1] ** 0.5))
            flat_params.append((k, w))
        elif k.endswith("A_log"):
            flat_params.append((k, v.astype(mx.float32)))
        else:
            flat_params.append((k, v.astype(mx.float32)))
    model.load_weights(flat_params, strict=True)
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda _p, m: isinstance(m, (nn.Linear, nn.Embedding))
        and m.weight.shape[-1] % 64 == 0,
    )
    mx.eval(model.parameters())
    model.eval()
    return model, cfg


def _build_synthetic_raw_mtp_31_keys(text_args: Any, *, seed: int = 9001) -> dict[str, mx.array]:
    from nvspool.qwen4_fast.mtp_head import Qwen4MTPHead

    mx.set_default_device(mx.cpu)
    mx.random.seed(seed)
    head = Qwen4MTPHead(text_args, weights_path=None)
    raw: dict[str, mx.array] = {}
    params = dict(tree_flatten(head.parameters()))

    gp = mx.random.normal(params["layers.0.mlp.switch_mlp.gate_proj.weight"].shape, dtype=mx.float32) * 0.1
    up = mx.random.normal(params["layers.0.mlp.switch_mlp.up_proj.weight"].shape, dtype=mx.float32) * 0.1
    dp = mx.random.normal(params["layers.0.mlp.switch_mlp.down_proj.weight"].shape, dtype=mx.float32) * 0.1
    raw["mtp.layers.0.mlp.experts.gate_up_proj"] = mx.concatenate([gp, up], axis=-2).astype(mx.bfloat16)
    raw["mtp.layers.0.mlp.experts.down_proj"] = dp.astype(mx.bfloat16)

    skip = {
        "layers.0.mlp.switch_mlp.gate_proj.weight",
        "layers.0.mlp.switch_mlp.up_proj.weight",
        "layers.0.mlp.switch_mlp.down_proj.weight",
    }
    hc_split_keys = {
        "layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
    }
    fold_one_suffixes = (
        ".hc_norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".q_layernorm.weight",
        ".k_layernorm.weight",
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
    )

    for k, v in params.items():
        if k in skip:
            continue
        if k in hc_split_keys:
            hc = int(text_args.hc_count)
            base_part = mx.random.normal((v.shape[0] - hc, v.shape[1]), dtype=mx.float32) * 0.1
            inj_part = mx.random.normal((hc, v.shape[1]), dtype=mx.float32) * 0.1
            hc_prefix = k.rsplit(".input_mix_weight_down.weight", 1)[0]
            raw[f"mtp.{hc_prefix}.input_mix_weight_down.weight"] = base_part.astype(mx.bfloat16)
            raw[f"mtp.{hc_prefix}.block_inject_weight.weight"] = inj_part.astype(mx.bfloat16)
            continue
        if v.ndim >= 2:
            w = mx.random.normal(v.shape, dtype=mx.float32) * (0.3 / (v.shape[-1] ** 0.5))
            raw[f"mtp.{k}"] = w.astype(mx.bfloat16)
        elif k.endswith(fold_one_suffixes):
            w = mx.random.normal(v.shape, dtype=mx.float32) * 0.05
            raw[f"mtp.{k}"] = w.astype(mx.bfloat16)
        else:
            w = mx.ones(v.shape, dtype=mx.float32) + mx.random.normal(v.shape, dtype=mx.float32) * 0.02
            raw[f"mtp.{k}"] = w.astype(mx.bfloat16)

    mx.eval(list(raw.values()))
    return raw


@unittest.skipUnless(_HAS_QWEN4_EXP, "mlx_lm.models.qwen4_exp not installed in this venv")
class TestQwen4ExpSyntheticParity(unittest.TestCase):
    """Part B: Full synthetic 4-layer ``qwen4_exp`` GDN fusion, ReplaySSM, MTP, and B>=2 parity."""

    def setUp(self) -> None:
        mx.set_default_device(mx.cpu)

    def test_gdn_fusion_parity_and_zero_ram_delta(self) -> None:
        from nvspool.qwen4_fast.gdn_fusion import fuse_qwen4_gdn_in_proj

        model, _ = _build_synthetic_qwen4(seed=101)
        ids = mx.array([[5, 17, 29, 41, 53, 67, 79, 97]], dtype=mx.int32)
        c_ref = model.make_cache()
        logits_ref = model(ids, cache=c_ref)
        mx.eval(logits_ref)

        info = fuse_qwen4_gdn_in_proj(model, compile_elementwise=False)
        self.assertEqual(info["fused_layers"], 3)
        self.assertEqual(info["deleted_modules"], 12)
        self.assertEqual(info["net_weight_bytes_delta"], 0)

        c_fused = model.make_cache()
        logits_fused = model(ids, cache=c_fused)
        mx.eval(logits_fused)

        max_diff = float(mx.max(mx.abs(logits_ref - logits_fused)).item())
        self.assertLess(max_diff, 1e-4)

    def test_mtp_strict_load_replay_ssm_exact_parity_and_batch_bypass(self) -> None:
        from nvspool.policy import Policy
        from nvspool.qwen4_fast.gdn_fusion import fuse_qwen4_gdn_in_proj
        from nvspool.qwen4_fast.mtp_decode import (
            forward_with_residual,
            qwen4_mtp_decode_loop,
            qwen4_mtp_prefill_with_sync,
        )
        from nvspool.qwen4_fast.mtp_fetch import fetch_and_quantize_qwen4_mtp
        from nvspool.qwen4_fast.mtp_head import Qwen4MTPHead
        from nvspool.qwen4_fast.replay_ssm import Qwen4ReplaySSM
        from nvspool.qwen4_fast.runtime import Qwen4FastRuntime

        model, cfg = _build_synthetic_qwen4(seed=202)
        fuse_qwen4_gdn_in_proj(model, compile_elementwise=False)

        raw = _build_synthetic_raw_mtp_31_keys(model.args.text, seed=9001)
        self.assertEqual(len(raw), 31)

        with tempfile.TemporaryDirectory() as td:
            mtp_dir = Path(td)
            fetch_and_quantize_qwen4_mtp(
                mtp_dir,
                fetch_fn=lambda _r: (raw, {"repo": _r}),
                log=lambda _m: None,
            )
            mtp = Qwen4MTPHead.from_safetensors(
                mtp_dir / "mtp_q4.safetensors",
                model.args.text,
            )

        replay = Qwen4ReplaySSM.install(model)
        self.assertEqual(replay.memory_bytes(), 0)
        self.assertEqual(len(replay.gdn_layers), 3)
        self.assertEqual(len(replay.ple_layers), 1)
        self.assertEqual(len(replay.qsa_layer_indices), 1)

        # 1. Verify 0.0 bit-diff rollback across ALL 4 cache types (accepted=0, partial=2, full=4)
        prefix = [7, 13, 19, 23, 31, 37, 41, 43, 47, 53, 59, 61]
        verify_seq = [71, 73, 79, 83]
        for accept_k in (0, 2, 4):
            c_ref = model.make_cache()
            _ = model(mx.array([prefix], dtype=mx.int32), cache=c_ref)
            if accept_k > 0:
                _ = model(mx.array([verify_seq[:accept_k]], dtype=mx.int32), cache=c_ref)
            mx.eval(
                c_ref[0][0], c_ref[0][1],
                c_ref[1][0], c_ref[1][1], c_ref[1][2], c_ref[1][3],
                c_ref[3].caches[0].keys, c_ref[3].caches[1].keys,
            )

            c_test = model.make_cache()
            _ = model(mx.array([prefix], dtype=mx.int32), cache=c_test)
            mx.eval(c_test[0][0], c_test[1][2], c_test[1][3], c_test[3].caches[0].keys)
            replay.snapshot(c_test)
            _ = model(mx.array([verify_seq], dtype=mx.int32), cache=c_test)
            replay.rollback(c_test, accepted_count=accept_k, total_verified=len(verify_seq))

            for li in (0, 1, 2):
                for si in range(len(c_ref[li].cache)):
                    diff = float(
                        mx.max(
                            mx.abs(
                                c_ref[li][si].astype(mx.float32)
                                - c_test[li][si].astype(mx.float32)
                            )
                        ).item()
                    )
                    if accept_k in (0, len(verify_seq)) or (li == 1 and si == 3):
                        self.assertEqual(diff, 0.0, f"accept_k={accept_k} L{li} slot {si}")
                    else:
                        # CPU quantized matmul M=4 vs M=2 tiling can differ by <= 1 ULP fp32
                        self.assertLess(diff, 1e-5, f"accept_k={accept_k} L{li} slot {si}")
            self.assertEqual(c_test[3].caches[0].offset, c_ref[3].caches[0].offset)
            self.assertEqual(c_test[3].caches[1].offset, c_ref[3].caches[1].offset)

        # 2. Verify 100% token-for-token exact greedy parity (Fixed D=5 MTP vs. autoregressive)
        prompt = [9, 15, 21, 27, 33, 39, 45, 51, 57, 63]
        max_new = 18

        c_ar = model.make_cache()
        logits_ar = model(mx.array([prompt], dtype=mx.int32), cache=c_ar)
        nxt = int(mx.argmax(logits_ar[0, -1]).item())
        ar_tokens = [nxt]
        for _ in range(1, max_new):
            logits_ar = model(mx.array([[nxt]], dtype=mx.int32), cache=c_ar)
            nxt = int(mx.argmax(logits_ar[0, -1]).item())
            ar_tokens.append(nxt)

        c_mtp = model.make_cache()
        m_cache = mtp.make_cache()
        first_tok, last_res, _ = qwen4_mtp_prefill_with_sync(
            model, mtp, prompt, c_mtp, m_cache, chunk=4
        )
        res_mtp = qwen4_mtp_decode_loop(
            first_token=first_tok,
            last_residual=last_res,
            cache=c_mtp,
            mtp_cache=m_cache,
            mtp=mtp,
            replay_ssm=replay,
            model=model,
            max_new=max_new,
            num_draft=5,
            max_draft_depth=5,
            adaptive_depth=False,
        )
        self.assertEqual(res_mtp["token_ids"], ar_tokens)

        # 3. Verify B >= 2 batch bypass (MTP cleanly bypassed without crash)
        rt = object.__new__(Qwen4FastRuntime)
        rt.model = model
        rt.config = cfg
        rt.man = {"experts": 8, "picks": 2, "adapter": "qwen4_softmax"}

        class _StubTok:
            eos_token_id = 0
            eos_token_ids = {0}
            def decode(self, ids: list[int]) -> str:
                return ",".join(map(str, ids))

        class _StubStore:
            context = None
            ledger: list[Any] = []

        rt.tokenizer = _StubTok()
        rt.policy = Policy("exact", 8, 2, 8, 32)
        rt.store = _StubStore()
        rt.ple_store = None
        rt.embed_store = None
        rt.prefix_cache = None
        rt.enable_mtp = True
        rt.mtp = mtp
        rt.replay_ssm = replay
        rt.enable_resident_bypass = False
        rt.enable_fr_spec = False
        rt.qsa_monitor = {}
        rt.begin_request = lambda _n: None  # type: ignore[method-assign]
        rt.begin_chunk = lambda _p, _l: None  # type: ignore[method-assign]
        rt.begin_token = lambda _p, batch_size=1: None  # type: ignore[method-assign]
        rt.end_token = lambda: None  # type: ignore[method-assign]
        rt.end_request = lambda: None  # type: ignore[method-assign]
        rt.request_stats = lambda: {}  # type: ignore[method-assign]

        batch_out = rt.generate([prompt, prompt[::-1]], max_new=6, ignore_eos=True)
        self.assertEqual(batch_out["batch_size"], 2)
        self.assertEqual(len(batch_out["token_ids"]), 2)
        self.assertEqual(len(batch_out["token_ids"][0]), 6)
        self.assertFalse(batch_out["mtp_stats"]["active"])
        self.assertTrue(batch_out["mtp_stats"]["bypassed"])

        # 4. Verify lossless speculative rejection sampling (temp=0.6, top_p=0.95, rep=1.1) seeded reproducibility
        c_s1, m_s1 = model.make_cache(), mtp.make_cache()
        ft1, lr1, _ = qwen4_mtp_prefill_with_sync(model, mtp, prompt, c_s1, m_s1, chunk=4)
        out_s1 = qwen4_mtp_decode_loop(
            first_token=ft1,
            last_residual=lr1,
            cache=c_s1,
            mtp_cache=m_s1,
            mtp=mtp,
            replay_ssm=replay,
            model=model,
            max_new=12,
            num_draft=4,
            max_draft_depth=4,
            adaptive_depth=False,
            temperature=0.6,
            top_p=0.95,
            repetition_penalty=1.1,
            seed=2026,
        )
        c_s2, m_s2 = model.make_cache(), mtp.make_cache()
        ft2, lr2, _ = qwen4_mtp_prefill_with_sync(model, mtp, prompt, c_s2, m_s2, chunk=4)
        out_s2 = qwen4_mtp_decode_loop(
            first_token=ft2,
            last_residual=lr2,
            cache=c_s2,
            mtp_cache=m_s2,
            mtp=mtp,
            replay_ssm=replay,
            model=model,
            max_new=12,
            num_draft=4,
            max_draft_depth=4,
            adaptive_depth=False,
            temperature=0.6,
            top_p=0.95,
            repetition_penalty=1.1,
            seed=2026,
        )
        self.assertEqual(len(out_s1["token_ids"]), 12)
        self.assertEqual(out_s1["token_ids"], out_s2["token_ids"])

        # 5. Verify multi-turn PrefixStateCache save/restore + MTP suffix prefill parity
        from nvspool.qwen4_fast.prefix_cache import Qwen4PrefixStateCache

        full_prompt = [(i * 13 + 5) % 500 + 1 for i in range(84)]
        prefix_72 = full_prompt[:72]
        suffix_12 = full_prompt[72:]

        c_full, m_full = model.make_cache(), mtp.make_cache()
        logits_full, _, _, res_full, _ = rt._prefill_with_mtp(
            full_prompt, cache=c_full, mtp_cache=m_full, chunk=32, _in_request=True
        )
        mx.eval(logits_full, res_full)

        with tempfile.TemporaryDirectory() as td_psc:
            psc = Qwen4PrefixStateCache(td_psc, model_fingerprint="syn_mtp_fp", max_cache_gb=1.0)
            try:
                c_p, m_p = model.make_cache(), mtp.make_cache()
                _, _, _, res_p, _ = rt._prefill_with_mtp(
                    prefix_72, cache=c_p, mtp_cache=m_p, chunk=32, _in_request=True
                )
                save_info = psc.save(prefix_72, [*c_p, m_p], gdn_dtype="fp32", async_write=False)
                ph, mlen = psc.match_longest_prefix(full_prompt, gdn_dtype="fp32")
                self.assertEqual(ph, save_info["prefix_hash"])
                self.assertEqual(mlen, 72)

                c_r, m_r = model.make_cache(), mtp.make_cache()
                psc.restore(ph, [*c_r, m_r])
                logits_suf, _, _, res_suf, _ = rt._prefill_with_mtp(
                    suffix_12,
                    cache=c_r,
                    mtp_cache=m_r,
                    pos0=72,
                    prev_r_tail=res_p,
                    chunk=32,
                    _in_request=True,
                )
                mx.eval(logits_suf, res_suf)
                self.assertEqual(int(m_r.caches[0].offset), 83)
                max_logit_diff = float(mx.max(mx.abs(logits_full[:, -1:, :] - logits_suf[:, -1:, :])).item())
                self.assertLess(max_logit_diff, 1e-3)
            finally:
                psc.close()

        replay.uninstall()

    def test_tiled_qsa_indexer_and_skip_intermediate_logits(self) -> None:
        """Verify bit-exact tiled QSAIndexer parity/lifecycle and last-chunk-only lm_head."""
        from mlx_lm.models.cache import KVCache

        from nvspool.qwen4_fast.blocked_qsdpa import (
            install_tiled_qsa_indexer,
            uninstall_tiled_qsa_indexer,
        )
        from nvspool.qwen4_fast.mtp_decode import forward_with_residual

        model, _cfg = _build_synthetic_qwen4(seed=77)
        model.eval()
        mx.eval(model.parameters())

        # Locate the full-attention QSA layer on the synthetic Qwen4 model
        attn = next(
            layer.self_attn
            for layer in model.model.layers
            if getattr(layer, "layer_type", None) == "full_attention"
        )
        orig_cls = type(attn.indexer)
        attn.indexer.token_budget = 64
        attn.indexer.block_topk = 64 // attn.indexer.compress_ratio

        seq_len, t_prev = 96, 256
        h_dim = int(model.args.text.hidden_size)
        idx_hdim = int(attn.indexer.head_dim)
        x = mx.random.normal((1, seq_len, h_dim), dtype=mx.bfloat16) * 0.1
        c_ref = KVCache()
        c_ref.keys = mx.random.normal((1, 1, t_prev, idx_hdim), dtype=mx.bfloat16) * 0.1
        c_ref.values = mx.random.normal((1, 1, t_prev, idx_hdim), dtype=mx.bfloat16) * 0.1
        c_ref.offset = t_prev
        c_got = KVCache()
        c_got.keys = mx.array(c_ref.keys)
        c_got.values = mx.array(c_ref.values)
        c_got.offset = t_prev
        mx.eval(x, c_ref.keys, c_ref.values, c_got.keys, c_got.values)

        tok_ref, val_ref = attn.indexer(x, c_ref)
        mx.eval(tok_ref, val_ref)

        info = install_tiled_qsa_indexer(model, q_tile=32, max_in_flight=2, min_blocks=16)
        self.assertEqual(info["layers"], 1)
        tok_got, val_got = attn.indexer(x, c_got)
        mx.eval(tok_got, val_got)
        self.assertEqual(info["tiled_calls"], 1)
        self.assertEqual(info["tiles"], 3)
        self.assertTrue(
            bool(mx.array_equal(mx.sort(tok_ref, axis=-1), mx.sort(tok_got, axis=-1)).item())
        )
        self.assertTrue(
            bool(
                mx.array_equal(
                    mx.sort(val_ref.astype(mx.int32), axis=-1),
                    mx.sort(val_got.astype(mx.int32), axis=-1),
                ).item()
            )
        )

        # Decode S=1 takes passthrough without tiling
        x_dec = mx.random.normal((1, 1, h_dim), dtype=mx.bfloat16)
        _ = attn.indexer(x_dec, c_got)
        self.assertEqual(info["passthrough_calls"], 1)
        self.assertEqual(info["tiled_calls"], 1)

        uninstall_tiled_qsa_indexer(model)
        self.assertIs(type(attn.indexer), orig_cls)

        # Verify forward_with_residual(compute_logits=False) & logits_last_only=True
        lm_head_calls: list[tuple[int, ...]] = []
        orig_lm_head = model.lm_head

        def _counting_lm_head(h_in: mx.array) -> mx.array:
            lm_head_calls.append(tuple(h_in.shape))
            return orig_lm_head(h_in)

        model.lm_head = _counting_lm_head  # type: ignore[assignment]
        ids = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)

        c1 = model.make_cache()
        logits_full, r_full = forward_with_residual(model, ids, c1)
        mx.eval(logits_full, r_full)
        self.assertEqual(lm_head_calls, [(1, 6, h_dim)])

        lm_head_calls.clear()
        c2 = model.make_cache()
        logits_none, r_skip = forward_with_residual(model, ids, c2, compute_logits=False)
        mx.eval(r_skip)
        self.assertIsNone(logits_none)
        self.assertEqual(lm_head_calls, [])
        self.assertLess(float(mx.max(mx.abs(r_full - r_skip)).item()), 1e-5)

        c3 = model.make_cache()
        logits_last, r_last = forward_with_residual(
            model, ids, c3, compute_logits=True, logits_last_only=True
        )
        mx.eval(logits_last, r_last)
        self.assertEqual(lm_head_calls, [(1, 1, h_dim)])
        self.assertEqual(logits_last.shape[:2], (1, 1))
        self.assertLess(
            float(mx.max(mx.abs(logits_full[:, -1:, :] - logits_last)).item()), 1e-5
        )

    def test_phase1_compact_indexer_quantized_qsa_and_mtp_q3(self) -> None:
        """Verify Phase 1: exact CompactQSAIndexerCache (0.0 diff + trim + PSC), Q4 QSA Metal kernel, and Q3 MTP."""
        from mlx_lm.models.cache import CacheList, KVCache, QuantizedKVCache

        from nvspool.qwen4_fast.blocked_qsdpa import install_qsa_monitor, uninstall_qsa_monitor
        from nvspool.qwen4_fast.mtp_fetch import fetch_and_quantize_qwen4_mtp
        from nvspool.qwen4_fast.mtp_head import Qwen4MTPHead
        from nvspool.qwen4_fast.prefix_cache import Qwen4PrefixStateCache
        from nvspool.qwen4_fast.qsa_compact import (
            CompactQSAIndexerCache,
            indexed_attention_q4,
            install_compact_qsa_indexer,
            install_quantized_qsa,
            uninstall_compact_qsa_indexer,
            uninstall_quantized_qsa,
        )

        # 1. CompactQSAIndexerCache 0.0 bit-diff vs stock KVCache across chunks, decode, trim(5), and PrefixStateCache
        model, _cfg = _build_synthetic_qwen4(seed=314)
        model.eval()
        mx.eval(model.parameters())
        attn = next(
            layer.self_attn
            for layer in model.model.layers
            if getattr(layer, "layer_type", None) == "full_attention"
        )
        attn.indexer.token_budget = 32
        attn.indexer.block_topk = 32 // attn.indexer.compress_ratio
        h_dim = int(model.args.text.hidden_size)

        c_stock = KVCache()
        c_comp = CompactQSAIndexerCache(compress_ratio=attn.indexer.compress_ratio)
        chunks = [
            mx.random.normal((1, s, h_dim), dtype=mx.bfloat16) * 0.1
            for s in (19, 11, 7, 1, 6)
        ]
        x_after_trim = mx.random.normal((1, 5, h_dim), dtype=mx.bfloat16) * 0.1
        mx.eval(*chunks, x_after_trim)

        # Run stock path on c_stock
        for ch in chunks:
            _ = attn.indexer(ch, c_stock)
        c_stock.trim(5)
        tok_ref, val_ref = attn.indexer(x_after_trim, c_stock)
        mx.eval(tok_ref, val_ref)

        # Run compact path on c_comp (including trim(5) across r=4 block boundary)
        comp_info = install_compact_qsa_indexer(model)
        self.assertEqual(comp_info["layers"], 1)
        for ch in chunks:
            _ = attn.indexer(ch, c_comp)
        c_comp.trim(5)
        tok_got, val_got = attn.indexer(x_after_trim, c_comp)
        mx.eval(tok_got, val_got)
        self.assertTrue(bool(mx.array_equal(tok_ref, tok_got).item()))
        self.assertTrue(bool(mx.array_equal(val_ref, val_got).item()))
        self.assertEqual(c_comp.offset, c_stock.offset)

        # 2. Quantized-QSA 4-bit KV + bitwise Metal kernel parity (if GPU) & full Attention + QSA monitor
        mx.random.seed(99)
        q_t = mx.random.normal((16, 6, 256), dtype=mx.bfloat16) * 0.1
        k_f = mx.random.normal((2, 256, 256), dtype=mx.bfloat16) * 0.1
        v_f = mx.random.normal((2, 256, 256), dtype=mx.bfloat16) * 0.1
        k_q = mx.quantize(k_f, group_size=64, bits=4, mode="affine")
        v_q = mx.quantize(v_f, group_size=64, bits=4, mode="affine")
        k_d = mx.dequantize(*k_q, group_size=64, bits=4, mode="affine")
        v_d = mx.dequantize(*v_q, group_size=64, bits=4, mode="affine")
        idx_t = mx.random.randint(0, 256, (6, 64)).astype(mx.int32)
        idx_t = mx.where(mx.arange(64)[None, :] < 60, idx_t, -1)
        mx.eval(q_t, k_q, v_q, k_d, v_d, idx_t)

        o_q4 = indexed_attention_q4(q_t, k_q, v_q, idx_t, 256**-0.5, group_size=64, bits=4)
        if o_q4 is not None:
            from mlx_lm.kernels import sparse_attention as sa

            o_ref = sa.indexed_attention(q_t, k_d, v_d, idx_t, 256**-0.5)
            mx.eval(o_q4, o_ref)
            self.assertLess(
                float(mx.max(mx.abs(o_q4.astype(mx.float32) - o_ref.astype(mx.float32))).item()),
                2e-3,
            )

        # Verify Quantized-QSA + QSA monitor + PrefixStateCache save/restore on synthetic Qwen4 model
        qsa_info = install_quantized_qsa(model)
        mon = install_qsa_monitor(model)
        self.assertEqual(qsa_info["layers"], 1)

        def _make_q4_compact_cache() -> list[Any]:
            cs = model.make_cache()
            return [
                CacheList(
                    QuantizedKVCache(group_size=64, bits=4),
                    CompactQSAIndexerCache(compress_ratio=attn.indexer.compress_ratio),
                )
                if hasattr(c, "caches")
                else c
                for c in cs
            ]

        ids_p = mx.array([[((i * 7 + 3) % 200) + 1 for i in range(48)]], dtype=mx.int32)
        ids_s = mx.array([[((i * 11 + 5) % 200) + 1 for i in range(4)]], dtype=mx.int32)
        c1 = _make_q4_compact_cache()
        _ = model(ids_p, cache=c1)
        out_full = model(ids_s, cache=c1)
        mx.eval(out_full)
        self.assertGreaterEqual(mon["sparse_calls"], 1)
        self.assertGreaterEqual(mon["quantized_calls"], 1)

        # PrefixStateCache round-trip for QuantizedKVCache + CompactQSAIndexerCache
        with tempfile.TemporaryDirectory() as td:
            psc = Qwen4PrefixStateCache(td, model_fingerprint="p1_test_fp", max_cache_gb=1.0)
            try:
                c_save = _make_q4_compact_cache()
                _ = model(ids_p, cache=c_save)
                mx.eval([c.state for c in c_save])
                info_s = psc.save(ids_p[0].tolist(), c_save, gdn_dtype="fp32", async_write=False)

                c_rest = _make_q4_compact_cache()
                psc.restore(info_s["prefix_hash"], c_rest)
                out_rest = model(ids_s, cache=c_rest)
                mx.eval(out_rest)
                self.assertLess(
                    float(mx.max(mx.abs(out_full - out_rest)).item()), 1e-4
                )
            finally:
                psc.close()

        uninstall_qsa_monitor(model)
        uninstall_quantized_qsa(model)
        uninstall_compact_qsa_indexer(model)

        # 3. Verify MTP Q3 re-quantization shrinks expert storage cleanly
        raw = _build_synthetic_raw_mtp_31_keys(model.args.text, seed=42)
        with tempfile.TemporaryDirectory() as td_m:
            mtp_dir = Path(td_m)
            fetch_and_quantize_qwen4_mtp(
                mtp_dir, fetch_fn=lambda _r: (raw, {"repo": _r}), log=lambda _m: None
            )
            mtp_q4 = Qwen4MTPHead(model.args.text, mtp_dir / "mtp_q4.safetensors")
            mtp_q3 = Qwen4MTPHead(
                model.args.text,
                mtp_dir / "mtp_q4.safetensors",
                expert_bits=3,
                expert_group_size=64,
            )
            sw4 = mtp_q4.layers[0].mlp.switch_mlp
            sw3 = mtp_q3.layers[0].mlp.switch_mlp
            self.assertEqual(int(sw3.gate_proj.bits), 3)
            self.assertLess(int(sw3.gate_proj.weight.nbytes), int(sw4.gate_proj.weight.nbytes))


class TestPrefillSpeedups(unittest.TestCase):
    """Tests for Track A prefill speedups runnable on all mlx-lm versions."""

    def test_resident_bypass_sorted_gather_parity(self) -> None:
        """Sorted gather_qmm matches unsorted PooledSwitchGLU._gather across shapes & fused mode."""
        import types

        from nvspool.pooled import PooledSwitchGLU
        from nvspool.qwen4_fast.resident_bypass import _gather_resident

        mx.random.seed(123)
        n_exp, dim, hid, top_k = 16, 128, 64, 8
        bits, gs = 4, 64

        def _q(shape: tuple[int, ...]) -> tuple[mx.array, mx.array, mx.array]:
            w = mx.random.normal(shape, dtype=mx.bfloat16) * 0.05
            qw, sc, bi = mx.quantize(w, group_size=gs, bits=bits, mode="affine")
            return qw, sc, bi

        up_w, up_s, up_b = _q((n_exp, hid, dim))
        ga_w, ga_s, ga_b = _q((n_exp, hid, dim))
        dn_w, dn_s, dn_b = _q((n_exp, dim, hid))
        stacked = {
            "up_proj.weight": up_w,
            "up_proj.scales": up_s,
            "up_proj.biases": up_b,
            "gate_proj.weight": ga_w,
            "gate_proj.scales": ga_s,
            "gate_proj.biases": ga_b,
            "down_proj.weight": dn_w,
            "down_proj.scales": dn_s,
            "down_proj.biases": dn_b,
        }
        pooled = types.SimpleNamespace(
            group_size=gs,
            bits=bits,
            mode="affine",
            fused=False,
            activation=lambda u, g: nn.silu(g) * u,
        )
        pooled._gather = types.MethodType(PooledSwitchGLU._gather, pooled)
        stats: dict[str, int] = {"sorted_calls": 0}

        for seq_len in (1, 6):
            x = mx.random.normal((1, seq_len, dim), dtype=mx.bfloat16)
            idx = mx.random.randint(0, n_exp, (1, seq_len, top_k)).astype(mx.uint32)
            y_ref = pooled._gather(x, stacked, idx)
            y_got = _gather_resident(pooled, x, stacked, idx, stats)
            mx.eval(y_ref, y_got)
            self.assertEqual(y_got.shape, y_ref.shape)
            self.assertEqual(float(mx.max(mx.abs(y_ref - y_got)).item()), 0.0)
        self.assertEqual(stats["sorted_calls"], 0)

        for x_shape, idx_shape in (
            ((1, 16, dim), (1, 16, top_k)),
            ((2, 16, dim), (2, 16, top_k)),
            ((16, dim), (16, top_k)),
        ):
            x = mx.random.normal(x_shape, dtype=mx.bfloat16)
            idx = mx.random.randint(0, n_exp, idx_shape).astype(mx.uint32)
            y_ref = pooled._gather(x, stacked, idx)
            y_got = _gather_resident(pooled, x, stacked, idx, stats)
            mx.eval(y_ref, y_got)
            self.assertEqual(y_got.shape, y_ref.shape)
            max_diff = float(
                mx.max(mx.abs(y_ref.astype(mx.float32) - y_got.astype(mx.float32))).item()
            )
            self.assertLess(max_diff, 2e-2)
        self.assertEqual(stats["sorted_calls"], 3)

        gu_w, gu_s, gu_b = _q((n_exp, hid * 2, dim))
        stacked_fused = {
            "gate_up_proj.weight": gu_w,
            "gate_up_proj.scales": gu_s,
            "gate_up_proj.biases": gu_b,
            "down_proj.weight": dn_w,
            "down_proj.scales": dn_s,
            "down_proj.biases": dn_b,
        }
        pooled.fused = True
        x = mx.random.normal((1, 16, dim), dtype=mx.bfloat16)
        idx = mx.random.randint(0, n_exp, (1, 16, top_k)).astype(mx.uint32)
        y_ref = pooled._gather(x, stacked_fused, idx)
        y_got = _gather_resident(pooled, x, stacked_fused, idx, stats)
        mx.eval(y_ref, y_got)
        self.assertEqual(y_got.shape, y_ref.shape)
        max_diff = float(
            mx.max(mx.abs(y_ref.astype(mx.float32) - y_got.astype(mx.float32))).item()
        )
        self.assertLess(max_diff, 2e-2)
        self.assertEqual(stats["sorted_calls"], 4)

    def test_presets_prefill_chunk_and_tiled_indexer(self) -> None:
        """Verify Qwen4 presets keep zero-RAM-regression prefill_chunk=512 and opt-in tiled QSAIndexer."""
        from nvspool.qwen4_fast.runtime import PRESETS

        self.assertEqual(PRESETS["turbo"]["runtime_kwargs"]["prefill_chunk"], 512)
        self.assertFalse(PRESETS["turbo"]["runtime_kwargs"]["enable_tiled_qsa_indexer"])
        self.assertEqual(PRESETS["exactfast"]["runtime_kwargs"]["prefill_chunk"], 512)
        self.assertFalse(PRESETS["exactfast"]["runtime_kwargs"]["enable_tiled_qsa_indexer"])
        self.assertEqual(PRESETS["top4fast"]["runtime_kwargs"]["prefill_chunk"], 512)
        self.assertFalse(PRESETS["top4fast"]["runtime_kwargs"]["enable_tiled_qsa_indexer"])


if __name__ == "__main__":
    unittest.main()
