"""Offline CPU unit tests for ``nvspool.unified_serve`` single-server model switcher."""

from __future__ import annotations

import asyncio
import io
import json
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

import mlx.core as mx

from nvspool import __main__ as nvspool_main
from nvspool import serve as nvspool_serve
from nvspool.profile import split_name
from nvspool.unified_serve import (
    UnifiedMainThreadWorker,
    _render_unified_html,
    _resolve_bare_model_in_body,
    _should_inject_qwen4_thinking_defaults,
    backend_for,
    create_unified_app,
    discover_unified_catalog,
    main as unified_main,
)


def _make_fake_moe_store(root: Path, name: str, *, with_mtp: bool = False) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"experts": 256, "layout": "packed"}), encoding="utf-8")
    (d / "core.safetensors").write_bytes(b"\x00" * 32)
    (d / "experts.bin").write_bytes(b"\x00" * 32)
    if with_mtp:
        (d / "mtp_q4.safetensors").write_bytes(b"\x00" * 32)
    return d


def _make_fake_dense_store(root: Path, name: str = "qwen38-27b", *, wrapper: str = "none") -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    man = {"quantization_map": {"lm_head": {"bits": 4, "group_size": 64, "wrapper": wrapper}}}
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    (d / "core.safetensors").write_bytes(b"\x00" * 32)
    (d / "embed.bin").write_bytes(b"\x00" * 32)
    return d


class _FakeProfile:
    def __init__(self, name: str, strategy: str, strategies: list[str], ram_gb: int = 10, context: int = 65536) -> None:
        self.name = name
        self.strategy = strategy
        self.strategies = tuple(strategies)
        self.ram_gb = ram_gb
        self.context = context
        self.packed = f"/tmp/{name}"
        self.tiers = {10: 71}
        self.size_gb = 15.0

    def model_names(self) -> list[str]:
        return [f"{self.name}:{s}" for s in self.strategies]


class TestUnifiedServe(unittest.TestCase):
    def setUp(self) -> None:
        mx.set_default_device(mx.cpu)

    def test_backend_for_mapping(self) -> None:
        self.assertEqual(backend_for("qwen4-35b", "top4"), "standard")
        self.assertEqual(backend_for("qwen4-35b", "exact"), "standard")
        self.assertEqual(backend_for("qwen4-35b", "turbo"), "qwen4_fast")
        self.assertEqual(backend_for("qwen4-35b", "top4fast"), "qwen4_fast")
        self.assertEqual(backend_for("qwen4-35b", "exactfast"), "qwen4_fast")
        self.assertEqual(backend_for("qwen4-35b", "exactfast-mtp"), "qwen4_fast")
        self.assertEqual(backend_for("qwen38-27b", None), "dense")
        self.assertEqual(backend_for("qwen38-27b", "exact"), "dense")
        self.assertEqual(backend_for("gemma4-26b", "top4"), "standard")
        self.assertEqual(backend_for("gemma4-26b", "turbo"), "moe_turbo")
        self.assertEqual(backend_for("qwen36-35b", "turbo"), "moe_turbo")
        self.assertEqual(backend_for("glm47-flash", "turbo"), "moe_turbo")

    def test_discover_unified_catalog_moe_turbo_and_dense(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_moe_store(root, "qwen4-35b", with_mtp=True)
            _make_fake_moe_store(root, "gemma4-26b", with_mtp=False)
            _make_fake_dense_store(root, "qwen38-27b", wrapper="none")

            cat = discover_unified_catalog(models_dirs=[str(root)])
            self.assertIn("qwen4-35b", cat)
            self.assertIn("gemma4-26b", cat)
            self.assertIn("qwen38-27b", cat)

            q4 = cat["qwen4-35b"]
            self.assertTrue(q4["has_mtp"])
            # Primary dropdown exposes ONLY default mode + :turbo (when MTP sidecar is ready)
            self.assertEqual(q4["model_names"], ["qwen4-35b:top4", "qwen4-35b:turbo"])
            # Full strategies remain available for Custom... popover and API callers
            self.assertIn("top4fast", q4["strategies"])
            self.assertIn("exactfast", q4["strategies"])
            self.assertIn("exact", q4["strategies"])
            for s in q4["strategies"]:
                self.assertEqual(split_name(f"qwen4-35b:{s}"), ("qwen4-35b", s))

            g4 = cat["gemma4-26b"]
            # MoE models with accelerated_strategies=["turbo"] expose Default + :turbo in primary dropdown
            self.assertEqual(g4["model_names"], ["gemma4-26b:top4", "gemma4-26b:turbo"])
            self.assertIn("turbo", g4["strategies"])
            self.assertGreater(len(g4["strategies"]), 2)

            # Without MTP sidecar, qwen4-35b exposes only default mode in primary dropdown
            no_mtp_root = root / "no-mtp"
            _make_fake_moe_store(no_mtp_root, "qwen4-35b", with_mtp=False)
            with mock.patch("nvspool.unified_serve.home", return_value=root / "empty-home"):
                cat_no_mtp = discover_unified_catalog(models_dirs=[str(no_mtp_root)])
                self.assertEqual(cat_no_mtp["qwen4-35b"]["model_names"], ["qwen4-35b:top4"])
                self.assertFalse(cat_no_mtp["qwen4-35b"]["has_mtp"])

            q38 = cat["qwen38-27b"]
            self.assertEqual(q38["model_names"], ["qwen38-27b:exact"])
            self.assertEqual(q38["storage"], "dense")

            # Experimental msb3 dense store must NOT be discovered as a valid lossless store
            bad_root = root / "bad"
            _make_fake_dense_store(bad_root, "qwen38-27b", wrapper="msb3")
            with mock.patch("nvspool.unified_serve.home", return_value=root / "empty-home"):
                cat_bad = discover_unified_catalog(models_dirs=[str(bad_root)])
                self.assertNotIn("qwen38-27b", cat_bad)

    def test_strict_unload_before_load_4_model_switching_and_main_thread(self) -> None:
        events_log: list[str] = []
        exec_threads: list[int] = []
        active_engines: list[str] = []

        class _FakeEngine:
            def __init__(self, name: str, strategy: str, kind: str, strategies: list[str]) -> None:
                self.p = _FakeProfile(name, strategy, strategies, ram_gb=10 if kind == "standard" else 16)
                self.strategy = "turbo" if (kind == "qwen4_fast" and strategy == "exactfast-mtp") else strategy
                self.kind = kind
                self.started = time.time()
                self.closed = False
                # Verify strict single-model-in-RAM invariant: previous engine MUST already be closed!
                assert not active_engines, f"Attempted to load {name}:{strategy} while {active_engines} still active!"
                active_engines.append(f"{name}:{self.strategy}")
                events_log.append(f"load:{name}:{self.strategy}:{kind}")
                exec_threads.append(threading.get_ident())

            def set_strategy(self, s: str) -> None:
                self.strategy = "turbo" if (self.kind == "qwen4_fast" and s == "exactfast-mtp") else s
                events_log.append(f"set_strategy:{self.p.name}:{self.strategy}")

            def set_context(self, ctx: int) -> None:
                self.p.context = int(ctx)

            def status(self) -> dict[str, Any]:
                return {"model": f"{self.p.name}:{self.strategy}", "context": self.p.context, "last_request": None}

            def complete(self, **kw: Any) -> dict[str, Any]:
                exec_threads.append(threading.get_ident())
                if kw.get("on_text"):
                    kw["on_text"](f"reply-from-{self.p.name}:{self.strategy}")
                return {
                    "content": f"reply-from-{self.p.name}:{self.strategy}",
                    "reasoning": "",
                    "tool_texts": [],
                    "finish_reason": "stop",
                }

            def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    active_engines.clear()
                    events_log.append(f"close:{self.p.name}:{self.strategy}")

        catalog = {
            "qwen4-35b": {
                "name": "qwen4-35b",
                "store": "/tmp/q4",
                "storage": "fast",
                "default_strategy": "top4",
                "strategies": ["top4", "top6", "exact", "turbo", "top4fast", "exactfast", "exactfast-mtp"],
                "model_names": ["qwen4-35b:top4", "qwen4-35b:turbo", "qwen4-35b:top4fast"],
                "ram_gb": 10,
                "tiers": [10, 15],
                "size_gb": 31.3,
            },
            "qwen38-27b": {
                "name": "qwen38-27b",
                "store": "/tmp/q38",
                "storage": "dense",
                "default_strategy": "exact",
                "strategies": ["exact"],
                "model_names": ["qwen38-27b:exact"],
                "ram_gb": 16,
                "tiers": [],
                "size_gb": 15.7,
            },
            "gemma4-26b": {
                "name": "gemma4-26b",
                "store": "/tmp/g4",
                "storage": "fast",
                "default_strategy": "top4",
                "strategies": ["top4", "exact"],
                "model_names": ["gemma4-26b:top4"],
                "ram_gb": 10,
                "tiers": [6, 8, 10],
                "size_gb": 15.3,
            },
        }

        def _open_backend(name: str, *, strategy: str | None = None, ram_gb=None, context=None):
            eff = strategy or catalog[name]["default_strategy"]
            kind = backend_for(name, eff)
            return _FakeEngine(name, eff, kind, catalog[name]["strategies"]), kind

        worker = UnifiedMainThreadWorker(catalog=catalog, open_backend=_open_backend)
        owner_tid = threading.get_ident()

        loop = asyncio.new_event_loop()
        jobs = [
            nvspool_serve.Job("load", {"name": "qwen4-35b", "strategy": "top4"}, loop),
            nvspool_serve.Job("chat", {"_target_model": "qwen4-35b", "strategy": "top4", "messages": [{"role": "user", "content": "hi"}]}, loop),
            nvspool_serve.Job("load", {"name": "qwen38-27b", "strategy": "exact"}, loop),
            nvspool_serve.Job("chat", {"_target_model": "qwen38-27b", "strategy": "exact", "messages": [{"role": "user", "content": "hi"}]}, loop),
            nvspool_serve.Job("load", {"name": "qwen4-35b", "strategy": "turbo"}, loop),
            nvspool_serve.Job("load", {"name": "qwen4-35b", "strategy": "exactfast-mtp"}, loop),  # alias no-op
            nvspool_serve.Job("chat", {"_target_model": "gemma4-26b", "strategy": "top4", "messages": [{"role": "user", "content": "hi"}]}, loop),  # auto-switch
            nvspool_serve.Job("unload", {}, loop),
        ]

        def _submit_all() -> None:
            for j in jobs:
                worker.submit(j)
            worker.stop()

        t = threading.Thread(target=_submit_all)
        t.start()
        worker.serve_forever()
        t.join()
        loop.run_until_complete(asyncio.sleep(0))

        # Collect results and verify zero errors
        results = []
        for j in jobs:
            ev = []
            while not j.events.empty():
                ev.append(j.events.get_nowait())
            self.assertEqual(ev[-1], nvspool_serve.DONE)
            self.assertFalse(any(isinstance(x, tuple) and x[0] == "error" for x in ev), ev)
            results.append([x[1] for x in ev if isinstance(x, tuple) and x[0] == "result"][0])
        loop.close()

        # Verify all MLX load/complete calls happened strictly on the main thread
        self.assertTrue(exec_threads and all(tid == owner_tid for tid in exec_threads))
        # Verify exact strict unload-before-load lifecycle across all 4 models & zero reload on exactfast-mtp alias
        self.assertEqual(
            events_log,
            [
                "load:qwen4-35b:top4:standard",
                "close:qwen4-35b:top4",
                "load:qwen38-27b:exact:dense",
                "close:qwen38-27b:exact",
                "load:qwen4-35b:turbo:qwen4_fast",
                "close:qwen4-35b:turbo",
                "load:gemma4-26b:top4:standard",
                "close:gemma4-26b:top4",
            ],
        )
        self.assertEqual(results[1]["content"], "reply-from-qwen4-35b:top4")
        self.assertEqual(results[3]["content"], "reply-from-qwen38-27b:exact")
        self.assertEqual(results[6]["content"], "reply-from-gemma4-26b:top4")
        self.assertIsNone(results[7]["model"])
        self.assertIsNone(worker.engine)

    def test_scoped_thinking_defaults_and_cli_validation(self) -> None:
        worker = UnifiedMainThreadWorker(catalog={}, open_backend=lambda *a, **k: (None, "standard"))
        # Thinking defaults apply ONLY to qwen4_fast when temperature omitted
        self.assertTrue(_should_inject_qwen4_thinking_defaults({"model": "qwen4-35b:turbo", "thinking": True}, worker))
        self.assertFalse(_should_inject_qwen4_thinking_defaults({"model": "qwen4-35b:turbo", "thinking": True, "temperature": 0}, worker))
        self.assertFalse(_should_inject_qwen4_thinking_defaults({"model": "qwen4-35b:top4", "thinking": True}, worker))
        self.assertFalse(_should_inject_qwen4_thinking_defaults({"model": "qwen38-27b:exact", "thinking": True}, worker))
        self.assertFalse(_should_inject_qwen4_thinking_defaults({"model": "gemma4-26b:top4", "thinking": True}, worker))

        # App creation works cleanly (Starlette app= middleware signature)
        app = create_unified_app(worker)
        routes = {getattr(r, "path", "") for r in app.routes}
        self.assertIn("/v1/chat/completions", routes)
        self.assertIn("/v1/models/load", routes)
        self.assertIn("/v1/models/unload", routes)
        self.assertIn("/v1/catalog", routes)
        self.assertIn("/", routes)

        # Rendered unified HTML includes Custom... popover & keeps BASELINE_HTML intact
        html = _render_unified_html()
        self.assertIn('id="customModelDialog"', html)
        self.assertIn("__custom__", html)
        self.assertIn("/v1/catalog", html)

        # CLI validation rejects --ram-gb on fixed-memory turbo & dense models, and invalid --context
        with self.assertRaises(SystemExit):
            unified_main(["qwen4-35b:turbo", "--ram-gb", "10"])
        with self.assertRaises(SystemExit):
            unified_main(["qwen38-27b", "--ram-gb", "8"])
        with self.assertRaises(SystemExit):
            unified_main(["--context", "0"])

        # --dry-run succeeds with discovered catalog JSON
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_moe_store(root, "qwen4-35b", with_mtp=True)
            _make_fake_dense_store(root, "qwen38-27b")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = unified_main(["--models-dir", str(root), "--dry-run"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["dry_run"], "PASS")
            self.assertIn("qwen4-35b", payload["available_models"])
            self.assertIn("qwen38-27b", payload["available_models"])
            self.assertIn("qwen4-35b:top4", payload["model_ids"])
            self.assertIn("qwen4-35b:turbo", payload["model_ids"])
            self.assertNotIn("qwen4-35b:top4fast", payload["model_ids"])
            self.assertIn("qwen38-27b:exact", payload["model_ids"])

    def test_bare_model_rewrite_and_custom_active_strategy(self) -> None:
        cat = {
            "qwen4-35b": {
                "name": "qwen4-35b",
                "store": "/tmp/q4",
                "storage": "fast",
                "default_strategy": "top4",
                "strategies": ["top4", "top6", "exact", "turbo", "top4fast"],
                "model_names": ["qwen4-35b:top4", "qwen4-35b:turbo"],
                "ram_gb": 10,
                "tiers": [10, 15],
                "size_gb": 31.3,
                "has_mtp": True,
            },
        }
        worker = UnifiedMainThreadWorker(catalog=cat, open_backend=lambda *a, **k: (None, "standard"))
        worker.backend_kind = "qwen4_fast"
        # Explicit bare "qwen4-35b" rewrites to default low-memory strategy even while :turbo is active
        self.assertEqual(_resolve_bare_model_in_body({"model": "qwen4-35b"}, worker), "qwen4-35b:top4")
        # Tagged or omitted model is NOT rewritten
        self.assertIsNone(_resolve_bare_model_in_body({"model": "qwen4-35b:turbo"}, worker))
        self.assertIsNone(_resolve_bare_model_in_body({}, worker))

        # Active custom strategy (e.g. top4fast loaded via Custom... popover) appears dynamically in available()
        class _DummyEngine:
            def __init__(self) -> None:
                self.p = _FakeProfile("qwen4-35b", "top4fast", ["top4", "turbo", "top4fast"])
                self.strategy = "top4fast"

        worker.engine = _DummyEngine()
        avail = worker.available()
        self.assertIn("qwen4-35b:top4fast", avail["qwen4-35b"]["model_names"])
        # Base catalog itself is not mutated
        self.assertNotIn("qwen4-35b:top4fast", worker.catalog["qwen4-35b"]["model_names"])

    def test_copilot_pass3_helpers_and_cli_value_flags(self) -> None:
        from nvspool.dense.serve_adapter import (
            _earliest_stop_index as dense_earliest_stop,
            _safe_stream_prefix as dense_safe_prefix,
        )
        from nvspool.qwen4_fast.cli import (
            _earliest_stop_index as q4_earliest_stop,
            _safe_stream_prefix as q4_safe_prefix,
        )

        # CLI _extract_model_arg skips --max-tokens / --prompt / --temp values
        m, rest = nvspool_main._extract_model_arg(["--max-tokens", "16", "--temp", "0.6", "qwen38-27b"])
        self.assertEqual(m, "qwen38-27b")
        self.assertEqual(rest, ["--max-tokens", "16", "--temp", "0.6"])

        m2, _ = nvspool_main._extract_model_arg(["--prompt", "hello", "qwen4-35b:turbo"])
        self.assertEqual(m2, "qwen4-35b:turbo")

        # Earliest stop string wins regardless of list order, and trailing stop prefixes are withheld
        for earliest_fn, safe_fn in ((dense_earliest_stop, dense_safe_prefix), (q4_earliest_stop, q4_safe_prefix)):
            self.assertEqual(earliest_fn("hello END then STOP", ["STOP", "END"]), 6)
            self.assertEqual(earliest_fn("no match", ["STOP", ""]), -1)
            self.assertEqual(safe_fn("hello ST", ["STOP"]), "hello ")
            self.assertEqual(safe_fn("hello world", ["STOP"]), "hello world")
            self.assertEqual(safe_fn("abc<|im_", ["<|im_end|>"]), "abc")

    def test_copilot_pass4_regressions(self) -> None:
        from mlx_lm.models.cache import CacheList, KVCache
        from nvspool.dense.runtime import DenseRuntime
        from nvspool.qwen4_fast.cli import _Qwen4Profile
        from nvspool.qwen4_fast.prefix_cache import Qwen4PrefixStateCache
        from nvspool.qwen4_fast.runtime import Qwen4FastRuntime

        # 1. DenseRuntime._compute_model_fingerprint incorporates model config (e.g. RoPE settings)
        rt_a = DenseRuntime.__new__(DenseRuntime)
        rt_a.manifest = {"format": "lossless_q4", "core": {"sha256": "aaa"}, "embed": {"sha256": "bbb"}}
        rt_a.kv_bits = 4
        rt_a._config_dict = {"rope_theta": 1000000.0}
        rt_b = DenseRuntime.__new__(DenseRuntime)
        rt_b.manifest = rt_a.manifest
        rt_b.kv_bits = 4
        rt_b._config_dict = {"rope_theta": 5000000.0}
        self.assertNotEqual(rt_a._compute_model_fingerprint(), rt_b._compute_model_fingerprint())

        # 2. nvspool models --models-dir finds qwen38-27b on external directories
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dense_dir = _make_fake_dense_store(root, "qwen38-27b")
            buf = io.StringIO()
            with mock.patch("nvspool.profile.home", return_value=root / "empty-home"):
                with redirect_stdout(buf):
                    nvspool_main._models_main(["--models-dir", str(root)])
            self.assertIn(f"ready (dense: {dense_dir})", buf.getvalue())

        # 3. _Qwen4Profile.model_names() includes active non-default preset (e.g. exactfast)
        prof = _Qwen4Profile(Path("/tmp/q4"), preset="exactfast")
        self.assertIn("qwen4-35b:exactfast", prof.model_names())

        # 4 & 5. Streaming F_NOCACHE save + wake_from_sleep with MTP cache template
        with tempfile.TemporaryDirectory() as td:
            cache_root = Path(td) / "psc"
            psc = Qwen4PrefixStateCache(cache_root, model_fingerprint="fp-mtp-test")
            trunk_kv = KVCache()
            trunk_kv.keys = mx.ones((1, 2, 4, 8), dtype=mx.bfloat16)
            trunk_kv.values = mx.full((1, 2, 4, 8), 2.0, dtype=mx.bfloat16)
            trunk_kv.offset = 4
            mtp_sub0 = KVCache()
            mtp_sub0.keys = mx.full((1, 1, 3, 8), 3.0, dtype=mx.bfloat16)
            mtp_sub0.values = mx.full((1, 1, 3, 8), 4.0, dtype=mx.bfloat16)
            mtp_sub0.offset = 3
            mtp_sub1 = KVCache()
            mtp_sub1.keys = mx.full((1, 1, 3, 8), 5.0, dtype=mx.bfloat16)
            mtp_sub1.values = mx.full((1, 1, 3, 8), 6.0, dtype=mx.bfloat16)
            mtp_sub1.offset = 3
            mtp_cl = CacheList(mtp_sub0, mtp_sub1)

            save_info = psc.save([10, 20, 30, 40], [trunk_kv, mtp_cl], next_token_id=99, async_write=False)

            class _FakeMtpRt:
                model_fingerprint = "fp-mtp-test"
                mtp = object()

                def make_cache(self) -> list[Any]:
                    return [KVCache()]

                def make_mtp_cache(self) -> Any:
                    return CacheList(KVCache(), KVCache())

            _, woken = psc.wake_from_sleep(
                Path(td),
                cache_root,
                save_info["prefix_hash"],
                runtime_factory=lambda *a, **k: _FakeMtpRt(),
            )
            self.assertEqual(len(woken["cache"]), 1)
            self.assertIsNotNone(woken["mtp_cache"])
            self.assertEqual(woken["cache"][0].offset, 4)
            self.assertEqual(woken["mtp_cache"].caches[0].offset, 3)
            self.assertEqual(woken["mtp_cache"].caches[1].offset, 3)

        # 6. Qwen4FastRuntime.get_io_stats() sums tuple byte field at index 5
        q4_rt = Qwen4FastRuntime.__new__(Qwen4FastRuntime)
        q4_rt.embed_store = None
        q4_rt.ple_store = None
        q4_rt.prefix_cache = None
        q4_rt.store = type(
            "_FakeStore",
            (),
            {"ledger": [(1, "decode", 10, 0, 4, 4096, 0.001), (1, "decode", 10, 1, 4, 8192, 0.002)]},
        )()
        self.assertEqual(q4_rt.get_io_stats()["experts_bytes"], 12288)

    def test_prefix_cache_owner_only_permissions(self) -> None:
        import os
        import stat
        from mlx_lm.models.cache import KVCache
        from nvspool.dense.prefix_state_cache import PrefixStateCache
        from nvspool.qwen4_fast.prefix_cache import Qwen4PrefixStateCache

        for cls in (PrefixStateCache, Qwen4PrefixStateCache):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td) / "shared_cache"
                root.mkdir(mode=0o755)
                os.chmod(root, 0o755)
                psc = cls(root, model_fingerprint="fp-perm-test")
                self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o700)

                kv = KVCache()
                kv.keys = mx.ones((1, 2, 4, 8), dtype=mx.bfloat16)
                kv.values = mx.ones((1, 2, 4, 8), dtype=mx.bfloat16)
                kv.offset = 4
                info = psc.save([1, 2, 3, 4], [kv], async_write=False)

                entry_dir = root / info["prefix_hash"]
                self.assertEqual(stat.S_IMODE(entry_dir.stat().st_mode), 0o700)
                for fname in ("state.bin", "tokens.bin", "meta.json"):
                    self.assertEqual(stat.S_IMODE((entry_dir / fname).stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE((root / "index.json").stat().st_mode), 0o600)

    def test_fr_spec_rejects_negative_and_oob_permutation_ids(self) -> None:
        import numpy as np
        from nvspool.dense.fr_spec import load_fr_spec

        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "bad_fr_spec.npz"
            np.savez(
                bad_path,
                perm_to_orig=np.array([-1, 0], dtype=np.int32),
                orig_to_perm=np.array([1, 0], dtype=np.int32),
                shortlist_bitset=np.array([1], dtype=np.uint64),
                shortlist_size=np.int32(1),
                vocab_size=np.int32(2),
            )
            with self.assertRaises(ValueError):
                load_fr_spec(bad_path)

    def test_format_stats_compat_for_unloaded_and_accelerated_engines(self) -> None:
        from nvspool.chat import format_stats

        worker = UnifiedMainThreadWorker(catalog={}, open_backend=lambda *a, **k: (None, "standard"))
        unloaded_txt = format_stats(worker.status())
        self.assertIn("none loaded", unloaded_txt)

        # Verify nvspool ps / format_stats accepts dense & qwen4_fast turn_stats payloads
        sample_status = {
            "model": "qwen4-35b:turbo",
            "cap": 256,
            "path": "C+MTP",
            "context": 131072,
            "requests": 7,
            "phys_footprint_gb": 24.8,
            "peak_phys_footprint_gb": 28.7,
            "mx_active_gb": 19.9,
            "pool_experts": 256,
            "last_request": {
                "model": "qwen4-35b:turbo",
                "prompt_tokens": 75725,
                "prefilled_tokens": 9899,
                "reused_tokens": 65826,
                "completion_tokens": 2390,
                "prefill_seconds": 25.2,
                "decode_tok_s": 64.6,
                "mb_per_reply_token": 0.0,
                "waiting_layers_per_token": 0.0,
                "finish_reason": "stop",
            },
        }
        rendered = format_stats(sample_status)
        self.assertIn("75725 prompt tokens", rendered)
        self.assertIn("65826 reused", rendered)
        self.assertIn("64.6 tok/s", rendered)

    def test_prefix_cache_chunked_pread_avoids_oversized_reads(self) -> None:
        import os
        import numpy as np
        from nvspool.dense.prefix_state_cache import _pread_chunked as dense_pread
        from nvspool.qwen4_fast.prefix_cache import _pread_chunked as q4_pread

        payload = os.urandom(98304)  # 6 x 16 KiB pages
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.bin"
            p.write_bytes(payload)
            for fn in (dense_pread, q4_pread):
                calls: list[int] = []
                real_preadv = os.preadv

                def _spy(fd: int, buffers: Any, off: int) -> int:
                    calls.append(sum(len(b) for b in buffers))
                    return real_preadv(fd, buffers, off)

                buf = np.empty(len(payload), dtype=np.uint8)
                fd = os.open(str(p), os.O_RDONLY)
                try:
                    with mock.patch("os.preadv", side_effect=_spy):
                        n = fn(fd, buf, 0, chunk_bytes=32768)
                finally:
                    os.close(fd)
                self.assertEqual(n, len(payload))
                self.assertEqual(buf.tobytes(), payload)
                self.assertEqual(calls, [32768, 32768, 32768])

    def test_pull_qwen38_dense_download_pack_reuse_and_find(self) -> None:
        from nvspool import pull as nvspool_pull

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dl_dir = root / "dl"
            store_dir = root / "store" / "qwen38-27b"
            events: list[str] = []

            def _fake_dl(repo_id: str, local_dir: Path, revision: Any) -> str:
                events.append(f"download:{repo_id}")
                Path(local_dir).mkdir(parents=True, exist_ok=True)
                (Path(local_dir) / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
                return str(local_dir)

            def _fake_pack(src: Path, out: Path, *, log: Any = print) -> str:
                events.append(f"pack:{Path(out).name}")
                _make_fake_dense_store(Path(out).parent, Path(out).name)
                return str(out)

            # 1. Fresh pull downloads, packs, verifies, and removes temporary download dir
            res = nvspool_pull.pull(
                "qwen38-27b",
                store_dir=str(store_dir),
                download_dir=str(dl_dir),
                search_roots=[],
                download_fn=_fake_dl,
                pack_dense_fn=_fake_pack,
                free_gb_fn=lambda _: 100.0,
                log=lambda *_: None,
            )
            self.assertEqual(res, str(store_dir))
            self.assertEqual(events, ["download:mlx-community/Qwen3.8-27B-4bit", "pack:qwen38-27b"])
            self.assertFalse(dl_dir.exists())

            # 2. Second pull short-circuits when dense store is already ready
            events.clear()
            res2 = nvspool_pull.pull(
                "qwen38-27b",
                store_dir=str(store_dir),
                download_dir=str(dl_dir),
                search_roots=[],
                download_fn=_fake_dl,
                pack_dense_fn=_fake_pack,
                free_gb_fn=lambda _: 100.0,
                log=lambda *_: None,
            )
            self.assertEqual(res2, str(store_dir))
            self.assertEqual(events, [])

            # 3. --storage shared is cleanly rejected for dense stores
            with self.assertRaises(SystemExit):
                nvspool_pull.pull("qwen38-27b", storage_mode="shared", store_dir=str(root / "other"), log=lambda *_: None)

            # 4. nvspool pull qwen38-27b --find works cleanly without profile error
            buf = io.StringIO()
            with mock.patch("nvspool.pull.find_existing", return_value=[]):
                with redirect_stdout(buf):
                    nvspool_pull.main(["qwen38-27b", "--find"])
            self.assertIn("no existing local copy of qwen38-27b", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
