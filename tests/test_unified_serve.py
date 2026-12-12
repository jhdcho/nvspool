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

from nvspool import serve as nvspool_serve
from nvspool.profile import split_name
from nvspool.unified_serve import (
    UnifiedMainThreadWorker,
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
            self.assertIn("qwen4-35b:top4", q4["model_names"])
            self.assertIn("qwen4-35b:turbo", q4["model_names"])
            self.assertIn("qwen4-35b:top4fast", q4["model_names"])
            for s in q4["strategies"]:
                self.assertEqual(split_name(f"qwen4-35b:{s}"), ("qwen4-35b", s))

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
            self.assertIn("qwen4-35b:turbo", payload["model_ids"])
            self.assertIn("qwen38-27b:exact", payload["model_ids"])


if __name__ == "__main__":
    unittest.main()
