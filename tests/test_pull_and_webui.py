"""Offline CPU tests for `nvspool pull`, `storage` verification failure cleanup, `serve` limit
validation, prefix cache clearing on `exact`, and the baseline web UI at `GET /`.

    PF_CPU=1 python -m tests.test_pull_and_webui
Writes nothing outside a temporary directory and makes zero network requests.
"""

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest import mock

import mlx.core as mx

if os.environ.get("PF_CPU"):
    mx.set_default_device(mx.cpu)

from nvspool import pull as pull_mod
from nvspool import storage
from nvspool.chat import Engine
from nvspool.profile import Profile, resolve
from nvspool.serve import create_app
from nvspool.webui import BASELINE_HTML
from tests.test_source_store import _checkpoint


def _fails_exit(fn, want):
    try:
        fn()
    except SystemExit as e:
        assert want in str(e), (want, str(e))
        return
    raise AssertionError(f"expected SystemExit containing {want!r}")


def main():
    q = lambda *_: None
    enough_disk = lambda _p: 200.0
    tiny_disk = lambda _p: 5.0

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        old_home = os.environ.get("NVSPOOL_HOME")
        os.environ["NVSPOOL_HOME"] = str(tmp / "nvspool-home")
        try:
            # 1. Build matching Gemma 4 4-bit fixture and verify identity + quantization checks.
            lm_parent = tmp / "lmstudio" / "mlx-community--gemma-4-26b-a4b-it-4bit"
            lm_parent.mkdir(parents=True)
            _, ck = _checkpoint("gemma4", lm_parent)

            # Wrong family/identity folder with same model_type must NOT be auto-reused.
            wrong_id = tmp / "lmstudio" / "other-gemma4-12b-finetune"
            wrong_id.mkdir(parents=True)
            shutil.copytree(ck, wrong_id / "ck")

            # Non-4bit quantization must NOT be auto-reused.
            fp8 = tmp / "lmstudio" / "gemma-4-26b-a4b-it-8bit" / "ck"
            shutil.copytree(ck, fp8)
            cfg8 = json.loads((fp8 / "config.json").read_text())
            cfg8["quantization"] = {"bits": 8, "group_size": 64}
            (fp8 / "config.json").write_text(json.dumps(cfg8))

            # Unindexed single-file checkpoint (no model.safetensors.index.json) must be excluded.
            unindexed = tmp / "lmstudio" / "gemma-4-26b-a4b-it-4bit-unindexed" / "ck"
            shutil.copytree(ck, unindexed)
            (unindexed / "model.safetensors.index.json").unlink()

            p = resolve("gemma4-26b")
            assert p.repo == "mlx-community/gemma-4-26b-a4b-it-4bit"
            hits = pull_mod.find_existing(p, search_roots=[tmp / "lmstudio"])
            assert len(hits) == 1 and hits[0].resolve() == ck.resolve(), hits

            # 2. `pull --storage shared` reuses the verified existing checkpoint without downloading.
            dl_calls = []

            def fake_download(repo_id, local_dir, revision=None):
                dl_calls.append((repo_id, str(local_dir), revision))
                shutil.copytree(ck, local_dir, dirs_exist_ok=True)
                return str(local_dir)

            shared_out = pull_mod.pull(
                "gemma4-26b",
                storage_mode="shared",
                search_roots=[tmp / "lmstudio"],
                download_fn=fake_download,
                free_gb_fn=enough_disk,
                log=q,
            )
            assert dl_calls == [], f"should reuse existing copy, got {dl_calls}"
            assert storage.kind(shared_out) == "shared"
            assert not (Path(shared_out) / "experts.bin").exists()

            # 3. Insufficient disk space fails clearly before downloading.
            _fails_exit(
                lambda: pull_mod.pull(
                    "gemma4-26b",
                    storage_mode="fast",
                    force_download=True,
                    download_dir=tmp / "dl-lowdisk",
                    download_fn=fake_download,
                    free_gb_fn=tiny_disk,
                    log=q,
                ),
                "not enough free space",
            )
            assert dl_calls == []

            # 4. Fresh download dir is cleaned up after verified fast pack.
            dl_dir = tmp / "dl-fast"
            fast_out = pull_mod.pull(
                "gemma4-26b",
                storage_mode="fast",
                download_dir=dl_dir,
                force_download=True,
                download_fn=fake_download,
                free_gb_fn=enough_disk,
                log=q,
            )
            assert len(dl_calls) == 1
            assert storage.kind(fast_out) == "fast"
            assert (Path(fast_out) / "experts.bin").is_file()
            assert not dl_dir.exists(), "temporary download owned by pull should be removed"

            # 5. Pre-existing download dir is NEVER deleted after fast pack.
            pre_dl = tmp / "preexisting-dl"
            pre_dl.mkdir()
            sentinel = pre_dl / "unrelated.txt"
            sentinel.write_text("keep")
            pull_mod.pull(
                "gemma4-26b",
                storage_mode="fast",
                store_dir=tmp / "fast-from-pre",
                download_dir=pre_dl,
                force_download=True,
                download_fn=fake_download,
                free_gb_fn=enough_disk,
                log=q,
            )
            assert sentinel.exists(), "pre-existing download dir must never be deleted"

            # 6. Explicit --repo/--revision/--force-download must not silently reuse an existing store.
            _fails_exit(
                lambda: pull_mod.pull(
                    "gemma4-26b",
                    storage_mode="fast",
                    revision="abc123",
                    download_fn=fake_download,
                    free_gb_fn=enough_disk,
                    log=q,
                ),
                "pass a fresh --store-dir",
            )

            # 7. `pull --download-only` downloads standard checkpoint without packing.
            dl_only_dir = tmp / "dl-only"
            got = pull_mod.pull(
                "gemma4-26b",
                download_dir=dl_only_dir,
                download_only=True,
                download_fn=fake_download,
                free_gb_fn=enough_disk,
                log=q,
            )
            assert Path(got) == dl_only_dir and (dl_only_dir / "config.json").is_file()
            assert storage.kind(dl_only_dir) is None

            # 8. storage.ensure invalidates manifest.json when verification fails.
            bad_out = tmp / "bad-verify"
            with mock.patch("nvspool.store.verify", return_value={"passed": False}):
                _fails_exit(
                    lambda: storage.ensure(
                        Profile(name="gemma4-26b", packed=str(bad_out)),
                        "shared",
                        src=ck,
                        out=str(bad_out),
                        log=q,
                    ),
                    "check after setup failed",
                )
            assert storage.kind(bad_out) is None, "failed verification must invalidate manifest.json"
        finally:
            if old_home is None:
                os.environ.pop("NVSPOOL_HOME", None)
            else:
                os.environ["NVSPOOL_HOME"] = old_home

    # 9. Baseline web UI served at GET / is offline, IME-safe, and guards New-chat races.
    assert "http://" not in BASELINE_HTML and "https://" not in BASELINE_HTML
    assert "!e.isComposing" in BASELINE_HTML
    assert "activeStreams" in BASELINE_HTML and "detachVisibleStream" in BASELINE_HTML and "history-live-dot" in BASELINE_HTML
    assert "/v1/chat/completions" in BASELINE_HTML and "/v1/models" in BASELINE_HTML and "/stats" in BASELINE_HTML
    assert "/v1/models/load" in BASELINE_HTML and "/v1/models/unload" in BASELINE_HTML
    assert "optgroup" in BASELINE_HTML and "autoScroll" in BASELINE_HTML and "isNearBottom" in BASELINE_HTML
    from nvspool.core import _alt_prefix, _resolve_compat
    assert _alt_prefix("language_model.model.layers.0.mlp") == "model.language_model.layers.0.mlp"
    assert _alt_prefix("model.language_model.layers.0.experts") == "language_model.model.layers.0.experts"
    assert _alt_prefix("language_model.lm_head") == "lm_head"
    fake_032 = type("M", (), {"model": type("IM", (), {"language_model": type("TM", (), {"layers": [type("L", (), {"mlp": "ok"})()]})()})()})()
    obj, resolved = _resolve_compat(fake_032, "language_model.model.layers.0.mlp")
    assert obj == "ok" and resolved == "model.language_model.layers.0.mlp"

    # 10. Server rejects max_tokens=0, negative max_tokens, and boolean numeric fields with HTTP 400.
    class FakeProfile:
        name = "qwen36-35b"
        strategy = "top4"
        def model_names(self):
            return ["qwen36-35b:top4", "qwen36-35b:exact"]

    class FakeEngine:
        p = FakeProfile()
        started = 0

    class DummyWorker:
        engine = FakeEngine()
        def status(self):
            return {"busy": False, "queued": 0}
        def submit(self, job):
            raise AssertionError("invalid request should never be queued")

    app = create_app(DummyWorker())
    root_route = [r for r in app.routes if getattr(r, "path", None) == "/"][0]
    assert root_route.endpoint() == BASELINE_HTML

    chat_route = [r for r in app.routes if getattr(r, "path", None) == "/v1/chat/completions"][0]

    class FakeReq:
        def __init__(self, body):
            self._body = body
        async def json(self):
            return self._body

    for bad_body in (
        {"model": "qwen36-35b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
        {"model": "qwen36-35b", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 0},
        {"model": "qwen36-35b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": -5},
        {"model": "qwen36-35b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": True},
        {"model": "qwen36-35b", "messages": [{"role": "user", "content": "hi"}], "temperature": False},
    ):
        resp = asyncio.run(chat_route.endpoint(FakeReq(bad_body)))
        assert resp.status_code == 400, (bad_body, resp.status_code, resp.body)

    # 11. Engine.set_strategy clears prefix cache when switching from a lossy strategy to exact.
    cleared = []
    eng = Engine.__new__(Engine)
    eng.p = Profile(name="qwen36-35b", packed="/tmp/x", strategies=("exact", "top4"), decode_prefetch=4)
    eng.strategy = "top4"
    eng.session = type("S", (), {"clear_prefix": lambda self: cleared.append(True)})()
    eng.rt = type("R", (), {
        "policy": type("P", (), {"set_strategy": lambda self, s: None})(),
        "prefetch_k": 4,
        "_init_prefetch": lambda self, k: None,
    })()
    eng.set_strategy("exact")
    assert cleared == [True], "switching from top4 to exact must clear prefix cache"

    # 12. storage.discover_stores + wrapper (lazy) mode + live model switching + unload-before-load.
    from nvspool.chat import format_stats
    from nvspool.serve import Worker
    with tempfile.TemporaryDirectory() as d2:
        models_dir = Path(d2) / "packed"
        for mname in ("qwen36-35b", "gemma4-26b"):
            md = models_dir / mname
            md.mkdir(parents=True)
            (md / "manifest.json").write_text(json.dumps({"layout": "packed"}))
            (md / "core.safetensors").write_bytes(b"x")
            (md / "experts.bin").write_bytes(b"x")
        # Shared copy whose source is missing must be ignored
        bad_shared = models_dir / "glm47-flash-shared"
        bad_shared.mkdir(parents=True)
        (bad_shared / "manifest.json").write_text(json.dumps({"layout": "source", "source": str(Path(d2) / "missing")}))
        (bad_shared / "core.safetensors").write_bytes(b"x")

        cat = storage.discover_stores(models_dirs=[models_dir])
        assert set(cat) >= {"qwen36-35b", "gemma4-26b"} and "glm47-flash" not in cat, cat

        events = []

        class SwitchFakeEngine:
            def __init__(self, name, strategy, ram_gb=10):
                self.p = Profile(name=name, packed=cat[name]["store"], strategy=strategy,
                                 strategies=tuple(cat[name]["strategies"]), ram_gb=ram_gb or 10)
                self.strategy = strategy
                self.started = 100
                self.tool_parser = None
                self.tok = type("T", (), {"tool_parser": None})()
                events.append(f"open:{name}")

            def set_strategy(self, s):
                events.append(f"strategy:{self.p.name}:{s}")
                self.strategy = s

            def status(self):
                return {"model": f"{self.p.name}:{self.strategy}", "name": self.p.name,
                        "strategy": self.strategy, "ram_gb": self.p.ram_gb, "cap": self.p.cap,
                        "path": "C", "context": 32768, "requests": 0, "uptime_s": 1.0,
                        "phys_footprint_gb": 5.0, "peak_phys_footprint_gb": 5.0,
                        "mx_active_gb": 4.0, "pool_experts": 10, "last_request": None}

            def complete(self, messages, strategy=None, **kw):
                if strategy and strategy != self.strategy:
                    self.set_strategy(strategy)
                return {"ids": [1], "raw_text": f"hi from {self.p.name}:{self.strategy}",
                        "content": f"hi from {self.p.name}:{self.strategy}", "tool_texts": [],
                        "finish_reason": "stop", "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                        "stats": {"model": f"{self.p.name}:{self.strategy}"}}

            def close(self):
                events.append(f"close:{self.p.name}")

        def open_fn(name, strategy=None, ram_gb=None):
            if name == "fail-model":
                raise RuntimeError("boom")
            return SwitchFakeEngine(name, strategy or cat[name]["default_strategy"], ram_gb)

        w = Worker(make_engine=None, catalog=cat, open_model=open_fn)
        w.start()
        w.ready.wait()
        try:
            app2 = create_app(w)
            routes = {getattr(r, "path", None): r.endpoint for r in app2.routes}

            # Wrapper mode starts idle (no model loaded)
            st0 = routes["/stats"]()
            assert st0["model"] is None and st0["can_switch"] is True
            assert "none loaded" in format_stats(st0)
            m0 = routes["/v1/models"]()
            assert len(m0["data"]) >= 4 and all(not x["loaded"] for x in m0["data"])

            # Chat without model while idle -> HTTP 400
            r_no_model = asyncio.run(routes["/v1/chat/completions"](FakeReq({"messages": [{"role": "user", "content": "hi"}]})))
            assert r_no_model.status_code == 400

            # Explicit load qwen36-35b:top4
            st1 = asyncio.run(routes["/v1/models/load"](FakeReq({"model": "qwen36-35b:top4"})))
            assert st1["model"] == "qwen36-35b:top4"
            assert events == ["open:qwen36-35b"]

            # Strategy-only switch on same model -> zero reload!
            st1b = asyncio.run(routes["/v1/models/load"](FakeReq({"model": "qwen36-35b:exact"})))
            assert st1b["model"] == "qwen36-35b:exact"
            assert events == ["open:qwen36-35b", "strategy:qwen36-35b:exact"]

            # Live switch to gemma4-26b: MUST close qwen36-35b BEFORE opening gemma4-26b!
            st2 = asyncio.run(routes["/v1/models/load"](FakeReq({"model": "gemma4-26b:top4"})))
            assert st2["model"] == "gemma4-26b:top4"
            assert events == ["open:qwen36-35b", "strategy:qwen36-35b:exact", "close:qwen36-35b", "open:gemma4-26b"], events

            # Auto-swap on /v1/chat/completions back to qwen36-35b:top4
            chat_out = asyncio.run(routes["/v1/chat/completions"](
                FakeReq({"model": "qwen36-35b:top4", "messages": [{"role": "user", "content": "hi"}]})))
            assert chat_out["choices"][0]["message"]["content"] == "hi from qwen36-35b:top4"
            assert events[-2:] == ["close:gemma4-26b", "open:qwen36-35b"], events

            # Validation errors: unknown model (404), bad strategy (400), invalid ram_gb (400)
            assert asyncio.run(routes["/v1/models/load"](FakeReq({"model": "nope"}))).status_code == 404
            assert asyncio.run(routes["/v1/models/load"](FakeReq({"model": "gemma4-26b:top2"}))).status_code == 400
            assert asyncio.run(routes["/v1/models/load"](FakeReq({"model": "gemma4-26b", "ram_gb": True}))).status_code == 400
            assert asyncio.run(routes["/v1/models/load"](FakeReq({"model": "gemma4-26b", "ram_gb": 99}))).status_code == 400

            # Unload returns cleanly to idle wrapper mode
            st3 = asyncio.run(routes["/v1/models/unload"]())
            assert st3["model"] is None and events[-1] == "close:qwen36-35b"
        finally:
            w.submit(None)
            w.join(timeout=2)

    print("test_pull_and_webui: all passed")


if __name__ == "__main__":
    main()
