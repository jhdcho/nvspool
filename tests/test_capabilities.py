"""Offline CPU tests for Reasoning, Local File Inspection, and Opt-in BYO Web Search.

    PF_CPU=1 python -m tests.test_capabilities
Writes nothing outside a temporary directory and makes zero real network requests.
"""

import asyncio
import base64
import json
import os
import stat
import tempfile
from pathlib import Path
from unittest import mock

import mlx.core as mx

if os.environ.get("PF_CPU"):
    mx.set_default_device(mx.cpu)

from nvspool import files as files_mod
from nvspool import web as web_mod
from nvspool.chat import Engine, extract_reasoning_blocks
from nvspool.profile import Profile
from nvspool.serve import Worker, create_app
from nvspool.webui import BASELINE_HTML


class FakeReq:
    def __init__(self, body, disconnected=False):
        self._body = body
        self._disconnected = disconnected

    async def json(self):
        return self._body

    async def is_disconnected(self):
        return self._disconnected


def _minimal_pdf_bytes(text: str = "Hello NVSpool PDF") -> bytes:
    """Construct a tiny, valid 1-page PDF in memory for offline PDF extractor testing."""
    esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 18 Tf 72 720 Td ({esc}) Tj ET\n".encode("ascii")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"endstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(buf)


def _test_reasoning_parser():
    # 1. Qwen / GLM <think>...</think> streaming with partial close-tag holdback
    vis, th, opn = extract_reasoning_blocks("<think>step 1\n</thi", "<think>", "</think>", final=False)
    assert vis == "" and th == ["step 1\n"] and opn is True, (vis, th, opn)

    vis, th, opn = extract_reasoning_blocks("<think>step 1\n</think>\n\nAnswer", "<think>", "</think>", final=True)
    assert vis == "\n\nAnswer" and th == ["step 1\n"] and opn is False, (vis, th, opn)

    # 2. Gemma 4 <|channel>thought\n...<channel|> streaming (holds back "thought\n", suppresses empty)
    vis, th, opn = extract_reasoning_blocks("<|channel>thou", "<|channel>", "<channel|>", final=False)
    assert vis == "" and th == [] and opn is True, (vis, th, opn)

    vis, th, opn = extract_reasoning_blocks("<|channel>thought\n2+2=4<chan", "<|channel>", "<channel|>", final=False)
    assert vis == "" and th == ["2+2=4"] and opn is True, (vis, th, opn)

    vis, th, opn = extract_reasoning_blocks("<|channel>thought\n<channel|>4", "<|channel>", "<channel|>", final=True)
    assert vis == "4" and th == [] and opn is False, (vis, th, opn)

    # 3. Inkling 2 Mini <|content_thinking|>...<|end_message|>
    vis, th, opn = extract_reasoning_blocks(
        "<|message_model|><|content_thinking|>check math<|end_message|><|message_model|><|content_text|>4<|end_message|>",
        "<|content_thinking|>", "<|end_message|>", final=True,
    )
    assert th == ["check math"] and "<|content_text|>4" in vis and opn is False, (vis, th, opn)

    # 4. Engine.complete end-to-end with prompt-opened `<think>` (Qwen/GLM style) + live streaming
    class FakeDetok:
        def __init__(self, pieces):
            self.pieces = pieces
            self.text = ""
        def reset(self):
            self.text = ""
        def add_token(self, tok_id):
            self.text += self.pieces[tok_id]
        def finalize(self):
            pass

    pieces = ["Let ", "me ", "think.", "\n</thi", "nk>\n\n", "Four."]

    class FakeTok:
        chat_template = "{% if enable_thinking %}<think>\n{% endif %}"
        tool_call_start = None
        tool_call_end = None
        tool_parser = None
        detokenizer = FakeDetok(pieces)

        def get_vocab(self):
            return {"<think>": 100, "</think>": 101}

        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False, **kw):
            return [1, 2, 100] if (add_generation_prompt and enable_thinking) else [1, 2]

        def decode(self, ids):
            return "<think>\n" if 100 in ids else "hi"

    class FakeSession:
        prefix = None
        def generate(self, ids, max_new, on_token=None, **kw):
            out = []
            for idx in range(len(pieces)):
                out.append(idx)
                if on_token:
                    on_token(out)
            return out, {"reused_tokens": 0, "prefilled_tokens": len(ids), "prefill_seconds": 0.01,
                         "prefill_tok_s": 100.0, "time_to_first_token": 0.01, "decode_tok_s": 50.0, "stopped": False}

    eng = Engine.__new__(Engine)
    eng.p = Profile(name="qwen36-35b", packed="/tmp/x", strategies=("exact", "top4"), thinking=False, context=4096)
    eng.tok = FakeTok()
    eng.strategy = "top4"
    eng.session = FakeSession()
    eng.rt = type("RT", (), {
        "policy": type("P", (), {"set_strategy": lambda self, s: None})(),
        "prefetch_k": 0,
        "store": type("S", (), {"ledger": []})(),
        "request_stats": lambda self: {
            "mb_per_reply_token": 0.0, "bytes_prompt": 0.0,
            "waiting_layers_per_token": 0.0, "picks_missing_share": 0.0, "peak_pool": 0,
        },
    })()
    eng._text_setup()
    eng.last = None
    eng.requests = 0
    eng.started = 0.0

    got_text, got_reason = [], []
    res = eng.complete(
        [{"role": "user", "content": "2+2?"}],
        thinking=True,
        on_text=got_text.append,
        on_reasoning=got_reason.append,
    )
    assert "".join(got_reason) == "Let me think.\n", got_reason
    assert res["reasoning"] == "Let me think.\n", res
    assert "".join(got_text) == "Four.", got_text
    assert res["content"] == "Four.", res
    assert res["stats"]["thinking"] is True


def _test_files():
    # Plain text + filename sanitization
    out = files_mod.extract_bytes("../../dir/notes.md", b"# Hello\nWorld\n")
    assert out["name"] == "notes.md" and out["text"] == "# Hello\nWorld" and out["truncated"] is False

    # HTML stripping
    html_out = files_mod.extract_bytes(
        "page.html",
        b"<html><head><title>Doc Title</title><script>evil()</script></head>"
        b"<body><nav>Menu</nav><main><p>This is a full readable paragraph inside the document.</p></main></body></html>",
    )
    assert "Doc Title" in html_out["text"] and "readable paragraph" in html_out["text"]
    assert "evil()" not in html_out["text"] and "Menu" not in html_out["text"]

    # Truncation cap
    big_txt = ("alpha beta gamma " * 200).encode("utf-8")
    trunc = files_mod.extract_bytes("big.txt", big_txt, max_chars=1000)
    assert trunc["truncated"] is True and "truncated at 1,000 characters" in trunc["text"]

    # Binary rejection & empty rejection & invalid base64
    for fn in (
        lambda: files_mod.extract_bytes("bin.dat", b"\x00\x01\x02\x03"),
        lambda: files_mod.extract_bytes("empty.txt", b""),
        lambda: files_mod.extract_base64("x.txt", "not-valid-base64!!!"),
    ):
        try:
            fn()
            raise AssertionError("expected ValueError")
        except ValueError:
            pass

    # macOS built-in textutil RTF extraction
    if Path("/usr/bin/textutil").exists():
        rtf = rb"{\rtf1\ansi Hello from local RTF document.}"
        r = files_mod.extract_bytes("memo.rtf", rtf)
        assert "Hello from local RTF document." in r["text"], r

    # PDF extraction (pypdf / pdftotext / macOS PDFKit)
    if Path("/usr/bin/osascript").exists():
        pdf = _minimal_pdf_bytes("Hello NVSpool PDF")
        p = files_mod.extract_bytes("sample.pdf", pdf)
        assert "Hello NVSpool PDF" in p["text"], p


def _test_web_and_server():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        old_env = {k: os.environ.get(k) for k in ("NVSPOOL_HOME", "NVSPOOL_WEB_PROVIDER", "NVSPOOL_WEB_API_KEY", "NVSPOOL_SEARXNG_URL")}
        os.environ["NVSPOOL_HOME"] = str(tmp / "nvspool-home")
        for k in ("NVSPOOL_WEB_PROVIDER", "NVSPOOL_WEB_API_KEY", "NVSPOOL_SEARXNG_URL"):
            os.environ.pop(k, None)
        try:
            # 1. Strictly OFF by default
            cfg0 = web_mod.load_config()
            assert cfg0.configured is False and web_mod.public_config(cfg0)["configured"] is False

            # 2. Privacy invariant: <file> blocks stripped completely; file-only message refused
            q = web_mod.user_question_without_files([
                {"role": "user", "content": '<file name="taxes.csv">\nSSN: 123-45-6789\n</file>\n\nWhat is the IRS standard deduction?'},
            ])
            assert "123-45-6789" not in q and "standard deduction" in q, q
            q_only_file = web_mod.user_question_without_files([
                {"role": "user", "content": '<file name="secret.txt">\nTOP SECRET\n</file>'},
            ])
            assert q_only_file == "", q_only_file

            # 3. SSRF protection rejects loopback/private/link-local & non-http schemes
            for bad_url in (
                "http://127.0.0.1:11500/stats",
                "http://localhost:8080/search",
                "http://169.254.169.254/latest/meta-data/",
                "http://10.0.0.1/admin",
                "file:///etc/passwd",
            ):
                assert web_mod._is_public_url(bad_url) is False, bad_url

            # 4. Config save/load permissions (0600) and API key redaction
            saved = web_mod.save_config("brave", api_key="sk-secret-brave-123")
            assert saved.configured is True and saved.provider == "brave"
            mode = stat.S_IMODE(web_mod.config_path().stat().st_mode)
            assert mode == 0o600, oct(mode)
            pub = web_mod.public_config(saved)
            assert pub["configured"] is True and pub["has_api_key"] is True
            assert "sk-secret-brave-123" not in json.dumps(pub)

            # Updating same provider with empty api_key preserves saved key
            saved2 = web_mod.save_config("brave", api_key="")
            assert saved2.api_key == "sk-secret-brave-123"

            # Clearing config deletes web.toml
            cleared = web_mod.save_config("")
            assert cleared.configured is False and not web_mod.config_path().exists()

            # 5. Full server integration: /v1/files/extract, /v1/web/config, reasoning + web chat (streaming & non-streaming)
            class CapFakeEngine:
                def __init__(self):
                    self.p = Profile(name="qwen36-35b", packed=str(tmp), strategy="top4",
                                     strategies=("exact", "top4"), ram_gb=10)
                    self.strategy = "top4"
                    self.started = 100
                    self.tool_parser = None
                    self.tok = type("T", (), {"tool_parser": None})()
                    self.calls = []

                def set_strategy(self, s):
                    self.strategy = s

                def status(self):
                    return {"model": f"{self.p.name}:{self.strategy}", "name": self.p.name,
                            "strategy": self.strategy, "ram_gb": 10, "cap": 71, "path": "C",
                            "context": 32768, "requests": len(self.calls), "uptime_s": 1.0,
                            "phys_footprint_gb": 5.0, "peak_phys_footprint_gb": 5.0,
                            "mx_active_gb": 4.0, "pool_experts": 10, "last_request": None}

                def complete(self, messages, on_text=None, on_reasoning=None, thinking=None, **kw):
                    self.calls.append((messages, thinking, kw))
                    sys_msg = str(messages[0].get("content") or "")
                    if "research planner" in sys_msg:
                        # Assert private file content NEVER reaches the planner!
                        assert "TOP_SECRET_SALARY" not in str(messages)
                        text = '{"queries": ["mlx apple silicon release"]}'
                        return {"ids": [1], "raw_text": text, "content": text, "reasoning": "",
                                "tool_texts": [], "finish_reason": "stop",
                                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                                "stats": {"model": "qwen36-35b:top4"}}
                    reasoning = "Checking the facts carefully." if thinking else ""
                    answer = "MLX runs natively on Apple Silicon [1]." if "<web_evidence>" in str(messages) else "Hello!"
                    if on_reasoning and reasoning:
                        on_reasoning(reasoning)
                    if on_text:
                        on_text(answer)
                    return {"ids": [1], "raw_text": answer, "content": answer, "reasoning": reasoning,
                            "tool_texts": [], "finish_reason": "stop",
                            "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
                            "stats": {"model": "qwen36-35b:top4", "prefill_tok_s": 320.5,
                                      "decode_tok_s": 18.4, "prefilled_tokens": 10, "reused_tokens": 0,
                                      "completion_tokens": 6, "prefill_seconds": 0.03}}

                def close(self):
                    pass

            w = Worker(make_engine=CapFakeEngine)
            w.start()
            w.ready.wait()
            try:
                app = create_app(w)
                routes = {}
                for r in app.routes:
                    p = getattr(r, "path", None)
                    for method in getattr(r, "methods", ()):
                        routes[(method, p)] = r.endpoint

                # /v1/files/extract happy path + error
                b64 = base64.b64encode(b"col1,col2\n1,2\n").decode("ascii")
                f_res = asyncio.run(routes[("POST", "/v1/files/extract")](FakeReq({"filename": "data.csv", "content_base64": b64})))
                assert f_res["name"] == "data.csv" and "col1,col2" in f_res["text"] and f_res["approx_tokens"] >= 1
                f_bad = asyncio.run(routes[("POST", "/v1/files/extract")](FakeReq({"filename": "", "content_base64": b64})))
                assert f_bad.status_code == 400

                # /v1/chat/completions with web=True while unconfigured -> HTTP 400
                r_unconf = asyncio.run(routes[("POST", "/v1/chat/completions")](
                    FakeReq({"model": "qwen36-35b", "messages": [{"role": "user", "content": "latest mlx"}], "web": True})
                ))
                assert r_unconf.status_code == 400

                # Validation errors on thinking / reasoning_effort / web / web_mode
                for bad in (
                    {"model": "qwen36-35b", "messages": [{"role": "user", "content": "hi"}], "thinking": "yes"},
                    {"model": "qwen36-35b", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "turbo"},
                    {"model": "qwen36-35b", "messages": [{"role": "user", "content": "hi"}], "web": "yes"},
                    {"model": "qwen36-35b", "messages": [{"role": "user", "content": "hi"}], "web_mode": "ultra"},
                ):
                    r_bad = asyncio.run(routes[("POST", "/v1/chat/completions")](FakeReq(bad)))
                    assert r_bad.status_code == 400, (bad, r_bad.status_code)

                # Non-streaming reasoning_content + Qwen4 reasoning_effort="off" accepted
                r_off = asyncio.run(routes[("POST", "/v1/chat/completions")](
                    FakeReq({"model": "qwen36-35b", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "off"})
                ))
                assert isinstance(r_off, dict) and r_off["choices"][0]["message"]["content"] == "Hello!"
                r_think = asyncio.run(routes[("POST", "/v1/chat/completions")](
                    FakeReq({"model": "qwen36-35b", "messages": [{"role": "user", "content": "hi"}], "thinking": True})
                ))
                assert r_think["choices"][0]["message"]["reasoning_content"] == "Checking the facts carefully."
                assert r_think["choices"][0]["message"]["content"] == "Hello!"

                # Configure web search via POST /v1/web/config + verify GET never leaks key
                wc_bad = asyncio.run(routes[("POST", "/v1/web/config")](FakeReq({"provider": "searxng", "searxng_url": "file:///etc/passwd"})))
                assert wc_bad.status_code == 400
                wc_ok = asyncio.run(routes[("POST", "/v1/web/config")](FakeReq({"provider": "brave", "api_key": "tok-xyz"})))
                assert wc_ok["configured"] is True and wc_ok["has_api_key"] is True and "tok-xyz" not in json.dumps(wc_ok)
                wc_get = routes[("GET", "/v1/web/config")]()
                assert wc_get["configured"] is True and wc_get["provider"] == "brave" and "tok-xyz" not in json.dumps(wc_get)

                # Mocked Brave search + HTML fetch -> streaming SSE with status, sources, reasoning_content, content
                fake_brave_resp = json.dumps({
                    "web": {"results": [{
                        "title": "MLX on Apple Silicon",
                        "url": "https://example.org/mlx",
                        "description": "MLX is an array framework for Apple silicon.",
                    }]}
                }).encode("utf-8")
                fake_html = "<html><title>MLX on Apple Silicon</title><body><p>MLX runs natively on Apple Silicon unified memory with high bandwidth.</p></body></html>"

                with mock.patch("nvspool.web.default_http_get", return_value=fake_brave_resp), \
                     mock.patch("nvspool.web.default_fetch_url", return_value=("text/html", fake_html)):
                    msg_with_file = '<file name="payroll.csv">\nTOP_SECRET_SALARY=999\n</file>\n\nWhat is MLX on Apple Silicon?'
                    async def _run_stream():
                        resp = await routes[("POST", "/v1/chat/completions")](FakeReq({
                            "model": "qwen36-35b",
                            "messages": [{"role": "user", "content": msg_with_file}],
                            "thinking": True,
                            "web": True,
                            "stream": True,
                        }))
                        chunks = []
                        async for part in resp.body_iterator:
                            chunks.append(part.decode("utf-8") if isinstance(part, bytes) else part)
                        return "".join(chunks)

                    sse = asyncio.run(_run_stream())
                    assert '"nvspool_status"' in sse, sse
                    assert '"nvspool_sources"' in sse and "example.org" in sse, sse
                    assert '"nvspool_stats"' in sse and "320.5" in sse and "18.4" in sse, sse
                    assert '"reasoning_content": "Checking the facts carefully."' in sse, sse
                    assert "MLX runs natively on Apple Silicon [1]." in sse, sse
                    assert "data: [DONE]" in sse, sse

                    # Non-streaming web response returns nvspool_sources + nvspool_queries + nvspool_stats + reasoning_content
                    ns = asyncio.run(routes[("POST", "/v1/chat/completions")](FakeReq({
                        "model": "qwen36-35b",
                        "messages": [{"role": "user", "content": "What is MLX on Apple Silicon?"}],
                        "thinking": True,
                        "web": True,
                    })))
                    assert ns["choices"][0]["message"]["reasoning_content"] == "Checking the facts carefully."
                    assert ns["nvspool_sources"][0]["url"] == "https://example.org/mlx"
                    assert ns["nvspool_queries"] == ["mlx apple silicon release"]
                    assert ns["nvspool_stats"]["prefill_tok_s"] == 320.5 and ns["nvspool_stats"]["decode_tok_s"] == 18.4
            finally:
                w.submit(None)
                w.join(timeout=2)
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def _test_context_length():
    from nvspool import chat as chat_mod
    from nvspool import serve as serve_mod
    from nvspool.profile import resolve, validate_context

    # 1. Profile defaults (64K across all profiles) and --context override
    for name in ("qwen36-35b", "gemma4-26b", "glm47-flash"):
        assert resolve(name).context == 65536, (name, resolve(name).context)
    assert resolve("qwen36-35b", context=131072).context == 131072
    assert resolve("gemma4-26b", context=262144).context == 262144

    # 2. Strict validation (rejects 0, negative, booleans, strings, floats)
    for bad in (0, -1, -32768, True, False, "65536", 65536.0):
        try:
            validate_context(bad)
            raise AssertionError(f"expected ValueError for {bad!r}")
        except ValueError:
            pass
        try:
            resolve("qwen36-35b", context=bad)
            raise AssertionError(f"expected ValueError from resolve for {bad!r}")
        except ValueError:
            pass

    # 3. Engine.complete enforces p.context and Engine.set_context raises it live with zero reload
    class Tok10:
        chat_template = ""
        tool_call_start = None
        tool_call_end = None
        tool_parser = None
        class _D:
            text = "ok"
            def reset(self): self.text = ""
            def add_token(self, _): self.text += "ok"
            def finalize(self): pass
        detokenizer = _D()
        def get_vocab(self): return {}
        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True, **kw):
            return list(range(10)) if add_generation_prompt else list(range(8))

    class Sess10:
        prefix = None
        def generate(self, ids, max_new, on_token=None, **kw):
            if on_token:
                on_token([1])
            return [1], {"reused_tokens": 0, "prefilled_tokens": len(ids), "prefill_seconds": 0.01,
                         "prefill_tok_s": 1000.0, "time_to_first_token": 0.01, "decode_tok_s": 50.0, "stopped": False}

    eng = Engine.__new__(Engine)
    eng.p = Profile(name="qwen36-35b", packed="/tmp/x", strategies=("exact", "top4"), context=8)
    eng.tok = Tok10()
    eng.strategy = "top4"
    eng.session = Sess10()
    eng.rt = type("RT", (), {
        "policy": type("P", (), {"set_strategy": lambda self, s: None})(),
        "prefetch_k": 0, "store": type("S", (), {"ledger": []})(),
        "request_stats": lambda self: {
            "mb_per_reply_token": 0.0, "bytes_prompt": 0.0,
            "waiting_layers_per_token": 0.0, "picks_missing_share": 0.0, "peak_pool": 0,
        },
    })()
    eng._text_setup()
    eng.last = None
    eng.requests = 0
    eng.started = 0.0

    try:
        eng.complete([{"role": "user", "content": "hi"}])
        raise AssertionError("prompt of 10 tokens should fail with context=8")
    except ValueError as err:
        assert "context limit is 8" in str(err), err

    eng.set_context(16)
    res = eng.complete([{"role": "user", "content": "hi"}])
    assert res["content"] == "ok" and res["usage"]["prompt_tokens"] == 10
    assert "context 16" in chat_mod.format_stats({"model": "qwen36-35b:top4", "cap": 71, "path": "C",
                                                  "context": 16, "phys_footprint_gb": 5.0,
                                                  "peak_phys_footprint_gb": 5.0, "mx_active_gb": 4.0})

    # 4. Wrapper mode + live switching + live context update via POST /v1/models/load (zero reload)
    events = []
    cat = {
        "qwen36-35b": {"name": "qwen36-35b", "store": "/tmp/q", "storage": "fast",
                       "default_strategy": "top4", "strategies": ["exact", "top4"],
                       "model_names": ["qwen36-35b:top4", "qwen36-35b:exact"],
                       "ram_gb": 10, "tiers": [10, 15], "size_gb": 20.4},
        "gemma4-26b": {"name": "gemma4-26b", "store": "/tmp/g", "storage": "fast",
                       "default_strategy": "top4", "strategies": ["exact", "top4"],
                       "model_names": ["gemma4-26b:top4", "gemma4-26b:exact"],
                       "ram_gb": 10, "tiers": [6, 8, 10], "size_gb": 15.3},
    }

    class CtxFakeEngine:
        def __init__(self, name, strategy, context=131072):
            self.p = Profile(name=name, packed=cat[name]["store"], strategy=strategy,
                             strategies=tuple(cat[name]["strategies"]), ram_gb=10, context=context)
            self.strategy = strategy
            self.started = 100
            self.tool_parser = None
            self.tok = type("T", (), {"tool_parser": None})()
            events.append(f"open:{name}:{context}")

        def set_strategy(self, s):
            self.strategy = s

        def set_context(self, ctx):
            self.p.context = validate_context(ctx)
            events.append(f"ctx:{self.p.name}:{self.p.context}")

        def status(self):
            return {"model": f"{self.p.name}:{self.strategy}", "name": self.p.name,
                    "strategy": self.strategy, "ram_gb": 10, "cap": 71, "path": "C",
                    "context": self.p.context, "requests": 0, "uptime_s": 1.0,
                    "phys_footprint_gb": 5.0, "peak_phys_footprint_gb": 5.0,
                    "mx_active_gb": 4.0, "pool_experts": 10, "last_request": None}

        def close(self):
            events.append(f"close:{self.p.name}")

    def open_fn(name, strategy=None, ram_gb=None, context=None):
        return CtxFakeEngine(name, strategy or "top4", context=context or 131072)

    w = Worker(make_engine=None, catalog=cat, open_model=open_fn, default_context=65536)
    w.start()
    w.ready.wait()
    try:
        app = create_app(w)
        routes = {(m, getattr(r, "path", None)): r.endpoint
                  for r in app.routes for m in getattr(r, "methods", ())}

        # Idle wrapper mode reports default_context
        assert routes[("GET", "/stats")]()["context"] == 65536

        # First load inherits default_context=65536
        st1 = asyncio.run(routes[("POST", "/v1/models/load")](FakeReq({"model": "qwen36-35b:top4"})))
        assert st1["context"] == 65536 and events == ["open:qwen36-35b:65536", "ctx:qwen36-35b:65536"], (st1, events)

        # Live context-only update (omitting model) -> zero close/open reload!
        st2 = asyncio.run(routes[("POST", "/v1/models/load")](FakeReq({"context": 98304})))
        assert st2["context"] == 98304 and events[-1] == "ctx:qwen36-35b:98304"
        assert "close:qwen36-35b" not in events, events

        # Switching to gemma4-26b carries over the updated default_context=98304
        st3 = asyncio.run(routes[("POST", "/v1/models/load")](FakeReq({"model": "gemma4-26b:top4"})))
        assert st3["context"] == 98304 and "open:gemma4-26b:98304" in events, (st3, events)

        # Same-model load with explicit context updates in place (zero reload)
        n_before = len(events)
        st4 = asyncio.run(routes[("POST", "/v1/models/load")](FakeReq({"model": "gemma4-26b:top4", "context": 262144})))
        assert st4["context"] == 262144 and events[n_before:] == ["ctx:gemma4-26b:262144"], (st4, events)

        # Invalid context values return HTTP 400
        for bad_ctx in (0, -100, True, "128k"):
            resp = asyncio.run(routes[("POST", "/v1/models/load")](FakeReq({"context": bad_ctx})))
            assert resp.status_code == 400, (bad_ctx, resp.status_code)
    finally:
        w.submit(None)
        w.join(timeout=2)

    # 5. CLI --context rejects non-positive values in both `run` and `serve`
    for fn, argv in (
        (chat_mod.main, ["qwen36-35b", "--context", "0"]),
        (serve_mod.main, ["--lazy", "--context", "-5"]),
    ):
        try:
            fn(argv)
            raise AssertionError(f"expected SystemExit for {argv}")
        except SystemExit as e:
            assert e.code == 2, (argv, e.code)


def _test_webui_invariants():
    assert "http://" not in BASELINE_HTML and "https://" not in BASELINE_HTML
    for needle in (
        "/v1/files/extract", "/v1/web/config", "reasoning_content",
        "nvspool_status", "nvspool_sources", "nvspool_stats", "webDialog", "thinkBtn", "attachBtn",
        "thinkAutoScroll", "chatHistory", "localStorage", "historyList", "bar-right",
        "Prefill:", "Decode:", "contextPreset", "contextCustom",
    ):
        assert needle in BASELINE_HTML, f"missing {needle!r} in BASELINE_HTML"
    # Switching models must retain chat context rather than calling resetConversation()
    sel_block = BASELINE_HTML.split('modelSel.addEventListener("change"', 1)[1].split("unloadBtn.addEventListener", 1)[0]
    assert "resetConversation" not in sel_block, "switching models should retain chat context"


def _test_repl_thinking_and_slug():
    from nvspool import chat as chat_mod
    from nvspool import pull as pull_mod
    from nvspool.profile import Profile

    class FakeReplEngine:
        def __init__(self):
            self.p = Profile(name="qwen4-35b", packed="/tmp/x", strategies=("exact", "top4"),
                             thinking=False, context=8192, cap=35)
            self.strategy = "top4"
            self.calls = []
            self.closed = False

        def complete(self, messages, max_tokens=None, temperature=0.0, thinking=None,
                     on_reasoning=None, on_text=None, **kw):
            self.calls.append((list(messages), thinking, on_reasoning is not None))
            if thinking and on_reasoning is not None:
                on_reasoning("step 1")
            if on_text is not None:
                on_text("hello")
            return {
                "raw_text": "hello",
                "stats": {"completion_tokens": 2, "decode_tok_s": 8.5, "prefilled_tokens": 4,
                          "prompt_tokens": 4, "prefill_seconds": 0.2, "thinking": bool(thinking)},
            }

        def close(self):
            self.closed = True

    eng = FakeReplEngine()
    inputs = iter([
        "first turn",
        "/set thinking on",
        "second turn",
        "/set thinking maybe",
        "/set thinking off",
        "third turn",
        "/bye",
    ])
    written = []
    chat_mod.repl(eng, read=lambda _p: next(inputs), write=written.append)
    out = "".join(written)

    assert "thinking off." in out and "/set thinking <on|off>" in out, out
    assert "thinking on\n" in out and "thinking must be 'on' or 'off'" in out and "thinking off\n" in out, out
    assert "[thinking]\nstep 1\n[answer]\nhello" in out, out
    assert [(t, has_cb) for _, t, has_cb in eng.calls] == [
        (False, False),
        (True, True),
        (False, False),
    ], eng.calls

    # Initial thinking=True override (equivalent to `nvspool run --thinking`)
    eng2 = FakeReplEngine()
    inputs2 = iter(["hi", "/bye"])
    written2 = []
    chat_mod.repl(eng2, read=lambda _p: next(inputs2), write=written2.append, thinking=True)
    out2 = "".join(written2)
    assert "thinking on." in out2 and "[thinking]\nstep 1\n[answer]\nhello" in out2, out2
    assert eng2.calls[0][1] is True and eng2.calls[0][2] is True

    # Pull checkpoint identity slug matches both -4bit and -4bit-text Qwen4 folders
    assert pull_mod._identity_slug("mlx-community/Qwen4-35B-A3B-4bit-text") == "qwen4-35b-a3b"
    assert pull_mod._identity_slug("mlx-community/Qwen4-35B-A3B-4bit") == "qwen4-35b-a3b"


def main():
    _test_reasoning_parser()
    _test_files()
    _test_web_and_server()
    _test_context_length()
    _test_webui_invariants()
    _test_repl_thinking_and_slug()
    print("test_capabilities: all passed")


if __name__ == "__main__":
    main()
