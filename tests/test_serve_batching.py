"""Tier 3 async HTTP / SSE stress tests for concurrent batching in nvspool.serve.

Tests against real FastAPI + uvicorn + Worker + BatchRunner + a tiny real hybrid
qwen3_5_moe MLX model (zero external checkpoints required):
  1. cap_for_batch & effective_max_batch policy rules
  2. B > 1 auto-disables decode_prefetch in core.py (B == 1 still prefetches)
  3. Simultaneous burst (4 concurrent SSE streams) + exact parity vs B=1
  4. Staggered asynchronous arrivals joining mid-decode
  5. Mid-flight client disconnect (socket abort) without harming peers
  6. Strategy switch (:top4 -> :exact) & /v1/models/unload drain under load
  7. KV / left-padding waste admission gate & max_batch FIFO queue cap

Run with:
    uv run python -m tests.test_serve_batching
"""

import asyncio
import json
import socket
import threading
import time

import mlx.core as mx
import mlx.nn as nn
import uvicorn
from mlx_lm.utils import _get_classes

from nvspool.batch import cap_for_batch, effective_max_batch
from nvspool.chat import Engine
from nvspool.core import Runtime
from nvspool.policy import Policy
from nvspool.pooled import PooledSwitchGLU
from nvspool.profile import Profile
from nvspool.serve import Worker, create_app
from nvspool.session import Session


class _TinyTokenizer:
    """Minimal deterministic tokenizer for synthetic end-to-end HTTP tests."""

    def __init__(self, vocab_size=128):
        self.vocab_size = vocab_size
        self.eos_token_id = 0
        self.eos_token_ids = {0}
        self.chat_template = ""
        self.tool_call_start = None
        self.tool_call_end = None
        self.tool_parser = None
        self._vocab = {f"t{i}": i for i in range(vocab_size)}

    def get_vocab(self):
        return self._vocab

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kw):
        text = " ".join(str(m.get("content", "")) for m in messages)
        # Map words deterministically to token ids in 1..120
        words = text.split() or ["hello"]
        ids = [1 + (sum(ord(c) for c in w) % 119) for w in words]
        if add_generation_prompt:
            ids.append(121)
        return ids

    def decode(self, ids):
        return " ".join(f"w{int(i)}" for i in ids)

    @property
    def detokenizer(self):
        return _TinyDetok(self)


class _TinyDetok:
    def __init__(self, tok):
        self._tok = tok
        self.tokens = []

    def reset(self):
        self.tokens = []

    def add_token(self, t):
        self.tokens.append(int(t))

    def finalize(self):
        pass

    @property
    def text(self):
        return self._tok.decode(self.tokens)


def _make_tiny_engine(strategy="top4", cap=71, step_delay_s=0.0):
    """Build a real tiny hybrid qwen3_5_moe Engine with a lightweight Runtime wrapper."""
    cfg_dict = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 64,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "vocab_size": 128,
            "rms_norm_eps": 1e-6,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 2,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
        },
    }
    ModelCls, ModelArgsCls = _get_classes(cfg_dict)
    mx.random.seed(99)
    base_model = ModelCls(ModelArgsCls.from_dict(cfg_dict))
    mx.eval(base_model.parameters())

    if step_delay_s > 0:
        orig_call = base_model.__call__

        def _slow_call(inputs, cache=None):
            if inputs.shape[1] == 1:
                time.sleep(step_delay_s)
            return orig_call(inputs, cache=cache)

        base_model.__call__ = _slow_call

    tok = _TinyTokenizer(128)

    class _MockStore:
        def __init__(self):
            self.ledger = []
            self.context = (0, "decode", 0)

        def close(self):
            pass

    rt = object.__new__(Runtime)
    rt.model = base_model
    rt.tokenizer = tok
    rt.policy = Policy(strategy, cap=cap, picks=2, experts=8)
    rt.store = _MockStore()
    rt.pooled = {}
    rt.blocks = {}
    rt.man = {"experts": 8, "picks": 2, "moe_layers": [0, 1, 2, 3]}
    rt.path = "C"
    rt.sweep = True
    rt.request = 0
    rt.prompt_len = 0
    rt.pos = 0
    rt.sync_seconds = 0.0
    rt._visit_order = None
    rt._visit_idx = 0
    rt._init_fast(False, 1)
    rt._init_prefetch(0)

    prof = Profile(
        name="tiny-moe",
        strategy=strategy,
        cap=cap,
        path="C",
        ram_gb=10,
        tiers={10: cap},
        strategies=("exact", "top4", "top2"),
        packed="/tmp/tiny-moe",
        context=1024,
        chunk=256,
        attn_budget_mb=0,
        prefill="chunk_major",
        prefix_entries=4,
        prefix_cache_gb=0.1,
    )
    eng = Engine(rt, prof)
    return eng


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _LiveServer:
    def __init__(self, worker):
        self.worker = worker
        self.port = _free_port()
        self.app = create_app(worker)
        self.config = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error")
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.worker.start()
        self.worker.ready.wait(timeout=15)
        assert self.worker.error is None, f"worker failed: {self.worker.error}"
        self.thread.start()
        deadline = time.time() + 10
        while not self.server.started and time.time() < deadline:
            time.sleep(0.02)
        assert self.server.started, "uvicorn failed to start"
        return self

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=5)
        self.worker.jobs.put(None)
        self.worker.join(timeout=5)


async def _http_post_json(port, path, payload):
    body = json.dumps(payload).encode()
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode() + body
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(req)
    await writer.drain()
    raw = await reader.read()
    writer.close()
    await writer.wait_closed()
    head, _, rest = raw.partition(b"\r\n\r\n")
    status = int(head.split(b" ", 2)[1])
    if b"transfer-encoding: chunked" in head.lower():
        rest = _decode_chunked(rest)
    return status, json.loads(rest.decode())


async def _http_get_json(port, path):
    req = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(req)
    await writer.drain()
    raw = await reader.read()
    writer.close()
    await writer.wait_closed()
    head, _, rest = raw.partition(b"\r\n\r\n")
    status = int(head.split(b" ", 2)[1])
    if b"transfer-encoding: chunked" in head.lower():
        rest = _decode_chunked(rest)
    return status, json.loads(rest.decode())


def _decode_chunked(data):
    out = bytearray()
    i = 0
    while i < len(data):
        j = data.find(b"\r\n", i)
        if j < 0:
            break
        n = int(data[i:j].split(b";", 1)[0], 16)
        i = j + 2
        if n == 0:
            break
        out.extend(data[i : i + n])
        i += n + 2
    return bytes(out)


async def _http_stream_sse(port, payload, abort_after_chunks=None):
    body = json.dumps(payload).encode()
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode() + body
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(req)
    await writer.drain()

    # Read HTTP headers
    header_bytes = await reader.readuntil(b"\r\n\r\n")
    status = int(header_bytes.split(b" ", 2)[1])
    assert status == 200, f"SSE status {status}: {header_bytes}"

    chunks = []
    text_parts = []
    done = False
    usage = None
    finish_reason = None
    try:
        while True:
            line = await reader.readline()
            if not line:
                break
            s = line.decode("utf-8", errors="replace").strip()
            if not s.startswith("data: "):
                continue
            data_str = s[6:]
            if data_str == "[DONE]":
                done = True
                break
            obj = json.loads(data_str)
            chunks.append(obj)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    text_parts.append(delta["content"])
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
            if abort_after_chunks is not None and len(chunks) >= abort_after_chunks:
                break
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
    return {
        "chunks": chunks,
        "text": "".join(text_parts),
        "done": done,
        "usage": usage,
        "finish_reason": finish_reason,
    }


def test_policy_helpers():
    assert cap_for_batch(71, 1, host_gb=36) == 71
    assert cap_for_batch(71, 2, host_gb=36) == 95
    assert cap_for_batch(71, 4, host_gb=36) == 119
    assert cap_for_batch(71, 4, host_gb=16) == 71  # 16 GB Mac never bumped
    assert cap_for_batch(71, 4, experts=100, host_gb=36) == 100

    assert effective_max_batch(4, "top4", 71, 8) == 4
    assert effective_max_batch(4, "exact", 71, 8) == 2  # exact capped at 2
    assert effective_max_batch(4, "top4", 20, 8) == 2   # small cap slot guard
    assert effective_max_batch(4, "exact", 20, 8) == 1
    assert effective_max_batch(1, "top4", 71, 8) == 1
    print("  test_policy_helpers: ok")


def test_core_prefetch_disabled_when_b_gt_1():
    """Verify decode_prefetch fires for B=1 and is auto-bypassed for B>1."""
    E, k, D = 16, 4, 32
    mx.random.seed(5)

    class ToyMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.top_k = k
            self.norm_topk_prob = True
            self.gate = nn.Linear(D, E, bias=False)
            self.shared_expert = nn.Linear(D, D, bias=False)
            self.shared_expert_gate = nn.Linear(D, 1, bias=False)

    class DummyStock:
        activation = staticmethod(lambda x, g: nn.silu(g) * x)
        gate_proj = {}

    all_w = {}
    for e in range(E):
        w_up, s_up, b_up = mx.quantize(mx.random.normal((D, D)).astype(mx.float16), group_size=32, bits=4)
        w_gt, s_gt, b_gt = mx.quantize(mx.random.normal((D, D)).astype(mx.float16), group_size=32, bits=4)
        w_dn, s_dn, b_dn = mx.quantize(mx.random.normal((D, D)).astype(mx.float16), group_size=32, bits=4)
        all_w[e] = {
            "up_proj.weight": w_up, "up_proj.scales": s_up, "up_proj.biases": b_up,
            "gate_proj.weight": w_gt, "gate_proj.scales": s_gt, "gate_proj.biases": b_gt,
            "down_proj.weight": w_dn, "down_proj.scales": s_dn, "down_proj.biases": b_dn,
        }
    mx.eval(all_w)

    class MockStore:
        def __init__(self):
            self.ledger = []
            self.context = (0, "decode", 0)
            self.submitted = 0

        def fetch_lazy(self, layer, ids):
            return {int(e): all_w[int(e)] for e in ids}

        def submit(self, layer, ids):
            self.submitted += 1
            from concurrent.futures import Future
            f = Future()
            f.set_result(({int(e): all_w[int(e)] for e in ids}, 0.0001))
            return f

        def wrap_prefetch(self, layer, ids, results, read_s):
            return results

    def run_two_layers(B):
        b0, b1 = ToyMoE(), ToyMoE()
        mx.eval(b0.parameters(), b1.parameters())
        rt = object.__new__(Runtime)
        rt.adapter = __import__("nvspool.adapters", fromlist=["get"]).get("qwen_softmax")
        rt.policy = Policy("top4", cap=16, picks=k, experts=E)
        rt.store = MockStore()
        rt.pooled = {
            0: PooledSwitchGLU(DummyStock(), {"layer": 0, "experts": E}, bits=4, group_size=32, cap=16, path="C"),
            1: PooledSwitchGLU(DummyStock(), {"layer": 1, "experts": E}, bits=4, group_size=32, cap=16, path="C"),
        }
        rt.blocks = {0: b0, 1: b1}
        rt.man = {"experts": E, "picks": k, "moe_layers": [0, 1]}
        rt.path = "C"
        rt.sweep = True
        rt.request = 0
        rt.sync_seconds = 0.0
        rt._visit_order = None
        rt._visit_idx = 0
        rt._init_fast(True, 1)
        rt._init_prefetch(4)
        b0._pooled_layer = 0
        b1._pooled_layer = 1
        rt.begin_request(prompt_len=1)
        rt.begin_token(pos=1, batch_size=B)
        x = mx.random.normal((B, 1, D)).astype(mx.float16)
        h = rt.block_call(b0, x)
        y = rt.block_call(b1, h)
        rt.end_token()
        mx.eval(y)
        return rt.prefetch_stats["issued"], rt.store.submitted

    issued_b1, sub_b1 = run_two_layers(1)
    issued_b4, sub_b4 = run_two_layers(4)
    assert issued_b1 > 0 and sub_b1 == 1, f"B=1 should prefetch, got {issued_b1}/{sub_b1}"
    assert issued_b4 == 0 and sub_b4 == 0, f"B=4 must auto-disable prefetch, got {issued_b4}/{sub_b4}"
    print(f"  test_core_prefetch_disabled_when_b_gt_1: ok (B=1 issued={issued_b1}, B=4 issued={issued_b4})")


async def _run_http_stress_tests():
    # 1. Compute reference B=1 outputs (max_batch=1)
    prompts = [
        "alpha beta gamma delta",
        "one two three four five six",
        "red green blue yellow purple orange",
        "cat dog bird fish horse sheep goat",
    ]
    max_toks = [12, 16, 10, 14]

    ref_texts = []
    ref_counts = []
    w1 = Worker(make_engine=lambda: _make_tiny_engine("top4", cap=71), max_batch=1)
    with _LiveServer(w1) as srv:
        for p, mt in zip(prompts, max_toks):
            res = await _http_stream_sse(srv.port, {
                "model": "tiny-moe:top4",
                "messages": [{"role": "user", "content": p}],
                "max_tokens": mt,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            })
            assert res["done"] and res["usage"] is not None
            ref_texts.append(res["text"])
            ref_counts.append(res["usage"]["completion_tokens"])

    # 2. Simultaneous burst (4 concurrent SSE streams) + Staggered + Mid-flight disconnect + Strategy/Unload drain
    w4 = Worker(
        make_engine=lambda: _make_tiny_engine("top4", cap=71, step_delay_s=0.015),
        open_model=lambda name, **kw: _make_tiny_engine(kw.get("strategy") or "top4", cap=71, step_delay_s=0.015),
        max_batch=4,
    )
    with _LiveServer(w4) as srv:
        # 2a. Simultaneous burst B=4
        burst = await asyncio.gather(*[
            _http_stream_sse(srv.port, {
                "model": "tiny-moe:top4",
                "messages": [{"role": "user", "content": p}],
                "max_tokens": mt,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            })
            for p, mt in zip(prompts, max_toks)
        ])
        for i, res in enumerate(burst):
            assert res["done"], f"burst[{i}] missing [DONE]"
            assert res["text"] == ref_texts[i], f"burst[{i}] mismatch: {res['text']!r} != {ref_texts[i]!r}"
            assert res["usage"]["completion_tokens"] == ref_counts[i]
            stages = [c["nvspool_status"]["stage"] for c in res["chunks"] if c.get("nvspool_status")]
            assert "prefill" in stages, f"burst[{i}] missing prefill status event: {stages}"
        assert w4.batch_runner.peak_batch >= 2, f"expected concurrent batching, peak_batch={w4.batch_runner.peak_batch}"
        _, st = await _http_get_json(srv.port, "/stats")
        assert st["active_batch"] == 0 and st["max_batch"] == 4
        print(f"  HTTP simultaneous burst B=4: ok (peak_batch={w4.batch_runner.peak_batch}, 4/4 exact parity)")

        # 2b. Staggered asynchronous arrivals (0ms, 30ms, 60ms)
        async def delayed_stream(delay_s, idx):
            if delay_s:
                await asyncio.sleep(delay_s)
            return await _http_stream_sse(srv.port, {
                "model": "tiny-moe:top4",
                "messages": [{"role": "user", "content": prompts[idx]}],
                "max_tokens": max_toks[idx],
                "temperature": 0.0,
                "stream": True,
            })

        stag = await asyncio.gather(
            delayed_stream(0.0, 0),
            delayed_stream(0.03, 1),
            delayed_stream(0.06, 2),
        )
        for i, res in enumerate(stag):
            assert res["done"]
            assert res["text"] == ref_texts[i], f"staggered[{i}] mismatch"
        print("  HTTP staggered arrivals: ok (3/3 exact parity)")

        # 2c. Mid-flight client disconnect (abort stream 1 after 2 chunks; streams 0 & 2 finish intact)
        disc_tasks = [
            _http_stream_sse(srv.port, {
                "model": "tiny-moe:top4",
                "messages": [{"role": "user", "content": prompts[0]}],
                "max_tokens": 18,
                "temperature": 0.0,
                "stream": True,
            }),
            _http_stream_sse(srv.port, {
                "model": "tiny-moe:top4",
                "messages": [{"role": "user", "content": prompts[1]}],
                "max_tokens": 30,
                "temperature": 0.0,
                "stream": True,
            }, abort_after_chunks=2),
            _http_stream_sse(srv.port, {
                "model": "tiny-moe:top4",
                "messages": [{"role": "user", "content": prompts[2]}],
                "max_tokens": 18,
                "temperature": 0.0,
                "stream": True,
            }),
        ]
        r0, r1, r2 = await asyncio.gather(*disc_tasks)
        assert r0["done"] and len(r0["text"]) > 0
        assert not r1["done"] and len(r1["chunks"]) == 2
        assert r2["done"] and len(r2["text"]) > 0
        await asyncio.sleep(0.05)
        _, st = await _http_get_json(srv.port, "/stats")
        assert st["active_batch"] == 0, f"active_batch leaked: {st['active_batch']}"
        print("  HTTP mid-flight disconnect: ok (aborted slot filtered, peers intact)")

        # 2d. Strategy switch (:top4 -> :exact) + /v1/models/unload drain under load
        async def fire_switch_and_unload():
            await asyncio.sleep(0.02)
            st_ex, res_ex = await _http_post_json(srv.port, "/v1/chat/completions", {
                "model": "tiny-moe:exact",
                "messages": [{"role": "user", "content": prompts[0]}],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": False,
            })
            assert st_ex == 200 and res_ex["model"] == "tiny-moe:exact"
            st_un, res_un = await _http_post_json(srv.port, "/v1/models/unload", {})
            assert st_un == 200 and res_un["model"] is None
            return res_ex

        t_top4_a = _http_stream_sse(srv.port, {
            "model": "tiny-moe:top4",
            "messages": [{"role": "user", "content": prompts[0]}],
            "max_tokens": max_toks[0],
            "temperature": 0.0,
            "stream": True,
        })
        t_top4_b = _http_stream_sse(srv.port, {
            "model": "tiny-moe:top4",
            "messages": [{"role": "user", "content": prompts[1]}],
            "max_tokens": max_toks[1],
            "temperature": 0.0,
            "stream": True,
        })
        ra, rb, rex = await asyncio.gather(t_top4_a, t_top4_b, fire_switch_and_unload())
        assert ra["done"] and ra["text"] == ref_texts[0]
        assert rb["done"] and rb["text"] == ref_texts[1]
        assert rex["choices"][0]["message"]["content"]
        _, st = await _http_get_json(srv.port, "/stats")
        assert st["model"] is None and st["active_batch"] == 0
        print("  HTTP strategy switch & unload drain: ok (drained cleanly before switch/unload)")

    # 3. Padding-waste admission gate + max_batch=2 FIFO queue cap
    w_pad = Worker(
        make_engine=lambda: _make_tiny_engine("top4", cap=71, step_delay_s=0.015),
        max_batch=2,
        max_pad_waste_mb=0.004,  # allows <=16 tok slack (after decode_burst=8), rejects 38-tok mismatch (~9.5 KiB)
    )
    with _LiveServer(w_pad) as srv:
        short_p = "alpha beta"
        long_p = " ".join(f"tok{i}" for i in range(40))
        res_pair = await asyncio.gather(
            _http_stream_sse(srv.port, {"model": "tiny-moe:top4", "messages": [{"role": "user", "content": long_p}], "max_tokens": 8, "stream": True}),
            _http_stream_sse(srv.port, {"model": "tiny-moe:top4", "messages": [{"role": "user", "content": short_p}], "max_tokens": 8, "stream": True}),
        )
        assert all(r["done"] for r in res_pair)
        assert w_pad.batch_runner.peak_batch == 1, f"padding gate should have serialized mismatched lengths, got peak={w_pad.batch_runner.peak_batch}"

        # Now send 4 equal-length requests: zero padding waste -> should batch to max_batch=2
        eq_res = await asyncio.gather(*[
            _http_stream_sse(srv.port, {"model": "tiny-moe:top4", "messages": [{"role": "user", "content": "one two three four"}], "max_tokens": 20, "stream": True})
            for _ in range(4)
        ])
        assert all(r["done"] for r in eq_res)
        assert w_pad.batch_runner.peak_batch == 2, f"equal lengths should batch to max_batch=2, got peak={w_pad.batch_runner.peak_batch}"
        print("  HTTP padding-waste gate & max_batch=2 queue cap: ok")

    # 4. Paced admission + resumable sliced prefill + quick-prompt fast-track
    w_paced = Worker(
        make_engine=lambda: _make_tiny_engine("top4", cap=71, step_delay_s=0.008),
        max_batch=4,
    )
    w_paced.batch_runner.decode_burst = 4
    w_paced.batch_runner.prefill_slice = 8
    w_paced.batch_runner.quick_prompt_max = 10
    long_30 = " ".join(f"tok{i}" for i in range(30))
    quick_4 = "alpha beta gamma"

    # Compute B=1 references for long_30 and quick_4
    ref_long_quick = {}
    w_ref = Worker(make_engine=lambda: _make_tiny_engine("top4", cap=71), max_batch=1)
    with _LiveServer(w_ref) as srv:
        for key, prompt_txt in [("long", long_30), ("quick", quick_4)]:
            r = await _http_stream_sse(srv.port, {
                "model": "tiny-moe:top4",
                "messages": [{"role": "user", "content": prompt_txt}],
                "max_tokens": 12,
                "temperature": 0.0,
                "stream": True,
            })
            assert r["done"]
            ref_long_quick[key] = r["text"]

    with _LiveServer(w_paced) as srv:
        # Start Chat 1 decoding (max_tokens=28), then submit long_30 (31 tok -> 4 slices of 8!)
        # and quick_4 (4 tok <= 10 -> fast-tracked ahead of long_30's slices!)
        async def timed_stream(prompt_txt, max_tok, delay_s):
            if delay_s:
                await asyncio.sleep(delay_s)
            t0 = time.perf_counter()
            r = await _http_stream_sse(srv.port, {
                "model": "tiny-moe:top4",
                "messages": [{"role": "user", "content": prompt_txt}],
                "max_tokens": max_tok,
                "temperature": 0.0,
                "stream": True,
            })
            r["done_t"] = time.perf_counter() - t0
            return r

        r_c1, r_long, r_quick = await asyncio.gather(
            timed_stream(prompts[0], 28, 0.0),
            timed_stream(long_30, 12, 0.01),
            timed_stream(quick_4, 12, 0.02),
        )
        assert r_c1["done"] and r_long["done"] and r_quick["done"]
        assert r_long["text"] == ref_long_quick["long"], f"sliced long parity mismatch: {r_long['text']!r} != {ref_long_quick['long']!r}"
        assert r_quick["text"] == ref_long_quick["quick"], f"fast-track quick parity mismatch"
        long_details = [c["nvspool_status"]["detail"] for c in r_long["chunks"] if c.get("nvspool_status")]
        assert any("%)" in d for d in long_details), f"expected sliced % progress status on long prompt, got {long_details}"
        assert w_paced.batch_runner.peak_batch >= 2
        print(f"  HTTP paced + sliced prefill + quick fast-track: ok (peak_batch={w_paced.batch_runner.peak_batch}, slices={sum('%)' in d for d in long_details)}, exact parity)")


def test_mid_prefill_cancellation():
    """Session.prefill must abort cleanly on stop() between chunks without polluting prefix cache."""
    from nvspool.session import PrefillCancelled

    eng = _make_tiny_engine("top4", cap=71)
    eng.session.chunk = 4
    calls = {"n": 0}

    def stop_on_second_check():
        calls["n"] += 1
        return calls["n"] >= 3

    raised = False
    try:
        eng.session.prefill(list(range(1, 30)), stop=stop_on_second_check)
    except PrefillCancelled:
        raised = True
    assert raised, "expected PrefillCancelled mid-prefill"
    assert eng.session.prefix.nbytes == 0, "cancelled prefill must not pollute prefix cache"
    print(f"  test_mid_prefill_cancellation: ok (aborted after {calls['n']} stop checks)")


def main():
    test_policy_helpers()
    test_core_prefetch_disabled_when_b_gt_1()
    test_mid_prefill_cancellation()
    asyncio.run(_run_http_stress_tests())
    print("test_serve_batching: all passed")


if __name__ == "__main__":
    main()
