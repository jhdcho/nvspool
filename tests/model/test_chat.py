"""Milestones 4-5 at small size: a tiny random qwen3_next model with the real Qwen3.6
tokenizer (chat template, tool parser), every MoE block pooled under a cap, the
store in memory. No checkpoint weights are read.

    python -m tests.model.test_chat     # needs the Qwen3.6 tokenizer files under $NVSPOOL_HOME
"""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import qwen3_next
from mlx_lm.tokenizer_utils import load as load_tokenizer

from nvspool.profile import model_dir
from nvspool.chat import Engine, repl, split_tool_blocks
from nvspool.profile import Profile, resolve, split_name
from tests.test_sweep import TestRuntime

PACKED = Path(model_dir("models/qwen36-35b"))   # the real model under $NVSPOOL_HOME; parts that need it skip without it
TOOLS = [{"type": "function", "function": {
    "name": "read", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
TOOL_REPLY = ("Let me look.<tool_call>\n<function=read>\n<parameter=path>\na.py\n"
              "</parameter>\n</function>\n</tool_call>")


def tiny_engine(cap=12, chunk=64, strategy="exact"):
    tok = load_tokenizer(PACKED)
    args = qwen3_next.ModelArgs(
        model_type="qwen3_next", hidden_size=128, num_hidden_layers=4, intermediate_size=128,
        num_attention_heads=2, linear_num_value_heads=2, linear_num_key_heads=1, linear_key_head_dim=64,
        linear_value_head_dim=64, linear_conv_kernel_dim=4, num_experts=32, num_experts_per_tok=8,
        decoder_sparse_step=1, shared_expert_intermediate_size=64, mlp_only_layers=[],
        moe_intermediate_size=64, rms_norm_eps=1e-6, vocab_size=248320, num_key_value_heads=1,
        rope_theta=10000.0, partial_rotary_factor=0.25, max_position_embeddings=8192, head_dim=64,
        norm_topk_prob=True, full_attention_interval=2)
    mx.random.seed(5)
    m = qwen3_next.Model(args)
    nn.quantize(m, group_size=64, bits=4,
                class_predicate=lambda p, mod: {"group_size": 64, "bits": 8} if p.endswith("mlp.gate")
                else (hasattr(mod, "to_quantized") and not p.endswith("shared_expert_gate")))
    mx.eval(m.parameters())
    rt = TestRuntime([l.mlp for l in m.model.layers], cap=cap, strategy=strategy, model=m, tokenizer=tok)
    p = Profile(name="tiny", packed="", strategy=strategy, cap=cap, chunk=chunk, context=4096,
                prefix_entries=6, prefix_cache_gb=0.5)
    return Engine(rt, p)


def test_split():
    s, e = "<tool_call>", "</tool_call>"
    assert split_tool_blocks("hello <tool", s, e) == ("hello ", [], False)          # partial marker held back
    assert split_tool_blocks("hello <tool", s, e, final=True) == ("hello <tool", [], False)
    assert split_tool_blocks("a<tool_call>x</tool_call>b", s, e) == ("ab", ["x"], False)
    assert split_tool_blocks("a<tool_call>x", s, e) == ("a", [], True)               # open block hidden
    assert split_tool_blocks("a<tool_call>x", s, e, final=True) == ("a<tool_call>x", [], False)
    assert split_name("qwen36-35b:top4") == ("qwen36-35b", "top4")
    p = resolve("qwen36-35b:top6")
    assert (p.strategy, p.cap, p.chunk, p.context, p.prefill_deterministic) == ("top6", 71, 2048, 65536, True), p
    assert resolve("qwen36-35b").strategy == "top4"
    return "ok"


def test_turns():
    eng = tiny_engine()
    msgs = [{"role": "user", "content": "Count the primes below twenty and explain your method briefly."}]
    r1 = eng.complete(msgs, max_tokens=24)
    s1 = r1["stats"]
    assert s1["reused_tokens"] == 0 and r1["usage"]["completion_tokens"] == len(r1["ids"])
    body = len(eng.tok.apply_chat_template(msgs, add_generation_prompt=False, tokenize=True, enable_thinking=False))
    msgs2 = msgs + [{"role": "assistant", "content": r1["raw_text"]},
                    {"role": "user", "content": "Now do the same below fifty."}]
    r2 = eng.complete(msgs2, max_tokens=24)
    s2 = r2["stats"]
    # at least everything up to the end of the first user message is reused
    assert s2["reused_tokens"] >= body, (s2, body)
    assert s2["reused_tokens"] + s2["prefilled_tokens"] == s2["prompt_tokens"]
    assert s2["peak_pool"] <= eng.p.cap
    # the same turn 2 prompt on a fresh engine (same weights, no prefix cache)
    fresh = tiny_engine()
    fresh.session.prefix = None
    rf = fresh.complete(msgs2, max_tokens=24)
    assert r2["ids"] == rf["ids"], ("turn 2 differs with the prefix cache", r2["ids"], rf["ids"])

    # a third turn, with a strategy switch between requests
    msgs3 = msgs2 + [{"role": "assistant", "content": r2["raw_text"]},
                     {"role": "user", "content": "Thanks."}]
    r3 = eng.complete(msgs3, max_tokens=8, strategy="top4")
    assert eng.strategy == "top4" and r3["stats"]["model"] == "tiny:top4"
    assert r3["stats"]["reused_tokens"] > s2["reused_tokens"]
    assert len(eng.rt.store.ledger) == 0          # ledger cleared after each request
    return {"turn2_prompt": s2["prompt_tokens"], "turn2_reused": s2["reused_tokens"],
            "turn2_prefilled": s2["prefilled_tokens"], "turn1_body": body,
            "turn2_reply_same_as_fresh": r2["ids"] == rf["ids"],
            "turn3_reused": r3["stats"]["reused_tokens"], "turn3_prompt": r3["stats"]["prompt_tokens"]}


def test_stop_and_cancel():
    eng = tiny_engine()
    msgs = [{"role": "user", "content": "Say anything."}]
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] >= 5
    r = eng.complete(msgs, max_tokens=50, stop=cancel)
    assert len(r["ids"]) == 5 and r["finish_reason"] == "stop" and r["stats"]["cancelled"], r["stats"]
    r = eng.complete(msgs, max_tokens=6)
    assert r["finish_reason"] in ("length", "stop") and len(r["ids"]) <= 6
    return "ok"


def fake_generate(eng, text):
    """Replace the model's reply with fixed text, streamed token by token through the real path."""
    ids = eng.tok.encode(text, add_special_tokens=False)
    real = eng.session.generate

    def gen(prompt, max_new, on_token=None, stop=None, **kw):
        eng.rt.begin_request(len(prompt))
        out = []
        for t in ids[:max_new]:
            out.append(t)
            if on_token:
                on_token(out)
            if stop and stop():
                break
        return out, {"reused_tokens": 0, "prefilled_tokens": len(prompt), "prefill_seconds": 0.01,
                     "prefill_tok_s": None, "time_to_first_token": 0.01, "decode_tok_s": None,
                     "stopped": False}
    eng.session.generate = gen
    return real


def test_tool_stream():
    eng = tiny_engine()
    fake_generate(eng, TOOL_REPLY)
    pieces = []
    r = eng.complete([{"role": "user", "content": "Open a.py"}], tools=TOOLS, max_tokens=200,
                     on_text=pieces.append)
    assert "".join(pieces) == "Let me look.", pieces
    assert not any("<tool" in p for p in pieces)
    assert r["finish_reason"] == "tool_calls" and len(r["tool_texts"]) == 1
    assert eng.tok.tool_parser(r["tool_texts"][0], TOOLS) == {"name": "read", "arguments": {"path": "a.py"}}
    return "ok"


def test_repl():
    eng = tiny_engine()
    inputs = iter(["Hello there, who are you?", "/stats", "/set strategy top6", "/set strategy bogus",
                   "And again?", "/clear", "/bye"])
    written = []
    msgs = repl(eng, max_tokens=8, read=lambda prompt: next(inputs), write=written.append)
    out = "".join(written)
    assert "strategy top6" in out and "unknown strategy" in out and "cleared" in out
    assert "last request:" in out and eng.strategy == "top6"
    assert eng.requests == 2 and msgs == []          # /clear emptied the history
    assert eng.last["reused_tokens"] > 0             # the second turn reused the first
    return "ok"


def test_server():
    from fastapi.testclient import TestClient
    from nvspool.serve import Worker, create_app
    holder = {}

    def make():
        e = tiny_engine()
        holder["e"] = e
        return e
    w = Worker(make)
    w.start()
    w.ready.wait()
    assert w.error is None, w.error
    c = TestClient(create_app(w))
    ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
    assert ids == ["tiny:exact", "tiny:top6", "tiny:top4", "tiny:fill71"], ids

    msgs = [{"role": "user", "content": "Hi"}]
    r = c.post("/v1/chat/completions", json={"model": "tiny:top4", "messages": msgs, "max_tokens": 6}).json()
    assert r["object"] == "chat.completion" and r["model"] == "tiny:top4", r
    assert r["usage"]["completion_tokens"] <= 6 and isinstance(r["choices"][0]["message"]["content"], str)

    with c.stream("POST", "/v1/chat/completions", json={
            "model": "tiny", "messages": msgs, "max_tokens": 6, "stream": True,
            "stream_options": {"include_usage": True}}) as s:
        lines = [l for l in s.iter_lines() if l.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(l[6:]) for l in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] <= 6
    assert chunks[-2]["choices"][0]["finish_reason"] in ("stop", "length")

    bad = c.post("/v1/chat/completions", json={"model": "other", "messages": msgs})
    assert bad.status_code == 404
    for field, value in (("temperature", "invalid"), ("max_tokens", [1]), ("stop", [1])):
        bad = c.post("/v1/chat/completions", json={"model": "tiny", "messages": msgs, field: value})
        assert bad.status_code == 400 and bad.json()["error"]["type"] == "invalid_request_error", (field, bad.text)
    img = c.post("/v1/chat/completions", json={"model": "tiny", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": "data:,"}}]}]})
    assert img.status_code == 400 and "vision" in img.json()["error"]["message"]
    st = c.get("/stats").json()
    assert st["last_request"]["model"] == "tiny:exact" and st["busy"] is False

    # tool call, streamed and not (the reply text is fixed; formatting and parsing are real)
    fake_generate(holder["e"], TOOL_REPLY)
    req = {"model": "tiny", "messages": [{"role": "user", "content": "Open a.py"}], "tools": TOOLS}
    r = c.post("/v1/chat/completions", json=req).json()
    m = r["choices"][0]
    assert m["finish_reason"] == "tool_calls" and m["message"]["content"] == "Let me look."
    fn = m["message"]["tool_calls"][0]["function"]
    assert fn["name"] == "read" and json.loads(fn["arguments"]) == {"path": "a.py"}
    with c.stream("POST", "/v1/chat/completions", json={**req, "stream": True}) as s:
        chunks = [json.loads(l[6:]) for l in s.iter_lines() if l.startswith("data: {")]
    text = "".join(ch["choices"][0]["delta"].get("content") or "" for ch in chunks if ch["choices"])
    tcs = [ch["choices"][0]["delta"]["tool_calls"] for ch in chunks if ch["choices"] and "tool_calls" in ch["choices"][0]["delta"]]
    assert text == "Let me look." and tcs[0][0]["index"] == 0 and tcs[0][0]["function"]["name"] == "read"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    # the assistant's tool call and the tool result go back in as a next turn
    follow = req["messages"] + [m["message"], {"role": "tool", "tool_call_id": m["message"]["tool_calls"][0]["id"],
                                                "content": "print(1)"}]
    r = c.post("/v1/chat/completions", json={**req, "messages": follow}).json()
    assert r["choices"][0]["finish_reason"] == "tool_calls"
    w.jobs.put(None)
    return "ok"


def test_stop_strings():
    """A stop string split across tokens never reaches the stream, stop strings end generation
    without a text callback too, and an unfinished hidden block stays hidden."""
    from nvspool.chat import prefetch_for
    eng = tiny_engine()
    msgs = [{"role": "user", "content": "Hi"}]
    text = "hello END world and more words after it"
    fake_generate(eng, text)
    total = len(eng.tok.encode(text, add_special_tokens=False))
    got = []
    r = eng.complete(msgs, max_tokens=100, stop_strings=["END"], on_text=got.append)
    assert "".join(got) == r["content"] == "hello ", (got, r["content"])
    r = eng.complete(msgs, max_tokens=100, stop_strings=["END"])
    assert r["content"] == "hello " and len(r["ids"]) < total and r["finish_reason"] == "stop", r
    eng.hidden = [("<think>", "</think>")]
    fake_generate(eng, "<think>still thinking when the limit hits")
    got = []
    r = eng.complete(msgs, max_tokens=100, on_text=got.append)
    assert r["content"] == "" and "".join(got) == "", (r["content"], got)
    fake_generate(eng, "<think>done</think>The answer.")
    assert eng.complete(msgs, max_tokens=100)["content"] == "The answer."

    p = Profile(name="t", packed="", strategy="top4", path="C", decode_prefetch=4)
    assert prefetch_for(p, "top4") == 4 and prefetch_for(p, "exact") == 4
    assert prefetch_for(p, "fill71") == 0
    p.path = "A"
    assert prefetch_for(p, "top4") == 0
    return "ok"


if __name__ == "__main__":
    if not (PACKED / "tokenizer.json").exists():
        raise SystemExit(f"skipped: needs the Qwen3.6 tokenizer in {PACKED} (set NVSPOOL_HOME)")
    print("split", test_split())
    print("turns", test_turns())
    print("stop", test_stop_and_cancel())
    print("stop strings", test_stop_strings())
    print("tool stream", test_tool_stream())
    print("repl", test_repl())
    print("server", test_server())
    print("OK")
