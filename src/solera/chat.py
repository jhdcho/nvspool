"""The chat engine and the terminal chat.

    python -m solera run qwen36-35b[:strategy] [--cap N | --ram-gb G] [--path A|B|C] [--max-tokens N] [--temp T]

In the chat: /set strategy top6, /stats, /clear, /bye.

`Engine` is shared with the server (src/solera/serve.py): it renders messages with the
model's chat template (thinking off, as in every experiment), prefills through
`Session` (chunked sweep, prefix reuse), decodes under the chosen strategy, streams
text with tool-call blocks held back, and parses tool calls with mlx-lm's own parser.

Prefix reuse per turn: the cache is stored twice per request, at the end of the last
message (before the generation prompt) and after the reply. A next turn whose template
renders the reply exactly as generated reuses everything; one that renders it
differently (Qwen3.6 drops the empty think block of earlier plain-text turns) still
reuses all but the last reply and the new message.
"""

import argparse
import json
import sys
import time

import mlx.core as mx

from solera.profile import STRATEGIES, resolve
from solera.session import Session
from solera.sysmem import rusage


class ImageContent(ValueError):
    pass


def normalize_messages(messages):
    """OpenAI messages -> what the chat template expects (text only, arguments as dicts)."""
    out = []
    for m in messages:
        m = dict(m)
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for f in c:
                kind = f.get("type")
                if kind in ("text", "input_text"):
                    parts.append(f.get("text", ""))
                elif kind in ("image_url", "input_image", "image"):
                    raise ImageContent("this runtime has no vision tower; image content is not supported")
                else:
                    raise ValueError(f"unsupported content part {kind!r}")
            m["content"] = "".join(parts)
        elif c is None:
            m["content"] = ""
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                f = tc.get("function", {})
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"]) if f["arguments"].strip() else {}
                    except json.JSONDecodeError:
                        pass
                calls.append(tc)
            m["tool_calls"] = calls
        out.append(m)
    return out


def split_tool_blocks(text, start, end, final=False):
    """-> (visible text, complete tool-call bodies, an unfinished block is open).
    While streaming, a trailing partial `start` marker is held back too."""
    visible, calls, i = [], [], 0
    while True:
        j = text.find(start, i)
        if j < 0:
            break
        visible.append(text[i:j])
        k = text.find(end, j + len(start))
        if k < 0:
            if final:          # cut off inside a block: give it back as text
                visible.append(text[j:])
            return "".join(visible), calls, not final
        calls.append(text[j + len(start):k])
        i = k + len(end)
    tail = text[i:]
    hold = 0
    if not final:
        for n in range(min(len(start) - 1, len(tail)), 0, -1):
            if start.startswith(tail[-n:]):
                hold = n
                break
    visible.append(tail[:len(tail) - hold])
    return "".join(visible), calls, False


# Reasoning blocks some chat templates leave for the model to write. Gemma 4 adds the empty
# thought block itself on normal turns but not after a tool result, so the model writes
# `<|channel>thought\n<channel|>` into the reply. Hidden from the reply text like tool blocks
# (raw_text keeps them; the template strips them from history).
HIDDEN_BLOCKS = (("<|channel>", "<channel|>"),)


class Engine:
    """One model, one request at a time."""

    def __init__(self, rt, profile):
        self.rt, self.p, self.tok = rt, profile, rt.tokenizer
        # Every product (run, serve, the web page) builds an Engine, so the prefill attention
        # bound is set here once, from the profile (attn_budget_mb; 0 = stock).
        from solera import attention
        attention.install(profile.attn_budget_mb)
        kw = dict(chunk=profile.chunk, prefix_entries=profile.prefix_entries,
                  prefix_bytes=int(profile.prefix_cache_gb * 2**30))
        if profile.prefill == "layer_major":
            from solera.layermajor import LayerMajorSession
            self.session = LayerMajorSession(rt, overlap=profile.prefill_overlap,
                                             prefetch_min=profile.prefetch_min,
                                             deterministic=profile.prefill_deterministic, **kw)
        elif profile.prefill == "chunk_major":
            self.session = Session(rt, **kw)
        else:
            raise ValueError(f"prefill must be layer_major or chunk_major, not {profile.prefill!r}")
        self.strategy = profile.strategy
        rt.policy.set_strategy(self.strategy)
        vocab = self.tok.get_vocab()
        self.hidden = [(a, b) for a, b in HIDDEN_BLOCKS if a in vocab and b in vocab]
        self.last = None
        self.requests = 0
        self.started = time.time()

    def set_strategy(self, s):
        if s not in self.p.strategies:
            raise ValueError(f"unknown strategy {s!r}; use one of {', '.join(self.p.strategies)}")
        if s == "exact" and self.strategy != "exact":
            # Lossy strategies produce prompt+reply KV states with substituted experts; clear prefix
            # cache when entering exact so continuations never reuse approximate KV states.
            self.session.clear_prefix()
        self.rt.policy.set_strategy(s)     # safe between requests: the pool does not depend on it
        k = prefetch_for(self.p, s)
        if k != self.rt.prefetch_k:          # e.g. off for fill71, back on for top4
            self.rt._init_prefetch(k)
        self.strategy = s

    def render(self, messages, tools=None):
        msgs = normalize_messages(messages)
        kw = {"tools": tools} if tools else {}
        full = list(self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                 enable_thinking=self.p.thinking, **kw))
        try:
            body = list(self.tok.apply_chat_template(msgs, add_generation_prompt=False, tokenize=True,
                                                     enable_thinking=self.p.thinking, **kw))
        except Exception:
            body = []
        snap = len(body) if 0 < len(body) < len(full) and full[:len(body)] == body else None
        return full, snap

    def complete(self, messages, tools=None, strategy=None, max_tokens=None, temperature=0.0,
                 top_p=1.0, seed=0, on_text=None, stop=None, stop_strings=None):
        if strategy and strategy != self.strategy:
            self.set_strategy(strategy)
        ids, snap = self.render(messages, tools)
        room = self.p.context - len(ids)
        if room <= 0:
            raise ValueError(f"prompt is {len(ids)} tokens; the context limit is {self.p.context}")
        max_new = min(max_tokens or room, room)
        sampler = None
        if temperature and temperature > 0:
            from mlx_lm.sample_utils import make_sampler
            sampler = make_sampler(temp=float(temperature), top_p=float(top_p or 1.0))
        detok = self.tok.detokenizer
        detok.reset()
        start, end = self.tok.tool_call_start, self.tok.tool_call_end
        state = {"sent": "", "hit_stop": False}

        def text_now(final=False):
            t = detok.text
            stops = [s for s in (stop_strings or []) if s]
            if stops:
                cut = [t.find(s) for s in stops if s in t]
                if cut:
                    t, state["hit_stop"] = t[:min(cut)], True
            fin = final or state["hit_stop"]
            shown = t
            if stops and not fin:
                # hold back a tail that may be the start of a stop string still arriving
                hold = max((n for s in stops for n in range(min(len(s) - 1, len(t)), 0, -1)
                            if s.startswith(t[-n:])), default=0)
                shown = t[:len(t) - hold]
            vis, calls, open_ = split_tool_blocks(shown, start, end, final=fin) if start else (shown, [], False)
            for hs, he in self.hidden:
                kept, _, unfinished = split_tool_blocks(vis, hs, he)
                # a reasoning block cut off by the token limit or a stop stays hidden (unlike an
                # unfinished tool call, which is given back as text)
                vis = kept if (unfinished or not fin) else split_tool_blocks(vis, hs, he, final=True)[0]
            return vis, calls, open_, t

        def on_token(out):
            detok.add_token(out[-1])
            if on_text or stop_strings:            # stop strings are checked on every token
                vis = text_now()[0]
                if on_text and len(vis) > len(state["sent"]):
                    on_text(vis[len(state["sent"]):])
                    state["sent"] = vis

        def should_stop():
            return state["hit_stop"] or bool(stop and stop())

        mx.random.seed(int(seed or 0))
        out, st = self.session.generate(ids, max_new, sampler=sampler, seed=seed or 0, on_token=on_token,
                                        stop=should_stop, snapshot_at=snap)
        detok.finalize()
        content, raw_calls, _, raw = text_now(final=True)
        if on_text and len(content) > len(state["sent"]) and content.startswith(state["sent"]):
            on_text(content[len(state["sent"]):])
        stats = self.rt.request_stats()
        del self.rt.store.ledger[:]          # keep a long-running server's ledger bounded
        if raw_calls:
            finish = "tool_calls"
        elif len(out) >= max_new and not st["stopped"]:
            finish = "length"
        else:
            finish = "stop"
        fp = rusage()
        self.requests += 1
        self.last = {
            "model": f"{self.p.name}:{self.strategy}", "strategy": self.strategy, "cap": self.p.cap,
            "path": self.p.path, "finished": time.time(), "finish_reason": finish,
            "cancelled": bool(stop and stop()),
            "prompt_tokens": len(ids), "reused_tokens": st["reused_tokens"], "prefilled_tokens": st["prefilled_tokens"],
            "completion_tokens": len(out), "prefill_seconds": st["prefill_seconds"], "prefill_tok_s": st["prefill_tok_s"],
            "time_to_first_token": st["time_to_first_token"], "decode_tok_s": st["decode_tok_s"],
            "mb_per_reply_token": stats["mb_per_reply_token"], "mb_prompt": stats["bytes_prompt"] / 1e6,
            "waiting_layers_per_token": stats["waiting_layers_per_token"],
            "picks_missing_share": stats["picks_missing_share"], "peak_pool": stats["peak_pool"],
            "phys_footprint_gb": fp["phys_footprint"] / 1e9, "peak_phys_footprint_gb": fp["peak_phys_footprint"] / 1e9,
            "mx_active_gb": mx.get_active_memory() / 1e9,
            "prefix_cache_gb": (self.session.prefix.nbytes / 1e9) if self.session.prefix is not None else 0.0,
        }
        return {"ids": out, "raw_text": raw, "content": content, "tool_texts": raw_calls,
                "finish_reason": finish, "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out),
                                                   "total_tokens": len(ids) + len(out)},
                "stats": self.last}

    def status(self):
        fp = rusage()
        return {"model": f"{self.p.name}:{self.strategy}", "strategy": self.strategy, "cap": self.p.cap,
                "path": self.p.path, "context": self.p.context, "requests": self.requests,
                "uptime_s": time.time() - self.started,
                "phys_footprint_gb": fp["phys_footprint"] / 1e9, "peak_phys_footprint_gb": fp["peak_phys_footprint"] / 1e9,
                "mx_active_gb": mx.get_active_memory() / 1e9,
                "pool_experts": sum(len(L.resident) for L in self.rt.policy.layers.values()),
                "last_request": self.last}


def format_stats(s):
    """One block of text for /stats and `ps`."""
    lines = [f"model {s['model']}  cap {s['cap']}  path {s['path']}  requests {s.get('requests', '-')}",
             f"memory {s['phys_footprint_gb']:.2f} GB in use (peak {s['peak_phys_footprint_gb']:.2f} GB), "
             f"MLX {s['mx_active_gb']:.2f} GB, pool {s.get('pool_experts', '-')} experts"]
    r = s.get("last_request")
    if r:
        dec = f"{r['decode_tok_s']:.1f}" if r["decode_tok_s"] else "-"
        lines.append(f"last request: {r['prompt_tokens']} prompt tokens ({r['reused_tokens']} reused, "
                     f"{r['prefilled_tokens']} prefilled in {r['prefill_seconds']:.1f} s), "
                     f"{r['completion_tokens']} reply tokens at {dec} tok/s, "
                     f"{r['mb_per_reply_token']:.1f} MB read per reply token, "
                     f"{r['waiting_layers_per_token']:.1f} waiting layers per token, finish {r['finish_reason']}")
    else:
        lines.append("no request yet")
    return "\n".join(lines)


HELP = "/set strategy <exact|top6|top4|fill71>   /stats   /clear   /bye"


def repl(engine, max_tokens=None, temp=0.0, read=input, write=None):
    """The terminal chat loop. `read`/`write` are swappable for tests."""
    write = write or (lambda s: (sys.stdout.write(s), sys.stdout.flush()))
    messages = []
    write(f"{engine.p.name}:{engine.strategy}, cap {engine.p.cap}. {HELP}\n")
    while True:
        try:
            line = read(">>> ")
        except (EOFError, KeyboardInterrupt):
            write("\n")
            return messages
        cmd = line.strip()
        if not cmd:
            continue
        if cmd in ("/bye", "/exit", "/quit"):
            return messages
        if cmd == "/clear":
            messages = []
            write("cleared (the expert pool and the prefix cache are kept)\n")
            continue
        if cmd == "/stats":
            write(format_stats(engine.status()) + "\n")
            continue
        if cmd.startswith("/set"):
            parts = cmd.split()
            if len(parts) == 3 and parts[1] == "strategy":
                try:
                    engine.set_strategy(parts[2])
                    write(f"strategy {parts[2]}\n")
                except ValueError as e:
                    write(f"{e}\n")
            else:
                write(HELP + "\n")
            continue
        if cmd.startswith("/"):
            write(HELP + "\n")
            continue
        messages.append({"role": "user", "content": line})
        try:
            r = engine.complete(messages, max_tokens=max_tokens, temperature=temp, on_text=write)
        except KeyboardInterrupt:
            messages.pop()
            write("\n[stopped]\n")
            continue
        messages.append({"role": "assistant", "content": r["raw_text"]})
        s = r["stats"]
        dec = f"{s['decode_tok_s']:.1f}" if s["decode_tok_s"] else "-"
        write(f"\n[{s['completion_tokens']} tokens, {dec} tok/s, prefilled {s['prefilled_tokens']} "
              f"of {s['prompt_tokens']} in {s['prefill_seconds']:.1f} s]\n")


def prefetch_for(profile, strategy):
    """The profile's decode prefetch where it can run: path C with fast decode, exact or topN.
    Off for fill strategies and paths A and B, so those advertised options still start."""
    ok = profile.path == "C" and profile.fast_decode and not strategy.startswith("fill")
    return profile.decode_prefetch if ok else 0


def open_engine(model, cap=None, path=None, strategy=None, ram_gb=None, store=None):
    """store: a model directory to open instead of the profile's (solera.storage.ensure)."""
    from solera.core import Runtime
    p = resolve(model, cap=cap, path=path, strategy=strategy, ram_gb=ram_gb)
    if store:
        p.packed = str(store)
    rt = Runtime(p.packed, cap=p.cap, strategy=p.strategy, path=p.path, width=p.window,
                 fast=p.fast_decode and p.path == "C", prefetch=prefetch_for(p, p.strategy))
    return Engine(rt, p)


def main(argv):
    ap = argparse.ArgumentParser(prog="solera run")
    ap.add_argument("model", nargs="?", default="qwen36-35b")
    ap.add_argument("--cap", type=int)
    ap.add_argument("--ram-gb", type=int, help="memory tier from the profile's tiers table (e.g. 10, 8, 6)")
    ap.add_argument("--path")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--temp", type=float, default=0.0)
    from solera import storage
    storage.add_args(ap)
    a = ap.parse_args(argv)
    store = storage.ensure(resolve(a.model, cap=a.cap, path=a.path, ram_gb=a.ram_gb), a.storage, a.src, a.store_dir, a.side)
    print(f"loading {store} ({storage.kind(store)} copy)...", flush=True)
    engine = open_engine(a.model, a.cap, a.path, ram_gb=a.ram_gb, store=store)
    repl(engine, a.max_tokens, a.temp)
