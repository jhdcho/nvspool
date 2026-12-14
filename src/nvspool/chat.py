"""The chat engine and the terminal chat.

    python -m nvspool run qwen36-35b[:strategy] [--cap N | --ram-gb G] [--path A|B|C] [--max-tokens N] [--temp T] [--thinking]

In the chat: /set strategy top6, /set context 8192, /set thinking on|off, /stats, /clear, /bye.

`Engine` is shared with the server (src/nvspool/serve.py): it renders messages with the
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
import re
import sys
import time

import mlx.core as mx

from nvspool.profile import STRATEGIES, resolve, validate_context
from nvspool.session import Session
from nvspool.sysmem import rusage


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


# Reasoning blocks emitted by supported model families:
# - Qwen3.6 / GLM-4.7-Flash: `<think>...</think>` (opening `<think>` is often in the prompt)
# - Gemma 4: `<|channel>thought\n...<channel|>`
# - Inkling 2 Mini: `<|content_thinking|>...<|end_message|>`
# Kept separate from visible reply text (and exposed via `reasoning` / `on_reasoning` when enabled).
HIDDEN_BLOCKS = (
    ("<think>", "</think>"),
    ("<|channel>", "<channel|>"),
    ("<|content_thinking|>", "<|end_message|>"),
)
STRIP_MARKERS = ("<|message_model|>", "<|content_text|>", "<|end_message|>")


def extract_reasoning_blocks(text, start, end, final=False):
    """-> (visible text, list of reasoning chunks, an unfinished block is open).

    Unlike tool calls, an open reasoning block streams its growing text immediately while holding
    back any trailing partial `end` marker so closing tags never flicker into reasoning_content.
    """
    visible, thoughts, i = [], [], 0
    while True:
        j = text.find(start, i)
        if j < 0:
            break
        visible.append(text[i:j])
        k = text.find(end, j + len(start))
        if k < 0:
            body = text[j + len(start):]
            if not final:
                hold = 0
                for n in range(min(len(end) - 1, len(body)), 0, -1):
                    if end.startswith(body[-n:]):
                        hold = n
                        break
                if hold:
                    body = body[:-hold]
            if start == "<|channel>":
                if body.startswith("thought\n"):
                    body = body[len("thought\n"):]
                elif body.startswith("thought\r\n"):
                    body = body[len("thought\r\n"):]
                elif not final and "thought\n".startswith(body):
                    body = ""
                elif final and body.strip() == "thought":
                    body = ""
            if body:
                thoughts.append(body)
            return "".join(visible), thoughts, True
        body = text[j + len(start):k]
        if start == "<|channel>":
            if body.startswith("thought\n"):
                body = body[len("thought\n"):]
            elif body.startswith("thought\r\n"):
                body = body[len("thought\r\n"):]
            elif body.strip() == "thought":
                body = ""
        if body:
            thoughts.append(body)
        i = k + len(end)
    tail = text[i:]
    hold = 0
    if not final:
        for n in range(min(len(start) - 1, len(tail)), 0, -1):
            if start.startswith(tail[-n:]):
                hold = n
                break
    visible.append(tail[:len(tail) - hold])
    return "".join(visible), thoughts, False


def strip_markers(text, markers, final=False):
    """Remove special framing markers from streamed text, holding back any trailing partial marker."""
    if not markers:
        return text
    for m in markers:
        text = text.replace(m, "")
    if not final:
        hold = max((n for m in markers for n in range(min(len(m) - 1, len(text)), 0, -1)
                    if m.startswith(text[-n:])), default=0)
        if hold:
            text = text[:-hold]
    return text


# Inkling 2 writes each part of a reply as its own message, <|message_model|>[name]<|content_KIND|>
# body<|end_message|>, and a tool call as
#     <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>
# (its chat template renders history the same way). mlx-lm has no parser for this, so the
# engine brings its own: the block between the marker and <|end_message|> is the tool call, and
# the NAME header in front of it is dropped from the reply text.
INKLING_TOOL = ("<|content_invoke_tool_json|>", "<|end_message|>")
_INKLING_HEAD = "<|message_model|>"
_INKLING_TOOL_HEADER = re.compile(r"<\|message_model\|>[^<]*(?=<\|content_invoke_tool_json\|>)")
_CONTENT_MARKER = re.compile(r"[^<]*<\|content_[a-z_]+\|>")


def inkling_tool_parser(text, tools=None):
    """{"name": ..., "args": {...}} -> mlx-lm's parsed form {"name", "arguments"}."""
    d = json.loads(text)
    if not isinstance(d, dict) or not isinstance(d.get("name"), str):
        raise ValueError(f"tool call is not {{name, args}}: {text[:80]!r}")
    args = d.get("args", d.get("arguments", {}))
    if isinstance(args, str):
        args = json.loads(args) if args.strip() else {}
    if not isinstance(args, dict):
        raise ValueError(f"tool call args are not an object: {text[:80]!r}")
    return {"name": d["name"], "arguments": args}


def drop_tool_headers(text, final=False):
    """Remove the `<|message_model|>NAME` header in front of each Inkling tool call. While
    streaming, a trailing header whose content marker has not arrived yet is held back, so a
    tool's name never shows up in the reply text before we know it is a tool call."""
    text = _INKLING_TOOL_HEADER.sub("", text)
    if not final:
        j = text.rfind(_INKLING_HEAD)
        if j >= 0 and not _CONTENT_MARKER.match(text, j + len(_INKLING_HEAD)):
            text = text[:j]
    return text


class Engine:
    """One model, one request at a time."""

    def __init__(self, rt, profile):
        self.rt, self.p, self.tok = rt, profile, rt.tokenizer
        # Every product (run, serve, the web page) builds an Engine, so the prefill attention
        # bound is set here once, from the profile (attn_budget_mb; 0 = stock).
        if profile.attn_budget_mb:
            from nvspool import attention
            attention.install(profile.attn_budget_mb)
        kw = dict(chunk=profile.chunk, prefix_entries=profile.prefix_entries,
                  prefix_bytes=int(profile.prefix_cache_gb * 2**30))
        if profile.prefill == "layer_major":
            from nvspool.layermajor import LayerMajorSession
            self.session = LayerMajorSession(rt, overlap=profile.prefill_overlap,
                                             prefetch_min=profile.prefetch_min,
                                             deterministic=profile.prefill_deterministic,
                                             macro_chunk=profile.prefill_macro_chunk, **kw)
        elif profile.prefill == "chunk_major":
            self.session = Session(rt, **kw)
        else:
            raise ValueError(f"prefill must be layer_major or chunk_major, not {profile.prefill!r}")
        self.strategy = profile.strategy
        rt.policy.set_strategy(self.strategy)
        self._text_setup()
        self.last = None
        self.requests = 0
        self.started = time.time()

    def _text_setup(self):
        """Reply-text handling from the tokenizer: hidden blocks, markers, tool-call format."""
        vocab = self.tok.get_vocab()
        tmpl = getattr(self.tok, "chat_template", "") or ""
        self.hidden = [(a, b) for a, b in HIDDEN_BLOCKS
                       if (a in vocab and b in vocab) or (a in tmpl and b in tmpl)]
        self.strip_markers = [m for m in STRIP_MARKERS if m in vocab]
        self.tool_start = getattr(self.tok, "tool_call_start", None)
        self.tool_end = getattr(self.tok, "tool_call_end", None)
        self.tool_parser = getattr(self.tok, "tool_parser", None)
        self.inkling_tools = INKLING_TOOL[0] in vocab and _INKLING_HEAD in vocab
        if self.inkling_tools:
            (self.tool_start, self.tool_end), self.tool_parser = INKLING_TOOL, inkling_tool_parser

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

    def set_context(self, context):
        """Update the prompt+reply context limit in tokens without reloading weights."""
        self.p.context = validate_context(context)

    def _resolve_thinking(self, thinking=None, reasoning_effort=None):
        eff = reasoning_effort.strip().lower() if isinstance(reasoning_effort, str) and reasoning_effort.strip() else None
        if thinking is None:
            think = (eff not in ("none", "off")) if eff is not None else bool(self.p.thinking)
        else:
            think = bool(thinking)
        return think, eff

    def _prompt_open_think(self, ids, think):
        """Detect when the generation prompt itself opened a reasoning tag (e.g. Qwen3.6/GLM `<think>`)."""
        if not think or not ids or not self.hidden:
            return None
        decode = getattr(self.tok, "decode", None)
        if decode is None:
            return None
        try:
            tail = decode(ids[-8:])
        except Exception:
            return None
        for hs, he in self.hidden:
            idx = tail.rfind(hs)
            if idx >= 0 and he not in tail[idx + len(hs):]:
                return hs
        return None

    def render(self, messages, tools=None, thinking=None, reasoning_effort=None):
        msgs = normalize_messages(messages)
        think, eff = self._resolve_thinking(thinking, reasoning_effort)
        kw = {"tools": tools} if tools else {}
        tmpl = getattr(self.tok, "chat_template", "") or ""
        if "reasoning_effort" in tmpl:
            qwen4_efforts = "'off'" in tmpl or '"off"' in tmpl
            if not think:
                kw["reasoning_effort"] = "off" if qwen4_efforts else "none"
            elif eff is not None:
                if qwen4_efforts:
                    kw["reasoning_effort"] = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}.get(eff, eff)
                else:
                    kw["reasoning_effort"] = {"off": "none", "xhigh": "high"}.get(eff, eff)
            else:
                kw["reasoning_effort"] = "high" if qwen4_efforts else "medium"
        full = list(self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                 enable_thinking=think, **kw))
        try:
            body = list(self.tok.apply_chat_template(msgs, add_generation_prompt=False, tokenize=True,
                                                     enable_thinking=think, **kw))
        except Exception:
            body = []
        snap = len(body) if 0 < len(body) < len(full) and full[:len(body)] == body else None
        return full, snap

    def complete(self, messages, tools=None, strategy=None, max_tokens=None, temperature=0.0,
                 top_p=1.0, seed=0, on_text=None, on_reasoning=None, stop=None, stop_strings=None,
                 thinking=None, reasoning_effort=None):
        if strategy and strategy != self.strategy:
            self.set_strategy(strategy)
        think, eff = self._resolve_thinking(thinking, reasoning_effort)
        ids, snap = self.render(messages, tools, thinking=think, reasoning_effort=eff)
        open_think = self._prompt_open_think(ids, think)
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
        start, end = self.tool_start, self.tool_end
        state = {"sent": "", "sent_reasoning": "", "hit_stop": False}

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
            if self.inkling_tools:
                shown = drop_tool_headers(shown, final=fin)
            vis, calls, open_ = split_tool_blocks(shown, start, end, final=fin) if start else (shown, [], False)
            if open_think and not vis.startswith(open_think):
                vis = open_think + vis
            thoughts = []
            for hs, he in self.hidden:
                vis, chunks, _ = extract_reasoning_blocks(vis, hs, he, final=fin)
                if chunks:
                    thoughts.extend(chunks)
            vis = strip_markers(vis, self.strip_markers, final=fin)
            reasoning = "".join(thoughts)
            if reasoning:
                vis = vis.lstrip("\r\n")
            return vis, reasoning, calls, open_, t

        def on_token(out):
            detok.add_token(out[-1])
            if on_text or on_reasoning or stop_strings:   # stop strings are checked on every token
                vis, reasoning, _, _, _ = text_now()
                if on_reasoning and len(reasoning) > len(state["sent_reasoning"]) and reasoning.startswith(state["sent_reasoning"]):
                    on_reasoning(reasoning[len(state["sent_reasoning"]):])
                    state["sent_reasoning"] = reasoning
                if on_text and len(vis) > len(state["sent"]) and vis.startswith(state["sent"]):
                    on_text(vis[len(state["sent"]):])
                    state["sent"] = vis

        def should_stop():
            return state["hit_stop"] or bool(stop and stop())

        mx.random.seed(int(seed or 0))
        out, st = self.session.generate(ids, max_new, sampler=sampler, seed=seed or 0, on_token=on_token,
                                        stop=should_stop, snapshot_at=snap)
        detok.finalize()
        content, reasoning, raw_calls, _, raw = text_now(final=True)
        if on_reasoning and len(reasoning) > len(state["sent_reasoning"]) and reasoning.startswith(state["sent_reasoning"]):
            on_reasoning(reasoning[len(state["sent_reasoning"]):])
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
            "cancelled": bool(stop and stop()), "thinking": think,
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
        return {"ids": out, "raw_text": raw, "content": content, "reasoning": reasoning,
                "tool_texts": raw_calls, "finish_reason": finish,
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out),
                          "total_tokens": len(ids) + len(out)},
                "stats": self.last}

    def close(self):
        """Release prefix cache, path-C slot tensors, model weights, and expert store resources."""
        import gc
        if getattr(self, "session", None) is not None:
            self.session.clear_prefix()
        rt = getattr(self, "rt", None)
        if rt is not None:
            for p in getattr(rt, "pooled", {}).values():
                if hasattr(p, "release"):
                    p.release()
            ple_store = getattr(rt, "ple_store", None)
            if ple_store is not None and hasattr(ple_store, "close"):
                ple_store.close()
                rt.ple_store = None
            store = getattr(rt, "store", None)
            if store is not None and hasattr(store, "close"):
                store.close()
            if hasattr(rt, "pooled"):
                rt.pooled.clear()
            if hasattr(rt, "blocks"):
                rt.blocks.clear()
            rt.model = None
            rt.tokenizer = None
        self.session = None
        self.rt = None
        self.tok = None
        gc.collect()
        mx.clear_cache()

    def status(self):
        fp = rusage()
        return {"model": f"{self.p.name}:{self.strategy}", "name": self.p.name, "strategy": self.strategy,
                "ram_gb": self.p.ram_gb, "cap": self.p.cap,
                "path": self.p.path, "context": self.p.context, "requests": self.requests,
                "uptime_s": time.time() - self.started,
                "phys_footprint_gb": fp["phys_footprint"] / 1e9, "peak_phys_footprint_gb": fp["peak_phys_footprint"] / 1e9,
                "mx_active_gb": mx.get_active_memory() / 1e9,
                "pool_experts": sum(len(L.resident) for L in self.rt.policy.layers.values()),
                "last_request": self.last}


def format_stats(s):
    """One block of text for /stats and `ps`."""
    if not s.get("model"):
        state = f"loading {s['loading']}" if s.get("loading") else "none loaded"
        avail = ", ".join(s.get("available_models") or ()) or "none"
        lines = [f"model ({state})  available: {avail}",
                 f"memory {s.get('phys_footprint_gb', 0.0):.2f} GB in use (peak {s.get('peak_phys_footprint_gb', 0.0):.2f} GB), "
                 f"MLX {s.get('mx_active_gb', 0.0):.2f} GB"]
        return "\n".join(lines)
    lines = [f"model {s['model']}  cap {s['cap']}  path {s['path']}  context {s.get('context', '-')}  requests {s.get('requests', '-')}",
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


HELP = "/set strategy <exact|top6|top4|fill71>   /set context <N>   /set thinking <on|off>   /stats   /clear   /bye"


def repl(engine, max_tokens=None, temp=0.0, read=input, write=None, thinking=None):
    """The terminal chat loop. `read`/`write` are swappable for tests."""
    write = write or (lambda s: (sys.stdout.write(s), sys.stdout.flush()))
    messages = []
    thinking_enabled = bool(engine.p.thinking if thinking is None else thinking)
    write(f"{engine.p.name}:{engine.strategy}, cap {engine.p.cap}, "
          f"thinking {'on' if thinking_enabled else 'off'}. {HELP}\n")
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
            elif len(parts) == 3 and parts[1] == "context":
                try:
                    n = int(parts[2])
                    engine.set_context(n)
                    write(f"context {engine.p.context}\n")
                except ValueError as e:
                    write(f"{e}\n")
            elif len(parts) == 3 and parts[1] == "thinking":
                val = parts[2].lower()
                if val in ("on", "off"):
                    thinking_enabled = val == "on"
                    write(f"thinking {val}\n")
                else:
                    write("thinking must be 'on' or 'off'\n")
            else:
                write(HELP + "\n")
            continue
        if cmd.startswith("/"):
            write(HELP + "\n")
            continue
        messages.append({"role": "user", "content": line})
        state = {"thought": False, "answer": False}

        def _on_reasoning(chunk):
            if not state["thought"]:
                write("[thinking]\n")
                state["thought"] = True
            write(chunk)

        def _on_text(chunk):
            if state["thought"] and not state["answer"]:
                write("\n[answer]\n")
            state["answer"] = True
            write(chunk)

        try:
            r = engine.complete(
                messages,
                max_tokens=max_tokens,
                temperature=temp,
                thinking=thinking_enabled,
                on_reasoning=_on_reasoning if thinking_enabled else None,
                on_text=_on_text if thinking_enabled else write,
            )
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


def open_engine(model, cap=None, path=None, strategy=None, ram_gb=None, store=None, context=None):
    """store: a model directory to open instead of the profile's (nvspool.storage.ensure).
    context: optional context limit in tokens replacing the profile's default."""
    from nvspool.core import Runtime
    p = resolve(model, cap=cap, path=path, strategy=strategy, ram_gb=ram_gb, context=context)
    if store:
        p.packed = str(store)
    rt = Runtime(p.packed, cap=p.cap, strategy=p.strategy, path=p.path, width=p.window,
                 fast=p.fast_decode and p.path == "C", prefetch=prefetch_for(p, p.strategy))
    return Engine(rt, p)


def main(argv):
    from nvspool.profile import format_models_help
    ap = argparse.ArgumentParser(
        prog="nvspool run",
        description="Interactive terminal chat with a local MoE model.",
        epilog=format_models_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("model", nargs="?", default="qwen36-35b",
                    help="model profile with optional :strategy tag (default: qwen36-35b)")
    ap.add_argument("--cap", type=int, help="experts per layer kept in RAM, overriding --ram-gb")
    ap.add_argument("--ram-gb", type=int, help="memory tier from the profile's tiers table (e.g. 15, 10, 8, 6)")
    ap.add_argument("--context", type=int, help="context limit in tokens, prompt plus reply (default: 65536)")
    ap.add_argument("--path", help="expert execution path (A, B, or C; default: C)")
    ap.add_argument("--max-tokens", type=int, help="max reply tokens per turn (default: remaining context)")
    ap.add_argument("--temp", type=float, default=0.0, help="sampling temperature (default: 0.0 greedy)")
    ap.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None,
                    help="enable or disable model thinking/reasoning output (default: off; toggle with /set thinking on|off)")
    from nvspool import storage
    storage.add_args(ap)
    a = ap.parse_args(argv)
    if a.context is not None:
        try:
            validate_context(a.context)
        except ValueError as err:
            ap.error(str(err))
    store = storage.ensure(resolve(a.model, cap=a.cap, path=a.path, ram_gb=a.ram_gb, context=a.context),
                           a.storage, a.src, a.store_dir, a.side)
    print(f"loading {store} ({storage.kind(store)} copy)...", flush=True)
    engine = open_engine(a.model, a.cap, a.path, ram_gb=a.ram_gb, store=store, context=a.context)
    try:
        repl(engine, a.max_tokens, a.temp, thinking=a.thinking)
    finally:
        engine.close()
