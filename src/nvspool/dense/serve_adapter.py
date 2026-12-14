"""OpenAI / Web-UI server adapter for ``DenseRuntime`` with main-thread ``Stream(gpu, 0)`` affinity.

Hardens live interactive chat and OpenCode / OpenAI tool calling:
1. **Main-Thread ``Stream(gpu, 0)`` Affinity:** On MLX >= 0.32.5, Metal ``Stream(gpu, 0)`` is
   bound to the thread that loads the model. ``_MainThreadWorker`` drains ``nvspool.serve._JobQueue``
   on the main thread while ``uvicorn.Server.run()`` executes on a background daemon thread.
2. **Strict OpenAI / OpenCode Message & Tool Schema Normalization:** Reuses
   ``nvspool.chat.normalize_messages()`` and enforces strict ``dict`` guards on
   ``tool_calls[].function.arguments`` and ``tools[].function.parameters.properties`` so strict
   Jinja chat templates (``|items``) never fail on malformed client payloads.
3. **Incremental ``<think>`` / ``<tool_call>`` Splitting & Extraction:** Streams visible text and
   reasoning cleanly while withholding raw ``<tool_call>...`` spans from streamed deltas and
   parsing finalized ``<tool_call>`` blocks into OpenAI ``tool_calls`` payloads.
4. **Valid Strategy Tag:** Registers strategy as ``"exact"`` (valid member of
   ``nvspool.profile.STRATEGIES``).
"""

from __future__ import annotations

import json
from pathlib import Path
import queue
import re
import sys
import threading
import time
import traceback
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import numpy as np

from nvspool import serve as nvspool_serve
from nvspool import sysmem
from nvspool.chat import normalize_messages
from nvspool.dense.defaults import recommended_dense_kwargs
from nvspool.dense.mtp_spec import mtp_draft_and_verify_step
from nvspool.dense.prefix_state_cache import PrefixStateCache
from nvspool.dense.runtime import DenseRuntime


class _DenseProfile:
    """Minimal profile descriptor compatible with ``nvspool.serve``."""

    def __init__(
        self,
        store_dir: Path,
        *,
        name: str = "qwen38-27b-dense",
        context: int = 32768,
        ram_gb: int = 16,
        size_gb: float = 14.33,
    ) -> None:
        self.name = str(name)
        self.strategy = "exact"
        self.strategies = ("exact",)
        self.cap = "dense-4bit"
        self.context = int(context)
        self.path = "dense"
        self.ram_gb = int(ram_gb)
        self.tiers = (16, 24, 36)
        self.size_gb = float(size_gb)
        self.packed = Path(store_dir)

    def model_names(self) -> list[str]:
        return [f"{self.name}:{self.strategy}"]


def normalize_dense_messages_and_tools(
    messages: list[dict[str, Any]],
    tools: Any = None,
) -> tuple[list[dict[str, Any]], Optional[list[Any]]]:
    """Normalize OpenAI messages & tools with strict ``dict`` guards for Jinja ``|items`` filters."""
    norm_msgs = normalize_messages(messages)
    for m in norm_msgs:
        if m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function")
                if isinstance(fn, dict) and not isinstance(fn.get("arguments"), dict):
                    raw_a = fn.get("arguments")
                    fn["arguments"] = {"raw": str(raw_a)} if raw_a is not None else {}

    norm_tools = None
    if tools:
        norm_tools = json.loads(json.dumps(tools))
        for t in norm_tools:
            if isinstance(t, dict):
                fn = t.get("function")
                if isinstance(fn, dict):
                    params = fn.get("parameters")
                    if not isinstance(params, dict):
                        fn["parameters"] = {"type": "object", "properties": {}}
                    elif not isinstance(params.get("properties"), dict):
                        params["properties"] = {}

    return norm_msgs, norm_tools


def extract_tool_call_blocks(
    raw_content: str,
    *,
    tool_start: str = "<tool_call>",
    tool_end: str = "</tool_call>",
) -> tuple[str, list[str]]:
    """Extract ``<tool_call>...</tool_call>`` payloads and return ``(cleaned_text, tool_texts)``."""
    if not tool_start or not tool_end or tool_start not in raw_content:
        return raw_content, []
    pat = re.compile(re.escape(tool_start) + r"(.*?)" + re.escape(tool_end), re.DOTALL)
    tool_texts = [m.group(1).strip() for m in pat.finditer(raw_content) if m.group(1).strip()]
    cleaned = pat.sub("", raw_content).strip()
    return cleaned, tool_texts


class _ThinkStreamSplitter:
    """Incremental parser routing ``<think>...</think>`` into ``on_reasoning`` and answer into ``on_text``.

    Holds back partial tag prefixes and suppresses raw ``<tool_call>...`` spans from streamed
    visible text so tool markup never leaks into client UI deltas.
    """

    def __init__(
        self,
        *,
        prompt_ends_in_think: bool,
        on_reasoning: Optional[Callable[[str], None]] = None,
        on_text: Optional[Callable[[str], None]] = None,
        tool_start: str = "<tool_call>",
    ) -> None:
        self.prompt_ends_in_think = bool(prompt_ends_in_think)
        self.on_reasoning = on_reasoning
        self.on_text = on_text
        self.tool_start = tool_start or "<tool_call>"
        self._seen_close = False
        self._emitted_reasoning = ""
        self._emitted_content = ""

    def update(self, full_decoded: str) -> None:
        if self.prompt_ends_in_think:
            idx = full_decoded.find("</think>")
            if idx == -1:
                safe = full_decoded[:-8] if len(full_decoded) > 8 else ""
                reasoning_now, content_now = safe, ""
            else:
                self._seen_close = True
                reasoning_now = full_decoded[:idx]
                content_now = full_decoded[idx + 8 :].lstrip("\n")
        else:
            s_idx = full_decoded.find("<think>")
            if s_idx == -1:
                safe = full_decoded[:-7] if len(full_decoded) > 7 else ""
                reasoning_now, content_now = "", safe
            else:
                e_idx = full_decoded.find("</think>", s_idx + 7)
                if e_idx == -1:
                    raw_r = full_decoded[s_idx + 7 :]
                    safe_r = raw_r[:-8] if len(raw_r) > 8 else ""
                    reasoning_now = safe_r
                    content_now = full_decoded[:s_idx]
                else:
                    self._seen_close = True
                    reasoning_now = full_decoded[s_idx + 7 : e_idx]
                    content_now = (full_decoded[:s_idx] + full_decoded[e_idx + 8 :]).lstrip("\n")

        # Remove completed `<tool_call>...</tool_call>` spans and withhold any incomplete span.
        ts = self.tool_start
        ts_end = ts.replace("<", "</", 1) if ts.startswith("<") else "</tool_call>"
        content_now = re.sub(re.escape(ts) + r".*?" + re.escape(ts_end), "", content_now, flags=re.DOTALL)
        tc_idx = content_now.find(ts)
        if tc_idx != -1:
            content_now = content_now[:tc_idx]
        elif len(content_now) > len(ts):
            content_now = content_now[: -len(ts)]
        else:
            content_now = ""

        if len(reasoning_now) > len(self._emitted_reasoning):
            delta = reasoning_now[len(self._emitted_reasoning) :]
            self._emitted_reasoning = reasoning_now
            if self.on_reasoning is not None:
                self.on_reasoning(delta)

        if len(content_now) > len(self._emitted_content):
            delta = content_now[len(self._emitted_content) :]
            self._emitted_content = content_now
            if self.on_text is not None:
                self.on_text(delta)

    def finalize(self, full_decoded: str) -> tuple[str, str]:
        if self.prompt_ends_in_think:
            idx = full_decoded.find("</think>")
            if idx == -1:
                reasoning_final, content_final = full_decoded, ""
            else:
                reasoning_final = full_decoded[:idx]
                content_final = full_decoded[idx + 8 :].lstrip("\n")
        else:
            s_idx = full_decoded.find("<think>")
            if s_idx == -1:
                reasoning_final, content_final = "", full_decoded
            else:
                e_idx = full_decoded.find("</think>", s_idx + 7)
                if e_idx == -1:
                    reasoning_final = full_decoded[s_idx + 7 :]
                    content_final = full_decoded[:s_idx]
                else:
                    reasoning_final = full_decoded[s_idx + 7 : e_idx]
                    content_final = (full_decoded[:s_idx] + full_decoded[e_idx + 8 :]).lstrip("\n")

        if len(reasoning_final) > len(self._emitted_reasoning):
            delta = reasoning_final[len(self._emitted_reasoning) :]
            self._emitted_reasoning = reasoning_final
            if self.on_reasoning is not None:
                self.on_reasoning(delta)

        ts = self.tool_start
        ts_end = ts.replace("<", "</", 1) if ts.startswith("<") else "</tool_call>"
        visible_final = re.sub(re.escape(ts) + r".*?" + re.escape(ts_end), "", content_final, flags=re.DOTALL)
        tc_idx = visible_final.find(ts)
        if tc_idx != -1:
            visible_final = visible_final[:tc_idx].rstrip()
        if len(visible_final) > len(self._emitted_content):
            delta = visible_final[len(self._emitted_content) :]
            self._emitted_content = visible_final
            if self.on_text is not None:
                self.on_text(delta)
        return reasoning_final, content_final


def _sample_from_logits_1d(
    logits_1d: mx.array,
    temperature: float,
    top_p: float,
    rng: np.random.Generator,
) -> int:
    """Sample a single token ID from 1-D logits with temperature + nucleus (top-p) filtering."""
    arr = np.asarray(logits_1d.astype(mx.float32), dtype=np.float64)
    scaled = arr / max(float(temperature), 1e-6)
    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    total = float(probs.sum())
    if not np.isfinite(total) or total <= 0.0:
        return int(np.argmax(arr))
    probs /= total
    p_cut = float(top_p)
    if 0.0 < p_cut < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cdf = np.cumsum(sorted_p)
        keep = int(np.searchsorted(cdf, p_cut, side="left")) + 1
        keep = max(1, min(keep, len(order)))
        kept_idx = order[:keep]
        kept_p = sorted_p[:keep]
        kept_p = kept_p / float(kept_p.sum())
        return int(rng.choice(kept_idx, p=kept_p))
    return int(rng.choice(len(probs), p=probs))


def _earliest_stop_index(text: str, stop_strings: Optional[Sequence[str]]) -> int:
    """Return the earliest index in ``text`` matching any non-empty stop string, or -1."""
    if not stop_strings or not text:
        return -1
    earliest = -1
    for s in stop_strings:
        if not s:
            continue
        pos = text.find(s)
        if pos != -1 and (earliest == -1 or pos < earliest):
            earliest = pos
    return earliest


def _safe_stream_prefix(text: str, stop_strings: Optional[Sequence[str]]) -> str:
    """Withhold any trailing suffix of ``text`` that is a proper prefix of a stop string."""
    if not stop_strings or not text:
        return text
    hold = 0
    for s in stop_strings:
        if len(s) <= 1:
            continue
        max_k = min(len(text), len(s) - 1)
        for k in range(max_k, hold, -1):
            if text.endswith(s[:k]):
                hold = k
                break
    return text[:-hold] if hold > 0 else text


class DenseServeEngine:
    """``nvspool.serve``-compatible engine wrapping ``DenseRuntime`` (executes on main MLX thread)."""

    def __init__(
        self,
        store_dir: str | Path,
        *,
        fr_spec_path: str | Path | bool | None = None,
        blocked_qsdpa_mb: float = 384.0,
        context: int = 32768,
        prefix_cache_dir: str | Path | None = None,
        prefix_cache_gb: float = 8.0,
        enable_prefix_cache: bool = True,
        model_name: Optional[str] = None,
    ) -> None:
        self.store_dir = Path(store_dir)
        name = model_name or self.store_dir.name or "dense-model"
        self.p = _DenseProfile(self.store_dir, name=name, context=context)
        self.strategy = self.p.strategy
        self.started = time.time()
        self.rt = None  # Disable MoE BatchRunner; use direct dense streaming path
        self.session = None
        self.requests = 0
        self.last_request: Optional[dict[str, Any]] = None

        rt_kw = recommended_dense_kwargs(
            blocked_qsdpa_mb=float(blocked_qsdpa_mb),
            fr_spec_path=fr_spec_path,
        )
        self.runtime = DenseRuntime(self.store_dir, **rt_kw)
        if enable_prefix_cache:
            psc_root = Path(prefix_cache_dir) if prefix_cache_dir is not None else (self.store_dir / "prefix_cache")
            self.prefix_cache: Optional[PrefixStateCache] = PrefixStateCache(
                psc_root,
                model_fingerprint=self.runtime.model_fingerprint,
                max_cache_gb=float(prefix_cache_gb),
            )
            self.runtime.prefix_cache = self.prefix_cache
        else:
            self.prefix_cache = None
            self.runtime.prefix_cache = None

        self.tokenizer = self.runtime.tokenizer
        self.tok = self.tokenizer
        self.tool_parser = None
        self.tool_start = "<tool_call>"
        self.tool_end = "</tool_call>"
        try:
            from mlx_lm.tokenizer_utils import load as _load_mlx_tok

            _mlx_tok = _load_mlx_tok(self.store_dir)
            self.tok = _mlx_tok
            self.tool_parser = getattr(_mlx_tok, "tool_parser", None)
            self.tool_start = getattr(_mlx_tok, "tool_call_start", None) or "<tool_call>"
            self.tool_end = getattr(_mlx_tok, "tool_call_end", None) or "</tool_call>"
        except Exception:
            pass

    def set_strategy(self, strategy: str) -> None:
        if strategy in self.p.strategies:
            self.strategy = strategy

    def set_context(self, context: int) -> None:
        self.p.context = int(context)

    def status(self) -> dict[str, Any]:
        fp = sysmem.rusage()
        return {
            "model": f"{self.p.name}:{self.strategy}",
            "name": self.p.name,
            "strategy": self.strategy,
            "ram_gb": self.p.ram_gb,
            "cap": self.p.cap,
            "path": self.p.path,
            "context": self.p.context,
            "requests": self.requests,
            "uptime_s": time.time() - self.started,
            "phys_footprint_gb": fp["phys_footprint"] / 1e9,
            "peak_phys_footprint_gb": fp["peak_phys_footprint"] / 1e9,
            "mx_active_gb": mx.get_active_memory() / 1e9,
            "pool_experts": 0,
            "last_request": self.last_request,
        }

    def close(self) -> None:
        try:
            self.prefix_cache.close()
        except Exception:
            pass
        try:
            self.runtime.close()
        except Exception:
            pass

    def _format_messages(
        self, messages: list[dict[str, Any]], *, enable_thinking: bool, tools: Any = None
    ) -> tuple[list[int], bool]:
        tok = self.tokenizer
        norm_msgs, norm_tools = normalize_dense_messages_and_tools(messages, tools=tools)

        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": bool(enable_thinking),
        }
        if norm_tools:
            kwargs["tools"] = norm_tools
        try:
            prompt_str = tok.apply_chat_template(norm_msgs, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            kwargs.pop("tools", None)
            prompt_str = tok.apply_chat_template(norm_msgs, **kwargs)

        prompt_ends_in_think = bool(enable_thinking) and prompt_str.rstrip().endswith("<think>")
        try:
            ids = [int(t) for t in tok.encode(prompt_str, add_special_tokens=False)]
        except TypeError:
            ids = [int(t) for t in tok.encode(prompt_str)]
        return ids, prompt_ends_in_think

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: Any = None,
        strategy: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        stop_strings: Optional[list[str]] = None,
        thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        on_text: Optional[Callable[[str], None]] = None,
        on_reasoning: Optional[Callable[[str], None]] = None,
        stop: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        del strategy
        rt = self.runtime
        tok = self.tokenizer
        enable_thinking = True if thinking is None else bool(thinking)
        if isinstance(reasoning_effort, str) and reasoning_effort.strip().lower() in ("none", "off"):
            enable_thinking = False
        eff_temp = max(0.0, float(temperature or 0.0))
        eff_top_p = 1.0 if top_p is None else float(top_p)
        if not (0.0 < eff_top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {eff_top_p!r}")
        rng = np.random.default_rng(int(seed) if int(seed or 0) != 0 else None) if eff_temp > 0.0 else None
        cap = int(max_tokens) if max_tokens is not None else 4096

        prompt_ids, prompt_ends_in_think = self._format_messages(
            messages, enable_thinking=enable_thinking, tools=tools
        )
        if not prompt_ids:
            raise ValueError("Formatted prompt encoded to 0 tokens")
        ctx_limit = int(self.p.context)
        if len(prompt_ids) >= ctx_limit:
            raise ValueError(
                f"Prompt length ({len(prompt_ids)} tokens) exceeds configured context limit ({ctx_limit})"
            )
        cap = min(cap, ctx_limit - len(prompt_ids))
        eos = set(rt._eos_ids)

        cache = rt.make_cache()
        mtp_cache = rt.mtp.make_cache(kv_bits=rt.kv_bits) if rt.mtp is not None else None

        reused_tokens = 0
        restore_s = 0.0
        suffix_ids = list(prompt_ids)
        prev_hidden = None
        first_tok_override = None

        if self.prefix_cache is not None and prompt_ids:
            self.prefix_cache.flush_pending()
            ph, mlen = self.prefix_cache.match_longest_prefix(prompt_ids, gdn_dtype="fp32")
            if ph is not None and mlen > 0:
                restored = self.prefix_cache.restore(ph, cache, mtp_cache=mtp_cache)
                reused_tokens = int(mlen)
                restore_s = float(restored["restore_seconds"])
                suffix_ids = prompt_ids[mlen:]
                prev_hidden = restored.get("last_hidden")
                if not suffix_ids:
                    first_tok_override = restored.get("next_token_id")

        if suffix_ids:
            last_logits, cache, prefill_stats = rt.prefill(
                suffix_ids,
                cache=cache,
                mtp_cache=mtp_cache,
                prev_hidden=prev_hidden,
            )
            h_pre_last, h_post_last = rt._last_prefill_hidden
            greedy_first_tok = int(mx.argmax(last_logits[0, -1]).item())
            if eff_temp > 0.0 and rng is not None:
                mx.eval(last_logits)
                first_tok = _sample_from_logits_1d(last_logits[0, -1], eff_temp, eff_top_p, rng)
            else:
                first_tok = greedy_first_tok
            prefill_s = float(prefill_stats["prefill_seconds"]) + restore_s
            prefill_tok_s = len(suffix_ids) / max(float(prefill_stats["prefill_seconds"]), 1e-9)
        else:
            assert prev_hidden is not None and first_tok_override is not None
            h_pre_last, h_post_last = prev_hidden
            greedy_first_tok = int(first_tok_override)
            if eff_temp > 0.0 and rng is not None:
                restored_logits = rt.model.lm_head(h_post_last)
                mx.eval(restored_logits)
                first_tok = _sample_from_logits_1d(restored_logits[0, -1], eff_temp, eff_top_p, rng)
            else:
                first_tok = greedy_first_tok
            prefill_s = restore_s
            prefill_tok_s = len(prompt_ids) / max(restore_s, 1e-9)

        if self.prefix_cache is not None and len(prompt_ids) >= 64 and suffix_ids:
            try:
                self.prefix_cache.save(
                    prompt_ids,
                    cache,
                    mtp_cache=mtp_cache,
                    last_hidden=(h_pre_last, h_post_last),
                    next_token_id=greedy_first_tok,
                    gdn_dtype="fp32",
                    async_write=True,
                )
            except Exception:
                pass

        if rt.fr_spec is not None and rt.dynamic_fr_spec and hasattr(rt.fr_spec, "set_prompt_tokens"):
            rt.fr_spec.set_prompt_tokens(prompt_ids)

        splitter = _ThinkStreamSplitter(
            prompt_ends_in_think=prompt_ends_in_think,
            on_reasoning=on_reasoning,
            on_text=on_text,
            tool_start=self.tool_start,
        )

        generated: list[int] = []
        finish_reason = "stop"
        mtp_steps = 0
        mtp_accepted_draft = 0
        t_dec0 = time.perf_counter()

        try:
            if cap > 0 and first_tok not in eos:
                generated.append(first_tok)
                first_decoded = tok.decode(generated)
                first_stop = _earliest_stop_index(first_decoded, stop_strings)
                if first_stop != -1:
                    splitter.update(first_decoded[:first_stop])
                else:
                    splitter.update(_safe_stream_prefix(first_decoded, stop_strings))

                    cur_tok = first_tok
                    cur_hidden = h_post_last if (rt.mtp is not None and rt.mtp.use_post_norm) else h_pre_last
                    lm = rt.model.model.language_model
                    pending_mtp_catchup = None

                    while len(generated) < cap:
                        if stop is not None and stop():
                            finish_reason = "stop"
                            break
                        remaining = cap - len(generated)
                        d = min(5, remaining - 1)
                        if eff_temp > 0.0 or d <= 0 or rt.mtp is None or mtp_cache is None:
                            rt.replay_ssm.wait_rollback()
                            if eff_temp > 0.0 and rng is not None:
                                step_logits, _, _ = rt.forward_with_hidden(
                                    mx.array([[cur_tok]], dtype=mx.int32), cache
                                )
                                mx.eval(step_logits)
                                nxt = _sample_from_logits_1d(step_logits[0, -1], eff_temp, eff_top_p, rng)
                            else:
                                preds_mx, _, _ = rt.forward_with_hidden_argmax(
                                    mx.array([[cur_tok]], dtype=mx.int32), cache
                                )
                                mx.eval(preds_mx)
                                nxt = int(preds_mx[0, -1].item())
                            if nxt in eos:
                                break
                            generated.append(nxt)
                            cur_tok = nxt
                            full_decoded = tok.decode(generated)
                            stop_pos = _earliest_stop_index(full_decoded, stop_strings)
                            if stop_pos != -1:
                                splitter.update(full_decoded[:stop_pos])
                                break
                            splitter.update(_safe_stream_prefix(full_decoded, stop_strings))
                            continue

                        eff_max_d = min(rt.max_draft_depth, remaining - 1) if rt.adaptive_mtp else d
                        st = mtp_draft_and_verify_step(
                            last_token=cur_tok,
                            last_hidden=cur_hidden,
                            cache=cache,
                            mtp_cache=mtp_cache,
                            mtp=rt.mtp,
                            replay_ssm=rt.replay_ssm,
                            embed_fn=lm.embed_tokens,
                            lm_head_fn=rt.model.lm_head,
                            forward_with_hidden_fn=rt.forward_with_hidden,
                            forward_with_hidden_argmax_fn=rt.forward_with_hidden_argmax,
                            num_draft=d,
                            adaptive_depth=rt.adaptive_mtp,
                            svip_tau=rt.svip_tau,
                            svip_extend_tau=rt.svip_extend_tau,
                            max_draft_depth=eff_max_d,
                            pending_mtp_catchup=pending_mtp_catchup,
                            defer_mtp_catchup=True,
                            async_rollback=True,
                        )
                        pending_mtp_catchup = st.get("pending_mtp_catchup")
                        emitted = st["accepted_tokens"]
                        cur_tok = int(st["next_tok"])
                        cur_hidden = st["last_hidden"]
                        mtp_steps += 1
                        mtp_accepted_draft += int(st["accepted_draft"])

                        hit_eos = False
                        for t in emitted:
                            if t in eos:
                                hit_eos = True
                                break
                            generated.append(int(t))
                            if len(generated) >= cap:
                                break

                        full_decoded = tok.decode(generated)
                        stop_pos = _earliest_stop_index(full_decoded, stop_strings)
                        if stop_pos != -1:
                            splitter.update(full_decoded[:stop_pos])
                            break

                        splitter.update(_safe_stream_prefix(full_decoded, stop_strings))
                        if hit_eos:
                            break
                    else:
                        finish_reason = "length"
        finally:
            rt.replay_ssm.wait_rollback()
            if rt.fr_spec is not None and hasattr(rt.fr_spec, "clear_prompt_tokens"):
                rt.fr_spec.clear_prompt_tokens()
            mx.clear_cache()

        final_decoded = tok.decode(generated) if generated else ""
        final_stop = _earliest_stop_index(final_decoded, stop_strings)
        if final_stop != -1:
            final_decoded = final_decoded[:final_stop]
        reasoning_text, raw_content = splitter.finalize(final_decoded)

        tool_texts: list[str] = []
        if tools:
            content_text, tool_texts = extract_tool_call_blocks(
                raw_content, tool_start=self.tool_start, tool_end=self.tool_end
            )
            if tool_texts:
                finish_reason = "tool_calls"
        else:
            content_text = raw_content

        dec_s = max(time.perf_counter() - t_dec0, 1e-9)
        dec_tok_s = len(generated) / dec_s
        self.requests += 1
        turn_stats = {
            "model": f"{self.p.name}:{self.strategy}",
            "prompt_tokens": len(prompt_ids),
            "prefill_tok_s": round(prefill_tok_s, 1),
            "decode_tok_s": round(dec_tok_s, 1),
            "prefilled_tokens": len(suffix_ids),
            "reused_tokens": reused_tokens,
            "completion_tokens": len(generated),
            "prefill_seconds": round(prefill_s, 3),
            "mb_per_reply_token": 0.0,
            "waiting_layers_per_token": 0.0,
            "finish_reason": finish_reason,
            "mtp_mean_al": round((mtp_accepted_draft + mtp_steps) / max(mtp_steps, 1), 2) if mtp_steps else 1.0,
        }
        self.last_request = turn_stats
        return {
            "content": content_text,
            "reasoning": reasoning_text,
            "tool_texts": tool_texts,
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(generated),
                "total_tokens": len(prompt_ids) + len(generated),
            },
            "stats": turn_stats,
        }


class _MainThreadWorker:
    """``nvspool.serve.Worker``-compatible dispatcher executing ALL MLX work on the main thread."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.catalog: dict[str, Any] = {}
        self.open_model = None
        self.default_context = engine.p.context
        self.max_batch = 1
        job_queue_cls = getattr(nvspool_serve, "_JobQueue", queue.Queue)
        self.jobs = job_queue_cls()
        self.busy = False
        self.loading = None
        self.started = engine.started
        self.status_cache = engine.status()

    def submit(self, job: Any) -> None:
        self.jobs.put(job)

    def stop(self) -> None:
        """Signal ``serve_forever()`` to exit cleanly."""
        self.jobs.put(None)

    def available(self) -> dict[str, Any]:
        p = self.engine.p
        return {
            p.name: {
                "name": p.name,
                "store": str(p.packed),
                "storage": "fast",
                "default_strategy": p.strategy,
                "strategies": list(p.strategies),
                "model_names": p.model_names(),
                "ram_gb": p.ram_gb,
                "tiers": sorted(p.tiers),
                "size_gb": p.size_gb,
            }
        }

    def status(self) -> dict[str, Any]:
        s = dict(self.status_cache)
        s["busy"] = self.busy
        s["queued"] = self.jobs.qsize()
        s["loading"] = self.loading
        s["available_models"] = list(self.available())
        s["can_switch"] = False
        s["max_batch"] = 1
        s["active_batch"] = 1 if self.busy else 0
        s["peak_batch"] = 1
        s["batch_agg_tok_s"] = (
            float(s["last_request"]["decode_tok_s"])
            if isinstance(s.get("last_request"), dict) and "decode_tok_s" in s["last_request"]
            else 0.0
        )
        s["kv_cache_mb"] = 0.0
        s["padding_waste_mb"] = 0.0
        return s

    def serve_forever(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return
            if job.cancel.is_set():
                job.emit(nvspool_serve.DONE)
                continue
            self.busy = True
            try:
                if job.kind == "load":
                    ctx = job.args.get("context")
                    if ctx is not None:
                        self.engine.set_context(ctx)
                    self.status_cache = self.engine.status()
                    job.emit(("result", self.status()))
                elif job.kind == "unload":
                    job.emit(("error", ValueError("unload is not supported in standalone dense serve mode")))
                else:
                    args = dict(job.args)
                    args.pop("_target_model", None)
                    use_web = bool(args.pop("_web", False))
                    web_mode = args.pop("_web_mode", "quick")
                    web_config = args.pop("_web_config", None)
                    args["on_text"] = lambda t: job.emit(("text", t))
                    args["on_reasoning"] = lambda t: job.emit(("reasoning", t))
                    args["stop"] = job.cancel.is_set
                    if use_web:
                        from nvspool.web import WebResearchPipeline, load_config

                        cfg = web_config if web_config is not None else load_config()
                        pipeline = WebResearchPipeline(self.engine.complete)
                        res = pipeline.run(
                            args["messages"],
                            cfg,
                            mode=web_mode,
                            strategy=args.get("strategy"),
                            max_tokens=args.get("max_tokens"),
                            temperature=args.get("temperature", 0.0),
                            top_p=args.get("top_p", 1.0),
                            seed=args.get("seed", 0),
                            thinking=args.get("thinking"),
                            reasoning_effort=args.get("reasoning_effort"),
                            stop_strings=args.get("stop_strings"),
                            on_text=args["on_text"],
                            on_reasoning=args["on_reasoning"],
                            on_status=lambda s: job.emit(("status", s)),
                            on_sources=lambda s: job.emit(("sources", s)),
                            stop=args["stop"],
                        )
                        job.emit(
                            (
                                "result",
                                {
                                    "content": res.content,
                                    "reasoning": res.reasoning,
                                    "tool_texts": [],
                                    "finish_reason": res.finish_reason,
                                    "usage": res.usage,
                                    "stats": res.stats
                                    or {"model": f"{self.engine.p.name}:{self.engine.strategy}"},
                                    "sources": [s.to_dict() for s in res.sources],
                                    "queries": res.queries,
                                },
                            )
                        )
                    else:
                        job.emit(("result", self.engine.complete(**args)))
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                job.emit(("error", exc))
            finally:
                self.busy = False
                try:
                    self.status_cache = self.engine.status()
                except Exception:
                    pass
                job.emit(nvspool_serve.DONE)


def serve_dense(
    store_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 11500,
    fr_spec_path: str | Path | bool | None = None,
    blocked_qsdpa_mb: float = 384.0,
    context: int = 32768,
    prefix_cache_dir: str | Path | None = None,
    model_name: Optional[str] = None,
    open_browser: bool = False,
) -> int:
    """Run ``DenseServeEngine`` on the main thread while ``uvicorn`` serves HTTP on a daemon thread."""
    import uvicorn

    print("loading dense runtime on main thread (Stream gpu, 0)...", flush=True)
    engine = DenseServeEngine(
        store_dir,
        fr_spec_path=fr_spec_path,
        blocked_qsdpa_mb=blocked_qsdpa_mb,
        context=context,
        prefix_cache_dir=prefix_cache_dir,
        model_name=model_name,
    )
    # 1-step main-thread self-check verifies Stream(gpu, 0) before opening traffic.
    chk = engine.complete(
        [{"role": "user", "content": "Say OK"}],
        max_tokens=4,
        thinking=False,
    )
    print(
        f"self-check ok ({chk['stats']['decode_tok_s']} tok/s, "
        f"RAM {engine.status()['phys_footprint_gb']:.2f} GB)",
        flush=True,
    )

    worker = _MainThreadWorker(engine)
    app = nvspool_serve.create_app(worker)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    http_err: list[BaseException] = []

    def _run_http() -> None:
        try:
            server.run()
        except BaseException as exc:  # noqa: BLE001
            http_err.append(exc)
        finally:
            worker.stop()

    http_thread = threading.Thread(target=_run_http, daemon=True, name="uvicorn-http")
    http_thread.start()

    url = f"http://{host}:{port}"
    print(
        f"serving {engine.p.name}:{engine.strategy} (context {engine.p.context}, "
        f"main-thread MLX) on {url}",
        flush=True,
    )
    print(f"baseline web app: {url}/", flush=True)

    if open_browser:
        import webbrowser

        webbrowser.open(f"{url}/")

    interrupted = False
    try:
        worker.serve_forever()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        started_ok = bool(getattr(server, "started", False))
        server.should_exit = True
        http_thread.join(timeout=5.0)
        engine.close()
    if http_err:
        raise http_err[0]
    if not interrupted and not started_ok:
        raise RuntimeError(f"HTTP server failed to start on {url}")
    return 0
