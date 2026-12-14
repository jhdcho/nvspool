"""CLI and native ``nvspool`` Web UI / OpenAI server for accelerated ``Qwen4-35B-A3B``.

Subcommands / modes:
  - ``nvspool qwen4-fast [--preset exactfast-mtp|top4fast|exactfast|top4] [--port 11500]``
    Serves the native ``nvspool`` Web UI and OpenAI-compatible ``/v1/chat/completions`` API
    with main-thread ``Stream(gpu, 0)`` execution (``_MainThreadWorker``), O(1) incremental
    detokenizer streaming, native Qwen4 ``reasoning_effort`` mapping, lossless speculative
    sampling (``temperature > 0`` / ``top_p``), and multi-turn NVMe ``PrefixStateCache`` reuse.
  - ``nvspool qwen4-fast fetch-mtp [--out-dir DIR] [--repo Qwen/Qwen4-35B-A3B] [--overwrite]``
    HTTP-Range extracts and Q4-quantizes the 31 official ``mtp.*`` tensors (~0.45 GiB sidecar)
    without downloading the full 70 GB checkpoint.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import numpy as np
from nvspool import profile as nvspool_profile
from nvspool import serve as nvspool_serve
from nvspool import storage as nvspool_storage
from nvspool import sysmem
from nvspool.qwen4_fast.mtp_decode import sample_from_logits
from nvspool.qwen4_fast.mtp_fetch import REPO as DEFAULT_MTP_REPO
from nvspool.qwen4_fast.mtp_fetch import fetch_and_quantize_qwen4_mtp
from nvspool.qwen4_fast.runtime import (
    ALL_PRESET_CHOICES,
    DEFAULT_PRESET,
    PRESET_ORDER,
    PRESETS,
    canonicalize_preset,
)

MODEL_BASE_NAME = "qwen4-35b"

_REASONING_EFFORT_MAP: dict[str, tuple[str, bool]] = {
    "none": ("off", False),
    "off": ("off", False),
    "minimal": ("low", True),
    "low": ("low", True),
    "medium": ("high", True),
    "high": ("high", True),
    "max": ("xhigh", True),
    "xhigh": ("xhigh", True),
}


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


def resolve_default_store_dir() -> Path:
    """Resolve the default ``qwen4-35b`` packed store directory via ``nvspool.profile``."""
    try:
        p = nvspool_profile.resolve(MODEL_BASE_NAME)
        if p.packed is not None:
            return Path(p.packed)
        return Path(nvspool_storage.default_dir(p, "fast"))
    except Exception:
        return Path.home() / ".cache" / "nvspool" / MODEL_BASE_NAME


def resolve_thinking_and_effort(
    thinking: Optional[bool],
    reasoning_effort: Optional[str],
) -> tuple[bool, str]:
    """Map ``(thinking, reasoning_effort)`` onto Qwen4's native ``reasoning_effort`` template levels.

    Defaults to ``thinking=False`` / ``reasoning_effort="off"`` when unspecified.
    """
    if reasoning_effort is not None:
        key = str(reasoning_effort).strip().lower()
        if key in _REASONING_EFFORT_MAP:
            effort, enabled = _REASONING_EFFORT_MAP[key]
            return enabled, effort
    if thinking is True:
        return True, "low"
    return False, "off"


def _save_residual_atomic(path: Path, residual: mx.array) -> None:
    """Atomically persist ``[1, 1, hc*H]`` residual (~16 KiB) as a sibling ``.npy`` sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(np.asarray(residual.astype(mx.float32), dtype=np.float32))
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npy")
    np.save(str(tmp), arr)
    os.replace(str(tmp), str(path))


class _IncrementalTextDecoder:
    """O(1) incremental token-to-text accumulator backed by ``tok.detokenizer`` when available."""

    def __init__(self, tok: Any) -> None:
        self._tok = tok
        self._detok = getattr(tok, "detokenizer", None)
        self._parts: list[str] = []
        self._ids: list[int] = []
        if self._detok is not None and hasattr(self._detok, "reset"):
            self._detok.reset()

    def add_token(self, token_id: int) -> str:
        tid = int(token_id)
        self._ids.append(tid)
        if self._detok is not None and hasattr(self._detok, "add_token"):
            self._detok.add_token(tid)
            seg = getattr(self._detok, "last_segment", "")
            if seg:
                self._parts.append(seg)
            return "".join(self._parts)
        return self._tok.decode(self._ids)

    def add_tokens(self, token_ids: list[int]) -> str:
        if not token_ids:
            return self.text()
        if self._detok is not None and hasattr(self._detok, "add_token"):
            for tid in token_ids:
                t = int(tid)
                self._ids.append(t)
                self._detok.add_token(t)
                seg = getattr(self._detok, "last_segment", "")
                if seg:
                    self._parts.append(seg)
            return "".join(self._parts)
        self._ids.extend(int(t) for t in token_ids)
        return self._tok.decode(self._ids)

    def text(self) -> str:
        if self._detok is not None and hasattr(self._detok, "add_token"):
            return "".join(self._parts)
        return self._tok.decode(self._ids) if self._ids else ""

    def finalize(self) -> str:
        if self._detok is not None and hasattr(self._detok, "finalize"):
            self._detok.finalize()
            seg = getattr(self._detok, "last_segment", "")
            if seg:
                self._parts.append(seg)
            return "".join(self._parts)
        return self.text()


class _Qwen4Profile:
    """Profile shim matching ``nvspool.serve.Worker`` expectations for all 4 Qwen4 presets."""

    def __init__(
        self,
        store_dir: Path,
        preset: str = DEFAULT_PRESET,
        context: int = 32768,
    ) -> None:
        self.name = MODEL_BASE_NAME
        self.strategies = PRESET_ORDER
        self.packed = Path(store_dir)
        self.context = int(context)
        self.tiers = (16, 24, 36)
        self.apply_preset(preset)

    def apply_preset(self, preset: str) -> None:
        spec = PRESETS[preset]
        self.strategy = preset
        self.cap = spec["cap"]
        self.path = spec["path"]
        self.ram_gb = spec["ram_gb"]
        self.size_gb = spec["size_gb"]

    def model_names(self) -> list[str]:
        names = [f"{self.name}:{s}" for s in self.strategies]
        active = f"{self.name}:{self.strategy}"
        if active not in names:
            names.append(active)
        return names


class _ThinkStreamSplitter:
    """Incremental parser routing ``<think>...</think>`` into ``on_reasoning`` and answer into ``on_text``."""

    def __init__(
        self,
        *,
        prompt_ends_in_think: bool,
        on_reasoning: Optional[Callable[[str], None]],
        on_text: Optional[Callable[[str], None]],
    ) -> None:
        self.prompt_ends_in_think = bool(prompt_ends_in_think)
        self.on_reasoning = on_reasoning
        self.on_text = on_text
        self._emitted_reasoning = ""
        self._emitted_content = ""

    def update(self, full_decoded: str) -> None:
        if self.prompt_ends_in_think:
            idx = full_decoded.find("</think>")
            if idx == -1:
                safe = full_decoded[:-8] if len(full_decoded) > 8 else ""
                reasoning_now, content_now = safe, ""
            else:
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
                    reasoning_now = full_decoded[s_idx + 7 : e_idx]
                    content_now = (full_decoded[:s_idx] + full_decoded[e_idx + 8 :]).lstrip("\n")

        content_now = re.sub(r"<tool_call>.*?</tool_call>", "", content_now, flags=re.DOTALL)
        tc_idx = content_now.find("<tool_call>")
        if tc_idx != -1:
            content_now = content_now[:tc_idx]
        elif len(content_now) > 11:
            content_now = content_now[:-11]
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

        visible_final = re.sub(r"<tool_call>.*?</tool_call>", "", content_final, flags=re.DOTALL)
        tc_idx = visible_final.find("<tool_call>")
        if tc_idx != -1:
            visible_final = visible_final[:tc_idx].rstrip()
        if len(visible_final) > len(self._emitted_content):
            delta = visible_final[len(self._emitted_content) :]
            self._emitted_content = visible_final
            if self.on_text is not None:
                self.on_text(delta)
        return reasoning_final, content_final


def _resolve_preset_name(model_or_strategy: Optional[str], fallback: str) -> str:
    if not model_or_strategy:
        return canonicalize_preset(fallback)
    raw = str(model_or_strategy).strip()
    if ":" in raw:
        _, strat = raw.split(":", 1)
        raw = strat.strip()
    elif raw == MODEL_BASE_NAME:
        raw = "default"
    canon = canonicalize_preset(raw)
    if canon in PRESETS:
        return canon
    return canonicalize_preset(fallback)


class Qwen4WebEngine:
    """``nvspool.serve``-compatible multi-preset engine for ``Qwen4-35B-A3B`` (main-thread MLX)."""

    def __init__(
        self,
        store_dir: Path,
        mtp_weights_path: Optional[Path] = None,
        *,
        initial_preset: str = DEFAULT_PRESET,
        context: int = 32768,
        cache_limit_mb: int = 256,
        threads: int = 8,
        prefix_cache_dir: Optional[Path] = None,
        prefix_max_cache_gb: float = 8.0,
        thinking_temp: float = 0.6,
        thinking_top_p: float = 0.95,
        thinking_rep_penalty: float = 1.0,
        lazy_load: bool = False,
    ) -> None:
        initial_preset = canonicalize_preset(initial_preset)
        if initial_preset not in PRESETS:
            raise ValueError(f"Unknown preset {initial_preset!r}; choose from {list(ALL_PRESET_CHOICES)}")
        self.store_dir = Path(store_dir)
        self.mtp_weights_path = (
            Path(mtp_weights_path)
            if mtp_weights_path is not None
            else (self.store_dir / "mtp_q4.safetensors")
        )
        self.cache_limit_mb = int(cache_limit_mb)
        self.threads = int(threads)
        self.prefix_cache_dir = Path(prefix_cache_dir) if prefix_cache_dir is not None else None
        self.prefix_max_cache_gb = float(prefix_max_cache_gb)
        self.thinking_temp = float(thinking_temp)
        self.thinking_top_p = float(thinking_top_p)
        self.thinking_rep_penalty = float(thinking_rep_penalty)
        self.p = _Qwen4Profile(self.store_dir, preset=initial_preset, context=context)
        self.strategy = initial_preset
        self.started = time.time()
        self.rt = None
        self.session = None
        self.requests = 0
        self.last_request: Optional[dict[str, Any]] = None

        self.runtime: Any = None
        self.prefix_cache: Any = None
        self.tokenizer: Any = None
        self.tok: Any = None
        self.tool_parser: Any = None
        self.tool_start: str = "<tool_call>"
        self.tool_end: str = "</tool_call>"

        if not lazy_load:
            self._load_preset(initial_preset)

    def _close_prefix_cache(self) -> None:
        if self.prefix_cache is not None:
            try:
                self.prefix_cache.flush_pending()
            except Exception:
                pass
            try:
                self.prefix_cache.close()
            except Exception:
                pass
            self.prefix_cache = None

    def _res_path(self, prefix_hash: str) -> Path:
        assert self.prefix_cache_dir is not None
        return self.prefix_cache_dir / "mtp_residuals" / f"{prefix_hash}.npy"

    def _unload_runtime(self) -> None:
        self._close_prefix_cache()
        if self.runtime is not None:
            try:
                self.runtime.close()
            except Exception:
                pass
            self.runtime = None
        gc.collect()
        mx.clear_cache()

    def _load_preset(self, preset: str) -> None:
        from nvspool.qwen4_fast.runtime import Qwen4FastRuntime

        preset = canonicalize_preset(preset)
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {list(ALL_PRESET_CHOICES)}")
        if self.runtime is not None and self.strategy == preset:
            return

        self._unload_runtime()
        mx.set_cache_limit(self.cache_limit_mb * 1024 * 1024)

        spec = PRESETS[preset]
        rt_kwargs = dict(spec["runtime_kwargs"])
        rt_kwargs["cache_mb"] = self.cache_limit_mb
        rt_kwargs["threads"] = self.threads
        if rt_kwargs.get("enable_mtp"):
            rt_kwargs["mtp_weights_path"] = self.mtp_weights_path

        print(
            f"[qwen4-fast] loading {MODEL_BASE_NAME}:{preset} "
            f"(cap={spec['cap']}, strategy={spec['strategy']}, mtp={rt_kwargs.get('enable_mtp', False)})...",
            flush=True,
        )
        t0 = time.perf_counter()
        self.runtime = Qwen4FastRuntime(
            self.store_dir,
            cap=spec["cap"],
            strategy=spec["strategy"],
            **rt_kwargs,
        )
        self.strategy = preset
        self.p.apply_preset(preset)
        self.tokenizer = self.runtime.tokenizer
        self.tok = self.tokenizer

        if self.prefix_cache_dir is not None:
            from nvspool.qwen4_fast.prefix_cache import Qwen4PrefixStateCache

            use_mtp_flag = bool(rt_kwargs.get("enable_mtp", False))
            fp_tag = f"{self.runtime.model_fingerprint}_{'mtp' if use_mtp_flag else 'nomtp'}"
            self.prefix_cache = Qwen4PrefixStateCache(
                self.prefix_cache_dir,
                model_fingerprint=fp_tag,
                max_cache_gb=self.prefix_max_cache_gb,
            )

        try:
            from mlx_lm.tokenizer_utils import load as _load_mlx_tok

            _mlx_tok = _load_mlx_tok(self.store_dir)
            self.tok = _mlx_tok
            self.tool_parser = getattr(_mlx_tok, "tool_parser", None)
            self.tool_start = getattr(_mlx_tok, "tool_call_start", None) or "<tool_call>"
            self.tool_end = getattr(_mlx_tok, "tool_call_end", None) or "</tool_call>"
        except Exception:
            pass

        dt = time.perf_counter() - t0
        fp_gb = sysmem.rusage()["phys_footprint"] / 1e9
        print(
            f"[qwen4-fast] ready {MODEL_BASE_NAME}:{preset} in {dt:.2f}s (RAM {fp_gb:.2f} GB)",
            flush=True,
        )

    def set_strategy(self, strategy: str) -> None:
        preset = _resolve_preset_name(strategy, self.strategy)
        if preset != self.strategy or self.runtime is None:
            self._load_preset(preset)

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
            "pool_experts": int(self.p.cap) if isinstance(self.p.cap, int) else 0,
            "last_request": self.last_request,
        }

    def close(self) -> None:
        self._unload_runtime()

    def _format_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool,
        reasoning_effort: str = "off",
        tools: Any = None,
    ) -> tuple[list[int], bool]:
        from nvspool.chat import normalize_messages

        tok = self.tokenizer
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

        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": bool(enable_thinking),
            "reasoning_effort": str(reasoning_effort),
        }
        if norm_tools:
            kwargs["tools"] = norm_tools
        try:
            prompt_str = tok.apply_chat_template(norm_msgs, **kwargs)
        except TypeError:
            kwargs.pop("reasoning_effort", None)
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
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        seed: int = 0,
        stop_strings: Optional[list[str]] = None,
        thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        repetition_penalty: Optional[float] = None,
        on_text: Optional[Callable[[str], None]] = None,
        on_reasoning: Optional[Callable[[str], None]] = None,
        stop: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        target_preset = _resolve_preset_name(strategy, self.strategy)
        if self.runtime is None or target_preset != self.strategy:
            self._load_preset(target_preset)

        rt = self.runtime
        tok = self.tok if self.tok is not None else self.tokenizer
        enable_thinking, effort_level = resolve_thinking_and_effort(thinking, reasoning_effort)
        cap_tokens = int(max_tokens) if max_tokens is not None else (8192 if enable_thinking else 4096)

        # Sampling resolution:
        # - Omitted temperature (None) + thinking ON -> Qwen4 thinking default (0.6, 0.95)
        # - Omitted temperature (None) + thinking OFF -> greedy (0.0, 1.0)
        # - Explicit temperature (including 0.0 for greedy) -> honored verbatim
        if temperature is None:
            eff_temp = self.thinking_temp if enable_thinking else 0.0
            eff_top_p = (self.thinking_top_p if enable_thinking else 1.0) if top_p is None else float(top_p)
        else:
            eff_temp = max(0.0, float(temperature))
            eff_top_p = 1.0 if top_p is None else float(top_p)
        eff_rep_pen = (
            float(repetition_penalty)
            if repetition_penalty is not None
            else (self.thinking_rep_penalty if enable_thinking else 1.0)
        )
        rng = np.random.default_rng(int(seed) if int(seed) != 0 else None) if eff_temp > 0.0 else None

        prompt_ids, prompt_ends_in_think = self._format_messages(
            messages,
            enable_thinking=enable_thinking,
            reasoning_effort=effort_level,
            tools=tools,
        )
        if not prompt_ids:
            raise ValueError("Formatted prompt encoded to 0 tokens")
        ctx_limit = int(self.p.context)
        if len(prompt_ids) >= ctx_limit:
            raise ValueError(
                f"Prompt length ({len(prompt_ids)} tokens) exceeds configured context limit ({ctx_limit})"
            )
        cap_tokens = min(cap_tokens, ctx_limit - len(prompt_ids))
        eos = rt._eos_ids()

        rt.begin_request(len(prompt_ids))
        use_mtp = bool(rt.enable_mtp and rt.mtp is not None and rt.replay_ssm is not None)

        cache: Any = None
        mtp_cache: Any = None
        last_residual: Any = None
        logits: Any = None

        generated: list[int] = []
        finish_reason = "stop"
        mtp_cycles = 0
        mtp_accepted_total = 0
        reused_tokens = 0
        restore_s = 0.0
        suffix_ids = list(prompt_ids)
        prefill_s = 0.0
        prefill_tok_s = 0.0
        t_dec0 = time.perf_counter()

        inc_decoder = _IncrementalTextDecoder(tok)
        splitter = _ThinkStreamSplitter(
            prompt_ends_in_think=prompt_ends_in_think,
            on_reasoning=on_reasoning,
            on_text=on_text,
        )

        try:
            # Multi-turn NVMe PrefixStateCache restore (F_NOCACHE)
            prev_r_tail: Any = None
            if self.prefix_cache is not None and len(prompt_ids) >= 64:
                try:
                    self.prefix_cache.flush_pending()
                    ph, mlen = self.prefix_cache.match_longest_prefix(prompt_ids, gdn_dtype="fp32")
                    if ph is not None and 64 <= int(mlen) < len(prompt_ids):
                        if use_mtp:
                            res_p = self._res_path(ph)
                            if res_p.is_file():
                                cache = rt.make_cache()
                                mtp_cache = rt.make_mtp_cache()
                                restored = self.prefix_cache.restore(ph, [*cache, mtp_cache])
                                res_np = np.load(str(res_p))
                                target_dtype = (
                                    cache[0].cache[0].dtype
                                    if (cache and hasattr(cache[0], "cache") and cache[0].cache[0] is not None)
                                    else mx.bfloat16
                                )
                                prev_r_tail = mx.array(res_np).astype(target_dtype)
                                reused_tokens = int(mlen)
                                restore_s = float(restored.get("restore_seconds", 0.0))
                                suffix_ids = prompt_ids[reused_tokens:]
                        else:
                            cache = rt.make_cache()
                            restored = self.prefix_cache.restore(ph, cache)
                            reused_tokens = int(mlen)
                            restore_s = float(restored.get("restore_seconds", 0.0))
                            suffix_ids = prompt_ids[reused_tokens:]
                except Exception as exc:
                    print(
                        f"[qwen4-fast] prefix-cache restore failed ({type(exc).__name__}: {exc}); "
                        "falling back to cold prefill",
                        file=sys.stderr,
                        flush=True,
                    )
                    cache = None
                    mtp_cache = None
                    prev_r_tail = None
                    reused_tokens = 0
                    restore_s = 0.0
                    suffix_ids = list(prompt_ids)

            eff_chunk = int(getattr(rt, "prefill_chunk", 512))
            if use_mtp:
                logits, cache, mtp_cache, last_residual, p_stats = rt._prefill_with_mtp(
                    suffix_ids,
                    cache=cache,
                    mtp_cache=mtp_cache,
                    pos0=reused_tokens,
                    prev_r_tail=prev_r_tail,
                    chunk=eff_chunk,
                    _in_request=True,
                )
            else:
                logits, cache, p_stats = rt.prefill(
                    suffix_ids,
                    cache=cache,
                    pos0=reused_tokens,
                    chunk=eff_chunk,
                    _in_request=True,
                )
            prefill_s = float(p_stats["prefill_seconds"])
            prefill_tok_s = len(suffix_ids) / max(prefill_s, 1e-9)

            first_tok = (
                sample_from_logits(
                    logits[0, -1],
                    temperature=eff_temp,
                    top_p=eff_top_p,
                    repetition_penalty=eff_rep_pen,
                    rng=rng,
                )
                if (eff_temp > 0.0 and rng is not None)
                else int(mx.argmax(logits[0, -1]).item())
            )

            # Save post-prefill boundary asynchronously (F_NOCACHE) before decode mutates cache
            if self.prefix_cache is not None and len(prompt_ids) >= 64 and len(suffix_ids) > 0:
                try:
                    if use_mtp and mtp_cache is not None and last_residual is not None:
                        save_info = self.prefix_cache.save(
                            prompt_ids,
                            [*cache, mtp_cache],
                            next_token_id=first_tok,
                            gdn_dtype="fp32",
                            async_write=True,
                        )
                        _save_residual_atomic(self._res_path(str(save_info["prefix_hash"])), last_residual)
                    else:
                        self.prefix_cache.save(
                            prompt_ids,
                            cache,
                            next_token_id=first_tok,
                            gdn_dtype="fp32",
                            async_write=True,
                        )
                except Exception:
                    pass

            mx.clear_cache()

            t_dec0 = time.perf_counter()
            if cap_tokens > 0:
                if first_tok not in eos:
                    generated.append(first_tok)
                    full_decoded = inc_decoder.add_token(first_tok)
                    first_stop = _earliest_stop_index(full_decoded, stop_strings)
                    if first_stop != -1:
                        splitter.update(full_decoded[:first_stop])
                    else:
                        splitter.update(_safe_stream_prefix(full_decoded, stop_strings))

                        if use_mtp and cap_tokens > 1:
                            from nvspool.qwen4_fast.mtp_decode import qwen4_mtp_draft_and_verify_step

                            embed_mod = rt._embed_module()
                            lm_head = rt._lm_head()
                            cur_tok = first_tok
                            pending_catchup = None

                            while len(generated) < cap_tokens:
                                if stop is not None and stop():
                                    finish_reason = "stop"
                                    break
                                rem = cap_tokens - len(generated)
                                cur_d = max(1, min(int(rt.mtp_draft_depth), rem))

                                def _begin_verify(n_ver: int) -> None:
                                    rt.begin_token(
                                        len(prompt_ids) + len(generated) - 1,
                                        batch_size=int(n_ver),
                                    )

                                def _end_verify() -> None:
                                    rt.end_token()

                                st = qwen4_mtp_draft_and_verify_step(
                                    last_token=cur_tok,
                                    last_residual=last_residual,
                                    cache=cache,
                                    mtp_cache=mtp_cache,
                                    mtp=rt.mtp,
                                    replay_ssm=rt.replay_ssm,
                                    model=rt.model,
                                    embed_fn=embed_mod,
                                    lm_head_or_frspec=lm_head,
                                    num_draft=cur_d,
                                    max_draft_depth=cur_d,
                                    adaptive_depth=bool(rt.enable_svip),
                                    pending_mtp_catchup=pending_catchup,
                                    async_rollback=True,
                                    begin_verify_fn=_begin_verify,
                                    end_verify_fn=_end_verify,
                                    temperature=eff_temp,
                                    top_p=eff_top_p,
                                    repetition_penalty=eff_rep_pen,
                                    recent_tokens=generated[:-1][-256:] if eff_rep_pen > 1.0 else None,
                                    rep_window=256 if eff_rep_pen > 1.0 else None,
                                    rng=rng,
                                )
                                mtp_cycles += 1
                                emitted = [int(t) for t in st["accepted_tokens"]]
                                mtp_accepted_total += len(emitted)
                                cur_tok = int(st["next_tok"])
                                last_residual = st["last_residual"]
                                pending_catchup = st.get("pending_mtp_catchup")

                                hit_eos = False
                                new_toks: list[int] = []
                                for t in emitted:
                                    if t in eos:
                                        hit_eos = True
                                        break
                                    generated.append(t)
                                    new_toks.append(t)
                                    if len(generated) >= cap_tokens:
                                        break

                                full_decoded = inc_decoder.add_tokens(new_toks)
                                stop_pos = _earliest_stop_index(full_decoded, stop_strings)
                                if stop_pos != -1:
                                    splitter.update(full_decoded[:stop_pos])
                                    break

                                splitter.update(_safe_stream_prefix(full_decoded, stop_strings))
                                if hit_eos:
                                    break
                            else:
                                finish_reason = "length"
                        else:
                            cur_tok = first_tok
                            for step_i in range(1, cap_tokens):
                                if stop is not None and stop():
                                    finish_reason = "stop"
                                    break
                                rt.begin_token(len(prompt_ids) + step_i - 1)
                                logits = rt.model(mx.array([[cur_tok]], dtype=mx.int32), cache=cache)
                                cur_tok = (
                                    sample_from_logits(
                                        logits[0, -1],
                                        temperature=eff_temp,
                                        top_p=eff_top_p,
                                        repetition_penalty=eff_rep_pen,
                                        recent_tokens=generated[-256:] if eff_rep_pen > 1.0 else None,
                                        rng=rng,
                                    )
                                    if ((eff_temp > 0.0 and rng is not None) or eff_rep_pen > 1.0)
                                    else int(mx.argmax(logits[0, -1]).item())
                                )
                                rt.end_token()
                                if cur_tok in eos:
                                    break
                                generated.append(cur_tok)
                                full_decoded = inc_decoder.add_token(cur_tok)
                                stop_pos = _earliest_stop_index(full_decoded, stop_strings)
                                if stop_pos != -1:
                                    splitter.update(full_decoded[:stop_pos])
                                    break
                                splitter.update(_safe_stream_prefix(full_decoded, stop_strings))
                            else:
                                if len(generated) >= cap_tokens:
                                    finish_reason = "length"
        finally:
            if use_mtp and rt.replay_ssm is not None:
                try:
                    rt.replay_ssm.wait_rollback()
                except Exception:
                    pass
            try:
                rt.end_request()
            except Exception:
                pass
            if getattr(rt, "store", None) is not None and hasattr(rt.store, "ledger"):
                rt.store.ledger.clear()
            del cache, mtp_cache, last_residual, logits
            gc.collect()
            mx.clear_cache()

        final_decoded = inc_decoder.finalize() if generated else ""
        final_stop = _earliest_stop_index(final_decoded, stop_strings)
        if final_stop != -1:
            final_decoded = final_decoded[:final_stop]
        reasoning_text, raw_content = splitter.finalize(final_decoded)

        tool_texts: list[str] = []
        if tools and self.tool_start and self.tool_end and self.tool_start in raw_content:
            pat = re.compile(re.escape(self.tool_start) + r"(.*?)" + re.escape(self.tool_end), re.DOTALL)
            tool_texts = [m.group(1).strip() for m in pat.finditer(raw_content) if m.group(1).strip()]
            content_text = pat.sub("", raw_content).strip()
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
            "prefill_seconds": round(prefill_s + restore_s, 3),
            "restore_seconds": round(restore_s, 3),
            "mb_per_reply_token": 0.0,
            "waiting_layers_per_token": 0.0,
            "finish_reason": finish_reason,
            "temperature": round(eff_temp, 3),
            "top_p": round(eff_top_p, 3),
            "mtp_mean_al": round(mtp_accepted_total / max(mtp_cycles, 1), 2) if mtp_cycles else 1.0,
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
    """``nvspool.serve.Worker``-compatible dispatcher executing all MLX ops on the main thread."""

    def __init__(self, engine: Qwen4WebEngine) -> None:
        self.engine = engine
        self.catalog: dict[str, Any] = {}
        self.open_model = None
        self.default_context = engine.p.context
        self.max_batch = 1
        job_queue_cls = getattr(nvspool_serve, "_JobQueue", queue.Queue)
        self.jobs = job_queue_cls()
        self.busy = False
        self.loading: Optional[str] = None
        self.started = engine.started
        self.status_cache = engine.status()

    def submit(self, job: Any) -> None:
        self.jobs.put(job)

    def stop(self) -> None:
        """Signal ``serve_forever()`` to exit cleanly."""
        self.jobs.put(None)

    def available(self) -> dict[str, Any]:
        p = self.engine.p
        api_strategies = [s for s in ALL_PRESET_CHOICES if s != "default"]
        return {
            p.name: {
                "name": p.name,
                "store": str(p.packed),
                "storage": "fast",
                "default_strategy": DEFAULT_PRESET,
                "strategies": api_strategies,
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
        s["can_switch"] = True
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
        import traceback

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
                    target = job.args.get("strategy") or job.args.get("model")
                    if target:
                        preset = _resolve_preset_name(target, self.engine.strategy)
                        self.loading = f"{MODEL_BASE_NAME}:{preset}"
                        self.engine.set_strategy(preset)
                        self.loading = None
                    self.status_cache = self.engine.status()
                    job.emit(("result", self.status()))
                elif job.kind == "unload":
                    self.engine.close()
                    self.status_cache = self.engine.status()
                    job.emit(("result", self.status()))
                else:
                    args = dict(job.args)
                    target_model = args.pop("_target_model", None)
                    if target_model and not args.get("strategy"):
                        args["strategy"] = _resolve_preset_name(target_model, self.engine.strategy)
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
                self.loading = None
                self.busy = False
                try:
                    self.status_cache = self.engine.status()
                except Exception:
                    pass
                job.emit(nvspool_serve.DONE)


def _inject_omitted_thinking_defaults(body: dict[str, Any], engine: Qwen4WebEngine) -> dict[str, Any]:
    """Fill Qwen4 thinking temperature/top_p defaults ONLY when omitted from an API payload.

    Explicit ``temperature: 0`` is preserved verbatim as greedy decoding.
    """
    enable_thinking, _ = resolve_thinking_and_effort(body.get("thinking"), body.get("reasoning_effort"))
    if not enable_thinking:
        return body
    if "temperature" in body and body["temperature"] is not None:
        return body
    out = dict(body)
    out["temperature"] = float(engine.thinking_temp)
    if "top_p" not in out or out["top_p"] is None:
        out["top_p"] = float(engine.thinking_top_p)
    return out


def _create_qwen4_app(worker: _MainThreadWorker) -> Any:
    """Create the FastAPI app with middleware that preserves explicit ``temperature: 0``."""
    app = nvspool_serve.create_app(worker)

    class _ThinkingDefaultsMiddleware:
        def __init__(self, app: Any) -> None:
            self.app = app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if (
                scope.get("type") == "http"
                and scope.get("method") == "POST"
                and scope.get("path") == "/v1/chat/completions"
            ):
                chunks: list[bytes] = []
                while True:
                    msg = await receive()
                    chunks.append(msg.get("body", b""))
                    if not msg.get("more_body", False):
                        break
                raw = b"".join(chunks)
                patched = raw
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                    if isinstance(parsed, dict):
                        updated = _inject_omitted_thinking_defaults(parsed, worker.engine)
                        if updated is not parsed:
                            patched = json.dumps(updated).encode("utf-8")
                except Exception:
                    pass
                delivered = False

                async def _replay_receive() -> dict[str, Any]:
                    nonlocal delivered
                    if not delivered:
                        delivered = True
                        return {"type": "http.request", "body": patched, "more_body": False}
                    return await receive()

                await self.app(scope, _replay_receive, send)
                return
            await self.app(scope, receive, send)

    app.add_middleware(_ThinkingDefaultsMiddleware)
    return app


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="nvspool qwen4-fast",
        description="Serve accelerated Qwen4-35B-A3B (exactfast-mtp / top4fast / exactfast / top4) via nvspool Web UI.",
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11500)
    ap.add_argument("--store-dir", default=None, help="Packed qwen4-35b store directory (defaults to nvspool profile)")
    ap.add_argument(
        "--mtp-weights",
        default=None,
        help="Path to mtp_q4.safetensors (defaults to <store-dir>/mtp_q4.safetensors)",
    )
    ap.add_argument("--preset", choices=ALL_PRESET_CHOICES, default=DEFAULT_PRESET)
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--cache-limit-mb", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--open-browser", action="store_true", help="Open the local Web UI in the default browser")
    ap.add_argument(
        "--prefix-cache-dir",
        default=None,
        help="Directory for NVMe multi-turn PrefixStateCache (defaults to <store-dir>/.prefix_cache)",
    )
    ap.add_argument("--prefix-max-cache-gb", type=float, default=8.0)
    ap.add_argument("--no-prefix-cache", action="store_true", help="Disable multi-turn NVMe PrefixStateCache")
    ap.add_argument("--thinking-temp", type=float, default=0.6)
    ap.add_argument("--thinking-top-p", type=float, default=0.95)
    ap.add_argument("--thinking-rep-penalty", type=float, default=1.0)
    ap.add_argument("--skip-self-check", action="store_true")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU-only smoke test: build FastAPI app and verify all 4 presets without loading weights.",
    )
    return ap


def _build_fetch_mtp_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="nvspool qwen4-fast fetch-mtp",
        description="HTTP-Range fetch and Q4-quantize official Qwen4-35B-A3B MTP sidecar (~0.45 GiB).",
    )
    ap.add_argument(
        "--out-dir",
        "--store-dir",
        dest="out_dir",
        default=None,
        help="Output store directory (defaults to qwen4-35b store dir)",
    )
    ap.add_argument("--repo", default=DEFAULT_MTP_REPO)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--overwrite", action="store_true")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "fetch-mtp":
        fap = _build_fetch_mtp_parser()
        fargs = fap.parse_args(raw_argv[1:])
        out_dir = Path(fargs.out_dir) if fargs.out_dir else resolve_default_store_dir()
        fetch_and_quantize_qwen4_mtp(
            out_dir,
            repo=fargs.repo,
            bits=fargs.bits,
            group_size=fargs.group_size,
            overwrite=fargs.overwrite,
        )
        return 0

    ap = build_parser()
    args = ap.parse_args(raw_argv)

    store_dir = Path(args.store_dir) if args.store_dir else resolve_default_store_dir()
    mtp_weights = Path(args.mtp_weights) if args.mtp_weights else (store_dir / "mtp_q4.safetensors")
    if args.no_prefix_cache:
        prefix_cache_dir: Optional[Path] = None
    elif args.prefix_cache_dir:
        prefix_cache_dir = Path(args.prefix_cache_dir)
    else:
        prefix_cache_dir = store_dir / ".prefix_cache"

    if args.dry_run:
        resolved_preset = canonicalize_preset(args.preset)
        engine = Qwen4WebEngine(
            store_dir,
            mtp_weights,
            initial_preset=resolved_preset,
            context=args.context,
            cache_limit_mb=args.cache_limit_mb,
            threads=args.threads,
            prefix_cache_dir=prefix_cache_dir,
            prefix_max_cache_gb=args.prefix_max_cache_gb,
            thinking_temp=args.thinking_temp,
            thinking_top_p=args.thinking_top_p,
            thinking_rep_penalty=args.thinking_rep_penalty,
            lazy_load=True,
        )
        worker = _MainThreadWorker(engine)
        app = _create_qwen4_app(worker)
        avail = worker.available()
        model_names = avail[MODEL_BASE_NAME]["model_names"]
        expected_names = [f"{MODEL_BASE_NAME}:{p}" for p in PRESET_ORDER]
        active_name = f"{MODEL_BASE_NAME}:{resolved_preset}"
        if active_name not in expected_names:
            expected_names.append(active_name)
        assert model_names == expected_names, model_names
        assert worker.status()["model"] == active_name
        routes = sorted({getattr(r, "path", "") for r in app.routes if getattr(r, "path", "")})
        print(
            json.dumps(
                {
                    "dry_run": "PASS",
                    "default_model": worker.status()["model"],
                    "models": model_names,
                    "host": args.host,
                    "port": args.port,
                    "prefix_cache_dir": str(prefix_cache_dir) if prefix_cache_dir else None,
                    "thinking_temp": args.thinking_temp,
                    "thinking_top_p": args.thinking_top_p,
                    "routes": routes,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    import uvicorn

    engine = Qwen4WebEngine(
        store_dir,
        mtp_weights,
        initial_preset=args.preset,
        context=args.context,
        cache_limit_mb=args.cache_limit_mb,
        threads=args.threads,
        prefix_cache_dir=prefix_cache_dir,
        prefix_max_cache_gb=args.prefix_max_cache_gb,
        thinking_temp=args.thinking_temp,
        thinking_top_p=args.thinking_top_p,
        thinking_rep_penalty=args.thinking_rep_penalty,
        lazy_load=False,
    )

    if not args.skip_self_check:
        chk = engine.complete(
            [{"role": "user", "content": "Say OK"}],
            max_tokens=6,
            thinking=False,
        )
        print(
            f"[qwen4-fast] self-check ok ({chk['stats']['decode_tok_s']} tok/s, "
            f"AL={chk['stats']['mtp_mean_al']}, RAM {engine.status()['phys_footprint_gb']:.2f} GB)",
            flush=True,
        )

    worker = _MainThreadWorker(engine)
    app = _create_qwen4_app(worker)
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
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

    url = f"http://{args.host}:{args.port}"
    print(
        f"serving {engine.p.name}:{engine.strategy} (presets={list(PRESET_ORDER)}, "
        f"context={engine.p.context}, main-thread MLX) on {url}",
        flush=True,
    )
    print(f"web chat UI: {url}/", flush=True)
    if args.open_browser:
        import webbrowser

        threading.Timer(0.6, webbrowser.open, args=(f"{url}/",)).start()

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


if __name__ == "__main__":
    raise SystemExit(main())
