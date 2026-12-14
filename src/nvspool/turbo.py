"""Generalized ``:turbo`` all-resident MoE runtime and serve engine for NVSpool.

Provides a shared, zero-sync pure-GPU ``:turbo`` backend for MoE families outside
``qwen4_fast`` (e.g. ``qwen36-35b:turbo``, ``gemma4-26b:turbo``, ``glm47-flash:turbo``,
and future MoE models):

- **All-resident Path-C expert bank + Resident-Bypass**: preloads every expert into
  stacked slot tensors (clearing Metal cache every 4 layers to prevent fragmentation)
  and dispatches via pure-GPU ``install_resident_bypass`` (0 host syncs/layer,
  ``sorted_indices=True`` coalesced ``gather_qmm`` on prefill chunks).
- **Automatic untied ``DiskEmbedTokens``**: offloads ``embed_tokens`` from unified RAM
  via ``F_NOCACHE`` ``pread`` + ``VocabBitset`` whenever ``tie_word_embeddings`` is false.
- **Family-aware ``GatedDeltaNet`` ``in_proj`` fusion**: fuses ``in_proj_{qkv,z,a,b}``
  into one ``QuantizedLinear`` on ``qwen3_5_moe`` (``-90`` GEMV launches/pass, ``+0 B`` RAM).
- **Long-context KV compression & bounded prefill**: upgrades standard global ``KVCache``
  layers to ``QuantizedKVCache(bits=4, group_size=64)`` on standard-GQA families
  (``qwen3_5_moe``, ``gemma4``) while keeping ``ArraysCache`` (GDN), ``RotatingKVCache``
  (sliding), and MLA caches untouched, paired with ``nvspool.attention.install(256)`` and
  last-chunk-only ``lm_head`` projection.
- **NVMe ``PrefixStateCache``**: persists turn-boundary caches (``ArraysCache``, ``KVCache``,
  ``QuantizedKVCache``, ``RotatingKVCache``) via ``F_NOCACHE`` for sub-second multi-turn
  prefix restore without reserving an in-RAM prefix cache.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from nvspool import attention as nvspool_attention
from nvspool.chat import (
    HIDDEN_BLOCKS,
    INKLING_TOOL,
    STRIP_MARKERS,
    drop_tool_headers,
    extract_reasoning_blocks,
    inkling_tool_parser,
    normalize_messages,
    split_tool_blocks,
    strip_markers as _strip_markers,
)
from nvspool.core import Runtime
from nvspool.profile import Profile, home, resolve, validate_context
from nvspool.qwen4_fast.embed_store import Qwen4DiskEmbedTokens, Qwen4EmbedStore
from nvspool.qwen4_fast.prefix_cache import Qwen4PrefixStateCache, compute_model_fingerprint
from nvspool.qwen4_fast.resident_bypass import (
    bypass_stats,
    install_resident_bypass,
    uninstall_resident_bypass,
)
from nvspool.sysmem import rusage

_GDN_IN_PROJ_NAMES: tuple[str, str, str, str] = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
)
_QWEN35_FUSED_CLASSES: dict[type, type] = {}
_QWEN35_GDN_UPDATE: Optional[Callable[..., Any]] = None

# Model types where standard global KVCache layers cleanly support 4-bit QuantizedKVCache
# via mlx-lm's quantized_scaled_dot_product_attention + nvspool.attention.blocked_sdpa.
_Q4_KV_MODEL_TYPES = frozenset({"qwen3_5_moe", "qwen3_5_moe_text", "gemma4", "gemma4_text"})
_QWEN35_GDN_MODEL_TYPES = frozenset({"qwen3_5_moe", "qwen3_5_moe_text"})


def _get_qwen35_gated_delta_update() -> Callable[..., Any]:
    """Lazily resolve ``gated_delta_update`` across mlx-lm 0.31 and 0.32+ layouts."""
    global _QWEN35_GDN_UPDATE
    if _QWEN35_GDN_UPDATE is None:
        try:
            from mlx_lm.models.gated_delta import gated_delta_update as fn
        except ImportError:
            from mlx_lm.layers.recurrent import gated_delta_update as fn
        _QWEN35_GDN_UPDATE = fn
    return _QWEN35_GDN_UPDATE


def _fused_qwen35_gdn_call(
    self: Any,
    inputs: mx.array,
    mask: Optional[mx.array] = None,
    cache: Optional[Any] = None,
) -> mx.array:
    """Drop-in fused forward matching ``mlx_lm.models.qwen3_5.GatedDeltaNet.__call__``."""
    B, S, _ = inputs.shape
    sharding_group = getattr(self, "sharding_group", None)
    if sharding_group is not None:
        from mlx.nn.layers.distributed import sum_gradients

        inputs = sum_gradients(sharding_group)(inputs)

    fused = self.in_proj_fused(inputs)
    qkv, z_flat, a, b = mx.split(fused, self._nvspool_gdn_splits, axis=-1)
    z = z_flat.reshape(B, S, self.num_v_heads, self.head_v_dim)

    if cache is not None and cache[0] is not None:
        conv_state = cache[0]
    else:
        conv_state = mx.zeros(
            (B, self.conv_kernel_size - 1, self.conv_dim),
            dtype=inputs.dtype,
        )

    if mask is not None:
        qkv = mx.where(mask[..., None], qkv, 0)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    if cache is not None:
        n_keep = self.conv_kernel_size - 1
        if cache.lengths is not None:
            ends = mx.clip(cache.lengths, 0, S)
            positions = (ends[:, None] + mx.arange(n_keep))[..., None]
            cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
        else:
            cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
    conv_out = nn.silu(self.conv1d(conv_input))

    q_raw, k_raw, v_raw = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
    q = q_raw.reshape(B, S, self.num_k_heads, self.head_k_dim)
    k = k_raw.reshape(B, S, self.num_k_heads, self.head_k_dim)
    v = v_raw.reshape(B, S, self.num_v_heads, self.head_v_dim)

    state = cache[1] if cache is not None else None
    inv_scale = k.shape[-1] ** -0.5
    q = (inv_scale**2) * mx.fast.rms_norm(q, None, 1e-6)
    k = inv_scale * mx.fast.rms_norm(k, None, 1e-6)

    gated_delta_update = _get_qwen35_gated_delta_update()
    out, state = gated_delta_update(
        q,
        k,
        v,
        a,
        b,
        self.A_log,
        self.dt_bias,
        state,
        mask,
        use_kernel=not self.training,
    )

    if cache is not None:
        cache[1] = state
        cache.advance(S)

    out = self.norm(out, z)
    out = self.out_proj(out.reshape(B, S, -1))
    if sharding_group is not None:
        out = mx.distributed.all_sum(out, group=sharding_group)
    return out


def _make_fused_qwen35_gdn_class(orig_cls: type) -> type:
    cls = _QWEN35_FUSED_CLASSES.get(orig_cls)
    if cls is None:
        cls = type(
            f"FusedQwen35{orig_cls.__name__}",
            (orig_cls,),
            {"__call__": _fused_qwen35_gdn_call, "_nvspool_gdn_fused": True},
        )
        _QWEN35_FUSED_CLASSES[orig_cls] = cls
    return cls


def fuse_qwen35_gdn(model: Any) -> dict[str, Any]:
    """Fuse ``in_proj_{qkv,z,a,b}`` on ``qwen3_5`` ``GatedDeltaNet`` layers in-place (``+0 B`` RAM)."""
    layers = None
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    if hasattr(inner, "layers"):
        layers = inner.layers
    if not layers:
        return {"layers_fused": 0, "skipped": 0}

    fused_count = 0
    skipped = 0
    for layer in layers:
        mod = getattr(layer, "linear_attn", None)
        if mod is None or getattr(mod, "_nvspool_gdn_fused", False):
            continue
        projs = [getattr(mod, name, None) for name in _GDN_IN_PROJ_NAMES]
        if not all(isinstance(p, nn.QuantizedLinear) for p in projs):
            skipped += 1
            continue
        p0 = projs[0]
        if not all(
            p.bits == p0.bits
            and p.group_size == p0.group_size
            and p.mode == p0.mode
            and p.weight.shape[1] == p0.weight.shape[1]
            and (getattr(p, "biases", None) is not None) == (getattr(p0, "biases", None) is not None)
            and getattr(p, "bias", None) is None
            for p in projs[1:]
        ) or getattr(p0, "bias", None) is not None:
            skipped += 1
            continue

        out_dims = [int(p.weight.shape[0]) for p in projs]
        in_dim = int(p0.weight.shape[1]) * (32 // int(p0.bits)) if p0.weight.dtype == mx.uint32 else int(mod.hidden_size)
        if hasattr(mod, "hidden_size"):
            in_dim = int(mod.hidden_size)
        splits = [
            out_dims[0],
            out_dims[0] + out_dims[1],
            out_dims[0] + out_dims[1] + out_dims[2],
        ]

        fused_proj = nn.QuantizedLinear(
            in_dim,
            sum(out_dims),
            bias=False,
            group_size=p0.group_size,
            bits=p0.bits,
            mode=p0.mode,
        )
        fused_proj.weight = mx.concatenate([p.weight for p in projs], axis=0)
        fused_proj.scales = mx.concatenate([p.scales for p in projs], axis=0)
        if getattr(p0, "biases", None) is not None:
            fused_proj.biases = mx.concatenate([p.biases for p in projs], axis=0)
        mx.eval(fused_proj.parameters())

        for name in _GDN_IN_PROJ_NAMES:
            delattr(mod, name)
        mod.in_proj_fused = fused_proj
        object.__setattr__(mod, "_nvspool_gdn_splits", splits)
        mod.__class__ = _make_fused_qwen35_gdn_class(type(mod))
        fused_count += 1

    if fused_count:
        mx.clear_cache()
    return {"layers_fused": fused_count, "skipped": skipped}


def _model_type_of(config: dict[str, Any]) -> str:
    tc = config.get("text_config")
    if isinstance(tc, dict) and tc.get("model_type"):
        return str(tc["model_type"])
    return str(config.get("model_type") or "")


def _is_tied_embeddings(config: dict[str, Any]) -> bool:
    tc = config.get("text_config")
    if isinstance(tc, dict) and "tie_word_embeddings" in tc:
        return bool(tc["tie_word_embeddings"])
    return bool(config.get("tie_word_embeddings", False))


def _project_last_hidden(model: Any, h: mx.array) -> Optional[mx.array]:
    """Project only the final token hidden state ``h[:, -1:, :]`` through ``lm_head`` (+ softcap)."""
    h_last = h[:, -1:, :]
    # Inkling 2 layout: model.model.language_model + model.lm_head + args.text.final_logit_softcapping
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model, "lm_head"):
        out = model.lm_head(h_last)
        text = getattr(getattr(model, "args", None), "text", None)
        softcap = getattr(text, "final_logit_softcapping", None)
        if softcap is not None:
            cap = float(softcap)
            out = mx.tanh(out.astype(mx.float32) / cap) * cap
        unpadded = getattr(text, "unpadded_vocab_size", None)
        if unpadded is not None:
            out = out[..., : int(unpadded)]
        return out

    lm = getattr(model, "language_model", model)
    tie = bool(getattr(lm, "tie_word_embeddings", False))
    if tie:
        inner = getattr(lm, "model", None)
        emb = getattr(inner, "embed_tokens", None) if inner is not None else None
        if emb is None or not hasattr(emb, "as_linear"):
            return None
        out = emb.as_linear(h_last)
    else:
        lm_head = getattr(lm, "lm_head", None)
        if lm_head is None:
            return None
        out = lm_head(h_last)

    softcap = getattr(lm, "final_logit_softcapping", None)
    if softcap is None:
        args = getattr(lm, "args", None)
        softcap = getattr(args, "final_logit_softcapping", None) if args is not None else None
    if softcap is not None:
        cap = float(softcap)
        out = mx.tanh(out / cap) * cap
    return out


def _forward_trunk_only(model: Any, chunk: mx.array, cache: list[Any]) -> Optional[mx.array]:
    """Run only the transformer trunk (skipping ``lm_head``) when the model exposes a text trunk."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model(chunk, cache=cache)
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", None)
    if inner is None:
        return None
    return inner(chunk, cache=cache)


def _sample_next_mx(
    logits_1d: mx.array,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> mx.array:
    """Sample next token ID as a 0-D MLX scalar array (stays on GPU for ``mx.async_eval`` pipelining)."""
    if temperature <= 0.0:
        return mx.argmax(logits_1d).astype(mx.int32)
    scaled = logits_1d.astype(mx.float32) / float(temperature)
    if 0.0 < top_p < 1.0:
        probs = mx.softmax(scaled, axis=-1)
        order = mx.argsort(-probs)
        sorted_probs = probs[order]
        cdf = mx.cumsum(sorted_probs)
        keep = cdf - sorted_probs <= float(top_p)
        filtered = mx.where(keep, sorted_probs, 0.0)
        filtered = filtered / mx.maximum(filtered.sum(), mx.array(1e-12, dtype=mx.float32))
        pick = mx.random.categorical(mx.log(mx.maximum(filtered, mx.array(1e-30, dtype=mx.float32))))
        return order[pick].astype(mx.int32)
    return mx.random.categorical(scaled).astype(mx.int32)


def _sample_next(
    logits_1d: mx.array,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> int:
    return int(_sample_next_mx(logits_1d, temperature=temperature, top_p=top_p).item())


def _is_standard_kv_cache(c: Any) -> bool:
    """True for unbounded dense ``KVCache`` (not ``RotatingKVCache``, ``ArraysCache``, or ``CacheList``)."""
    return (
        hasattr(c, "keys")
        and hasattr(c, "values")
        and hasattr(c, "offset")
        and not hasattr(c, "max_size")
        and not hasattr(c, "_idx")
        and not hasattr(c, "bits")
        and not hasattr(c, "caches")
    )


def _collect_mx_arrays(obj: Any, out: list[mx.array]) -> None:
    if isinstance(obj, mx.array):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_mx_arrays(item, out)
    elif isinstance(obj, dict):
        for item in obj.values():
            _collect_mx_arrays(item, out)


def _eval_cache_state(cache: Sequence[Any]) -> None:
    arrays: list[mx.array] = []
    for c in cache:
        if hasattr(c, "state"):
            _collect_mx_arrays(c.state, arrays)
    if arrays:
        mx.eval(*arrays)


class MoETurboRuntime(Runtime):
    """All-resident pure-GPU ``:turbo`` runtime for standard MoE models."""

    def __init__(
        self,
        store_dir: str | Path,
        *,
        kv_bits: Optional[int] = None,
        kv_group_size: int = 64,
        auto_kv_bits: bool = True,
        enable_disk_embed: bool = False,
        enable_gdn_fusion: bool = True,
        attn_budget_mb: Optional[int] = None,
        prefill_chunk: Optional[int] = None,
        cache_limit_mb: int = 256,
        threads: int = 8,
        prefix_cache_dir: Optional[str | Path] = None,
        prefix_max_cache_gb: float = 20.0,
        enable_prefix_cache: bool = True,
    ) -> None:
        self.store_dir = Path(store_dir).expanduser().resolve()
        man = json.loads((self.store_dir / "manifest.json").read_text(encoding="utf-8"))
        n_experts = int(man["experts"])

        self._prefill_chunk_arg = prefill_chunk
        self._attn_budget_arg = attn_budget_mb
        self.kv_group_size = int(kv_group_size)
        self._prev_cache_limit: Optional[int] = None
        if cache_limit_mb and int(cache_limit_mb) > 0:
            try:
                self._prev_cache_limit = int(mx.set_cache_limit(int(cache_limit_mb) * 1024 * 1024))
            except Exception:
                self._prev_cache_limit = None

        super().__init__(
            str(self.store_dir),
            cap=n_experts,
            strategy="exact",
            path="C",
            level=2,
            cache_mb=int(cache_limit_mb),
            threads=int(threads),
            preload=False,
            sweep=False,
            fast=True,
            prefetch=0,
        )

        self.model_type = _model_type_of(self.config)
        # MLA models (glm4_moe_lite) re-project all Lk cached latents per chunk, so larger chunks
        # avoid 4x redundant embed_q/unembed_out passes while attention.py bounds score RAM.
        # Inkling 2 uses its own tiled relative_attention kernel (attn_budget_mb=0, chunk=1024).
        if self.model_type == "glm4_moe_lite":
            default_chunk = 2048
        elif self.model_type in ("inkling2_loop", "inkling2"):
            default_chunk = 1024
        else:
            default_chunk = 512
        self.prefill_chunk = max(64, int(default_chunk if self._prefill_chunk_arg is None else self._prefill_chunk_arg))
        default_attn_budget = 0 if self.model_type in ("inkling2_loop", "inkling2") else 256
        self.attn_budget_mb = int(default_attn_budget if self._attn_budget_arg is None else self._attn_budget_arg)
        self.tied_embeddings = _is_tied_embeddings(self.config)
        if kv_bits is not None:
            self.kv_bits: Optional[int] = int(kv_bits)
        elif auto_kv_bits and self.model_type in _Q4_KV_MODEL_TYPES:
            # 8-bit quantized KV preserves 16/16 top-1 parity on both Qwen3.6 and Gemma 4
            # while cutting global KV RAM in half (-1.28 GiB at 128k); kv_bits=4 remains opt-in.
            self.kv_bits = 8
        else:
            self.kv_bits = None

        # Preload all experts with periodic Metal cache flushes to avoid fragmentation spikes.
        self._preload_all()

        # Install 0-sync pure-GPU Resident-Bypass + sorted gather_qmm on prefill chunks.
        self.bypass_info = install_resident_bypass(self)

        # Install DiskEmbedTokens whenever embed_tokens is untied and present in core.safetensors.
        self.embed_store: Optional[Qwen4EmbedStore] = None
        self.embed_info: dict[str, Any] = {"installed": False}
        if enable_disk_embed and not self.tied_embeddings:
            try:
                from nvspool.core import _resolve

                embed_store = Qwen4EmbedStore(self.store_dir, layout="source", cache_mb=16)
                disk_embed = Qwen4DiskEmbedTokens(embed_store)
                attached = False
                for cand_parent in ("model", "language_model.model", "model.language_model"):
                    try:
                        parent_mod = _resolve(self.model, cand_parent)
                        if hasattr(parent_mod, "embed_tokens"):
                            setattr(parent_mod, "embed_tokens", disk_embed)
                            attached = True
                            break
                    except AttributeError:
                        continue
                if attached:
                    self.embed_store = embed_store
                    self.embed_info = {"installed": True, "layout": "source"}
                    gc.collect()
                    mx.clear_cache()
                else:
                    embed_store.close()
            except Exception:
                self.embed_info = {"installed": False}

        # Install load-time GDN in_proj fusion on qwen3_5_moe (Qwen3.6).
        self.gdn_fusion_info: dict[str, Any] = {"layers_fused": 0, "skipped": 0}
        if enable_gdn_fusion and self.model_type in _QWEN35_GDN_MODEL_TYPES:
            self.gdn_fusion_info = fuse_qwen35_gdn(self.model)

        # Install bounded prefill attention (handles both bf16 & Q4 QuantizedKVCache).
        if self.attn_budget_mb > 0:
            nvspool_attention.install(self.attn_budget_mb)

        base_fp = compute_model_fingerprint(self.store_dir)
        cfg_tag = json.dumps(
            {
                "base": base_fp,
                "mode": "moe_turbo",
                "kv_bits": self.kv_bits,
                "kv_group_size": self.kv_group_size if self.kv_bits else None,
            },
            sort_keys=True,
        )
        self.model_fingerprint = hashlib.sha256(cfg_tag.encode("utf-8")).hexdigest()[:16]

        self.prefix_cache: Optional[Qwen4PrefixStateCache] = None
        if enable_prefix_cache:
            pc_dir = (
                Path(prefix_cache_dir).expanduser()
                if prefix_cache_dir
                else home() / "prefix-cache" / f"{self.store_dir.name}-turbo"
            )
            self.prefix_cache = Qwen4PrefixStateCache(
                pc_dir,
                model_fingerprint=self.model_fingerprint,
                max_cache_gb=float(prefix_max_cache_gb),
            )

        mx.clear_cache()

    def _preload_all(self) -> None:
        """Load every expert into Path-C slot tensors, flushing Metal cache every 4 layers."""
        ids = list(range(int(self.man["experts"])))
        for idx, (layer, pooled) in enumerate(self.pooled.items()):
            fetched = self.store.fetch(layer, ids)
            stacked = {k: mx.stack([fetched[e][k] for e in ids]) for k in fetched[0]}
            mx.eval(list(stacked.values()))
            del fetched
            pooled.load_stacked(stacked)
            del stacked
            for e in ids:
                self.policy.layer(layer).resident[e] = None
            if (idx + 1) % 4 == 0:
                mx.clear_cache()
        self.store.ledger.clear()
        mx.clear_cache()

    def make_cache(self) -> list[Any]:
        """Create model KV/recurrent caches, upgrading global KVCache layers to Q4 when enabled."""
        from mlx_lm.models.cache import QuantizedKVCache, make_prompt_cache

        cache = make_prompt_cache(self.model)
        if self.kv_bits is not None:
            for i, c in enumerate(cache):
                if _is_standard_kv_cache(c):
                    cache[i] = QuantizedKVCache(
                        group_size=self.kv_group_size,
                        bits=self.kv_bits,
                    )
        return cache

    def prefill(
        self,
        prompt_tokens: Sequence[int],
        *,
        cache: Optional[list[Any]] = None,
        use_prefix_cache: bool = True,
        save_prefix_cache: bool = True,
    ) -> tuple[list[Any], mx.array, dict[str, Any]]:
        """Prefill ``prompt_tokens`` in chunks with optional NVMe prefix restore and last-token ``lm_head``."""
        t0 = time.perf_counter()
        toks = [int(t) for t in prompt_tokens]
        if not toks:
            raise ValueError("prompt_tokens must be non-empty")

        reused = 0
        restore_s = 0.0
        if cache is None:
            cache = self.make_cache()
            if use_prefix_cache and self.prefix_cache is not None and len(toks) >= 16:
                # Match strictly shorter than len(toks) so at least 1 token produces next logits
                prefix_hash, matched_len = self.prefix_cache.match_longest_prefix(toks[:-1])
                if prefix_hash is not None and matched_len > 0:
                    res = self.prefix_cache.restore(prefix_hash, cache)
                    reused = int(res["prefix_len"])
                    restore_s = float(res["restore_seconds"])

        tail = toks[reused:]
        n_tail = len(tail)
        step = self.prefill_chunk
        logits: Optional[mx.array] = None

        for start in range(0, n_tail, step):
            end = min(start + step, n_tail)
            chunk = mx.array([tail[start:end]], dtype=mx.int32)
            is_last = end == n_tail
            if not is_last:
                h = _forward_trunk_only(self.model, chunk, cache)
                if h is None:
                    _ = self.model(chunk, cache=cache)
                _eval_cache_state(cache)
            else:
                if chunk.shape[1] > 1:
                    h = _forward_trunk_only(self.model, chunk, cache)
                    if h is not None:
                        proj = _project_last_hidden(self.model, h)
                        if proj is not None:
                            logits = proj
                if logits is None:
                    logits = self.model(chunk, cache=cache)[:, -1:, :]
                mx.eval(logits)

        assert logits is not None
        elapsed = time.perf_counter() - t0
        if save_prefix_cache and self.prefix_cache is not None and len(toks) >= 64:
            try:
                self.prefix_cache.save(toks, cache, async_write=True)
            except Exception:
                pass

        return cache, logits, {
            "prompt_tokens": len(toks),
            "reused_tokens": reused,
            "prefilled_tokens": n_tail,
            "prefill_seconds": elapsed,
            "restore_seconds": restore_s,
            "prefill_tok_s": (n_tail / elapsed) if elapsed > 0 and n_tail > 0 else 0.0,
        }

    def generate_tokens(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: Optional[int] = None,
        stop_ids: Optional[set[int]] = None,
        on_token: Optional[Callable[[int], bool | None]] = None,
        use_prefix_cache: bool = True,
    ) -> tuple[list[int], dict[str, Any]]:
        """Prefill and decode up to ``max_tokens`` tokens using pure-GPU resident execution."""
        if seed is not None:
            mx.random.seed(int(seed))
        stop_set = set(stop_ids or ())
        if not stop_set and self.tokenizer is not None:
            eos_ids = getattr(self.tokenizer, "eos_token_ids", None)
            if eos_ids:
                stop_set.update(int(x) for x in eos_ids)
            elif getattr(self.tokenizer, "eos_token_id", None) is not None:
                stop_set.add(int(self.tokenizer.eos_token_id))

        cache, logits, pstats = self.prefill(
            prompt_tokens,
            use_prefix_cache=use_prefix_cache,
            save_prefix_cache=use_prefix_cache,
        )

        out_ids: list[int] = []
        finish_reason = "length"
        t_dec0 = time.perf_counter()
        n_max = max(0, int(max_tokens))
        use_async = not bool(self.embed_info.get("installed", False))
        cache_over_advanced = False

        if n_max > 0 and use_async:
            # 1-step GPU async pipelining (mirrors mlx_lm.generate_step): overlap token t+1
            # Metal execution with token t CPU extraction and detokenization.
            y = _sample_next_mx(logits[0, -1], temperature=temperature, top_p=top_p)
            mx.async_eval(y)
            for step_i in range(n_max):
                if (step_i + 1) < n_max:
                    next_logits = self.model(y[None, None], cache=cache)[0, -1]
                    next_y: Optional[mx.array] = _sample_next_mx(
                        next_logits, temperature=temperature, top_p=top_p
                    )
                    mx.async_eval(next_y)
                else:
                    next_y = None
                tok = int(y.item())
                if tok in stop_set:
                    finish_reason = "stop"
                    if next_y is not None:
                        mx.eval(next_y)
                        cache_over_advanced = True
                    break
                out_ids.append(tok)
                if on_token is not None and on_token(tok) is False:
                    finish_reason = "stop"
                    if next_y is not None:
                        mx.eval(next_y)
                        cache_over_advanced = True
                    break
                if next_y is None:
                    break
                y = next_y
        else:
            cur_logits = logits[0, -1]
            for _ in range(n_max):
                tok = _sample_next(cur_logits, temperature=temperature, top_p=top_p)
                if tok in stop_set:
                    finish_reason = "stop"
                    break
                out_ids.append(tok)
                if on_token is not None and on_token(tok) is False:
                    finish_reason = "stop"
                    break
                if len(out_ids) >= n_max:
                    break
                step_in = mx.array([[tok]], dtype=mx.int32)
                cur_logits = self.model(step_in, cache=cache)[0, -1]
                mx.eval(cur_logits)

        dec_s = time.perf_counter() - t_dec0
        if (
            use_prefix_cache
            and not cache_over_advanced
            and self.prefix_cache is not None
            and out_ids
            and (len(prompt_tokens) + len(out_ids)) >= 64
        ):
            try:
                self.prefix_cache.save([*prompt_tokens, *out_ids], cache, async_write=True)
            except Exception:
                pass

        stats = dict(pstats)
        stats.update(
            {
                "completion_tokens": len(out_ids),
                "decode_seconds": dec_s,
                "decode_tok_s": (len(out_ids) / dec_s) if dec_s > 0 and out_ids else 0.0,
                "finish_reason": finish_reason,
                "mb_per_reply_token": 0.0,
                "waiting_layers_per_token": 0.0,
                "kv_bits": self.kv_bits,
                "gdn_layers_fused": self.gdn_fusion_info.get("layers_fused", 0),
                "disk_embed": bool(self.embed_info.get("installed", False)),
                "bypass": bypass_stats(self),
            }
        )
        return out_ids, stats

    def close(self) -> None:
        """Cleanly uninstall hooks, release slot tensors and handles, and clear Metal memory."""
        try:
            uninstall_resident_bypass(self)
        except Exception:
            pass
        if self.embed_store is not None:
            try:
                self.embed_store.close()
            except Exception:
                pass
            self.embed_store = None
        if self.prefix_cache is not None:
            try:
                self.prefix_cache.close()
            except Exception:
                pass
            self.prefix_cache = None
        if self.attn_budget_mb > 0:
            try:
                nvspool_attention.install(None)
            except Exception:
                pass
        for p in list(getattr(self, "pooled", {}).values()):
            if hasattr(p, "release"):
                p.release()
        if getattr(self, "store", None) is not None and hasattr(self.store, "close"):
            self.store.close()
        self.pooled.clear()
        self.blocks.clear()
        self.model = None
        self.tokenizer = None
        if self._prev_cache_limit is not None:
            try:
                mx.set_cache_limit(self._prev_cache_limit)
            except Exception:
                pass
        gc.collect()
        mx.clear_cache()


class MoETurboEngine:
    """``nvspool.serve`` / ``unified_serve`` compatible engine backed by :class:`MoETurboRuntime`."""

    def __init__(
        self,
        name: str,
        store_dir: str | Path,
        *,
        context: Optional[int] = None,
        kv_bits: Optional[int] = None,
        prefill_chunk: Optional[int] = None,
        cache_limit_mb: int = 256,
        threads: int = 8,
        prefix_cache_dir: Optional[str | Path] = None,
        prefix_max_cache_gb: float = 20.0,
        enable_prefix_cache: bool = True,
    ) -> None:
        base_profile = resolve(name, context=context)
        self.rt = MoETurboRuntime(
            store_dir,
            kv_bits=kv_bits,
            prefill_chunk=prefill_chunk,
            cache_limit_mb=cache_limit_mb,
            threads=threads,
            prefix_cache_dir=prefix_cache_dir,
            prefix_max_cache_gb=prefix_max_cache_gb,
            enable_prefix_cache=enable_prefix_cache,
        )
        self.tok = self.rt.tokenizer
        self.p = Profile(
            name=base_profile.name,
            packed=str(self.rt.store_dir),
            strategy="turbo",
            cap=int(self.rt.man["experts"]),
            path="C",
            context=base_profile.context,
            thinking=base_profile.thinking,
            ram_gb=None,
            tiers=base_profile.tiers,
            strategies=base_profile.strategies,
            accelerated_strategies=base_profile.accelerated_strategies,
            repo=base_profile.repo,
            size_gb=base_profile.size_gb,
            model_types=base_profile.model_types,
        )
        self.strategy = "turbo"
        self.started = time.time()
        self.requests = 0
        self.last: Optional[dict[str, Any]] = None
        vocab = self.tok.get_vocab() if hasattr(self.tok, "get_vocab") else {}
        tmpl = getattr(self.tok, "chat_template", "") or ""
        self._tool_start = getattr(self.tok, "tool_call_start", None)
        self._tool_end = getattr(self.tok, "tool_call_end", None)
        self.tool_parser = getattr(self.tok, "tool_parser", None)
        self._inkling_tools = (INKLING_TOOL[0] in vocab and "<|message_model|>" in vocab) or (
            self._in_vocab(INKLING_TOOL[0]) and self._in_vocab("<|message_model|>")
        )
        if self._inkling_tools:
            (self._tool_start, self._tool_end), self.tool_parser = INKLING_TOOL, inkling_tool_parser
        self._has_tools = bool(
            (getattr(self.tok, "has_tool_calling", False) or self._inkling_tools)
            and self._tool_start
            and self._tool_end
        )
        self._hidden = [
            (s, e)
            for s, e in HIDDEN_BLOCKS
            if (s in vocab and e in vocab) or (s in tmpl and e in tmpl) or (self._in_vocab(s) and self._in_vocab(e))
        ]
        self._strip_markers = [m for m in STRIP_MARKERS if (m in vocab) or self._in_vocab(m)]

    def _in_vocab(self, marker: str) -> bool:
        try:
            ids = self.tok.encode(marker, add_special_tokens=False)
            return len(ids) == 1 and self.tok.decode(ids) == marker
        except Exception:
            return False

    def set_strategy(self, strategy: str) -> None:
        if strategy != "turbo":
            raise ValueError(f"{self.p.name}:turbo only runs strategy 'turbo' (got {strategy!r})")

    def set_context(self, context: int) -> None:
        self.p.context = validate_context(context)

    def _resolve_thinking(
        self,
        thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
    ) -> tuple[bool, Optional[str]]:
        eff = reasoning_effort.strip().lower() if isinstance(reasoning_effort, str) and reasoning_effort.strip() else None
        if thinking is None:
            think = (eff not in ("none", "off")) if eff is not None else bool(self.p.thinking)
        else:
            think = bool(thinking)
        return think, eff

    def _prompt_open_think(self, ids: list[int], think: bool) -> Optional[str]:
        if not think or not ids or not self._hidden:
            return None
        try:
            tail = self.tok.decode(ids[-12:])
        except Exception:
            return None
        for hs, he in self._hidden:
            idx = tail.rfind(hs)
            if idx >= 0 and he not in tail[idx + len(hs) :]:
                return hs
        return None

    def render(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        *,
        thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
    ) -> list[int]:
        msgs = normalize_messages(messages)
        think, eff = self._resolve_thinking(thinking, reasoning_effort)
        kw: dict[str, Any] = {"tools": tools} if tools else {}
        tmpl = getattr(self.tok, "chat_template", "") or ""
        if "reasoning_effort" in tmpl:
            if not think:
                kw["reasoning_effort"] = "none"
            elif eff is not None:
                kw["reasoning_effort"] = {"off": "none", "xhigh": "high"}.get(eff, eff)
            else:
                kw["reasoning_effort"] = "medium"
        return list(
            self.tok.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                enable_thinking=think,
                **kw,
            )
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        strategy: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        on_text: Optional[Callable[[str], Any]] = None,
        on_reasoning: Optional[Callable[[str], Any]] = None,
        stop: Optional[Any] = None,
        stop_strings: Optional[list[str]] = None,
        thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        **_: Any,
    ) -> dict[str, Any]:
        if strategy and strategy != self.strategy:
            self.set_strategy(strategy)
        think, eff = self._resolve_thinking(thinking, reasoning_effort)
        prompt_ids = self.render(messages, tools=tools, thinking=think, reasoning_effort=eff)
        open_think = self._prompt_open_think(prompt_ids, think)
        room = self.p.context - len(prompt_ids)
        if room <= 0:
            raise ValueError(f"prompt is {len(prompt_ids)} tokens; the context limit is {self.p.context}")
        max_new = min(int(max_tokens) if max_tokens else room, room)

        stops: list[str] = []
        if isinstance(stop, str):
            stops.append(stop)
        elif isinstance(stop, (list, tuple)):
            stops.extend(str(s) for s in stop if s)
        if stop_strings:
            stops.extend(str(s) for s in stop_strings if s)

        detok = self.tok.detokenizer
        detok.reset()
        raw_parts: list[str] = []
        emitted_text = 0
        emitted_reason = 0
        stopped_by_str = False

        def _clean(text: str, final: bool = False) -> tuple[str, str, list[str]]:
            cur = (open_think + text) if open_think else text
            if self._inkling_tools:
                cur = drop_tool_headers(cur, final=final)
            calls: list[str] = []
            if self._has_tools:
                cur, calls, _ = split_tool_blocks(cur, self._tool_start, self._tool_end, final=final)
            thoughts: list[str] = []
            for hs, he in self._hidden:
                cur, th, _ = extract_reasoning_blocks(cur, hs, he, final=final)
                thoughts.extend(th)
            if self._strip_markers:
                cur = _strip_markers(cur, self._strip_markers, final=final)
            return cur, "".join(thoughts), calls

        def _on_tok(tid: int) -> bool:
            nonlocal emitted_text, emitted_reason, stopped_by_str
            detok.add_token(tid)
            seg = detok.last_segment
            if seg:
                raw_parts.append(seg)
            raw_now = "".join(raw_parts)
            for s in stops:
                idx = raw_now.find(s)
                if idx >= 0:
                    stopped_by_str = True
                    return False
            vis, rsn, _ = _clean(raw_now, final=False)
            if think and on_reasoning is not None and len(rsn) > emitted_reason:
                on_reasoning(rsn[emitted_reason:])
                emitted_reason = len(rsn)
            if on_text is not None and len(vis) > emitted_text:
                on_text(vis[emitted_text:])
                emitted_text = len(vis)
            return True

        out_ids, st = self.rt.generate_tokens(
            prompt_ids,
            max_tokens=max_new,
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed) if seed is not None else None,
            on_token=_on_tok,
        )
        detok.finalize()
        if detok.last_segment:
            raw_parts.append(detok.last_segment)
        raw_text = "".join(raw_parts)
        if stopped_by_str:
            for s in stops:
                idx = raw_text.find(s)
                if idx >= 0:
                    raw_text = raw_text[:idx]
                    break

        visible, reasoning, tool_texts = _clean(raw_text, final=True)
        if think and on_reasoning is not None and len(reasoning) > emitted_reason:
            on_reasoning(reasoning[emitted_reason:])
        if on_text is not None and len(visible) > emitted_text:
            on_text(visible[emitted_text:])

        finish_reason = "tool_calls" if tool_texts else st["finish_reason"]
        fp = rusage()
        self.requests += 1
        self.last = {
            "model": f"{self.p.name}:{self.strategy}",
            "strategy": self.strategy,
            "cap": self.p.cap,
            "path": "C",
            "thinking": think,
            "prompt_tokens": int(st["prompt_tokens"]),
            "reused_tokens": int(st["reused_tokens"]),
            "prefilled_tokens": int(st["prefilled_tokens"]),
            "prefill_seconds": float(st["prefill_seconds"]),
            "completion_tokens": int(st["completion_tokens"]),
            "decode_seconds": float(st["decode_seconds"]),
            "decode_tok_s": float(st["decode_tok_s"]),
            "mb_per_reply_token": 0.0,
            "waiting_layers_per_token": 0.0,
            "finish_reason": finish_reason,
            "phys_footprint_gb": fp["phys_footprint"] / 1e9,
            "peak_phys_footprint_gb": fp["peak_phys_footprint"] / 1e9,
            "mx_active_gb": mx.get_active_memory() / 1e9,
            "kv_bits": st.get("kv_bits"),
            "gdn_layers_fused": st.get("gdn_layers_fused", 0),
        }
        return {
            "text": visible,
            "raw_text": raw_text,
            "reasoning": reasoning if think else "",
            "tool_texts": tool_texts,
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(out_ids),
                "total_tokens": len(prompt_ids) + len(out_ids),
            },
            "stats": self.last,
        }

    def status(self) -> dict[str, Any]:
        fp = rusage()
        return {
            "model": f"{self.p.name}:{self.strategy}",
            "name": self.p.name,
            "strategy": self.strategy,
            "ram_gb": None,
            "cap": self.p.cap,
            "path": "C",
            "context": self.p.context,
            "requests": self.requests,
            "uptime_s": time.time() - self.started,
            "phys_footprint_gb": fp["phys_footprint"] / 1e9,
            "peak_phys_footprint_gb": fp["peak_phys_footprint"] / 1e9,
            "mx_active_gb": mx.get_active_memory() / 1e9,
            "pool_experts": sum(len(L.resident) for L in self.rt.policy.layers.values()),
            "kv_bits": self.rt.kv_bits,
            "disk_embed": bool(self.rt.embed_info.get("installed", False)),
            "gdn_layers_fused": self.rt.gdn_fusion_info.get("layers_fused", 0),
            "last_request": self.last,
        }

    def close(self) -> None:
        if getattr(self, "rt", None) is not None:
            self.rt.close()
            self.rt = None
        self.tok = None
