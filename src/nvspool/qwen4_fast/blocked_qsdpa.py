"""Pure-MLX query-row tiled Blocked Q-SDPA and QSA sparse-attention monitor for ``qwen4_exp``.

Runtime-patches ``mlx_lm.models.qwen4_exp.layers.scaled_dot_product_attention`` with a
2-in-flight ``mx.async_eval`` FIFO ring (``budget_mb=256.0`` default) to bound dense prefill
score scratch while leaving native QSA ``Attention._sparse_attention`` (``bf16`` KV)
100% untouched.

Also provides ``install_qsa_monitor(model)`` to count live ``sparse_calls``, ``dense_calls``,
and ``quantized_calls`` across all ``qwen4_exp.layers.Attention`` modules.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import math
from typing import Any, Iterator, Optional

import mlx.core as mx

_QWEN4_LAYERS: Any = None
_STOCK_SDPA: Any = None
_QUANTIZED_SDPA: Any = None
_MONITOR_CLASS_CACHE: dict[type, type] = {}
_TILED_INDEXER_CLASS_CACHE: dict[type, type] = {}

BYTES_PER_SCORE: int = 12  # score + mask + fp32 softmax peak estimate
MIN_QUERY_ROWS: int = 16
DEFAULT_BUDGET_MB: float = 256.0
DEFAULT_MAX_IN_FLIGHT: int = 2
DEFAULT_QSA_INDEXER_Q_TILE: int = 128
DEFAULT_QSA_INDEXER_KEY_STEP: int = 4096
DEFAULT_QSA_INDEXER_MIN_BLOCKS: int = 2048

STATE: dict[str, Any] = {
    "budget_bytes": None,
    "installed": False,
    "max_in_flight": DEFAULT_MAX_IN_FLIGHT,
    "calls": 0,
    "blocked_calls": 0,
    "blocks": 0,
    "async_evals": 0,
}


def _get_quantized_sdpa() -> Any:
    """Lazily import ``quantized_scaled_dot_product_attention`` across ``mlx-lm`` versions."""
    global _QUANTIZED_SDPA
    if _QUANTIZED_SDPA is None:
        try:
            from mlx_lm.layers.attention import quantized_scaled_dot_product_attention
        except ImportError:
            from mlx_lm.models.base import quantized_scaled_dot_product_attention
        _QUANTIZED_SDPA = quantized_scaled_dot_product_attention
    return _QUANTIZED_SDPA


def _get_qwen4_layers() -> tuple[Any, Any]:
    """Lazily import ``mlx_lm.models.qwen4_exp.layers`` and capture stock SDPA once."""
    global _QWEN4_LAYERS, _STOCK_SDPA
    if _QWEN4_LAYERS is None:
        try:
            from mlx_lm.models.qwen4_exp import layers as qwen4_layers
        except ImportError as exc:
            raise RuntimeError(
                "nvspool.qwen4_fast requires an mlx-lm build with Qwen4 support "
                "(mlx_lm.models.qwen4_exp, e.g. mlx-lm PR #2140)."
            ) from exc

        _QWEN4_LAYERS = qwen4_layers
        _STOCK_SDPA = qwen4_layers.scaled_dot_product_attention
    return _QWEN4_LAYERS, _STOCK_SDPA


def reset_state() -> None:
    """Zero call/block telemetry counters while preserving active budget and install status."""
    STATE["calls"] = 0
    STATE["blocked_calls"] = 0
    STATE["blocks"] = 0
    STATE["async_evals"] = 0


def stats() -> dict[str, Any]:
    """Return a snapshot of ``qwen4_exp`` Blocked Q-SDPA telemetry."""
    return {
        "budget_bytes": STATE["budget_bytes"],
        "installed": bool(STATE["installed"]),
        "max_in_flight": int(STATE["max_in_flight"]),
        "calls": int(STATE["calls"]),
        "blocked_calls": int(STATE["blocked_calls"]),
        "blocks": int(STATE["blocks"]),
        "async_evals": int(STATE["async_evals"]),
    }


def _slice_mask(mask: Any, a: int, b: int, off: int, lk: int) -> tuple[int, Any]:
    """Return ``(key_end, mask_slice)`` for query rows ``[a:b]`` aligned to ``[off + a : off + b]``."""
    if isinstance(mask, str):
        return off + b, mask
    if mask is None:
        return lk, None
    if getattr(mask, "ndim", 0) >= 2 and int(mask.shape[-2]) == 1:
        return lk, mask
    return lk, mask[..., a:b, :]


def blocked_scaled_dot_product_attention(
    queries: mx.array,
    keys: Any,
    values: Any,
    cache: Any,
    scale: float,
    mask: Optional[Any],
    sinks: Optional[mx.array] = None,
) -> mx.array:
    """Query-row tiled SDPA for ``qwen4_exp`` supporting ``bf16`` ``KVCache`` and ``QuantizedKVCache``."""
    _, stock_sdpa = _get_qwen4_layers()
    STATE["calls"] += 1
    budget = STATE["budget_bytes"]

    b_sz, n_q_heads, l_q, _ = queries.shape
    is_quant = hasattr(cache, "bits")
    l_k = int(keys[0].shape[2]) if is_quant else int(keys.shape[2])

    if (
        budget is None
        or l_q <= 1
        or sinks is not None
        or (b_sz * n_q_heads * l_q * l_k * BYTES_PER_SCORE) <= budget
    ):
        return stock_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

    rows = max(
        MIN_QUERY_ROWS,
        int(budget // max(1, b_sz * n_q_heads * l_k * BYTES_PER_SCORE)),
    )
    if rows >= l_q:
        return stock_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

    off = l_k - l_q
    outs: list[mx.array] = []
    max_in_flight = max(1, int(STATE.get("max_in_flight", DEFAULT_MAX_IN_FLIGHT)))
    pending: deque[mx.array] = deque()
    qsdpa = _get_quantized_sdpa() if is_quant else None

    for a in range(0, l_q, rows):
        b = min(a + rows, l_q)
        end, m_sub = _slice_mask(mask, a, b, off, l_k)
        q_sub = queries[:, :, a:b, :]
        if is_quant:
            k_sub = tuple(t[:, :, :end, :] for t in keys)
            v_sub = tuple(t[:, :, :end, :] for t in values)
            o = qsdpa(
                q_sub,
                k_sub,
                v_sub,
                scale=scale,
                mask=m_sub,
                group_size=cache.group_size,
                bits=cache.bits,
            )
        else:
            o = mx.fast.scaled_dot_product_attention(
                q_sub,
                keys[:, :, :end, :],
                values[:, :, :end, :],
                scale=scale,
                mask=m_sub,
            )
        if max_in_flight <= 1:
            mx.eval(o)
        else:
            mx.async_eval(o)
            STATE["async_evals"] += 1
            pending.append(o)
            if len(pending) >= max_in_flight:
                mx.eval(pending.popleft())
        outs.append(o)
        STATE["blocks"] += 1

    if pending:
        mx.eval(*pending)

    STATE["blocked_calls"] += 1
    return mx.concatenate(outs, axis=2)


def install(
    budget_mb: float | int | None = DEFAULT_BUDGET_MB,
    *,
    max_in_flight: int = DEFAULT_MAX_IN_FLIGHT,
) -> dict[str, Any]:
    """Install query-row Blocked Q-SDPA on ``mlx_lm.models.qwen4_exp.layers``."""
    if budget_mb is None or float(budget_mb) <= 0.0:
        return uninstall()

    qwen4_layers, _ = _get_qwen4_layers()
    budget_bytes = max(1, int(float(budget_mb) * (1 << 20)))
    STATE["budget_bytes"] = budget_bytes
    STATE["max_in_flight"] = max(1, int(max_in_flight))
    STATE["installed"] = True
    qwen4_layers.scaled_dot_product_attention = blocked_scaled_dot_product_attention
    return stats()


def uninstall() -> dict[str, Any]:
    """Restore stock ``mlx_lm.models.qwen4_exp.layers.scaled_dot_product_attention``."""
    qwen4_layers, stock_sdpa = _get_qwen4_layers()
    STATE["budget_bytes"] = None
    STATE["installed"] = False
    qwen4_layers.scaled_dot_product_attention = stock_sdpa
    return stats()


@contextmanager
def blocked_qsdpa_context(
    budget_mb: float | int | None = DEFAULT_BUDGET_MB,
    *,
    max_in_flight: int = DEFAULT_MAX_IN_FLIGHT,
) -> Iterator[dict[str, Any]]:
    """Context manager installing Blocked Q-SDPA and restoring prior state on exit."""
    qwen4_layers, _ = _get_qwen4_layers()
    prev_budget = STATE["budget_bytes"]
    prev_installed = STATE["installed"]
    prev_max_in_flight = STATE["max_in_flight"]
    prev_fn = qwen4_layers.scaled_dot_product_attention
    try:
        yield install(budget_mb, max_in_flight=max_in_flight)
    finally:
        STATE["budget_bytes"] = prev_budget
        STATE["installed"] = prev_installed
        STATE["max_in_flight"] = prev_max_in_flight
        qwen4_layers.scaled_dot_product_attention = prev_fn


class _QSAMonitorState:
    """Plain non-Module container so attaching to ``nn.Module`` adds 0 parameters."""

    __slots__ = ("counters", "orig_cls", "layer_idx")

    def __init__(self, counters: dict[str, Any], orig_cls: type, layer_idx: int) -> None:
        self.counters = counters
        self.orig_cls = orig_cls
        self.layer_idx = layer_idx


def _get_monitored_attention_class(orig_cls: type) -> type:
    mon_cls = _MONITOR_CLASS_CACHE.get(orig_cls)
    if mon_cls is not None:
        return mon_cls

    class _MonitoredQSAAttention(orig_cls):
        """Lightweight pass-through monitor counting sparse/dense/quantized calls."""

        def _sparse_attention(self, *args: Any, **kwargs: Any) -> mx.array:
            st: Optional[_QSAMonitorState] = getattr(self, "_qsa_monitor_state", None)
            if st is not None:
                st.counters["sparse_calls"] += 1
            return orig_cls._sparse_attention(self, *args, **kwargs)

        def __call__(
            self,
            x: mx.array,
            mask: Any = None,
            cache: Any = None,
        ) -> mx.array:
            st: Optional[_QSAMonitorState] = getattr(self, "_qsa_monitor_state", None)
            if st is None:
                return orig_cls.__call__(self, x, mask, cache)

            counters = st.counters
            before_sparse = counters["sparse_calls"]
            kv_cache = cache[0] if cache is not None else None
            is_quant = hasattr(kv_cache, "bits")
            out = orig_cls.__call__(self, x, mask, cache)
            counters["total_calls"] += 1
            if is_quant:
                counters["quantized_calls"] += 1
            if counters["sparse_calls"] == before_sparse:
                counters["dense_calls"] += 1
            return out

    _MonitoredQSAAttention.__name__ = f"_Monitored{orig_cls.__name__}"
    _MonitoredQSAAttention.__qualname__ = _MonitoredQSAAttention.__name__
    _MONITOR_CLASS_CACHE[orig_cls] = _MonitoredQSAAttention
    return _MonitoredQSAAttention


def _iter_qsa_attention_modules(model: Any) -> list[tuple[int, Any]]:
    """Find all QSA ``Attention`` modules on a ``qwen4_exp`` model."""
    found: list[tuple[int, Any]] = []
    layers = getattr(model, "layers", None)
    if layers is None and hasattr(model, "model"):
        layers = getattr(model.model, "layers", None)

    if layers is not None:
        for idx, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "_sparse_attention"):
                found.append((idx, attn))
        if found:
            return found

    if hasattr(model, "modules"):
        for idx, mod in enumerate(model.modules()):
            if hasattr(mod, "_sparse_attention") and hasattr(mod, "indexer"):
                found.append((idx, mod))
    return found


def install_qsa_monitor(model: Any) -> dict[str, Any]:
    """Attach lightweight telemetry counters to all QSA ``Attention`` layers."""
    counters: dict[str, Any] = {
        "sparse_calls": 0,
        "dense_calls": 0,
        "quantized_calls": 0,
        "total_calls": 0,
        "qsa_layers": 0,
    }
    attn_modules = _iter_qsa_attention_modules(model)
    counters["qsa_layers"] = len(attn_modules)

    for layer_idx, attn in attn_modules:
        existing: Optional[_QSAMonitorState] = getattr(attn, "_qsa_monitor_state", None)
        if existing is not None:
            existing.counters = counters
            existing.layer_idx = layer_idx
            continue
        orig_cls = type(attn)
        mon_cls = _get_monitored_attention_class(orig_cls)
        attn._qsa_monitor_state = _QSAMonitorState(counters, orig_cls, layer_idx)
        attn.__class__ = mon_cls

    return counters


def uninstall_qsa_monitor(model: Any) -> None:
    """Restore original ``Attention`` classes and detach monitor state from ``model``."""
    for _, attn in _iter_qsa_attention_modules(model):
        existing: Optional[_QSAMonitorState] = getattr(attn, "_qsa_monitor_state", None)
        if existing is not None:
            attn.__class__ = existing.orig_cls
            try:
                delattr(attn, "_qsa_monitor_state")
            except AttributeError:
                pass


class _TiledQSAIndexerState:
    """Plain non-Module container for tiled ``QSAIndexer`` configuration & counters."""

    __slots__ = (
        "counters",
        "orig_cls",
        "layer_idx",
        "q_tile",
        "max_in_flight",
        "key_step",
        "min_blocks",
    )

    def __init__(
        self,
        counters: dict[str, Any],
        orig_cls: type,
        layer_idx: int,
        *,
        q_tile: int,
        max_in_flight: int,
        key_step: int,
        min_blocks: int,
    ) -> None:
        self.counters = counters
        self.orig_cls = orig_cls
        self.layer_idx = layer_idx
        self.q_tile = int(q_tile)
        self.max_in_flight = int(max_in_flight)
        self.key_step = int(key_step)
        self.min_blocks = int(min_blocks)


def _get_tiled_qsa_indexer_class(orig_cls: type) -> type:
    tiled_cls = _TILED_INDEXER_CLASS_CACHE.get(orig_cls)
    if tiled_cls is not None:
        return tiled_cls

    class _TiledQSAIndexer(orig_cls):
        """Query-row tiled ``QSAIndexer`` bounding long-context prefill score spikes.

        For long contexts (``n_blocks > min_blocks``) and prefill chunks (``S > q_tile``),
        evaluates ``block_keys``/``q`` once and streams query tiles of ``q_tile`` rows
        through a 2-in-flight ``mx.async_eval`` ring. Preserves bit-exact block selection
        while preventing multi-GiB lazy graph accumulation across full-attention layers.
        """

        def __call__(
            self,
            x: mx.array,
            cache: Any | None = None,
        ) -> tuple[mx.array, mx.array] | None:
            st: Optional[_TiledQSAIndexerState] = getattr(self, "_qsa_tiled_indexer_state", None)
            if st is None or self.training:
                return orig_cls.__call__(self, x, cache)

            B, S, _ = x.shape
            r = self.compress_ratio
            q_tile = st.q_tile

            if cache is None:
                est_kv = S
            else:
                off_raw = getattr(cache, "offset", 0)
                if isinstance(off_raw, int):
                    est_kv = off_raw + S
                else:
                    c_keys = getattr(cache, "keys", None)
                    est_kv = (int(c_keys.shape[2]) if c_keys is not None else 0) + S

            if (
                S <= q_tile
                or est_kv <= self.token_budget
                or (est_kv // r) <= st.min_blocks
            ):
                st.counters["passthrough_calls"] += 1
                return orig_cls.__call__(self, x, cache)

            qk = self.index_qk_proj(x)
            split = self.n_heads * self.head_dim
            q = qk[..., :split].reshape(B, S, self.n_heads, self.head_dim)
            raw_k = qk[..., split:].reshape(B, S, self.head_dim)

            offset = cache.offset if cache is not None else 0
            pad = getattr(cache, "left_padding", None)
            if cache is not None:
                raw_k = self._update_cache(raw_k, cache, pad)
            kv_len = raw_k.shape[1]

            if kv_len <= self.token_budget:
                st.counters["passthrough_calls"] += 1
                return None

            n_blocks = kv_len // r
            if cache is None:
                blocks = raw_k[:, : n_blocks * r].reshape(B, n_blocks, r, self.head_dim)
                block_keys = blocks.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
                block_keys = self.block_rope(self.k_layernorm(block_keys))
            elif pad is None:
                block_keys = cache.values[:, 0, r - 1 : n_blocks * r : r]
            else:
                ends = pad[:, None] + mx.arange(r - 1, n_blocks * r, r)
                ends = mx.minimum(ends, kv_len - 1)[..., None]
                block_keys = mx.take_along_axis(cache.values[:, 0], ends, axis=1)

            q = self.q_layernorm(q).transpose(0, 2, 1, 3)
            q = self.rope(q, offset=offset).astype(mx.float32)

            if isinstance(offset, int):
                n_complete_all = (offset + 1 + mx.arange(S)) // r
                all_visible = offset + 1 >= n_blocks * r
            else:
                q_pos = offset.reshape(-1, 1) + mx.arange(S)
                n_complete_all = mx.maximum(q_pos + 1, 0) // r
                all_visible = False
            n_complete_all = mx.broadcast_to(n_complete_all, (B, S))

            # Materialize shared block_keys & queries once so tiles stay bounded in RAM.
            mx.eval(block_keys, q, n_complete_all)

            k = min(self.block_topk, n_blocks)
            step = max(st.key_step, k)
            inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)
            max_in_flight = max(1, st.max_in_flight)

            tok_parts: list[mx.array] = []
            valid_parts: list[mx.array] = []
            pending: deque[tuple[mx.array, mx.array]] = deque()
            n_tiles = 0

            for qa in range(0, S, q_tile):
                qb = min(S, qa + q_tile)
                q_sub = q[:, :, qa:qb, :]
                n_comp = n_complete_all[:, qa:qb]
                best = ids = None
                for s0 in range(0, n_blocks, step):
                    kb = block_keys[:, s0 : s0 + step]
                    if best is not None:
                        kb = mx.depends(kb, best)
                    scores = q_sub @ kb[:, None].astype(mx.float32).swapaxes(-1, -2)
                    scores = mx.maximum(scores, 0).sum(axis=1) * inv_sqrt_d
                    cols = mx.arange(s0, s0 + kb.shape[1])
                    if not all_visible:
                        scores = mx.where(cols < n_comp[..., None], scores, -mx.inf)
                    cols = mx.broadcast_to(cols, scores.shape)
                    if best is not None:
                        scores = mx.concatenate([best, scores], axis=-1)
                        cols = mx.concatenate([ids, cols], axis=-1)
                    top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
                    top = mx.stop_gradient(top)
                    best = mx.take_along_axis(scores, top, axis=-1)
                    ids = mx.take_along_axis(cols, top, axis=-1)

                ids = mx.concatenate([ids, n_comp[..., None]], axis=-1)
                tok = (ids[..., None] * r + mx.arange(r)).reshape(B, qb - qa, -1)
                if pad is not None:
                    tok = tok + pad[:, None, None]
                picked = mx.concatenate(
                    [best > -mx.inf, mx.ones((B, qb - qa, 1), mx.bool_)], axis=-1
                )
                valid = mx.repeat(picked, r, axis=-1) & (
                    tok <= mx.arange(kv_len - S + qa, kv_len - S + qb)[:, None]
                )
                tok_part = mx.minimum(tok, kv_len - 1)
                valid_part = mx.stop_gradient(valid)

                if max_in_flight <= 1:
                    mx.eval(tok_part, valid_part)
                else:
                    mx.async_eval(tok_part, valid_part)
                    pending.append((tok_part, valid_part))
                    if len(pending) >= max_in_flight:
                        mx.eval(*pending.popleft())

                tok_parts.append(tok_part)
                valid_parts.append(valid_part)
                n_tiles += 1

            while pending:
                mx.eval(*pending.popleft())

            st.counters["tiled_calls"] += 1
            st.counters["tiles"] += n_tiles
            return mx.concatenate(tok_parts, axis=1), mx.concatenate(valid_parts, axis=1)

    _TiledQSAIndexer.__name__ = f"_Tiled{orig_cls.__name__}"
    _TiledQSAIndexer.__qualname__ = _TiledQSAIndexer.__name__
    _TILED_INDEXER_CLASS_CACHE[orig_cls] = _TiledQSAIndexer
    return _TiledQSAIndexer


def install_tiled_qsa_indexer(
    model: Any,
    *,
    q_tile: int = DEFAULT_QSA_INDEXER_Q_TILE,
    max_in_flight: int = DEFAULT_MAX_IN_FLIGHT,
    key_step: int = DEFAULT_QSA_INDEXER_KEY_STEP,
    min_blocks: int = DEFAULT_QSA_INDEXER_MIN_BLOCKS,
    counters: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Attach query-row tiled ``QSAIndexer`` subclasses to all QSA attention layers."""
    q_tile_i = max(16, int(q_tile))
    mif_i = max(1, int(max_in_flight))
    key_step_i = max(512, int(key_step))
    min_blocks_i = max(0, int(min_blocks))

    if counters is None:
        counters = {
            "installed": True,
            "layers": 0,
            "q_tile": q_tile_i,
            "max_in_flight": mif_i,
            "tiled_calls": 0,
            "passthrough_calls": 0,
            "tiles": 0,
        }
    attn_modules = _iter_qsa_attention_modules(model)
    n_layers = 0
    for layer_idx, attn in attn_modules:
        indexer = getattr(attn, "indexer", None)
        if indexer is None:
            continue
        n_layers += 1
        existing: Optional[_TiledQSAIndexerState] = getattr(
            indexer, "_qsa_tiled_indexer_state", None
        )
        if existing is not None:
            existing.counters = counters
            existing.layer_idx = layer_idx
            existing.q_tile = q_tile_i
            existing.max_in_flight = mif_i
            existing.key_step = key_step_i
            existing.min_blocks = min_blocks_i
            continue
        orig_cls = type(indexer)
        tiled_cls = _get_tiled_qsa_indexer_class(orig_cls)
        indexer._qsa_tiled_indexer_state = _TiledQSAIndexerState(
            counters,
            orig_cls,
            layer_idx,
            q_tile=q_tile_i,
            max_in_flight=mif_i,
            key_step=key_step_i,
            min_blocks=min_blocks_i,
        )
        indexer.__class__ = tiled_cls

    counters["layers"] = int(counters.get("layers", 0)) + n_layers
    return counters


def uninstall_tiled_qsa_indexer(model: Any) -> None:
    """Restore original ``QSAIndexer`` classes and detach tiled indexer state from ``model``."""
    for _, attn in _iter_qsa_attention_modules(model):
        indexer = getattr(attn, "indexer", None)
        if indexer is None:
            continue
        existing: Optional[_TiledQSAIndexerState] = getattr(
            indexer, "_qsa_tiled_indexer_state", None
        )
        if existing is not None:
            indexer.__class__ = existing.orig_cls
            try:
                delattr(indexer, "_qsa_tiled_indexer_state")
            except AttributeError:
                pass
