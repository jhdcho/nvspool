"""Pure-MLX query-row tiled Blocked Quantized SDPA (100% lossless).

Supports both ``QuantizedKVCache`` (e.g. ``kv_bits=4``) and standard unquantized
``KVCache``, using a double-buffered ``mx.async_eval`` ring (default ``max_in_flight=2``,
``budget_mb=384.0``) to bound score scratch memory across 4k-128k contexts without
GPU tile-drain bubbles.

Compatible with both ``mlx-lm == 0.31.3`` (``mlx_lm.models.base`` / ``qwen3_next``)
and ``mlx-lm >= 0.32`` (``mlx_lm.layers.attention`` / ``qwen3_next.layers``).
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import importlib
from typing import Any, Iterator, Optional

import mlx.core as mx
from mlx_lm.models import qwen3_next

try:
    from mlx_lm.layers.attention import quantized_scaled_dot_product_attention
except ImportError:
    from mlx_lm.models.base import quantized_scaled_dot_product_attention


def _layers_mod(pkg: Any) -> Any:
    """Resolve ``<model>.layers`` on ``mlx-lm >= 0.32`` with fallback to ``<model>``."""
    try:
        return importlib.import_module(f"{pkg.__name__}.layers")
    except ImportError:
        return pkg


_QWEN_MOD = _layers_mod(qwen3_next)
_STOCK_SDPA = getattr(_QWEN_MOD, "scaled_dot_product_attention", None)

BYTES_PER_SCORE: int = 6  # empirically calibrated bf16 quantized SDPA peak (~5.5 B/score at max_in_flight=2)
MIN_QUERY_ROWS: int = 16
DEFAULT_BUDGET_MB: float = 384.0
DEFAULT_MAX_IN_FLIGHT: int = 2

STATE: dict[str, Any] = {
    "budget_bytes": None,
    "installed": False,
    "max_in_flight": DEFAULT_MAX_IN_FLIGHT,
    "calls": 0,
    "blocked_calls": 0,
    "blocks": 0,
    "async_evals": 0,
}


def reset_state() -> None:
    """Zero call/block telemetry counters while preserving active budget and install status."""
    STATE["calls"] = 0
    STATE["blocked_calls"] = 0
    STATE["blocks"] = 0
    STATE["async_evals"] = 0


def stats() -> dict[str, Any]:
    """Return a snapshot of Blocked Q-SDPA telemetry."""
    return {
        "budget_bytes": STATE["budget_bytes"],
        "installed": STATE["installed"],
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
    """Query-row tiled SDPA supporting both ``QuantizedKVCache`` and unquantized ``KVCache``."""
    STATE["calls"] += 1
    budget = STATE["budget_bytes"]

    batch, n_q_heads, l_q, _ = queries.shape
    is_quant = hasattr(cache, "bits") and isinstance(keys, tuple)
    l_k = int(keys[0].shape[2]) if is_quant else int(keys.shape[2])

    # Fast zero-overhead pass-through for decode (l_q <= 1), disabled budget, sinks, or in-budget calls.
    if (
        budget is None
        or l_q <= 1
        or sinks is not None
        or (batch * n_q_heads * l_q * l_k * BYTES_PER_SCORE) <= budget
    ):
        return _STOCK_SDPA(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

    rows = max(MIN_QUERY_ROWS, int(budget // max(1, batch * n_q_heads * l_k * BYTES_PER_SCORE)))
    if rows >= l_q:
        return _STOCK_SDPA(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

    off = l_k - l_q
    outs: list[mx.array] = []
    max_in_flight = max(1, int(STATE.get("max_in_flight", DEFAULT_MAX_IN_FLIGHT)))
    pending: deque[mx.array] = deque()

    for a in range(0, l_q, rows):
        b = min(a + rows, l_q)
        end, m_sub = _slice_mask(mask, a, b, off, l_k)
        q_sub = queries[:, :, a:b, :]
        if is_quant:
            # Slice quantized 3-tuple strictly along sequence axis 2; leave packed axis -1 intact.
            k_sub = tuple(t[:, :, :end, :] for t in keys)
            v_sub = tuple(t[:, :, :end, :] for t in values)
            o = quantized_scaled_dot_product_attention(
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
    """Install query-row Blocked Q-SDPA with a score scratch cap of ``budget_mb`` MiB.

    Passing ``None`` or ``<= 0`` uninstalls and restores stock ``scaled_dot_product_attention``.
    ``max_in_flight`` (default 2) controls the ``mx.async_eval`` double-buffer depth.
    """
    if budget_mb is None or float(budget_mb) <= 0.0:
        return uninstall()

    budget_bytes = max(1, int(float(budget_mb) * (1 << 20)))
    STATE["budget_bytes"] = budget_bytes
    STATE["max_in_flight"] = max(1, int(max_in_flight))
    STATE["installed"] = True
    if _STOCK_SDPA is not None:
        _QWEN_MOD.scaled_dot_product_attention = blocked_scaled_dot_product_attention
    return stats()


def uninstall() -> dict[str, Any]:
    """Restore stock ``scaled_dot_product_attention`` on the Qwen attention module."""
    STATE["budget_bytes"] = None
    STATE["installed"] = False
    if _STOCK_SDPA is not None:
        _QWEN_MOD.scaled_dot_product_attention = _STOCK_SDPA
    return stats()


@contextmanager
def blocked_qsdpa_context(
    budget_mb: float | int | None = DEFAULT_BUDGET_MB,
    *,
    max_in_flight: int = DEFAULT_MAX_IN_FLIGHT,
) -> Iterator[dict[str, Any]]:
    """Context manager installing Blocked Q-SDPA and restoring prior state on exit."""
    prev_budget = STATE["budget_bytes"]
    prev_installed = STATE["installed"]
    prev_max_in_flight = STATE["max_in_flight"]
    prev_fn = getattr(_QWEN_MOD, "scaled_dot_product_attention", _STOCK_SDPA)
    try:
        yield install(budget_mb, max_in_flight=max_in_flight)
    finally:
        STATE["budget_bytes"] = prev_budget
        STATE["installed"] = prev_installed
        STATE["max_in_flight"] = prev_max_in_flight
        if _STOCK_SDPA is not None:
            _QWEN_MOD.scaled_dot_product_attention = prev_fn
