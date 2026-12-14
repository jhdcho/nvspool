"""Recommended default runtime parameters for the lossless 4-bit dense stack.

Key defaults:
- ``kv_bits=4``: 4-bit quantized full-attention KV cache with negligible KL delta.
- ``cache_limit_mb=256``, ``step_size=512``: bounds Metal allocator drift across
  4k-128k contexts.
- ``blocked_qsdpa_mb=384.0``, ``blocked_qsdpa_max_in_flight=2``: double-buffered
  ``mx.async_eval`` query-row tiled quantized SDPA bounding prefill score memory.
- ``enable_gdn_fusion=True``: load-time fused GDN ``in_proj`` (+0.00 GiB RAM) plus
  compiled post-conv elementwise kernels.
- ``enable_mtp=True``, ``adaptive_mtp=True`` (``svip_tau=0.45``,
  ``svip_extend_tau=0.92``, ``max_draft_depth=7``): 1-sync pipelined MTP drafting,
  zero-copy ``ReplaySSM`` with overlapped ``rollback_async()``, lazy MTP catchup,
  and lossless SVIP adaptive depth.
- ``dynamic_fr_spec=True``: BPE merge-ranked shortlist unioned with unique prompt
  tokens via ``VocabBitset`` + zero-gather ``full_argmax`` verification.
- ``prefix_cache`` defaults: ``gdn_dtype="fp32"`` lossless default (``"bf16"``
  RNE opt-in), ``F_NOCACHE`` async ``os.pwrite`` saves and aligned single-read
  restores.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

RECOMMENDED_DENSE_DEFAULTS: dict[str, Any] = {
    "cache_limit_mb": 256,
    "kv_bits": 4,
    "step_size": 512,
    "enable_mtp": True,
    "blocked_qsdpa_mb": 384.0,
    "blocked_qsdpa_max_in_flight": 2,
    "enable_gdn_fusion": True,
    "adaptive_mtp": True,
    "svip_tau": 0.45,
    "svip_extend_tau": 0.92,
    "max_draft_depth": 7,
    "fr_spec_path": None,
    "dynamic_fr_spec": True,
}

RECOMMENDED_PREFIX_CACHE_DEFAULTS: dict[str, Any] = {
    "gdn_dtype": "fp32",
    "max_cache_gb": 16.0,
    "async_write": True,
}


def recommended_dense_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return a copy of the recommended lossless ``DenseRuntime`` kwargs with overrides."""
    cfg = dict(RECOMMENDED_DENSE_DEFAULTS)
    cfg.update(overrides)
    return cfg


def create_dense_runtime(store_dir: str | Path, **overrides: Any) -> Any:
    """Instantiate ``DenseRuntime`` using ``RECOMMENDED_DENSE_DEFAULTS`` and overrides."""
    from nvspool.dense.runtime import DenseRuntime

    return DenseRuntime(store_dir, **recommended_dense_kwargs(**overrides))
