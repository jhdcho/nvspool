"""Lossless 4-bit dense runtime subpackage for hybrid Gated DeltaNet + GQA models.

Public entry points are import-safe across both ``mlx-lm == 0.31.3`` and
``mlx-lm >= 0.33`` (PR #2140): ``mlx_lm.models.qwen3_5`` is imported lazily only
when instantiating ``DenseRuntime`` or ``Qwen35MTPHead``.
"""

from __future__ import annotations

from nvspool.dense.bitwise_vocab import VocabBitset
from nvspool.dense.defaults import (
    RECOMMENDED_DENSE_DEFAULTS,
    RECOMMENDED_PREFIX_CACHE_DEFAULTS,
    create_dense_runtime,
    recommended_dense_kwargs,
)
from nvspool.dense.embed_store import DiskEmbedTokens, EmbedStore
from nvspool.dense.fr_spec import (
    FRSpecLMHead,
    build_fr_spec_permutation,
    load_fr_spec,
    save_fr_spec,
)
from nvspool.dense.pack import pack_dense_checkpoint, verify_dense_store
from nvspool.dense.prefix_state_cache import (
    PrefixStateCache,
    bf16_u16_to_fp32,
    compute_prefix_hash,
    fp32_to_bf16_rne_u16,
)
from nvspool.dense.runtime import DenseRuntime

__all__ = [
    "DenseRuntime",
    "DiskEmbedTokens",
    "EmbedStore",
    "FRSpecLMHead",
    "PrefixStateCache",
    "RECOMMENDED_DENSE_DEFAULTS",
    "RECOMMENDED_PREFIX_CACHE_DEFAULTS",
    "VocabBitset",
    "bf16_u16_to_fp32",
    "build_fr_spec_permutation",
    "compute_prefix_hash",
    "create_dense_runtime",
    "fp32_to_bf16_rne_u16",
    "load_fr_spec",
    "pack_dense_checkpoint",
    "recommended_dense_kwargs",
    "save_fr_spec",
    "verify_dense_store",
]
