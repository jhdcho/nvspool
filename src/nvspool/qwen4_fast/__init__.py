"""Accelerated Qwen4-35B-A3B runtime, Fixed-D=5 MTP speculative decode, and Web UI CLI.

All ``mlx_lm.models.qwen4_exp`` imports are lazy so this subpackage imports cleanly under
older ``mlx-lm`` builds without breaking standard ``nvspool`` commands.
"""

from __future__ import annotations

from nvspool.qwen4_fast.blocked_qsdpa import (
    blocked_qsdpa_context,
    blocked_scaled_dot_product_attention,
    install as install_blocked_qsdpa,
    install_qsa_monitor,
    install_tiled_qsa_indexer,
    uninstall as uninstall_blocked_qsdpa,
    uninstall_qsa_monitor,
    uninstall_tiled_qsa_indexer,
)
from nvspool.qwen4_fast.embed_store import (
    Qwen4DiskEmbedTokens,
    Qwen4EmbedStore,
    pack_embed_sidecar,
)
from nvspool.qwen4_fast.gdn_fusion import fuse_qwen4_gdn_in_proj
from nvspool.qwen4_fast.mtp_decode import (
    apply_repetition_penalty,
    forward_with_residual,
    qwen4_mtp_decode_loop,
    qwen4_mtp_draft_and_verify_step,
    qwen4_mtp_prefill_with_sync,
    sample_from_logits,
    top_p_probs,
)
from nvspool.qwen4_fast.mtp_fetch import (
    fetch_and_quantize_qwen4_mtp,
    fetch_raw_mtp_tensors,
    sanitize_and_quantize_mtp,
)
from nvspool.qwen4_fast.mtp_head import (
    Qwen4MTPHead,
    attach_qwen4_fr_spec,
    lock_qwen4_mtp_convention,
)
from nvspool.qwen4_fast.prefix_cache import (
    Qwen4PrefixStateCache,
    compute_model_fingerprint,
    compute_prefix_hash,
)
from nvspool.qwen4_fast.qsa_compact import (
    CompactQSAIndexerCache,
    indexed_attention_q4,
    install_compact_qsa_indexer,
    install_quantized_qsa,
    uninstall_compact_qsa_indexer,
    uninstall_quantized_qsa,
)
from nvspool.qwen4_fast.replay_ssm import Qwen4ReplaySSM
from nvspool.qwen4_fast.resident_bypass import (
    bypass_stats,
    install_resident_bypass,
    uninstall_resident_bypass,
)
from nvspool.qwen4_fast.runtime import (
    ALL_PRESET_CHOICES,
    DEFAULT_PRESET,
    PRESET_ALIASES,
    PRESET_ORDER,
    PRESETS,
    Qwen4FastRuntime,
    canonicalize_preset,
)

__all__ = [
    "ALL_PRESET_CHOICES",
    "CompactQSAIndexerCache",
    "DEFAULT_PRESET",
    "PRESETS",
    "PRESET_ALIASES",
    "PRESET_ORDER",
    "Qwen4DiskEmbedTokens",
    "Qwen4EmbedStore",
    "Qwen4FastRuntime",
    "Qwen4MTPHead",
    "Qwen4PrefixStateCache",
    "Qwen4ReplaySSM",
    "apply_repetition_penalty",
    "attach_qwen4_fr_spec",
    "blocked_qsdpa_context",
    "blocked_scaled_dot_product_attention",
    "bypass_stats",
    "canonicalize_preset",
    "compute_model_fingerprint",
    "compute_prefix_hash",
    "fetch_and_quantize_qwen4_mtp",
    "fetch_raw_mtp_tensors",
    "forward_with_residual",
    "fuse_qwen4_gdn_in_proj",
    "indexed_attention_q4",
    "install_blocked_qsdpa",
    "install_compact_qsa_indexer",
    "install_qsa_monitor",
    "install_quantized_qsa",
    "install_resident_bypass",
    "install_tiled_qsa_indexer",
    "lock_qwen4_mtp_convention",
    "pack_embed_sidecar",
    "qwen4_mtp_decode_loop",
    "qwen4_mtp_draft_and_verify_step",
    "qwen4_mtp_prefill_with_sync",
    "sample_from_logits",
    "sanitize_and_quantize_mtp",
    "top_p_probs",
    "uninstall_blocked_qsdpa",
    "uninstall_compact_qsa_indexer",
    "uninstall_qsa_monitor",
    "uninstall_quantized_qsa",
    "uninstall_resident_bypass",
    "uninstall_tiled_qsa_indexer",
]
