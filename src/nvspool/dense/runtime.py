"""Lossless 4-bit ``DenseRuntime`` for hybrid Gated DeltaNet + GQA models.

Loads strictly from a self-contained packed dense store (``manifest.json``, ``config.json``,
``core.safetensors``, ``embed.bin``, optional ``mtp.safetensors`` and ``fr_spec_*.npz``) —
never opens or mmaps the original source checkpoint.

Implements the lossless 4-bit stack:
- Stage-0 ``DiskEmbedTokens`` (``F_NOCACHE`` + 16 MiB LRU + optional 30 KiB L1 ``VocabBitset``)
- ``mx.set_cache_limit(256 MiB)`` + chunked prefill (``step_size=512``) + ``kv_bits=4``
- 384 MiB 2-in-flight async ``Blocked Q-SDPA``
- Load-time fused GDN ``in_proj_fused`` (+0.00 GiB RAM) + shapeless compiled helpers
- Zero-copy ``ReplaySSM`` + 1-sync pipelined ``Qwen35MTPHead`` + SVIP adaptive depth
- Prompt-Dynamic BPE ``FRSpecLMHead`` with zero-gather ``full_argmax`` verification
- Optional NVMe ``PrefixStateCache`` integration and warm-daemon ``sleep_weights`` / ``wake_weights``

All ``mlx_lm.models.qwen3_5`` imports are lazy so this module imports cleanly on
``mlx-lm == 0.31.3``.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache

from nvspool import attention as nvspool_attention
from nvspool import sysmem
from nvspool.dense import blocked_qsdpa
from nvspool.dense.embed_store import DiskEmbedTokens, EmbedStore
from nvspool.dense.gdn_fusion import fuse_gdn_in_proj
from nvspool.dense.mtp_spec import Qwen35MTPHead, mtp_draft_and_verify_step
from nvspool.dense.replay_ssm import ReplaySSM

try:
    from mlx_lm.layers.attention import create_attention_mask
except ImportError:
    from mlx_lm.models.base import create_attention_mask

_UNSET = object()


def _import_qwen35_runtime_deps() -> tuple[Any, Any, Any]:
    try:
        from mlx_lm.layers.recurrent import create_ssm_mask
        from mlx_lm.models.qwen3_5.config import ModelArgs
        from mlx_lm.models.qwen3_5.model import Model as Qwen35Model

        return ModelArgs, Qwen35Model, create_ssm_mask
    except ImportError as exc:
        raise RuntimeError(
            "DenseRuntime requires mlx-lm >= 0.33 (with mlx_lm.models.qwen3_5 / PR #2140). "
            "Install a Qwen3.5/3.8-capable mlx-lm build in an isolated venv to load dense checkpoints."
        ) from exc


def _resolve_parent(root: Any, dotted_path: str) -> tuple[Any, str, Any]:
    """Resolve a dot-separated path (supporting list indices like ``layers.0``) to ``(parent, attr, obj)``."""
    parts = dotted_path.split(".")
    cur = root
    for seg in parts[:-1]:
        if isinstance(cur, list):
            cur = cur[int(seg)]
        else:
            cur = getattr(cur, seg)
    last = parts[-1]
    obj = cur[int(last)] if isinstance(cur, list) else getattr(cur, last)
    return cur, last, obj


def _set_child(parent: Any, attr: str, value: Any) -> None:
    if isinstance(parent, list):
        parent[int(attr)] = value
    else:
        setattr(parent, attr, value)


def _infer_linear_dims(mod: nn.Module) -> tuple[int, int, bool]:
    w = mod.weight
    out_dims, in_dims = int(w.shape[0]), int(w.shape[1])
    has_bias = "bias" in mod
    return in_dims, out_dims, has_bias


def _load_tokenizer_if_present(store_dir: Path) -> Any:
    """Load HF/MLX tokenizer from ``store_dir`` if tokenizer artifacts are present."""
    has_tok = any(
        (store_dir / name).is_file()
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json")
    )
    if not has_tok:
        return None
    from mlx_lm import tokenizer_utils

    loader_fn = getattr(tokenizer_utils, "load", None) or getattr(
        tokenizer_utils, "load_tokenizer", None
    )
    if loader_fn is None:
        raise ImportError("mlx_lm.tokenizer_utils exposes neither `load` nor `load_tokenizer`")
    return loader_fn(store_dir)


class DenseRuntime:
    """Lossless 4-bit cold-load runtime for packed hybrid dense stores."""

    def __init__(
        self,
        store_dir: str | Path,
        *,
        cache_limit_mb: int = 256,
        kv_bits: int | None = 4,
        step_size: int = 512,
        enable_mtp: bool = True,
        blocked_attn_mb: int | None = None,
        blocked_qsdpa_mb: float | int | None = 384.0,
        blocked_qsdpa_max_in_flight: int = 2,
        enable_gdn_fusion: bool = True,
        adaptive_mtp: bool = True,
        svip_tau: float = 0.45,
        svip_extend_tau: float = 0.92,
        max_draft_depth: int = 7,
        fr_spec_path: str | Path | bool | None = None,
        dynamic_fr_spec: bool = True,
        prefix_cache: Any = None,
        device: str | None = None,
    ) -> None:
        self._model_args_cls, self._model_cls, self._create_ssm_mask = _import_qwen35_runtime_deps()

        self.store_dir = Path(store_dir)
        self.cache_limit_mb = int(cache_limit_mb)
        self.kv_bits = kv_bits
        self.step_size = int(step_size)
        self.enable_mtp = bool(enable_mtp)
        self.blocked_attn_mb = blocked_attn_mb
        self.blocked_qsdpa_mb = blocked_qsdpa_mb
        self.blocked_qsdpa_max_in_flight = max(1, int(blocked_qsdpa_max_in_flight))
        self.enable_gdn_fusion = bool(enable_gdn_fusion)
        self.adaptive_mtp = bool(adaptive_mtp)
        self.svip_tau = float(svip_tau)
        self.svip_extend_tau = float(svip_extend_tau)
        self.max_draft_depth = int(max_draft_depth)
        self.dynamic_fr_spec = bool(dynamic_fr_spec)
        self.prefix_cache = prefix_cache

        self._installed_blocked_attn = False
        self._installed_blocked_qsdpa = False
        self._closed = False
        self.gdn_fusion_stats: dict[str, Any] = {}

        if device == "cpu":
            mx.set_default_device(mx.cpu)
        elif device == "gpu":
            mx.set_default_device(mx.gpu)
        elif device is not None:
            raise ValueError(f"Unsupported device {device!r}; expected 'cpu', 'gpu', or None")

        mx.set_cache_limit(self.cache_limit_mb * 1024 * 1024)

        if self.blocked_qsdpa_mb is not None:
            blocked_qsdpa.install(
                self.blocked_qsdpa_mb,
                max_in_flight=self.blocked_qsdpa_max_in_flight,
            )
            self._installed_blocked_qsdpa = True
        elif self.blocked_attn_mb is not None:
            nvspool_attention.install(self.blocked_attn_mb)
            self._installed_blocked_attn = True

        manifest_path = self.store_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Packed store manifest not found: {manifest_path}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != 1 or self.manifest.get("architecture") != "dense":
            raise ValueError(
                f"Unsupported manifest schema={self.manifest.get('schema_version')!r}, "
                f"architecture={self.manifest.get('architecture')!r}"
            )

        config_path = self.store_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Packed store config.json not found: {config_path}")
        self._config_dict: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        self.tokenizer = _load_tokenizer_if_present(self.store_dir)

        # Resolve FR-Spec path: explicit path, explicit disable (False/""), or manifest auto-discovery.
        self.fr_spec_path: Optional[Path] = None
        if fr_spec_path is False or fr_spec_path == "":
            self.fr_spec_path = None
        elif fr_spec_path is not None:
            self.fr_spec_path = Path(fr_spec_path)
        else:
            fr_meta = self.manifest.get("fr_spec") or {}
            if isinstance(fr_meta, dict) and fr_meta.get("file"):
                cand = self.store_dir / str(fr_meta["file"])
                if cand.is_file():
                    self.fr_spec_path = cand

        # Stage-0: open EmbedStore once (stays warm across sleep_weights / wake_weights)
        self.embed_store: Optional[EmbedStore] = None
        embed_meta = self.manifest.get("embed")
        if embed_meta:
            embed_cache_mb = int(self.manifest.get("embed_cache_mb", 16))
            self.embed_store = EmbedStore(self.store_dir, embed_meta, cache_mb=embed_cache_mb)

        self.model_fingerprint: str = self._compute_model_fingerprint()

        self.model: Any = None
        self.fr_spec: Any = None
        self.replay_ssm: Optional[ReplaySSM] = None
        self.mtp: Optional[Qwen35MTPHead] = None
        self._last_prefill_hidden: Optional[tuple[mx.array, mx.array]] = None

        self._load_model_and_mtp()
        self._eos_ids: set[int] = self._collect_eos_ids()

    def _load_model_and_mtp(self) -> None:
        """Load ``core.safetensors``, optional ``FRSpecLMHead``, GDN fusion, ``ReplaySSM``, and ``MTP``."""
        model_args = self._model_args_cls.from_dict(self._config_dict)
        self.model = self._model_cls(model_args)

        if self.embed_store is not None:
            self.model.model.language_model.embed_tokens = DiskEmbedTokens(self.embed_store)

        self._apply_quantization_map(self.manifest.get("quantization_map") or {})

        core_file = self.store_dir / self.manifest["core"]["file"]
        core_weights = mx.load(str(core_file))
        self.model.load_weights(list(core_weights.items()), strict=True)
        self.model.eval()
        mx.eval(self.model.parameters())
        del core_weights

        # Optional FR-Spec in-place lm_head permutation (+0.00 GiB RAM) + VocabBitset LRU gate
        self.fr_spec = None
        if self.fr_spec_path is not None and self.fr_spec_path.is_file():
            from nvspool.dense.fr_spec import FRSpecLMHead

            self.fr_spec = FRSpecLMHead(self.model.lm_head, self.fr_spec_path)
            self.model.lm_head = self.fr_spec
            shortlist_bitset = getattr(self.fr_spec, "shortlist_bitset", None)
            if self.embed_store is not None and shortlist_bitset is not None:
                self.embed_store.set_hot_bitset(shortlist_bitset)

        # Load-time GDN in_proj fusion (-144 GEMVs/pass, +0.00 GiB RAM)
        self.gdn_fusion_stats = {}
        if self.enable_gdn_fusion:
            self.gdn_fusion_stats = fuse_gdn_in_proj(self.model, compile_elementwise=True)

        # Unified ReplaySSM controller (zero-copy GDN anchor + async rollback + KV trim)
        self.replay_ssm = ReplaySSM.install(self.model)

        # Optional MTP head
        self.mtp = None
        mtp_meta = self.manifest.get("mtp") or {}
        if self.enable_mtp and mtp_meta.get("file"):
            mtp_path = self.store_dir / mtp_meta["file"]
            if mtp_path.exists():
                emb_first = bool(mtp_meta.get("emb_first", True))
                raw_upn = mtp_meta.get("use_post_norm")
                use_post_norm = True if raw_upn is None else bool(raw_upn)
                self.mtp = Qwen35MTPHead(
                    self.model.args.text,
                    mtp_path,
                    emb_first=emb_first,
                    use_post_norm=use_post_norm,
                )

        mx.clear_cache()

    def sleep_weights(self) -> dict[str, Any]:
        """Release model and MTP weight references while keeping the process warm for fast wake."""
        if self.replay_ssm is not None:
            self.replay_ssm.wait_rollback()
            self.replay_ssm.clear()
        self.model = None
        self.mtp = None
        self.fr_spec = None
        self.replay_ssm = None
        self._last_prefill_hidden = None
        gc.collect()
        mx.clear_cache()
        pf_bytes = int(sysmem.rusage().get("phys_footprint", 0))
        return {
            "sleeping": True,
            "phys_footprint_bytes": pf_bytes,
            "phys_footprint_gib": round(pf_bytes / float(1024**3), 4),
        }

    def wake_weights(self) -> dict[str, Any]:
        """Reload model and MTP weights onto a warm sleeping runtime."""
        if self._closed:
            raise RuntimeError("Cannot call wake_weights() on a closed DenseRuntime")
        t0 = time.perf_counter()
        if self.model is None:
            self._load_model_and_mtp()
        elapsed = time.perf_counter() - t0
        pf_bytes = int(sysmem.rusage().get("phys_footprint", 0))
        return {
            "wake_weights_s": elapsed,
            "phys_footprint_bytes": pf_bytes,
            "phys_footprint_gib": round(pf_bytes / float(1024**3), 4),
            "gdn_fusion": dict(self.gdn_fusion_stats),
        }

    def _compute_model_fingerprint(self) -> str:
        payload = json.dumps(
            {
                "format": self.manifest.get("format", "lossless_q4"),
                "core_sha256": (self.manifest.get("core") or {}).get("sha256", ""),
                "embed_sha256": (self.manifest.get("embed") or {}).get("sha256", ""),
                "config": self._config_dict,
                "kv_bits": self.kv_bits,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:32]

    def _apply_quantization_map(self, qmap: dict[str, dict[str, Any]]) -> None:
        for mod_path, spec in qmap.items():
            parent, attr, orig = _resolve_parent(self.model, mod_path)
            in_dims, out_dims, has_bias = _infer_linear_dims(orig)
            bits = int(spec["bits"])
            group_size = int(spec["group_size"])
            mode = str(spec.get("mode", "affine"))
            wrapper = str(spec.get("wrapper", "none"))
            if wrapper != "none":
                raise ValueError(
                    f"Unsupported quantization_map wrapper {wrapper!r} for {mod_path}; "
                    "DenseRuntime supports lossless native QuantizedLinear stores ('none')."
                )
            new_mod = nn.QuantizedLinear(
                in_dims,
                out_dims,
                bias=has_bias,
                group_size=group_size,
                bits=bits,
                mode=mode,
            )
            _set_child(parent, attr, new_mod)

    def _collect_eos_ids(self) -> set[int]:
        ids: set[int] = set()
        if self.tokenizer is not None:
            tok_eos_set = getattr(self.tokenizer, "eos_token_ids", None)
            if tok_eos_set:
                ids.update(int(x) for x in tok_eos_set)
            tok_eos = getattr(self.tokenizer, "eos_token_id", None)
            if tok_eos is not None:
                ids.add(int(tok_eos))
        for container in (self._config_dict, self._config_dict.get("text_config") or {}):
            val = container.get("eos_token_id")
            if isinstance(val, list):
                ids.update(int(x) for x in val)
            elif isinstance(val, int):
                ids.add(val)
        return ids

    def make_cache(self, *, kv_bits: Any = _UNSET) -> list[Any]:
        """Construct the hybrid cache (``ArraysCache`` for GDN, ``KVCache`` or ``QuantizedKVCache`` for GQA)."""
        kb = self.kv_bits if kv_bits is _UNSET else kv_bits
        caches: list[Any] = []
        for layer in self.model.layers:
            if layer.is_linear:
                caches.append(ArraysCache(size=2))
            elif kb is not None:
                caches.append(QuantizedKVCache(group_size=64, bits=int(kb)))
            else:
                caches.append(KVCache())
        return caches

    def forward_with_hidden(
        self,
        tokens: mx.array,
        cache: list[Any],
        *,
        compute_logits: bool = True,
        logits_last_only: bool = False,
    ) -> tuple[Optional[mx.array], mx.array, mx.array]:
        """Run resident model forward pass returning ``(logits, h_pre_norm, h_post_norm)``."""
        lm = self.model.model.language_model
        h = lm.embed_tokens(tokens)

        fa_mask = create_attention_mask(h, cache[lm.fa_idx]) if lm.fa_idx is not None else None
        ssm_mask = self._create_ssm_mask(h, cache[lm.ssm_idx]) if lm.ssm_idx is not None else None

        for layer, c in zip(lm.layers, cache):
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=mask, cache=c)

        h_post = lm.norm(h)
        if not compute_logits:
            return None, h, h_post
        h_for_head = h_post[:, -1:, :] if logits_last_only else h_post
        logits = self.model.lm_head(h_for_head)
        return logits, h, h_post

    def forward_with_hidden_argmax(
        self,
        tokens: mx.array,
        cache: list[Any],
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Run forward returning ``(argmax_ids[B, S], h_pre_norm, h_post_norm)`` without ``[B, S, V]`` gather."""
        _, h_pre, h_post = self.forward_with_hidden(tokens, cache, compute_logits=False)
        if self.fr_spec is not None and hasattr(self.fr_spec, "full_argmax"):
            argmax_ids = self.fr_spec.full_argmax(h_post)
        else:
            argmax_ids = mx.argmax(self.model.lm_head(h_post), axis=-1)
        return argmax_ids, h_pre, h_post

    def prefill(
        self,
        token_ids: list[int],
        cache: Optional[list[Any]] = None,
        *,
        mtp_cache: Any = None,
        prev_hidden: Optional[tuple[mx.array, mx.array]] = None,
    ) -> tuple[mx.array, list[Any], dict[str, Any]]:
        """Chunked prompt prefill (``step_size=512``, last-chunk ``lm_head`` only)."""
        if not token_ids:
            raise ValueError("prefill() requires a non-empty token_ids sequence")

        if cache is None:
            cache = self.make_cache()

        lm = self.model.model.language_model

        t0 = time.perf_counter()
        last_logits: Optional[mx.array] = None
        last_h_pre: Optional[mx.array] = None
        last_h_post: Optional[mx.array] = None
        prev_tail_h: Optional[mx.array] = None
        if prev_hidden is not None and self.mtp is not None:
            prev_tail_h = prev_hidden[1] if self.mtp.use_post_norm else prev_hidden[0]

        n_prompt = len(token_ids)
        for start in range(0, n_prompt, self.step_size):
            end = min(start + self.step_size, n_prompt)
            is_last_chunk = end == n_prompt
            chunk_ids = token_ids[start:end]
            chunk_arr = mx.array([chunk_ids], dtype=mx.int32)
            logits, h_pre, h_post = self.forward_with_hidden(
                chunk_arr,
                cache,
                compute_logits=is_last_chunk,
                logits_last_only=True,
            )
            eval_targets: list[Any] = [h_pre, h_post]
            if logits is not None:
                eval_targets.append(logits)

            if mtp_cache is not None and self.mtp is not None:
                h_sel = h_post if self.mtp.use_post_norm else h_pre
                if start == 0 and prev_tail_h is None:
                    if end > 1:
                        emb_slice = lm.embed_tokens(mx.array([chunk_ids[1:]], dtype=mx.int32))
                        _, m_out = self.mtp.step(emb_slice, h_sel[:, :-1, :], mtp_cache)
                        eval_targets.append(m_out)
                else:
                    assert prev_tail_h is not None
                    h_for_mtp = (
                        mx.concatenate([prev_tail_h, h_sel[:, :-1, :]], axis=1)
                        if (end - start) > 1
                        else prev_tail_h
                    )
                    emb_slice = lm.embed_tokens(chunk_arr)
                    _, m_out = self.mtp.step(emb_slice, h_for_mtp, mtp_cache)
                    eval_targets.append(m_out)
                prev_tail_h = h_sel[:, -1:, :]

            cache_states = [c.state for c in cache if hasattr(c, "state")]
            if cache_states:
                eval_targets.append(cache_states)
            mx.eval(*eval_targets)

            if is_last_chunk:
                last_logits = logits
            last_h_pre = h_pre[:, -1:, :]
            last_h_post = h_post[:, -1:, :]

        mx.clear_cache()
        elapsed = time.perf_counter() - t0

        assert last_logits is not None and last_h_pre is not None and last_h_post is not None
        self._last_prefill_hidden = (last_h_pre, last_h_post)

        stats = {
            "prompt_tokens": n_prompt,
            "prefill_seconds": elapsed,
            "prefill_tok_s": n_prompt / max(elapsed, 1e-9),
            "step_size": self.step_size,
        }
        return last_logits, cache, stats

    def generate(
        self,
        token_ids: list[int],
        max_new: int,
        *,
        ignore_eos: bool = False,
        stop_token_ids: Optional[set[int]] = None,
        draft_depth: int = 5,
        initial_cache: Optional[list[Any]] = None,
        initial_mtp_cache: Any = None,
        initial_hidden: Optional[tuple[mx.array, mx.array]] = None,
        initial_first_tok: Optional[int] = None,
        use_prefix_cache: bool = False,
        prefix_cache: Any = None,
        on_post_prefill: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        """Greedy generation with pipelined MTP + SVIP + Dynamic FR-Spec + PrefixStateCache."""
        if max_new < 0:
            raise ValueError(f"max_new must be non-negative; got {max_new}")
        if self.model is None:
            raise RuntimeError("DenseRuntime weights are sleeping; call wake_weights() before generate().")

        eos = set(self._eos_ids)
        if stop_token_ids:
            eos.update(int(x) for x in stop_token_ids)

        prefix_cache_info: dict[str, Any] = {
            "hit": False,
            "matched_tokens": 0,
            "restore_seconds": 0.0,
            "bytes_read": 0,
        }

        cache = initial_cache if initial_cache is not None else self.make_cache()
        if initial_mtp_cache is not None:
            mtp_cache = initial_mtp_cache
        else:
            mtp_cache = self.mtp.make_cache(kv_bits=self.kv_bits) if self.mtp is not None else None

        active_psc = prefix_cache if prefix_cache is not None else self.prefix_cache
        suffix_ids = list(token_ids)
        prev_hidden = initial_hidden
        first_tok_override = initial_first_tok

        if initial_cache is None and use_prefix_cache and active_psc is not None and token_ids:
            ph, matched_len = active_psc.match_longest_prefix(token_ids)
            if ph is not None and matched_len > 0:
                restored = active_psc.restore(ph, cache, mtp_cache=mtp_cache)
                prefix_cache_info = {
                    "hit": True,
                    "prefix_hash": ph,
                    "matched_tokens": int(matched_len),
                    "restore_seconds": float(restored["restore_seconds"]),
                    "bytes_read": int(restored["bytes_read"]),
                    "gdn_dtype": restored["gdn_dtype"],
                }
                suffix_ids = token_ids[matched_len:]
                prev_hidden = restored.get("last_hidden")
                if not suffix_ids:
                    first_tok_override = restored.get("next_token_id")

        if suffix_ids and not (
            initial_cache is not None and first_tok_override is not None and prev_hidden is not None
        ):
            last_logits, cache, prefill_stats = self.prefill(
                suffix_ids,
                cache=cache,
                mtp_cache=mtp_cache,
                prev_hidden=prev_hidden,
            )
            h_pre_last, h_post_last = self._last_prefill_hidden
            first_tok = int(mx.argmax(last_logits[0, -1]).item())
        else:
            if prev_hidden is None or first_tok_override is None:
                raise ValueError(
                    "Resuming with empty uncached suffix requires both `initial_hidden` and `initial_first_tok`."
                )
            h_pre_last, h_post_last = prev_hidden
            first_tok = int(first_tok_override)
            prefill_stats = {
                "prompt_tokens": len(token_ids),
                "prefill_seconds": float(prefix_cache_info["restore_seconds"]),
                "prefill_tok_s": len(token_ids) / max(float(prefix_cache_info["restore_seconds"]), 1e-9),
                "step_size": self.step_size,
            }

        if on_post_prefill is not None:
            on_post_prefill(prefill_stats)

        generated: list[int] = []
        mtp_stats: dict[str, Any] = {
            "enabled": self.mtp is not None,
            "draft_depth": int(draft_depth) if self.mtp is not None else 0,
            "adaptive_mtp": bool(self.adaptive_mtp),
            "max_draft_depth": int(self.max_draft_depth),
            "fr_spec_enabled": self.fr_spec is not None,
            "dynamic_fr_spec": bool(self.dynamic_fr_spec and self.fr_spec is not None),
            "fr_spec_shortlist": int(getattr(self.fr_spec, "shortlist_size", 0)) if self.fr_spec is not None else 0,
            "fr_spec_extra_tokens": 0,
            "steps": 0,
            "drafted": 0,
            "accepted_draft": 0,
            "mean_al": 1.0,
        }

        if max_new == 0:
            return self._build_generate_result(generated, prefill_stats, 0.0, mtp_stats, prefix_cache_info)

        t_dec0 = time.perf_counter()
        if not ignore_eos and first_tok in eos:
            dec_s = time.perf_counter() - t_dec0
            return self._build_generate_result(generated, prefill_stats, dec_s, mtp_stats, prefix_cache_info)

        generated.append(first_tok)
        cur_tok = first_tok
        cur_hidden = (
            h_post_last if (self.mtp is not None and self.mtp.use_post_norm) else h_pre_last
        )
        lm = self.model.model.language_model

        dyn_fr_active = (
            self.fr_spec is not None
            and self.dynamic_fr_spec
            and hasattr(self.fr_spec, "set_prompt_tokens")
        )
        if dyn_fr_active:
            dyn_info = self.fr_spec.set_prompt_tokens(token_ids)
            if isinstance(dyn_info, dict):
                mtp_stats["fr_spec_extra_tokens"] = int(dyn_info.get("extra_tokens", 0))

        try:
            if self.mtp is not None and mtp_cache is not None and draft_depth > 0:
                pending_mtp_catchup: Optional[tuple[mx.array, mx.array]] = None
                while len(generated) < max_new:
                    remaining = max_new - len(generated)
                    d = min(int(draft_depth), remaining - 1)
                    if d <= 0:
                        self.replay_ssm.wait_rollback()
                        preds_mx, _, _ = self.forward_with_hidden_argmax(
                            mx.array([[cur_tok]], dtype=mx.int32), cache
                        )
                        mx.eval(preds_mx)
                        nxt = int(preds_mx[0, -1].item())
                        if not ignore_eos and nxt in eos:
                            break
                        generated.append(nxt)
                        break

                    eff_max_d = min(self.max_draft_depth, remaining - 1) if self.adaptive_mtp else d
                    st = mtp_draft_and_verify_step(
                        last_token=cur_tok,
                        last_hidden=cur_hidden,
                        cache=cache,
                        mtp_cache=mtp_cache,
                        mtp=self.mtp,
                        replay_ssm=self.replay_ssm,
                        embed_fn=lm.embed_tokens,
                        lm_head_fn=self.model.lm_head,
                        forward_with_hidden_fn=self.forward_with_hidden,
                        forward_with_hidden_argmax_fn=self.forward_with_hidden_argmax,
                        num_draft=d,
                        adaptive_depth=self.adaptive_mtp,
                        svip_tau=self.svip_tau,
                        svip_extend_tau=self.svip_extend_tau,
                        max_draft_depth=eff_max_d,
                        pending_mtp_catchup=pending_mtp_catchup,
                        defer_mtp_catchup=True,
                        async_rollback=True,
                    )
                    pending_mtp_catchup = st.get("pending_mtp_catchup")
                    emitted = st["accepted_tokens"]
                    next_tok = int(st["next_tok"])
                    cur_hidden = st["last_hidden"]
                    mtp_stats["steps"] += 1
                    mtp_stats["drafted"] += int(st["drafted"])
                    mtp_stats["accepted_draft"] += int(st["accepted_draft"])

                    hit_eos = False
                    for t in emitted:
                        if not ignore_eos and t in eos:
                            hit_eos = True
                            break
                        generated.append(int(t))
                        if len(generated) >= max_new:
                            break
                    if hit_eos or len(generated) >= max_new:
                        break
                    cur_tok = next_tok
            else:
                while len(generated) < max_new:
                    preds_mx, _, _ = self.forward_with_hidden_argmax(
                        mx.array([[cur_tok]], dtype=mx.int32), cache
                    )
                    mx.eval(preds_mx)
                    nxt = int(preds_mx[0, -1].item())
                    if not ignore_eos and nxt in eos:
                        break
                    generated.append(nxt)
                    cur_tok = nxt
        finally:
            if self.replay_ssm is not None:
                self.replay_ssm.wait_rollback()
            if dyn_fr_active and hasattr(self.fr_spec, "clear_prompt_tokens"):
                self.fr_spec.clear_prompt_tokens()

        dec_s = time.perf_counter() - t_dec0
        if mtp_stats["steps"] > 0:
            mtp_stats["mean_al"] = (
                mtp_stats["accepted_draft"] + mtp_stats["steps"]
            ) / mtp_stats["steps"]

        return self._build_generate_result(generated, prefill_stats, dec_s, mtp_stats, prefix_cache_info)

    def _build_generate_result(
        self,
        generated: list[int],
        prefill_stats: dict[str, Any],
        decode_seconds: float,
        mtp_stats: dict[str, Any],
        prefix_cache_info: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        text = self.tokenizer.decode(generated) if self.tokenizer is not None else ""
        gen_tokens = len(generated)
        return {
            "token_ids": generated,
            "text": text,
            "prompt_tokens": int(prefill_stats["prompt_tokens"]),
            "gen_tokens": gen_tokens,
            "prefill_seconds": float(prefill_stats["prefill_seconds"]),
            "decode_seconds": float(decode_seconds),
            "prefill_tok_s": float(prefill_stats["prefill_tok_s"]),
            "decode_tok_s": gen_tokens / max(decode_seconds, 1e-9) if gen_tokens > 0 else 0.0,
            "io_stats": self.get_io_stats(),
            "mtp_stats": mtp_stats,
            "prefix_cache_stats": prefix_cache_info if prefix_cache_info is not None else {"hit": False},
        }

    def get_io_stats(self) -> dict[str, Any]:
        """Return aggregated disk I/O ledger across ``EmbedStore``, ``PrefixStateCache``, and Q-SDPA."""
        embed_stats = (
            self.embed_store.get_stats()
            if self.embed_store is not None
            else {"lookups": 0, "hits": 0, "misses": 0, "bytes": 0, "read_seconds": 0.0}
        )
        psc_stats = (
            self.prefix_cache.get_stats()
            if self.prefix_cache is not None
            else {"saves": 0, "restores": 0, "bytes_read": 0, "bytes_written": 0}
        )
        total_pread_bytes = int(embed_stats.get("bytes", 0)) + int(psc_stats.get("bytes_read", 0))
        return {
            "embed": embed_stats,
            "prefix_cache": psc_stats,
            "blocked_qsdpa": blocked_qsdpa.stats(),
            "gdn_fusion": dict(self.gdn_fusion_stats),
            "total_pread_bytes": total_pread_bytes,
            "replay_ssm_bytes": self.replay_ssm.memory_bytes() if self.replay_ssm is not None else 0,
        }

    def reset_io_stats(self) -> None:
        if self.embed_store is not None:
            self.embed_store.reset_stats()
        if self.prefix_cache is not None:
            self.prefix_cache.reset_stats()
        blocked_qsdpa.reset_state()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.replay_ssm is not None:
            self.replay_ssm.wait_rollback()
            self.replay_ssm.clear()
        if self.embed_store is not None:
            self.embed_store.close()
        if self._installed_blocked_qsdpa:
            blocked_qsdpa.uninstall()
            self._installed_blocked_qsdpa = False
        if self._installed_blocked_attn:
            nvspool_attention.install(None)
            self._installed_blocked_attn = False
        # Release model weights and auxiliary state immediately so RAM drops on unload/switch
        self.model = None
        self.mtp = None
        self.fr_spec = None
        self.replay_ssm = None
        self.embed_store = None
        self._last_prefill_hidden = None
        gc.collect()
        mx.clear_cache()

    def __enter__(self) -> DenseRuntime:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
