"""Accelerated ``Qwen4-35B-A3B`` runtime composing GDN fusion, Resident Bypass, DiskEmbed, Prefix Cache, and Fixed-D=5 MTP.

Subclasses ``nvspool.core.Runtime`` cleanly with strictly opt-in accelerations:
  - ``nvspool.qwen4_fast.gdn_fusion``: 30x GDN 4->1 ``in_proj`` fusion + shapeless compile
  - ``nvspool.qwen4_fast.resident_bypass``: ``cap == experts`` pure-GPU 0-sync MoE bypass
  - ``nvspool.qwen4_fast.embed_store``: zero-copy ``F_NOCACHE`` DiskEmbedTokens (16 MiB LRU + VocabBitset)
  - ``nvspool.qwen4_fast.prefix_cache``: thread-safe Async ``F_NOCACHE`` NVMe PrefixStateCache
  - ``nvspool.qwen4_fast.blocked_qsdpa``: 2-in-flight async Blocked Q-SDPA + QSA monitor
  - ``nvspool.qwen4_fast.mtp_head`` / ``replay_ssm`` / ``mtp_decode``: Native 1-layer Q4 MTP
    speculative decoding (Fixed ``D=5``, locked ``group_size=2048``, ``offset=0.0``, SVIP OFF,
    FR-Spec OFF) with zero-copy ReplaySSM and automatic ``B >= 2`` batch bypass.

Safety invariants enforced by default:
  - ``kv_bits`` must be ``None`` (preserves native ``bf16`` QSA sparse attention).
  - MTP is hard-disabled for ``cap < experts`` (partial expert pools thrash NVMe on verify).
  - ``B >= 2`` batched calls automatically bypass MTP to standard batched autoregressive decode.
  - ``embed_tokens`` keys are stripped before ``load_weights`` when ``enable_disk_embed=True``.
  - ``Qwen4ReplaySSM`` is installed strictly after ``fuse_qwen4_gdn_in_proj(self.model)``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import time
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.utils import _get_classes

from nvspool import layermajor
from nvspool.core import Runtime, _alt_prefix, _resolve, _resolve_compat
from nvspool.pooled import PooledSwitchGLU, make_pooled_block, make_split_hooks

_TURBO_SPEC: dict[str, Any] = {
    "cap": 256,
    "strategy": "exact",
    "ram_gb": 24,
    "size_gb": 21.1,
    "path": "C+MTP",
    "runtime_kwargs": {
        "enable_gdn_fusion": True,
        "enable_resident_bypass": True,
        "enable_disk_embed": True,
        "enable_blocked_qsdpa": True,
        "blocked_qsdpa_mb": 256.0,
        "enable_tiled_qsa_indexer": False,
        "qsa_indexer_q_tile": 128,
        "enable_compact_qsa_indexer": True,
        "enable_quantized_qsa": True,
        "prefill_chunk": 512,
        "enable_mtp": True,
        "mtp_draft_depth": 5,
        "mtp_max_draft_depth": 5,
        "enable_svip": False,
        "enable_fr_spec": False,
        "mtp_hidden_norm_group_size": 2048,
        "mtp_pre_fc_norm_offset": 0.0,
        "mtp_async_rollback": True,
        "use_layermajor_resident_prefill": True,
        "kv_bits": 4,
        "kv_group_size": 64,
        "enforce_qsa_active": True,
    },
}

PRESETS: dict[str, dict[str, Any]] = {
    "turbo": _TURBO_SPEC,
    "exactfast-mtp": _TURBO_SPEC,
    "top4fast": {
        "cap": 90,
        "strategy": "top4",
        "ram_gb": 16,
        "size_gb": 8.8,
        "path": "C",
        "runtime_kwargs": {
            "enable_gdn_fusion": True,
            "enable_resident_bypass": False,
            "enable_disk_embed": True,
            "enable_blocked_qsdpa": True,
            "blocked_qsdpa_mb": 256.0,
            "enable_tiled_qsa_indexer": False,
            "qsa_indexer_q_tile": 128,
            "enable_compact_qsa_indexer": True,
            "enable_quantized_qsa": True,
            "prefill_chunk": 512,
            "enable_mtp": False,
            "enable_svip": False,
            "enable_fr_spec": False,
            "kv_bits": 4,
            "kv_group_size": 64,
            "enforce_qsa_active": True,
        },
    },
    "exactfast": {
        "cap": 256,
        "strategy": "exact",
        "ram_gb": 24,
        "size_gb": 20.4,
        "path": "C",
        "runtime_kwargs": {
            "enable_gdn_fusion": True,
            "enable_resident_bypass": True,
            "enable_disk_embed": True,
            "enable_blocked_qsdpa": True,
            "blocked_qsdpa_mb": 256.0,
            "enable_tiled_qsa_indexer": False,
            "qsa_indexer_q_tile": 128,
            "enable_compact_qsa_indexer": True,
            "enable_quantized_qsa": True,
            "prefill_chunk": 512,
            "enable_mtp": False,
            "enable_svip": False,
            "enable_fr_spec": False,
            "use_layermajor_resident_prefill": True,
            "kv_bits": 4,
            "kv_group_size": 64,
            "enforce_qsa_active": True,
        },
    },
    "top4": {
        "cap": 71,
        "strategy": "top4",
        "ram_gb": 16,
        "size_gb": 7.7,
        "path": "C",
        "runtime_kwargs": {
            "enable_gdn_fusion": False,
            "enable_resident_bypass": False,
            "enable_disk_embed": False,
            "enable_blocked_qsdpa": False,
            "enable_mtp": False,
            "enable_svip": False,
            "enable_fr_spec": False,
            "kv_bits": None,
            "enforce_qsa_active": True,
        },
    },
}

PRESET_ORDER: tuple[str, ...] = ("turbo", "top4fast", "top4")
ALL_PRESET_CHOICES: tuple[str, ...] = ("turbo", "default", "exactfast-mtp", "top4fast", "exactfast", "top4")
PRESET_ALIASES: dict[str, str] = {
    "default": "top4fast",
    "exactfast-mtp": "turbo",
}
DEFAULT_PRESET: str = "turbo"


def canonicalize_preset(preset: str) -> str:
    """Resolve user/legacy preset aliases (``default`` -> ``top4fast``, ``exactfast-mtp`` -> ``turbo``)."""
    key = str(preset).strip()
    return PRESET_ALIASES.get(key, key)


class Qwen4FastRuntime(Runtime):
    """Accelerated ``nvspool.core.Runtime`` subclass for ``Qwen4-35B-A3B``."""

    def __init__(
        self,
        packed: str | Path,
        cap: int | str = 71,
        strategy: str = "top4",
        *,
        path: str = "C",
        level: int = 2,
        width: int = 32,
        memory_gb: float | None = None,
        cache_mb: int = 256,
        threads: int = 8,
        preload: bool = False,
        sweep: bool = True,
        fast: bool = True,
        check_every: int = 64,
        prefetch: int = 0,
        # Accelerated opt-in toggles
        enable_gdn_fusion: bool = False,
        gdn_compile_elementwise: bool = True,
        enable_resident_bypass: bool = False,
        resident_top_k: int | None = None,
        enable_disk_embed: bool = False,
        embed_layout: str = "source",
        embed_cache_mb: int = 16,
        embed_sidecar_path: str | Path | None = None,
        enable_blocked_qsdpa: bool = False,
        blocked_qsdpa_mb: float = 256.0,
        blocked_qsdpa_max_in_flight: int = 2,
        enable_tiled_qsa_indexer: bool = False,
        qsa_indexer_q_tile: int = 128,
        enable_compact_qsa_indexer: bool = False,
        enable_quantized_qsa: bool = False,
        prefill_chunk: int = 512,
        prefix_cache_dir: str | Path | None = None,
        prefix_max_cache_gb: float = 16.0,
        kv_bits: int | None = None,
        kv_group_size: int = 64,
        enforce_qsa_active: bool = True,
        device: str | None = None,
        # Native MTP & cap=256 prefill toggles (validated defaults: Fixed D=5, SVIP OFF, FR-Spec OFF)
        enable_mtp: bool = False,
        mtp_weights_path: str | Path | None = None,
        mtp_expert_bits: int | None = None,
        mtp_expert_group_size: int = 128,
        mtp_draft_depth: int = 5,
        mtp_max_draft_depth: int = 5,
        enable_svip: bool = False,
        svip_tau: float = 0.45,
        svip_extend_tau: float = 0.92,
        enable_fr_spec: bool = False,
        fr_spec_path: str | Path | None = None,
        mtp_hidden_norm_group_size: int | None = 2048,
        mtp_pre_fc_norm_offset: float = 0.0,
        mtp_async_rollback: bool = True,
        use_layermajor_resident_prefill: bool = True,
        layermajor_resident_min_len: int = 512,
    ) -> None:
        if enforce_qsa_active and kv_bits is not None:
            if not (enable_quantized_qsa and int(kv_bits) == 4):
                raise ValueError(
                    f"kv_bits={kv_bits!r} disables native bf16 QSA sparse attention in qwen4_exp. "
                    "Pass kv_bits=None, set enable_quantized_qsa=True with kv_bits=4, "
                    "or explicitly set enforce_qsa_active=False."
                )

        man_preview = json.loads((Path(packed) / "manifest.json").read_text(encoding="utf-8"))
        n_experts = int(man_preview["experts"])

        # Hard-enforce MTP OFF for partial expert pools (cap < experts) where verify thrashes NVMe.
        if enable_mtp and isinstance(cap, int) and cap < n_experts:
            raise ValueError(
                f"MTP speculative decoding requires all experts resident (cap == {n_experts}); "
                f"refusing enable_mtp=True with cap={cap}. Use preset 'top4fast' (MTP OFF) for "
                f"low-RAM streaming or 'exactfast-mtp' (cap={n_experts}) for MTP."
            )

        if device == "cpu":
            mx.set_default_device(mx.cpu)

        self.kv_bits = None if kv_bits is None else int(kv_bits)
        self.kv_group_size = int(kv_group_size)
        self.enforce_qsa_active = bool(enforce_qsa_active)
        self.enable_gdn_fusion = bool(enable_gdn_fusion)
        self.gdn_compile_elementwise = bool(gdn_compile_elementwise)
        self.enable_resident_bypass = bool(enable_resident_bypass)
        self.resident_top_k = resident_top_k
        self.enable_disk_embed = bool(enable_disk_embed)
        self.embed_layout = str(embed_layout)
        self.embed_cache_mb = int(embed_cache_mb)
        self.embed_sidecar_path = Path(embed_sidecar_path) if embed_sidecar_path else None
        self.enable_blocked_qsdpa = bool(enable_blocked_qsdpa)
        self.blocked_qsdpa_mb = float(blocked_qsdpa_mb)
        self.blocked_qsdpa_max_in_flight = int(blocked_qsdpa_max_in_flight)
        self.enable_tiled_qsa_indexer = bool(enable_tiled_qsa_indexer)
        self.qsa_indexer_q_tile = max(16, int(qsa_indexer_q_tile))
        self.enable_compact_qsa_indexer = bool(enable_compact_qsa_indexer)
        self.enable_quantized_qsa = bool(enable_quantized_qsa)
        self.prefill_chunk = max(1, int(prefill_chunk))

        self.enable_mtp = bool(enable_mtp)
        self.mtp_weights_path = (
            Path(mtp_weights_path)
            if mtp_weights_path is not None
            else (Path(packed) / "mtp_q4.safetensors")
        )
        self.mtp_expert_bits = None if mtp_expert_bits is None else int(mtp_expert_bits)
        self.mtp_expert_group_size = int(mtp_expert_group_size)
        self.mtp_draft_depth = int(mtp_draft_depth)
        self.mtp_max_draft_depth = max(int(mtp_max_draft_depth), int(mtp_draft_depth))
        self.enable_svip = bool(enable_svip)
        self.svip_tau = float(svip_tau)
        self.svip_extend_tau = float(svip_extend_tau)
        self.enable_fr_spec = bool(enable_fr_spec)
        self.fr_spec_path = Path(fr_spec_path) if fr_spec_path is not None else None
        self.mtp_hidden_norm_group_size = mtp_hidden_norm_group_size
        self.mtp_pre_fc_norm_offset = float(mtp_pre_fc_norm_offset)
        self.mtp_async_rollback = bool(mtp_async_rollback)
        self.use_layermajor_resident_prefill = bool(use_layermajor_resident_prefill)
        self.layermajor_resident_min_len = int(layermajor_resident_min_len)

        self.embed_store: Any = None
        self.prefix_cache: Any = None
        self.mtp: Any = None
        self.replay_ssm: Any = None
        self.fr_spec_head: Any = None
        self.gdn_fusion_info: dict[str, Any] = {}
        self.resident_bypass_info: dict[str, Any] = {}
        self.qsa_monitor: dict[str, Any] = {}
        self.tiled_qsa_indexer_info: dict[str, Any] = {}
        self.compact_qsa_indexer_info: dict[str, Any] = {}
        self.quantized_qsa_info: dict[str, Any] = {}
        self._blocked_qsdpa_installed = False
        self._closed = False

        effective_preload = bool(preload)
        if self.enable_resident_bypass and isinstance(cap, int) and cap == n_experts:
            effective_preload = True

        super().__init__(
            packed=packed,
            cap=cap,
            strategy=strategy,
            path=path,
            level=level,
            width=width,
            memory_gb=memory_gb,
            cache_mb=cache_mb,
            threads=threads,
            preload=effective_preload,
            sweep=sweep,
            fast=fast,
            check_every=check_every,
            prefetch=prefetch,
        )

        if self.enable_gdn_fusion:
            from nvspool.qwen4_fast.gdn_fusion import fuse_qwen4_gdn_in_proj

            self.gdn_fusion_info = fuse_qwen4_gdn_in_proj(
                self.model, compile_elementwise=self.gdn_compile_elementwise
            )

        if self.enable_resident_bypass:
            from nvspool.qwen4_fast.resident_bypass import install_resident_bypass

            self.resident_bypass_info = install_resident_bypass(
                self, resident_top_k=self.resident_top_k
            )

        if self.enable_blocked_qsdpa:
            from nvspool.qwen4_fast import blocked_qsdpa

            blocked_qsdpa.install(
                budget_mb=self.blocked_qsdpa_mb,
                max_in_flight=self.blocked_qsdpa_max_in_flight,
            )
            self._blocked_qsdpa_installed = True

        if self.enable_quantized_qsa:
            from nvspool.qwen4_fast.qsa_compact import install_quantized_qsa

            self.quantized_qsa_info = install_quantized_qsa(self.model)

        if self.enforce_qsa_active:
            from nvspool.qwen4_fast.blocked_qsdpa import install_qsa_monitor

            self.qsa_monitor = install_qsa_monitor(self.model)

        if self.enable_compact_qsa_indexer:
            from nvspool.qwen4_fast.qsa_compact import install_compact_qsa_indexer

            self.compact_qsa_indexer_info = install_compact_qsa_indexer(self.model)

        if self.enable_tiled_qsa_indexer:
            from nvspool.qwen4_fast.blocked_qsdpa import install_tiled_qsa_indexer

            self.tiled_qsa_indexer_info = install_tiled_qsa_indexer(
                self.model,
                q_tile=self.qsa_indexer_q_tile,
                max_in_flight=self.blocked_qsdpa_max_in_flight,
            )

        if prefix_cache_dir is not None:
            from nvspool.qwen4_fast.prefix_cache import Qwen4PrefixStateCache

            self.prefix_cache = Qwen4PrefixStateCache(
                prefix_cache_dir,
                model_fingerprint=self.model_fingerprint,
                max_cache_gb=float(prefix_max_cache_gb),
            )

        if self.enable_mtp:
            from nvspool.qwen4_fast.mtp_head import Qwen4MTPHead
            from nvspool.qwen4_fast.replay_ssm import Qwen4ReplaySSM

            text_args = getattr(self.model.args, "text", self.model.args)
            self.mtp = Qwen4MTPHead(
                text_args,
                self.mtp_weights_path,
                hidden_norm_group_size=self.mtp_hidden_norm_group_size,
                pre_fc_norm_offset=self.mtp_pre_fc_norm_offset,
                expert_bits=self.mtp_expert_bits,
                expert_group_size=self.mtp_expert_group_size,
            )
            if self.enable_quantized_qsa:
                from nvspool.qwen4_fast.qsa_compact import install_quantized_qsa

                self.quantized_qsa_info = install_quantized_qsa(
                    self.mtp, counters=self.quantized_qsa_info or None
                )
            if self.enable_compact_qsa_indexer:
                from nvspool.qwen4_fast.qsa_compact import install_compact_qsa_indexer

                self.compact_qsa_indexer_info = install_compact_qsa_indexer(
                    self.mtp, counters=self.compact_qsa_indexer_info or None
                )
            if self.enable_tiled_qsa_indexer:
                from nvspool.qwen4_fast.blocked_qsdpa import install_tiled_qsa_indexer

                self.tiled_qsa_indexer_info = install_tiled_qsa_indexer(
                    self.mtp,
                    q_tile=self.qsa_indexer_q_tile,
                    max_in_flight=self.blocked_qsdpa_max_in_flight,
                    counters=self.tiled_qsa_indexer_info or None,
                )
            self.replay_ssm = Qwen4ReplaySSM.install(self.model)

        if self.enable_fr_spec:
            from nvspool.qwen4_fast.mtp_head import attach_qwen4_fr_spec

            self.fr_spec_head = attach_qwen4_fr_spec(
                self,
                fr_spec_path=self.fr_spec_path,
            )

    @classmethod
    def from_preset(
        cls,
        packed: str | Path,
        preset: str = DEFAULT_PRESET,
        *,
        mtp_weights_path: str | Path | None = None,
        **overrides: Any,
    ) -> Qwen4FastRuntime:
        """Construct ``Qwen4FastRuntime`` from one of the named presets or aliases."""
        canon = canonicalize_preset(preset)
        if canon not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {list(ALL_PRESET_CHOICES)}")
        spec = PRESETS[canon]
        kwargs = dict(spec["runtime_kwargs"])
        if mtp_weights_path is not None:
            kwargs["mtp_weights_path"] = mtp_weights_path
        kwargs.update(overrides)
        return cls(
            packed=packed,
            cap=spec["cap"],
            strategy=spec["strategy"],
            **kwargs,
        )

    _SUPER_BEGIN_TOKEN_ACCEPTS_BATCH_SIZE: bool | None = None

    def begin_token(self, pos: int, batch_size: int = 1) -> None:
        """Compat wrapper around ``Runtime.begin_token`` supporting both single-arg and ``batch_size``."""
        accepts = type(self)._SUPER_BEGIN_TOKEN_ACCEPTS_BATCH_SIZE
        if accepts is None:
            accepts = "batch_size" in inspect.signature(Runtime.begin_token).parameters
            type(self)._SUPER_BEGIN_TOKEN_ACCEPTS_BATCH_SIZE = accepts
        if accepts:
            super().begin_token(pos, batch_size=int(batch_size))
        else:
            super().begin_token(pos)

    def _preload_all(self) -> None:
        """Override ``Runtime._preload_all`` to clear Metal cache every 4 layers (cuts load drift)."""
        if any(self.cap_for(layer) != self.man["experts"] for layer in self.pooled):
            raise ValueError("preload is for cap = expert count at every layer")
        ids = list(range(self.man["experts"]))
        for idx_i, (layer, pooled) in enumerate(self.pooled.items()):
            fetched = self.store.fetch(layer, ids)
            if self.path == "C":
                stacked = {k: mx.stack([fetched[e][k] for e in ids]) for k in fetched[0]}
                mx.eval(list(stacked.values()))
                del fetched
                pooled.load_stacked(stacked)
            else:
                pooled.add(fetched)
            for e in ids:
                self.policy.layer(layer).resident[e] = None
            if (idx_i + 1) % 4 == 0:
                mx.clear_cache()
        mx.clear_cache()

    @property
    def model_fingerprint(self) -> str:
        """Deterministic fingerprint over packed store manifest, config, and KV/indexer cache layout."""
        from nvspool.qwen4_fast.prefix_cache import compute_model_fingerprint

        base = compute_model_fingerprint(self.root)
        kb = getattr(self, "kv_bits", None)
        comp = bool(getattr(self, "enable_compact_qsa_indexer", False))
        if kb is None and not comp:
            return base
        tag = f"{base}:kv={kb}:gs={getattr(self, 'kv_group_size', 64)}:cidx={int(comp)}"
        return hashlib.sha256(tag.encode("utf-8")).hexdigest()[:32]

    def _build(self):
        """Override ``Runtime._build`` to strip ``embed_tokens`` before ``load_weights`` when disk-backed."""
        if not self.enable_disk_embed:
            return super()._build()

        config = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") in ("inkling2", "inkling2_loop") and self.man.get("skipped_bytes", {}).get(
            "vision_tower"
        ):
            config = dict(config, vision_config=None)
        model_class, args_class = _get_classes(config=config)
        model = model_class(args_class.from_dict(config))

        self.pooled = {}
        self.blocks = {}
        self._split = {}

        if self.man.get("ple_layers"):
            from nvspool.ple import DiskNGramEmbedding, PleStore

            self.ple_store = PleStore(self.root, self.man, threads=getattr(self, "_threads", 8))
            for pmeta in self.man["ple_layers"]:
                parent_path, attr = pmeta["prefix"].rsplit(".", 1)
                parent, _ = _resolve_compat(model, parent_path)
                stock_emb = getattr(parent, attr)
                setattr(parent, attr, DiskNGramEmbedding(stock_emb, self.ple_store, pmeta["layer"]))

        for meta in self.man["moe_layers"]:
            block, prefix = _resolve_compat(model, meta["prefix"])
            stock = getattr(block, meta["attr"])
            pooled = PooledSwitchGLU(
                stock,
                meta,
                meta.get("bits", self.man["bits"]),
                meta.get("group_size", self.man["group_size"]),
                self.cap_for(meta["layer"]),
                self.path,
                mode=meta.get("mode", "affine"),
            )
            setattr(block, meta["attr"], pooled)
            pooled._runtime = self if self.level == 1 else None
            self.pooled[meta["layer"]] = pooled
            self.blocks[meta["layer"]] = block
            if self.level == 2 and self.adapter.split:
                router = _resolve(model, prefix.rsplit(".", 1)[0] + ".router")
                make_split_hooks(router, block, self, meta["layer"])
                self.blocks[meta["layer"]] = router
            elif self.level == 2:
                make_pooled_block(block, self, meta["layer"])

        from nvspool.qwen4_fast.embed_store import Qwen4DiskEmbedTokens, Qwen4EmbedStore

        self.embed_store = Qwen4EmbedStore(
            self.root,
            layout=self.embed_layout,
            cache_mb=self.embed_cache_mb,
            sidecar_path=self.embed_sidecar_path,
        )
        disk_embed = Qwen4DiskEmbedTokens(self.embed_store)

        embed_prefix = None
        for cand_parent in ("model", "model.language_model", "language_model.model"):
            try:
                parent_mod = _resolve(model, cand_parent)
                if hasattr(parent_mod, "embed_tokens"):
                    setattr(parent_mod, "embed_tokens", disk_embed)
                    embed_prefix = f"{cand_parent}.embed_tokens."
                    break
            except AttributeError:
                continue
        if embed_prefix is None:
            raise AttributeError("Could not locate embed_tokens on qwen4 model")

        weights = mx.load(str(self.root / "core.safetensors"))
        if hasattr(model, "sanitize"):
            weights = model.sanitize(weights)

        weights = {k: v for k, v in weights.items() if ".embed_tokens." not in k and not k.startswith("embed_tokens.")}

        quant = config.get("quantization")
        if quant:
            def predicate(p, m):
                if isinstance(m, Qwen4DiskEmbedTokens):
                    return False
                if p in quant:
                    return quant[p]
                alt = _alt_prefix(p)
                if alt is not None and alt in quant:
                    return quant[alt]
                if not hasattr(m, "to_quantized"):
                    return False
                return f"{p}.scales" in weights

            nn.quantize(
                model,
                group_size=quant["group_size"],
                bits=quant["bits"],
                mode=quant.get("mode", "affine"),
                class_predicate=predicate,
            )

        model.load_weights(list(weights.items()), strict=True)
        del weights
        mx.eval(model.parameters())
        model.eval()
        return model, config

    def make_cache(self) -> list[Any]:
        caches = self.model.make_cache()
        kb = getattr(self, "kv_bits", None)
        comp = bool(getattr(self, "enable_compact_qsa_indexer", False))
        if kb is None and not comp:
            return caches

        from mlx_lm.models.cache import CacheList, QuantizedKVCache
        from nvspool.qwen4_fast.qsa_compact import CompactQSAIndexerCache

        text_args = getattr(getattr(self.model, "args", None), "text", getattr(self.model, "args", None))
        cr = int(getattr(text_args, "indexer_compress_ratio", 4))
        gs = int(getattr(self, "kv_group_size", 64))

        out: list[Any] = []
        for c in caches:
            if hasattr(c, "caches") and len(c.caches) == 2:
                kv_c = QuantizedKVCache(group_size=gs, bits=int(kb)) if kb is not None else c.caches[0]
                idx_c = CompactQSAIndexerCache(compress_ratio=cr) if comp else c.caches[1]
                out.append(CacheList(kv_c, idx_c))
            else:
                out.append(c)
        return out

    def make_mtp_cache(self) -> Any:
        if self.mtp is None:
            raise RuntimeError("make_mtp_cache() called when enable_mtp=False")
        return self.mtp.make_cache(
            kv_bits=getattr(self, "kv_bits", None),
            kv_group_size=int(getattr(self, "kv_group_size", 64)),
            compact_indexer=bool(getattr(self, "enable_compact_qsa_indexer", False)),
        )

    def _embed_module(self) -> Any:
        for cand_parent in ("model", "model.language_model", "language_model.model"):
            try:
                parent_mod = _resolve(self.model, cand_parent)
                if hasattr(parent_mod, "embed_tokens"):
                    return parent_mod.embed_tokens
            except AttributeError:
                continue
        raise AttributeError("Could not locate embed_tokens on qwen4 model")

    def _lm_head(self) -> Any:
        if hasattr(self.model, "lm_head"):
            return self.model.lm_head
        lm = getattr(self.model, "language_model", None)
        if lm is not None and hasattr(lm, "lm_head"):
            return lm.lm_head
        raise AttributeError("Could not locate lm_head on qwen4 model")

    def _ple_read_count(self) -> int:
        if self.ple_store is None:
            return 0
        st = getattr(self.ple_store, "stats", None)
        if isinstance(st, dict):
            return int(st.get("reads", st.get("lookups", st.get("disk_reads", 0))))
        for attr in ("reads", "lookups", "n_reads"):
            if hasattr(self.ple_store, attr):
                return int(getattr(self.ple_store, attr))
        return 0

    def _eos_ids(self) -> set[int]:
        eos = getattr(self.tokenizer, "eos_token_ids", None)
        if eos:
            return {int(e) for e in eos}
        eid = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eid, (list, tuple, set)):
            return {int(e) for e in eid}
        if eid is not None:
            return {int(eid)}
        return set()

    def prefill(
        self,
        token_ids: list[int],
        cache: list[Any] | None = None,
        *,
        chunk: int | None = None,
        pos0: int = 0,
        use_layermajor: bool = True,
        _in_request: bool = False,
    ) -> tuple[mx.array, list[Any], dict[str, Any]]:
        """Prefill ``token_ids`` on main thread, returning ``(last_logits, cache, stats)``."""
        if not token_ids:
            raise ValueError("prefill() requires at least 1 token")
        if cache is None:
            cache = self.make_cache()

        eff_chunk = max(1, int(chunk if chunk is not None else getattr(self, "prefill_chunk", 512)))
        total_len = int(pos0) + len(token_ids)
        if not _in_request or total_len > int(getattr(self, "prompt_len", 0)):
            self.begin_request(total_len)

        t0 = time.perf_counter()
        lm_stats: dict[str, Any] | None = None
        # Never run layer-major prefill when Resident-Bypass is installed: layer-major empties
        # and rebuilds expert pools in arbitrary order, invalidating Resident-Bypass's static slot map.
        should_layermajor = (
            bool(use_layermajor)
            and len(token_ids) > 1
            and not self.enable_resident_bypass
        )

        if should_layermajor:
            self.policy.begin_token(int(pos0) - self.prompt_len)
            self.store.context = (self.request, "prefill", int(pos0))
            _snaps, lm_stats = layermajor.prefill(
                self,
                self.model,
                cache,
                token_ids[:-1],
                eff_chunk,
                pos0=int(pos0),
            )
            last_pos = int(pos0) + len(token_ids) - 1
            self.begin_token(last_pos)
            logits = self.model(mx.array([[int(token_ids[-1])]], dtype=mx.int32), cache=cache)
            self.end_token()
            mx.eval(logits)
            prefill_mode = "layermajor"
        else:
            from nvspool.qwen4_fast.mtp_decode import forward_with_residual

            inner_model = getattr(self.model, "model", None)
            can_skip_logits = inner_model is not None and hasattr(
                inner_model, "hyper_connection_mixer"
            )
            logits = None
            pos = 0
            n = len(token_ids)
            while pos < n:
                sl = token_ids[pos : pos + eff_chunk]
                abs_pos = int(pos0) + pos
                is_last_chunk = (pos + len(sl)) >= n
                ids_mx = mx.array([sl], dtype=mx.int32)
                if len(sl) > 1:
                    self.begin_chunk(abs_pos, len(sl))
                    if can_skip_logits:
                        logits_chunk, r_chunk = forward_with_residual(
                            self.model,
                            ids_mx,
                            cache,
                            return_argmax_only=False,
                            compute_logits=is_last_chunk,
                            logits_last_only=True,
                        )
                        cache_states = [c.state for c in cache if hasattr(c, "state")]
                        if logits_chunk is not None:
                            logits = logits_chunk
                            mx.eval(logits, r_chunk, cache_states)
                        else:
                            mx.eval(r_chunk, cache_states)
                    else:
                        logits = self.model(ids_mx, cache=cache)
                        mx.eval(logits)
                else:
                    self.begin_token(abs_pos)
                    if can_skip_logits:
                        logits_chunk, r_chunk = forward_with_residual(
                            self.model,
                            ids_mx,
                            cache,
                            return_argmax_only=False,
                            compute_logits=is_last_chunk,
                            logits_last_only=True,
                        )
                        self.end_token()
                        cache_states = [c.state for c in cache if hasattr(c, "state")]
                        if logits_chunk is not None:
                            logits = logits_chunk
                            mx.eval(logits, r_chunk, cache_states)
                        else:
                            mx.eval(r_chunk, cache_states)
                    else:
                        logits = self.model(ids_mx, cache=cache)
                        self.end_token()
                        mx.eval(logits)
                pos += len(sl)
            assert logits is not None
            prefill_mode = "chunked"

        elapsed = time.perf_counter() - t0
        stats: dict[str, Any] = {
            "prompt_tokens": len(token_ids),
            "prefill_seconds": elapsed,
            "prefill_tok_s": len(token_ids) / max(elapsed, 1e-9),
            "prefill_mode": prefill_mode,
        }
        if lm_stats is not None:
            stats["layer_major"] = lm_stats
        return logits, cache, stats

    def _prefill_with_mtp(
        self,
        token_ids: list[int],
        cache: list[Any] | None = None,
        mtp_cache: Any | None = None,
        *,
        chunk: int | None = None,
        pos0: int = 0,
        prev_r_tail: mx.array | None = None,
        _in_request: bool = False,
    ) -> tuple[mx.array, list[Any], Any, mx.array, dict[str, Any]]:
        """Chunked prefill capturing pre-mixer ``R_t`` and synchronizing ``mtp_cache`` over ``token_ids[:-1]``."""
        from nvspool.qwen4_fast.mtp_decode import forward_with_residual

        if not token_ids:
            raise ValueError("_prefill_with_mtp() requires at least 1 token")
        if cache is None:
            cache = self.make_cache()
        if mtp_cache is None:
            mtp_cache = self.make_mtp_cache()

        eff_chunk = max(1, int(chunk if chunk is not None else getattr(self, "prefill_chunk", 512)))
        total_len = int(pos0) + len(token_ids)
        if not _in_request or total_len > int(getattr(self, "prompt_len", 0)):
            self.begin_request(total_len)

        lm_head = self._lm_head()
        if self.enable_fr_spec and hasattr(lm_head, "set_prompt_tokens"):
            lm_head.set_prompt_tokens(token_ids)

        embed_mod = self._embed_module()
        t0 = time.perf_counter()
        logits: mx.array | None = None
        pos = 0
        n = len(token_ids)
        while pos < n:
            sl = token_ids[pos : pos + eff_chunk]
            abs_pos = int(pos0) + pos
            is_last_chunk = (pos + len(sl)) >= n
            ids_mx = mx.array([sl], dtype=mx.int32)
            if len(sl) > 1:
                self.begin_chunk(abs_pos, len(sl))
                logits_chunk, r_chunk = forward_with_residual(
                    self.model,
                    ids_mx,
                    cache,
                    return_argmax_only=False,
                    compute_logits=is_last_chunk,
                    logits_last_only=True,
                )
            else:
                self.begin_token(abs_pos)
                logits_chunk, r_chunk = forward_with_residual(
                    self.model,
                    ids_mx,
                    cache,
                    return_argmax_only=False,
                    compute_logits=is_last_chunk,
                    logits_last_only=True,
                )
                self.end_token()

            if logits_chunk is not None:
                logits = logits_chunk

            cache_states = [c.state for c in cache if hasattr(c, "state")]
            eval_targets: list[Any] = [r_chunk, cache_states]
            if logits_chunk is not None:
                eval_targets.append(logits_chunk)

            if prev_r_tail is not None:
                aligned_ids = ids_mx
                aligned_r = (
                    mx.concatenate([prev_r_tail, r_chunk[:, :-1, :]], axis=1)
                    if len(sl) > 1
                    else prev_r_tail
                )
                aligned_emb = embed_mod(aligned_ids)
                r_mtp_out, _ = self.mtp.step(aligned_emb, aligned_r, mtp_cache, ids=aligned_ids)
                eval_targets.append(r_mtp_out)
            elif len(sl) > 1:
                aligned_ids = ids_mx[:, 1:]
                aligned_r = r_chunk[:, :-1, :]
                aligned_emb = embed_mod(aligned_ids)
                r_mtp_out, _ = self.mtp.step(aligned_emb, aligned_r, mtp_cache, ids=aligned_ids)
                eval_targets.append(r_mtp_out)

            mx.eval(*eval_targets)
            prev_r_tail = r_chunk[:, -1:, :]
            pos += len(sl)

        assert logits is not None and prev_r_tail is not None
        elapsed = time.perf_counter() - t0
        stats: dict[str, Any] = {
            "prompt_tokens": len(token_ids),
            "prefill_seconds": elapsed,
            "prefill_tok_s": len(token_ids) / max(elapsed, 1e-9),
            "prefill_mode": "mtp_chunked",
        }
        return logits, cache, mtp_cache, prev_r_tail, stats

    def _generate_batched(
        self,
        batch_token_ids: list[list[int]],
        max_new: int,
        *,
        ignore_eos: bool = False,
        chunk: int | None = None,
        on_post_prefill: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Autoregressive batched (``B >= 2``) decode bypassing MTP cleanly."""
        batch_size = len(batch_token_ids)
        seq_len = len(batch_token_ids[0])
        if any(len(seq) != seq_len for seq in batch_token_ids):
            raise ValueError("Batched generate() requires equal-length token sequences")
        eff_chunk = max(1, int(chunk if chunk is not None else getattr(self, "prefill_chunk", 512)))
        self.begin_request(seq_len)
        eos = set() if ignore_eos else self._eos_ids()
        cache = self.make_cache()

        from nvspool.qwen4_fast.mtp_decode import forward_with_residual

        inner_model = getattr(self.model, "model", None)
        can_skip_logits = inner_model is not None and hasattr(
            inner_model, "hyper_connection_mixer"
        )

        t_pre0 = time.perf_counter()
        logits: mx.array | None = None
        pos = 0
        while pos < seq_len:
            end = min(seq_len, pos + eff_chunk)
            sl_batch = [seq[pos:end] for seq in batch_token_ids]
            c_len = end - pos
            is_last_chunk = end >= seq_len
            ids_mx = mx.array(sl_batch, dtype=mx.int32)
            if c_len > 1:
                self.begin_chunk(pos, c_len)
                if can_skip_logits:
                    logits_chunk, r_chunk = forward_with_residual(
                        self.model,
                        ids_mx,
                        cache,
                        return_argmax_only=False,
                        compute_logits=is_last_chunk,
                        logits_last_only=True,
                    )
                    cache_states = [c.state for c in cache if hasattr(c, "state")]
                    if logits_chunk is not None:
                        logits = logits_chunk
                        mx.eval(logits, r_chunk, cache_states)
                    else:
                        mx.eval(r_chunk, cache_states)
                else:
                    logits = self.model(ids_mx, cache=cache)
                    mx.eval(logits)
            else:
                self.begin_token(pos, batch_size=batch_size)
                if can_skip_logits:
                    logits_chunk, r_chunk = forward_with_residual(
                        self.model,
                        ids_mx,
                        cache,
                        return_argmax_only=False,
                        compute_logits=is_last_chunk,
                        logits_last_only=True,
                    )
                    self.end_token()
                    cache_states = [c.state for c in cache if hasattr(c, "state")]
                    if logits_chunk is not None:
                        logits = logits_chunk
                        mx.eval(logits, r_chunk, cache_states)
                    else:
                        mx.eval(r_chunk, cache_states)
                else:
                    logits = self.model(ids_mx, cache=cache)
                    self.end_token()
                    mx.eval(logits)
            pos = end
        assert logits is not None
        pre_s = time.perf_counter() - t_pre0
        p_stats = {
            "prompt_tokens": seq_len * batch_size,
            "prefill_seconds": pre_s,
            "prefill_tok_s": (seq_len * batch_size) / max(pre_s, 1e-9),
            "prefill_mode": "batched_chunked",
        }
        mx.clear_cache()
        if on_post_prefill is not None:
            on_post_prefill(p_stats)

        out_seqs: list[list[int]] = [[] for _ in range(batch_size)]
        finished = [False] * batch_size
        t_dec0 = time.perf_counter()
        if max_new > 0:
            nxt_arr = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(nxt_arr)
            nxt_list = [int(x) for x in nxt_arr.tolist()]
            for b in range(batch_size):
                if nxt_list[b] in eos:
                    finished[b] = True
                else:
                    out_seqs[b].append(nxt_list[b])

            for step_i in range(1, int(max_new)):
                if all(finished):
                    break
                self.begin_token(seq_len + step_i - 1, batch_size=batch_size)
                step_in = mx.array([[t] for t in nxt_list], dtype=mx.int32)
                logits = self.model(step_in, cache=cache)
                nxt_arr = mx.argmax(logits[:, -1, :], axis=-1)
                mx.eval(nxt_arr)
                self.end_token()
                nxt_list = [int(x) for x in nxt_arr.tolist()]
                for b in range(batch_size):
                    if not finished[b]:
                        if nxt_list[b] in eos:
                            finished[b] = True
                        else:
                            out_seqs[b].append(nxt_list[b])
        dec_seconds = time.perf_counter() - t_dec0

        req_stats = self.request_stats() if hasattr(self, "request_stats") else {}
        self.end_request()
        byp = self.bypass_stats()
        qsa_mon = self.qsa_monitor_stats()
        io_st = self.get_io_stats()
        n_gen = sum(len(s) for s in out_seqs)
        del cache, logits
        mx.clear_cache()

        return {
            "token_ids": out_seqs,
            "text": [
                self.tokenizer.decode(s) if hasattr(self.tokenizer, "decode") else ""
                for s in out_seqs
            ],
            "batch_size": batch_size,
            "prompt_tokens": seq_len,
            "gen_tokens": n_gen,
            "prefill_seconds": round(float(pre_s), 4),
            "decode_seconds": round(dec_seconds, 4),
            "prefill_tok_s": round(float(p_stats["prefill_tok_s"]), 3),
            "decode_tok_s": round(n_gen / max(dec_seconds, 1e-9), 3),
            "mtp_stats": {
                "active": False,
                "bypassed": bool(getattr(self, "enable_mtp", False)),
                "bypass_reason": (
                    "batch_size >= 2"
                    if bool(getattr(self, "enable_mtp", False))
                    else None
                ),
                "batch_size": batch_size,
            },
            "request_stats": req_stats,
            "qsa_monitor": qsa_mon,
            "bypass_stats": byp,
            "io_stats": io_st,
        }

    def generate(
        self,
        token_ids: list[int] | list[list[int]],
        max_new: int,
        *,
        ignore_eos: bool = False,
        chunk: int | None = None,
        initial_cache: list[Any] | None = None,
        initial_logits: mx.array | None = None,
        on_post_prefill: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Greedy prefill + decode loop with optional MTP speculative decode (``B == 1``)."""
        if not token_ids:
            raise ValueError("generate() requires non-empty token_ids")

        if isinstance(token_ids[0], (list, tuple)):
            batch_seqs = [list(s) for s in token_ids]  # type: ignore[arg-type]
            if len(batch_seqs) >= 2:
                return self._generate_batched(
                    batch_seqs,
                    max_new=max_new,
                    ignore_eos=ignore_eos,
                    chunk=chunk,
                    on_post_prefill=on_post_prefill,
                )
            token_ids = batch_seqs[0]

        prompt_ids: list[int] = [int(t) for t in token_ids]  # type: ignore[arg-type]
        self.begin_request(len(prompt_ids))
        eos = set() if ignore_eos else self._eos_ids()

        use_mtp_now = (
            bool(getattr(self, "enable_mtp", False))
            and getattr(self, "mtp", None) is not None
            and getattr(self, "replay_ssm", None) is not None
            and initial_cache is None
            and initial_logits is None
        )

        mtp_cache: Any = None
        last_residual: mx.array | None = None
        if use_mtp_now:
            logits, cache, mtp_cache, last_residual, p_stats = self._prefill_with_mtp(
                prompt_ids, chunk=chunk, _in_request=True
            )
        elif initial_cache is not None and initial_logits is not None:
            cache = initial_cache
            logits = initial_logits
            p_stats = {
                "prompt_tokens": len(prompt_ids),
                "prefill_seconds": 0.0,
                "prefill_tok_s": 0.0,
                "prefill_mode": "cached",
            }
        else:
            logits, cache, p_stats = self.prefill(
                prompt_ids, cache=initial_cache, chunk=chunk, _in_request=True
            )

        mx.clear_cache()
        if on_post_prefill is not None:
            on_post_prefill(p_stats)

        out_ids: list[int] = []
        mtp_stats: dict[str, Any] = {"active": False}
        t_dec0 = time.perf_counter()

        if max_new > 0:
            nxt = int(mx.argmax(logits[0, -1]).item())
            if nxt not in eos:
                out_ids.append(nxt)
                if use_mtp_now and int(max_new) > 1:
                    from nvspool.qwen4_fast.mtp_decode import qwen4_mtp_draft_and_verify_step

                    assert mtp_cache is not None and last_residual is not None
                    embed_mod = self._embed_module()
                    lm_head = self._lm_head()
                    pending_catchup: tuple[mx.array, mx.array] | None = None
                    last_tok = nxt

                    cycles = 0
                    total_drafted = 0
                    total_accepted_draft = 0
                    total_accepted_all = 0
                    mtp_step_ms_sum = 0.0
                    verify_ms_sum = 0.0
                    rollback_ms_sum = 0.0
                    ple_reads_during_rollback = 0

                    while len(out_ids) < int(max_new):
                        rem = int(max_new) - len(out_ids)
                        cur_num_draft = max(1, min(self.mtp_draft_depth, rem))
                        cur_max_depth = max(cur_num_draft, min(self.mtp_max_draft_depth, rem))

                        def _begin_verify(n_ver: int) -> None:
                            self.begin_token(
                                len(prompt_ids) + len(out_ids) - 1,
                                batch_size=int(n_ver),
                            )

                        def _end_verify() -> None:
                            self.end_token()

                        t_step0 = time.perf_counter()
                        step_res = qwen4_mtp_draft_and_verify_step(
                            last_token=last_tok,
                            last_residual=last_residual,
                            cache=cache,
                            mtp_cache=mtp_cache,
                            mtp=self.mtp,
                            replay_ssm=self.replay_ssm,
                            model=self.model,
                            embed_fn=embed_mod,
                            lm_head_or_frspec=lm_head,
                            num_draft=cur_num_draft,
                            max_draft_depth=cur_max_depth,
                            adaptive_depth=self.enable_svip,
                            svip_tau=self.svip_tau,
                            svip_extend_tau=self.svip_extend_tau,
                            pending_mtp_catchup=pending_catchup,
                            async_rollback=self.mtp_async_rollback,
                            begin_verify_fn=_begin_verify,
                            end_verify_fn=_end_verify,
                        )
                        step_elapsed_ms = (time.perf_counter() - t_step0) * 1000.0
                        cycles += 1
                        total_drafted += int(step_res.get("drafted", 0))
                        total_accepted_draft += int(step_res.get("accepted_draft", 0))
                        emitted_step = [int(t) for t in step_res["accepted_tokens"]]
                        total_accepted_all += len(emitted_step)

                        if "mtp_draft_seconds" in step_res:
                            mtp_step_ms_sum += float(step_res["mtp_draft_seconds"]) * 1000.0
                        else:
                            mtp_step_ms_sum += float(step_res.get("mtp_step_ms", 0.0))
                        if "verify_seconds" in step_res:
                            verify_ms_sum += float(step_res["verify_seconds"]) * 1000.0
                        else:
                            verify_ms_sum += float(step_res.get("verify_ms", step_elapsed_ms))
                        if "rollback_seconds" in step_res:
                            rollback_ms_sum += float(step_res["rollback_seconds"]) * 1000.0
                        else:
                            rollback_ms_sum += float(step_res.get("rollback_ms", 0.0))

                        last_tok = int(step_res["next_tok"])
                        last_residual = step_res["last_residual"]
                        pending_catchup = step_res.get("pending_mtp_catchup")

                        hit_eos = False
                        for tok in emitted_step:
                            if tok in eos:
                                hit_eos = True
                                break
                            out_ids.append(tok)
                            if len(out_ids) >= int(max_new):
                                break
                        if hit_eos:
                            break

                    ple_before_wait = self._ple_read_count()
                    self.replay_ssm.wait_rollback()
                    ple_reads_during_rollback += max(0, self._ple_read_count() - ple_before_wait)

                    avg_al = total_accepted_all / max(cycles, 1)
                    mtp_stats = {
                        "active": True,
                        "cycles": cycles,
                        "drafted": total_drafted,
                        "accepted_draft": total_accepted_draft,
                        "accepted_total": total_accepted_all,
                        "AL": round(avg_al, 4),
                        "draft_accept_rate": round(total_accepted_draft / max(total_drafted, 1), 4),
                        "mtp_step_ms": round(mtp_step_ms_sum / max(total_drafted, 1), 4),
                        "verify_ms": round(verify_ms_sum / max(cycles, 1), 4),
                        "rollback_ms": round(rollback_ms_sum / max(cycles, 1), 4),
                        "ple_reads_during_rollback": int(ple_reads_during_rollback),
                        "enable_svip": self.enable_svip,
                        "enable_fr_spec": self.enable_fr_spec,
                        "num_draft": self.mtp_draft_depth,
                        "max_draft_depth": self.mtp_max_draft_depth,
                    }
                else:
                    for step_i in range(1, int(max_new)):
                        self.begin_token(len(prompt_ids) + step_i - 1)
                        logits = self.model(mx.array([[nxt]], dtype=mx.int32), cache=cache)
                        nxt = int(mx.argmax(logits[0, -1]).item())
                        self.end_token()
                        if nxt in eos:
                            break
                        out_ids.append(nxt)
        dec_seconds = time.perf_counter() - t_dec0

        req_stats = self.request_stats() if hasattr(self, "request_stats") else {}
        self.end_request()

        text = self.tokenizer.decode(out_ids) if hasattr(self.tokenizer, "decode") else ""
        n_gen = len(out_ids)
        byp = self.bypass_stats()
        qsa_mon = self.qsa_monitor_stats()
        io_st = self.get_io_stats()

        if initial_cache is None:
            del cache
        if mtp_cache is not None:
            del mtp_cache
        if last_residual is not None:
            del last_residual
        del logits
        mx.clear_cache()

        return {
            "token_ids": out_ids,
            "text": text,
            "prompt_tokens": len(prompt_ids),
            "gen_tokens": n_gen,
            "prefill_seconds": round(float(p_stats["prefill_seconds"]), 4),
            "decode_seconds": round(dec_seconds, 4),
            "prefill_tok_s": round(float(p_stats["prefill_tok_s"]), 3),
            "decode_tok_s": round(n_gen / max(dec_seconds, 1e-9), 3),
            "prefill_mode": p_stats.get("prefill_mode", "chunked"),
            "mtp_stats": mtp_stats,
            "request_stats": req_stats,
            "qsa_monitor": qsa_mon,
            "bypass_stats": byp,
            "io_stats": io_st,
        }

    def bypass_stats(self) -> dict[str, Any]:
        if not self.enable_resident_bypass:
            return {"active": False}
        from nvspool.qwen4_fast.resident_bypass import bypass_stats

        return bypass_stats(self)

    def qsa_monitor_stats(self) -> dict[str, Any]:
        return dict(self.qsa_monitor) if self.qsa_monitor else {}

    def tiled_qsa_indexer_stats(self) -> dict[str, Any]:
        return dict(self.tiled_qsa_indexer_info) if getattr(self, "tiled_qsa_indexer_info", None) else {}

    def get_io_stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.embed_store is not None and hasattr(self.embed_store, "get_stats"):
            out["embed"] = self.embed_store.get_stats()
        if self.ple_store is not None and hasattr(self.ple_store, "stats"):
            st = self.ple_store.stats
            out["ple"] = dict(st) if isinstance(st, dict) else {}
        if self.store is not None and hasattr(self.store, "ledger"):
            ledger = self.store.ledger
            out["experts_bytes"] = (
                int(
                    sum(
                        (e[5] if isinstance(e, (tuple, list)) and len(e) > 5 else getattr(e, "nbytes", 0))
                        for e in ledger
                    )
                )
                if ledger
                else 0
            )
        if self.prefix_cache is not None and hasattr(self.prefix_cache, "stats"):
            st = self.prefix_cache.stats
            out["prefix_cache"] = dict(st) if isinstance(st, dict) else {}
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if getattr(self, "replay_ssm", None) is not None:
            try:
                self.replay_ssm.uninstall()
            except Exception:
                pass
            self.replay_ssm = None
        if self.enable_resident_bypass:
            try:
                from nvspool.qwen4_fast.resident_bypass import uninstall_resident_bypass

                uninstall_resident_bypass(self)
            except Exception:
                pass
        if getattr(self, "enable_tiled_qsa_indexer", False):
            try:
                from nvspool.qwen4_fast.blocked_qsdpa import uninstall_tiled_qsa_indexer

                uninstall_tiled_qsa_indexer(self.model)
                if getattr(self, "mtp", None) is not None:
                    uninstall_tiled_qsa_indexer(self.mtp)
            except Exception:
                pass
        if getattr(self, "enable_compact_qsa_indexer", False):
            try:
                from nvspool.qwen4_fast.qsa_compact import uninstall_compact_qsa_indexer

                uninstall_compact_qsa_indexer(self.model)
                if getattr(self, "mtp", None) is not None:
                    uninstall_compact_qsa_indexer(self.mtp)
            except Exception:
                pass
        if getattr(self, "enable_quantized_qsa", False):
            try:
                from nvspool.qwen4_fast.qsa_compact import uninstall_quantized_qsa

                uninstall_quantized_qsa(self.model)
                if getattr(self, "mtp", None) is not None:
                    uninstall_quantized_qsa(self.mtp)
            except Exception:
                pass
        if getattr(self, "_blocked_qsdpa_installed", False):
            try:
                from nvspool.qwen4_fast import blocked_qsdpa

                blocked_qsdpa.uninstall()
            except Exception:
                pass
            self._blocked_qsdpa_installed = False
        if self.embed_store is not None:
            try:
                self.embed_store.close()
            except Exception:
                pass
        if self.prefix_cache is not None:
            try:
                self.prefix_cache.close()
            except Exception:
                pass
        try:
            super().close()
        except Exception:
            pass

    def __enter__(self) -> Qwen4FastRuntime:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
