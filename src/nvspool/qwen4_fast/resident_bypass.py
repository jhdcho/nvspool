"""Pure-GPU zero-sync ``cap == experts`` Resident-Bypass for pooled MoE blocks.

When every routed expert is resident in Path-C stacked slot tensors (``cap == experts`` via
``Runtime._preload_all()``), standard pooled MoE dispatch still pays one blocking GPU->CPU
``mx.eval(rank, wanted)`` round-trip per MoE layer (40 host syncs/token on ``Qwen4-35B-A3B``)
purely to check a pool where 0 experts can ever miss.

``install_resident_bypass(runtime)`` replaces each pooled MoE block's instance-level
``__call__`` with a pure-GPU adapter dispatch over ``pooled._bank.slots`` (0 host syncs/token,
``+0 B`` RAM, ``0.0 MB/tok`` expert reads, ``0.0`` bit diff vs. standard ``Runtime.block_call()``).
Supports clean ``uninstall_resident_bypass(runtime)``.
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx

_BYPASS_CLASSES: dict[type, type] = {}
_SPLIT_EXPERTS_CLASSES: dict[type, type] = {}
_SPLIT_ROUTER_CLASSES: dict[type, type] = {}
_STATE_ATTR = "_qwen4_resident_bypass_state"
_SORT_MIN_INDICES = 64


def _gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Sort flattened token-expert assignments by slot ID for coalesced ``gather_qmm``."""
    *_, k = indices.shape
    flat = indices.flatten()
    order = mx.argsort(flat)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // k], flat[order], inv_order


def _scatter_unsort(x: mx.array, inv_order: mx.array, shape: tuple[int, ...]) -> mx.array:
    """Restore original token-expert layout after sorted ``gather_qmm``."""
    return mx.unflatten(x[inv_order], 0, shape)


def _gather_resident(
    pooled: Any,
    x: mx.array,
    stacked: Any,
    idx: mx.array,
    stats: Optional[dict[str, Any]] = None,
) -> mx.array:
    """Execute Path-C ``gather_qmm`` over resident slots, sorting by slot ID on prefill chunks.

    Mirrors ``mlx_lm.layers.moe.SwitchGLU``: decode steps (``idx.size < 64``, e.g. ``S=1..6``
    at ``top_k=8``) stay on the unsorted fast path with zero sort overhead, while prefill
    chunks (``idx.size >= 64``) sort by slot ID and dispatch ``mx.gather_qmm(...,
    sorted_indices=True)`` so Metal executes tiled per-expert GEMMs with coalesced cache hits.
    """
    if idx.size < _SORT_MIN_INDICES or not isinstance(stacked, dict):
        return pooled._gather(x, stacked, idx)

    idx_sg = mx.stop_gradient(idx)
    orig_shape = idx_sg.shape
    x_exp = mx.expand_dims(x, (-2, -3))
    x_sorted, sorted_idx, inv_order = _gather_sort(x_exp, idx_sg)

    group_size = pooled.group_size
    bits = pooled.bits
    mode = pooled.mode

    def proj(h: mx.array, name: str) -> mx.array:
        kwargs: dict[str, Any] = {
            "rhs_indices": sorted_idx,
            "transpose": True,
            "group_size": group_size,
            "bits": bits,
            "mode": mode,
            "sorted_indices": True,
        }
        gs = stacked.get(f"{name}.global_scale")
        if gs is not None:
            kwargs["global_scale"] = gs
        return mx.gather_qmm(
            h,
            stacked[f"{name}.weight"],
            stacked[f"{name}.scales"],
            stacked.get(f"{name}.biases"),
            **kwargs,
        )

    if pooled.fused:
        gu = proj(x_sorted, "gate_up_proj")
        y = proj(pooled.activation(gu[..., 0::2], gu[..., 1::2]), "down_proj")
    else:
        up = proj(x_sorted, "up_proj")
        gate = proj(x_sorted, "gate_proj")
        y = proj(pooled.activation(up, gate), "down_proj")

    if stats is not None:
        stats["sorted_calls"] += 1
    return _scatter_unsort(y, inv_order, orig_shape).squeeze(-2)


def _bypass_block_call(self: Any, x: mx.array) -> mx.array:
    """Zero-sync pure-GPU MoE forward over fully-resident Path-C slot tensors."""
    ctx = self._qwen4_bypass_ctx
    rt = ctx["runtime"]
    pooled = ctx["pooled"]
    adapter = rt.adapter
    k_override = ctx["resident_top_k"]
    slot_map = ctx["slot_map"]
    stats = ctx["stats"]

    rank, gates = adapter.scores(self, x)
    if k_override is None or k_override == getattr(self, "top_k", k_override):
        inds = adapter.wanted(self, gates)
    else:
        inds = mx.argpartition(-rank, k_override - 1, axis=-1)[..., :k_override]

    w = adapter.weights(self, gates, inds)
    slot_inds = inds.astype(mx.uint32) if slot_map is None else slot_map[inds]
    y = _gather_resident(pooled, x, pooled._bank.slots, slot_inds, stats)
    out = adapter.combine(self, x, y, w)

    stats["calls"] += 1
    stats["host_syncs_avoided"] += 1
    return out


def _make_bypass_class(orig_cls: type) -> type:
    """Create or fetch an instance-level bypass subclass preserving ``isinstance`` checks."""
    cls = _BYPASS_CLASSES.get(orig_cls)
    if cls is None:
        cls = type(
            f"ResidentBypass{orig_cls.__name__}",
            (orig_cls,),
            {"__call__": _bypass_block_call, "_is_qwen4_resident_bypass": True},
        )
        _BYPASS_CLASSES[orig_cls] = cls
    return cls


def _bypass_split_router_call(self: Any, x: mx.array) -> tuple[mx.array, mx.array]:
    """Zero-sync pure-GPU router forward for split-router models (e.g. Gemma 4)."""
    ctx = self._qwen4_bypass_ctx
    adapter = ctx["runtime"].adapter
    k_override = ctx["resident_top_k"]
    rank, gates = adapter.scores(self, x)
    if k_override is None:
        inds = adapter.wanted(self, gates)
    else:
        inds = mx.argpartition(-rank, k_override - 1, axis=-1)[..., :k_override]
    w = adapter.weights(self, gates, inds)
    return inds, w


def _bypass_split_experts_call(
    self: Any,
    x: mx.array,
    top_k_indices: mx.array,
    top_k_weights: mx.array,
) -> mx.array:
    """Zero-sync pure-GPU experts forward for split-router models (e.g. Gemma 4)."""
    ctx = self._qwen4_bypass_ctx
    pooled = ctx["pooled"]
    adapter = ctx["runtime"].adapter
    slot_map = ctx["slot_map"]
    stats = ctx["stats"]

    slot_inds = top_k_indices.astype(mx.uint32) if slot_map is None else slot_map[top_k_indices]
    y = _gather_resident(pooled, x, pooled._bank.slots, slot_inds, stats)
    out = adapter.combine(self, x, y, top_k_weights)

    stats["calls"] += 1
    stats["host_syncs_avoided"] += 1
    return out


def _make_split_router_class(orig_cls: type) -> type:
    cls = _SPLIT_ROUTER_CLASSES.get(orig_cls)
    if cls is None:
        cls = type(
            f"ResidentBypassRouter{orig_cls.__name__}",
            (orig_cls,),
            {"__call__": _bypass_split_router_call, "_is_qwen4_resident_bypass": True},
        )
        _SPLIT_ROUTER_CLASSES[orig_cls] = cls
    return cls


def _make_split_experts_class(orig_cls: type) -> type:
    cls = _SPLIT_EXPERTS_CLASSES.get(orig_cls)
    if cls is None:
        cls = type(
            f"ResidentBypassExperts{orig_cls.__name__}",
            (orig_cls,),
            {"__call__": _bypass_split_experts_call, "_is_qwen4_resident_bypass": True},
        )
        _SPLIT_EXPERTS_CLASSES[orig_cls] = cls
    return cls


def _resolve_split_experts(runtime: Any, layer: int) -> Any:
    """Locate the sibling experts module for a split-router MoE layer (e.g. Gemma 4)."""
    from nvspool.core import _resolve_compat

    man = getattr(runtime, "man", None) or {}
    for meta in man.get("moe_layers") or ():
        if int(meta["layer"]) == int(layer):
            mod, _ = _resolve_compat(runtime.model, meta["prefix"])
            return mod
    raise RuntimeError(f"layer {layer}: split-router experts module not found in manifest")


def _expected_experts(runtime: Any, pooled: Any) -> int:
    man = getattr(runtime, "man", None)
    if isinstance(man, dict) and "experts" in man:
        return int(man["experts"])
    meta = getattr(pooled, "meta", None)
    if isinstance(meta, dict) and "experts" in meta:
        return int(meta["experts"])
    return int(pooled.cap)


def install_resident_bypass(
    runtime: Any,
    *,
    resident_top_k: Optional[int] = None,
) -> dict[str, Any]:
    """Install pure-GPU 0-sync MoE bypass when ``cap == experts``.

    Validates that every MoE layer uses Path ``"C"``, has ``cap == experts``, and has all
    ``0..experts-1`` experts materialized in ``pooled._bank.slots``. Default ``resident_top_k=None``
    preserves exact ``block.top_k`` (8 on ``Qwen4-35B-A3B``) with ``0.0`` bit diff.
    """
    if getattr(runtime, _STATE_ATTR, None) is not None and getattr(runtime, _STATE_ATTR)["installed"]:
        uninstall_resident_bypass(runtime)

    adapter = getattr(runtime, "adapter", None)
    if adapter is None:
        raise ValueError("install_resident_bypass requires a Level-2 runtime with an active router adapter")
    is_split = bool(getattr(adapter, "split", False))

    pooled_map = getattr(runtime, "pooled", None) or {}
    blocks_map = getattr(runtime, "blocks", None) or {}
    if not pooled_map or not blocks_map:
        raise ValueError("install_resident_bypass requires non-empty runtime.pooled and runtime.blocks")

    k_override = None if resident_top_k is None else int(resident_top_k)
    if k_override is not None and k_override <= 0:
        raise ValueError(f"resident_top_k must be positive when specified; got {k_override}")

    # Phase 1: strictly validate all layers before mutating any block instance
    layer_plans: list[tuple[int, Any, Any, Any, Optional[mx.array]]] = []
    identity_layers = 0
    for layer in sorted(pooled_map.keys()):
        if layer not in blocks_map:
            raise RuntimeError(f"layer {layer}: present in runtime.pooled but missing from runtime.blocks")
        pooled = pooled_map[layer]
        block = blocks_map[layer]
        experts_mod = _resolve_split_experts(runtime, layer) if is_split else None
        n_experts = _expected_experts(runtime, pooled)

        if pooled.path != "C":
            raise ValueError(
                f"layer {layer}: install_resident_bypass requires Path 'C' stacked slots, got path={pooled.path!r}"
            )
        if int(pooled.cap) != n_experts:
            raise ValueError(
                f"layer {layer}: install_resident_bypass requires cap == experts ({pooled.cap} != {n_experts})"
            )
        if hasattr(runtime, "cap_for") and int(runtime.cap_for(layer)) != n_experts:
            raise ValueError(
                f"layer {layer}: runtime.cap_for({layer})={runtime.cap_for(layer)} != experts={n_experts}"
            )
        bank = getattr(pooled, "_bank", None)
        if bank is None or bank.slots is None:
            raise RuntimeError(
                f"layer {layer}: Path-C slot tensors are not loaded; call runtime._preload_all() first"
            )
        slot_of = bank.slot_of
        if len(slot_of) != n_experts or any(e not in slot_of for e in range(n_experts)):
            raise RuntimeError(
                f"layer {layer}: only {len(slot_of)}/{n_experts} experts are resident; "
                "all experts must be loaded before installing resident bypass"
            )
        if k_override is not None and k_override > n_experts:
            raise ValueError(
                f"layer {layer}: resident_top_k ({k_override}) exceeds experts ({n_experts})"
            )

        is_identity = all(int(slot_of[e]) == e for e in range(n_experts))
        if is_identity:
            slot_map: Optional[mx.array] = None
            identity_layers += 1
        else:
            slot_map = mx.array([int(slot_of[e]) for e in range(n_experts)], dtype=mx.uint32)
            mx.eval(slot_map)

        layer_plans.append((layer, block, experts_mod, pooled, slot_map))

    # Phase 2: attach instance-level zero-sync bypass subclasses
    stats: dict[str, Any] = {
        "installed": True,
        "layers_bypassed": len(layer_plans),
        "identity_slot_layers": identity_layers,
        "resident_top_k": k_override,
        "calls": 0,
        "sorted_calls": 0,
        "host_syncs_avoided": 0,
    }
    saved_classes: list[tuple[Any, type]] = []

    for _, block, experts_mod, pooled, slot_map in layer_plans:
        ctx = {
            "runtime": runtime,
            "pooled": pooled,
            "resident_top_k": k_override,
            "slot_map": slot_map,
            "stats": stats,
        }
        if is_split:
            router_cls = type(block)
            experts_cls = type(experts_mod)
            saved_classes.append((block, router_cls))
            saved_classes.append((experts_mod, experts_cls))
            object.__setattr__(block, "_qwen4_bypass_ctx", ctx)
            object.__setattr__(experts_mod, "_qwen4_bypass_ctx", ctx)
            block.__class__ = _make_split_router_class(router_cls)
            experts_mod.__class__ = _make_split_experts_class(experts_cls)
        else:
            orig_cls = type(block)
            saved_classes.append((block, orig_cls))
            object.__setattr__(block, "_qwen4_bypass_ctx", ctx)
            block.__class__ = _make_bypass_class(orig_cls)

    object.__setattr__(
        runtime,
        _STATE_ATTR,
        {
            "installed": True,
            "stats": stats,
            "saved_classes": saved_classes,
        },
    )
    return bypass_stats(runtime)


def bypass_stats(runtime: Any) -> dict[str, Any]:
    """Return a snapshot of resident-bypass telemetry on ``runtime``."""
    rec = getattr(runtime, _STATE_ATTR, None)
    if rec is None:
        return {
            "installed": False,
            "layers_bypassed": 0,
            "identity_slot_layers": 0,
            "resident_top_k": None,
            "calls": 0,
            "sorted_calls": 0,
            "host_syncs_avoided": 0,
        }
    return dict(rec["stats"])


def uninstall_resident_bypass(runtime: Any) -> dict[str, Any]:
    """Restore every MoE block's original class on ``runtime`` cleanly."""
    rec = getattr(runtime, _STATE_ATTR, None)
    if rec is None or not rec.get("installed", False):
        return bypass_stats(runtime)

    for block, orig_cls in rec["saved_classes"]:
        block.__class__ = orig_cls
        if hasattr(block, "_qwen4_bypass_ctx"):
            try:
                object.__delattr__(block, "_qwen4_bypass_ctx")
            except AttributeError:
                pass

    rec["installed"] = False
    rec["stats"]["installed"] = False
    rec["saved_classes"].clear()
    return dict(rec["stats"])
