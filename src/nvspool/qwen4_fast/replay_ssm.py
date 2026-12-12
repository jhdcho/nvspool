"""Zero-copy ``Qwen4ReplaySSM`` speculative rollback across all 4 ``qwen4_exp`` cache types.

Supports bit-exact (``max_abs_diff == 0.0``) snapshot and async rollback for speculative
decoding on ``Qwen4-35B-A3B`` (``mlx_lm.models.qwen4_exp``):
  1. 29x GDN ``ArraysCache(2)`` (``cache[0]`` bf16 conv, ``cache[1]`` fp32 recurrent):
     compatible with both unfused ``GatedDeltaNet`` and fused ``GdnFusion`` layers.
  2. 1x Layer-1 PLE+GDN ``ArraysCache(4)``:
     replays GDN ``cache[0..1]``, shifts PLE short-conv ``cache[2]``, and updates
     ``NGramEmbedding`` XOR token history ``cache[3]`` with zero ``PleStore`` disk reads.
  3. 10x Trunk QSA ``CacheList(KVCache, KVCache)``: O(1) ``c.trim(...)`` trimming both
     main KV and ``QSAIndexer`` KV across ``compress_ratio=4`` boundaries.
  4. 1x MTP QSA ``CacheList(KVCache, KVCache)``: O(1) ``mtp_cache.trim(...)``.

``snapshot()`` stores immutable MLX array Python references (``0 B`` copied, ``0`` ``mx.eval``).
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

_RECURRENT_OPS: Optional[tuple[Any, Any]] = None


def _get_recurrent_ops() -> tuple[Any, Any]:
    global _RECURRENT_OPS
    if _RECURRENT_OPS is None:
        try:
            from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
        except ImportError as exc:
            raise RuntimeError(
                "Qwen4ReplaySSM requires an mlx-lm build with Qwen4 support "
                "(mlx_lm.layers.recurrent, e.g. mlx-lm PR #2140)."
            ) from exc
        _RECURRENT_OPS = (gated_delta_update, normalize_qk)
    return _RECURRENT_OPS


def _keep_last(x: mx.array, *, n: int, lengths: mx.array | None = None) -> mx.array:
    """Exact match for ``mlx_lm.models.qwen4_exp.layers._keep_last``."""
    if lengths is None:
        return mx.contiguous(x[:, -n:])
    positions = mx.clip(lengths, 0, x.shape[1] - n)[:, None] + mx.arange(n)
    if x.ndim == 3:
        positions = positions[..., None]
    return mx.take_along_axis(x, positions, axis=1)


def _resolve_layers(model: Any) -> list[Any]:
    if hasattr(model, "layers") and isinstance(model.layers, list):
        return model.layers
    inner = getattr(model, "model", None)
    if inner is not None:
        if hasattr(inner, "layers") and isinstance(inner.layers, list):
            return inner.layers
        lm = getattr(inner, "language_model", None)
        if lm is not None and hasattr(lm, "layers") and isinstance(lm.layers, list):
            return lm.layers
    raise AttributeError(f"Could not locate decoder layers on model of type {type(model).__name__}")


def _cache_offset(c: Any) -> int:
    if c is None:
        return 0
    if hasattr(c, "caches"):
        return int(c.caches[0].offset)
    return int(getattr(c, "offset", 0))


class _ReplayHookBox:
    """Plain non-Module container attached to hooked layers (``+0`` MLX parameters)."""

    __slots__ = ("owner", "layer_idx", "orig_cls")

    def __init__(self, owner: Qwen4ReplaySSM, layer_idx: int, orig_cls: type) -> None:
        self.owner = owner
        self.layer_idx = int(layer_idx)
        self.orig_cls = orig_cls


_GDN_REPLAY_CLASSES: dict[type, type] = {}
_PLE_REPLAY_CLASSES: dict[type, type] = {}


def _gdn_replay_call(
    self: Any,
    x: mx.array,
    mask: mx.array | None = None,
    cache: Any | None = None,
) -> mx.array:
    """Drop-in GDN ``__call__`` with zero-overhead pass-through when not recording."""
    rbox: Optional[_ReplayHookBox] = getattr(self, "_qwen4_replay_box", None)
    if rbox is None or not rbox.owner.recording:
        if rbox is not None:
            return rbox.orig_cls.__call__(self, x, mask, cache)
        return super(type(self), self).__call__(x, mask, cache)

    gated_delta_update, normalize_qk = _get_recurrent_ops()
    B, S, _ = x.shape
    fbox = getattr(self, "_gdn_fusion_box", None)

    if "in_proj_fused" in self:
        splits = getattr(self, "_fused_splits", None)
        if splits is None:
            splits = (
                fbox.splits
                if fbox is not None
                else (
                    int(self.conv_dim),
                    int(self.conv_dim + self.value_dim),
                    int(self.conv_dim + self.value_dim + self.n_v),
                )
            )
        fused = self.in_proj_fused(x)
        mixed_qkv, z_flat, a, b = mx.split(fused, list(splits), axis=-1)
        z = z_flat.reshape(B, S, self.n_v, self.dv)
    else:
        mixed_qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, S, self.n_v, self.dv)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

    conv_state = (
        cache[0]
        if (cache is not None and cache[0] is not None)
        else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype)
    )
    if mask is not None:
        mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)

    rbox.owner._gdn_captured[rbox.layer_idx] = (mixed_qkv, a, b)

    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
    if cache is not None:
        n_keep = self.conv_kernel_size - 1
        cache[0] = _keep_last(conv_input, n=n_keep, lengths=cache.lengths)

    raw_conv = self.conv1d(conv_input)
    if fbox is not None and fbox.post_conv_fn is not None:
        q, k, v = fbox.post_conv_fn(raw_conv)
    else:
        conv_out = nn.silu(raw_conv)
        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.n_k, self.dk)
        k = k.reshape(B, S, self.n_k, self.dk)
        v = v.reshape(B, S, self.n_v, self.dv)
        q, k = normalize_qk(q, k, inv_scale=self.dk**-0.5, eps=1e-6)

    state = cache[1] if cache is not None else None
    out, state = gated_delta_update(
        q,
        k,
        v,
        a=a,
        b=b,
        A_log=self.A_log,
        dt_bias=self.dt_bias,
        state=state,
        mask=mask,
        use_kernel=not self.training,
    )
    if cache is not None:
        cache[1] = state
        cache.advance(S)

    if fbox is not None and fbox.norm_gated_fn is not None and hasattr(self.norm, "weight"):
        normed = fbox.norm_gated_fn(out, z, self.norm.weight)
    else:
        normed = self.norm(out, gate=z)
    return self.out_proj(normed.reshape(B, S, -1))


def _ple_replay_call(
    self: Any,
    hidden: mx.array,
    ids: mx.array,
    cache: Any | None = None,
    *,
    mask: mx.array | None = None,
) -> mx.array:
    rbox: Optional[_ReplayHookBox] = getattr(self, "_qwen4_replay_box", None)
    if rbox is not None and rbox.owner.recording:
        ids_eff = mx.where(mask, ids, self.ple_embedding.eos_token_id) if mask is not None else ids
        rbox.owner._ple_ids_captured[rbox.layer_idx] = ids_eff
    if rbox is not None:
        return rbox.orig_cls.__call__(self, hidden, ids, cache, mask=mask)
    return super(type(self), self).__call__(hidden, ids, cache, mask=mask)


def _ple_replay_short_conv(self: Any, x: mx.array, cache: Any | None) -> mx.array:
    rbox: Optional[_ReplayHookBox] = getattr(self, "_qwen4_replay_box", None)
    if rbox is not None and rbox.owner.recording:
        rbox.owner._ple_conv_captured[rbox.layer_idx] = x
    if rbox is not None:
        return rbox.orig_cls._short_conv(self, x, cache)
    return super(type(self), self)._short_conv(x, cache)


def _get_gdn_replay_class(orig_cls: type) -> type:
    cls = _GDN_REPLAY_CLASSES.get(orig_cls)
    if cls is None:
        cls = type(
            f"Replay{orig_cls.__name__}",
            (orig_cls,),
            {"__call__": _gdn_replay_call, "_is_qwen4_replay_gdn": True},
        )
        _GDN_REPLAY_CLASSES[orig_cls] = cls
    return cls


def _get_ple_replay_class(orig_cls: type) -> type:
    cls = _PLE_REPLAY_CLASSES.get(orig_cls)
    if cls is None:
        cls = type(
            f"Replay{orig_cls.__name__}",
            (orig_cls,),
            {
                "__call__": _ple_replay_call,
                "_short_conv": _ple_replay_short_conv,
                "_is_qwen4_replay_ple": True,
            },
        )
        _PLE_REPLAY_CLASSES[orig_cls] = cls
    return cls


class Qwen4ReplaySSM:
    """Zero-copy snapshot and async rollback manager for all 4 ``qwen4_exp`` cache types."""

    def __init__(self) -> None:
        self.gdn_layers: list[tuple[int, Any]] = []
        self.ple_layers: list[tuple[int, Any]] = []
        self.qsa_layer_indices: list[int] = []
        self.recording: bool = False

        self._anchors: dict[int, tuple[Any, ...]] = {}
        self._qsa_anchor_offsets: dict[int, int] = {}
        self._mtp_anchor_offset: Optional[int] = None

        self._gdn_captured: dict[int, tuple[mx.array, mx.array, mx.array]] = {}
        self._ple_conv_captured: dict[int, mx.array] = {}
        self._ple_ids_captured: dict[int, mx.array] = {}
        self._pending_rollback: list[mx.array] = []

        self.stats: dict[str, int] = {
            "snapshots": 0,
            "rollbacks": 0,
            "full_accept_skips": 0,
            "zero_accept_restores": 0,
            "partial_replays": 0,
        }

    @classmethod
    def install(cls, model: Any) -> Qwen4ReplaySSM:
        """Install zero-overhead recording hooks on all ``linear_attn`` and ``ple`` layers.

        Must be called after ``fuse_qwen4_gdn_in_proj(model)`` when GDN fusion is enabled so
        the replay subclass wraps the fused class and preserves ``_gdn_fusion_box`` / ``in_proj_fused``.
        """
        inst = cls()
        layers = _resolve_layers(model)

        for idx, layer in enumerate(layers):
            gdn = getattr(layer, "linear_attn", None)
            if gdn is not None:
                inst.gdn_layers.append((idx, gdn))
                existing: Optional[_ReplayHookBox] = getattr(gdn, "_qwen4_replay_box", None)
                if existing is not None:
                    existing.owner = inst
                    existing.layer_idx = idx
                else:
                    orig_cls = type(gdn)
                    object.__setattr__(gdn, "_qwen4_replay_box", _ReplayHookBox(inst, idx, orig_cls))
                    gdn.__class__ = _get_gdn_replay_class(orig_cls)

            ple = getattr(layer, "ple", None)
            if ple is not None:
                inst.ple_layers.append((idx, ple))
                existing_p: Optional[_ReplayHookBox] = getattr(ple, "_qwen4_replay_box", None)
                if existing_p is not None:
                    existing_p.owner = inst
                    existing_p.layer_idx = idx
                else:
                    orig_p_cls = type(ple)
                    object.__setattr__(
                        ple, "_qwen4_replay_box", _ReplayHookBox(inst, idx, orig_p_cls)
                    )
                    ple.__class__ = _get_ple_replay_class(orig_p_cls)

            if getattr(layer, "layer_type", None) == "full_attention" or (
                getattr(layer, "self_attn", None) is not None and gdn is None
            ):
                inst.qsa_layer_indices.append(idx)

        return inst

    def uninstall(self) -> None:
        """Restore original layer classes and release all anchor/capture references."""
        self.wait_rollback()
        self.recording = False
        self._clear_buffers()
        for _, gdn in self.gdn_layers:
            box: Optional[_ReplayHookBox] = getattr(gdn, "_qwen4_replay_box", None)
            if box is not None and box.owner is self:
                gdn.__class__ = box.orig_cls
                try:
                    object.__delattr__(gdn, "_qwen4_replay_box")
                except AttributeError:
                    pass
        for _, ple in self.ple_layers:
            box_p: Optional[_ReplayHookBox] = getattr(ple, "_qwen4_replay_box", None)
            if box_p is not None and box_p.owner is self:
                ple.__class__ = box_p.orig_cls
                try:
                    object.__delattr__(ple, "_qwen4_replay_box")
                except AttributeError:
                    pass

    def _clear_buffers(self) -> None:
        self._anchors.clear()
        self._qsa_anchor_offsets.clear()
        self._mtp_anchor_offset = None
        self._gdn_captured.clear()
        self._ple_conv_captured.clear()
        self._ple_ids_captured.clear()

    def memory_bytes(self) -> int:
        """Zero-copy Python reference snapshot allocates ``0 B`` of extra tensor storage."""
        return 0

    def snapshot(self, cache: list[Any], mtp_cache: Any = None) -> None:
        """Take a zero-copy Python ref snapshot of all 4 cache types and arm verify recording."""
        self.wait_rollback()
        self._clear_buffers()

        for idx, _ in self.gdn_layers:
            c = cache[idx]
            self._anchors[idx] = tuple(c.cache)

        for idx in self.qsa_layer_indices:
            self._qsa_anchor_offsets[idx] = _cache_offset(cache[idx])

        if mtp_cache is not None:
            self._mtp_anchor_offset = _cache_offset(mtp_cache)

        self.recording = True
        self.stats["snapshots"] += 1

    def rollback_async(
        self,
        cache: list[Any],
        accepted_count: int,
        total_verified: int,
        mtp_cache: Any = None,
    ) -> list[mx.array]:
        """Rewind all 4 Qwen4 cache types to ``accepted_count`` and launch ``mx.async_eval`` replay."""
        self.recording = False
        a = int(accepted_count)
        tot = int(total_verified)
        if a < 0 or a > tot:
            raise ValueError(f"Invalid rollback counts: accepted_count={a}, total_verified={tot}")

        self.stats["rollbacks"] += 1
        if a == tot:
            self.stats["full_accept_skips"] += 1
            self._clear_buffers()
            self._pending_rollback = []
            return []

        trim_n = tot - a
        to_eval: list[mx.array] = []

        for idx in self.qsa_layer_indices:
            c = cache[idx]
            if idx in self._qsa_anchor_offsets:
                target_off = self._qsa_anchor_offsets[idx] + a
                actual_trim = _cache_offset(c) - target_off
            else:
                actual_trim = trim_n
            if actual_trim > 0:
                c.trim(actual_trim)

        if mtp_cache is not None:
            if self._mtp_anchor_offset is not None:
                target_m_off = self._mtp_anchor_offset + a
                actual_m_trim = _cache_offset(mtp_cache) - target_m_off
            else:
                actual_m_trim = trim_n
            if actual_m_trim > 0:
                mtp_cache.trim(actual_m_trim)

        if a == 0:
            self.stats["zero_accept_restores"] += 1
            for idx, _ in self.gdn_layers:
                c = cache[idx]
                anc = self._anchors[idx]
                c[0] = anc[0]
                c[1] = anc[1]
            for idx, _ in self.ple_layers:
                c = cache[idx]
                anc = self._anchors[idx]
                c[2] = anc[2]
                c[3] = anc[3]
        else:
            gated_delta_update, normalize_qk = _get_recurrent_ops()
            self.stats["partial_replays"] += 1
            for idx, gdn in self.gdn_layers:
                c = cache[idx]
                anc = self._anchors[idx]
                captured = self._gdn_captured.get(idx)
                if captured is None:
                    raise RuntimeError(
                        f"Qwen4ReplaySSM missing GDN capture for layer {idx}; "
                        "ensure snapshot() was called before verify forward."
                    )
                mixed_qkv, a_in, b_in = captured
                qkv_a = mixed_qkv[:, :a, :]
                a_a = a_in[:, :a, :]
                b_a = b_in[:, :a, :]

                B = qkv_a.shape[0]
                conv_state = (
                    anc[0]
                    if anc[0] is not None
                    else mx.zeros((B, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=qkv_a.dtype)
                )
                conv_input = mx.concatenate([conv_state, qkv_a], axis=1)
                n_keep = gdn.conv_kernel_size - 1
                new_conv = _keep_last(conv_input, n=n_keep, lengths=None)

                raw_conv = gdn.conv1d(conv_input)
                fbox = getattr(gdn, "_gdn_fusion_box", None)
                if fbox is not None and fbox.post_conv_fn is not None:
                    q, k, v = fbox.post_conv_fn(raw_conv)
                else:
                    conv_out = nn.silu(raw_conv)
                    q, k, v = mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], axis=-1)
                    q = q.reshape(B, a, gdn.n_k, gdn.dk)
                    k = k.reshape(B, a, gdn.n_k, gdn.dk)
                    v = v.reshape(B, a, gdn.n_v, gdn.dv)
                    q, k = normalize_qk(q, k, inv_scale=gdn.dk**-0.5, eps=1e-6)

                _, new_state = gated_delta_update(
                    q,
                    k,
                    v,
                    a=a_a,
                    b=b_a,
                    A_log=gdn.A_log,
                    dt_bias=gdn.dt_bias,
                    state=anc[1],
                    mask=None,
                    use_kernel=not gdn.training,
                )
                c[0] = new_conv
                c[1] = new_state
                to_eval.append(new_conv)
                to_eval.append(new_state)

            for idx, ple in self.ple_layers:
                c = cache[idx]
                anc = self._anchors[idx]

                ple_x_full = self._ple_conv_captured.get(idx)
                v_ids_full = self._ple_ids_captured.get(idx)
                if ple_x_full is None or v_ids_full is None:
                    raise RuntimeError(
                        f"Qwen4ReplaySSM missing PLE capture for layer {idx}; "
                        "ensure snapshot() was called before verify forward."
                    )

                ple_x_a = ple_x_full[:, :a, :]
                n_conv = int(ple.short_conv_state_len)
                prev_c2 = (
                    anc[2]
                    if anc[2] is not None
                    else mx.zeros((ple_x_a.shape[0], n_conv, ple_x_a.shape[-1]), dtype=ple_x_a.dtype)
                )
                new_c2 = _keep_last(mx.concatenate([prev_c2, ple_x_a], axis=1), n=n_conv, lengths=None)
                c[2] = new_c2
                to_eval.append(new_c2)

                v_ids_a = v_ids_full[:, :a]
                eos = int(ple.ple_embedding.eos_token_id)
                n_hist = int(ple.ple_embedding.ngram_size) - 1
                if anc[3] is not None:
                    prev_toks = anc[3] ^ eos
                    v_ids_cast = v_ids_a.astype(prev_toks.dtype)
                else:
                    prev_toks = mx.full((v_ids_a.shape[0], n_hist), eos, dtype=v_ids_a.dtype)
                    v_ids_cast = v_ids_a
                history = mx.concatenate([prev_toks, v_ids_cast], axis=1)
                new_c3 = _keep_last(history, n=n_hist, lengths=None) ^ eos
                c[3] = new_c3
                to_eval.append(new_c3)

        self._clear_buffers()
        if to_eval:
            mx.async_eval(*to_eval)
            self._pending_rollback = to_eval
        else:
            self._pending_rollback = []
        return to_eval

    def wait_rollback(self) -> None:
        """Idempotently wait for any in-flight ``rollback_async()`` evaluation to complete."""
        if self._pending_rollback:
            mx.eval(*self._pending_rollback)
            self._pending_rollback = []

    def rollback(
        self,
        cache: list[Any],
        accepted_count: int,
        total_verified: int,
        mtp_cache: Any = None,
    ) -> list[mx.array]:
        """Synchronous rollback convenience wrapper (``rollback_async`` + ``wait_rollback``)."""
        res = self.rollback_async(
            cache,
            accepted_count=accepted_count,
            total_verified=total_verified,
            mtp_cache=mtp_cache,
        )
        self.wait_rollback()
        return res
