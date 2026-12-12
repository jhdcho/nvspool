"""Unified ``ReplaySSM`` rollback controller for ``qwen3_5`` Gated DeltaNet + Full-Attn KV caches.

- Maintains 1 zero-copy immutable anchor of all linear GDN layers (``conv_state`` +
  ``recurrent_state``) plus full-attention (and optional MTP) KV cache offsets.
- During speculative verification, ``ReplayGatedDeltaNet`` captures pre-conv inputs
  ``(qkv, a, b)`` into a non-parameter ring buffer.
- On partial acceptance (``a < total_verified``), restores the GDN anchor and replays ONLY
  the first ``a`` captured ``(qkv, a, b)`` steps via ``rollback_async()`` overlapped with
  the next cycle's MTP drafting, while trimming Full-Attn ``KVCache``/``QuantizedKVCache``
  in O(1).

All ``mlx_lm.models.qwen3_5`` imports are performed lazily via ``_make_replay_gdn_class()``
so this module imports cleanly even on ``mlx-lm == 0.31.3``.
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from nvspool.dense.gdn_fusion import (
    fused_gdn_in_proj_forward,
    gdn_apply_norm_gated,
    gdn_post_conv_qkv,
)

_REPLAY_GDN_CLS_CACHE: dict[type, type] = {}


def _import_qwen35_replay_deps() -> tuple[type, Any]:
    try:
        from mlx_lm.layers.recurrent import gated_delta_update
        from mlx_lm.models.qwen3_5.layers import GatedDeltaNet

        return GatedDeltaNet, gated_delta_update
    except ImportError as exc:
        raise RuntimeError(
            "ReplaySSM requires mlx-lm >= 0.33 (with mlx_lm.models.qwen3_5 and "
            "mlx_lm.layers.recurrent / PR #2140)."
        ) from exc


class _CaptureBox:
    """Plain Python container kept outside MLX ``nn.Module`` parameter tracking."""

    __slots__ = ("recording", "qkv", "a", "b")

    def __init__(self) -> None:
        self.recording: bool = False
        self.qkv: list[mx.array] = []
        self.a: list[mx.array] = []
        self.b: list[mx.array] = []

    def clear(self) -> None:
        self.qkv.clear()
        self.a.clear()
        self.b.clear()

    def nbytes(self) -> int:
        total = 0
        for lst in (self.qkv, self.a, self.b):
            for arr in lst:
                total += int(arr.nbytes)
        return total


def _make_replay_gdn_class(base_cls: Optional[type] = None) -> type:
    """Construct (and cache) the ``ReplayGatedDeltaNet`` subclass lazily."""
    gdn_base, gated_delta_update = _import_qwen35_replay_deps()
    target_base = gdn_base if base_cls is None else base_cls
    cached = _REPLAY_GDN_CLS_CACHE.get(target_base)
    if cached is not None:
        return cached

    class ReplayGatedDeltaNet(target_base):  # type: ignore[misc, valid-type]
        """Drop-in ``GatedDeltaNet`` subclass that captures ``(qkv, a, b)`` for exact replay.

        Shares every weight and submodule reference directly with the wrapped module (zero
        extra weight memory, identical ``model.parameters()`` paths, compatible with fused
        ``in_proj_fused``).
        """

        _is_replay_gdn = True

        def __init__(self, gdn: Any) -> None:
            nn.Module.__init__(self)
            for attr in (
                "hidden_size",
                "num_v_heads",
                "num_k_heads",
                "head_k_dim",
                "head_v_dim",
                "key_dim",
                "value_dim",
                "conv_kernel_size",
                "layer_norm_epsilon",
                "conv_dim",
                "sharding_group",
            ):
                setattr(self, attr, getattr(gdn, attr))
            dict.update(self, gdn)
            self._training = gdn.training
            if hasattr(gdn, "_fused_splits"):
                self._fused_splits = gdn._fused_splits
            if hasattr(gdn, "_gdn_fusion_box"):
                self._gdn_fusion_box = gdn._gdn_fusion_box
            self._replay_box = _CaptureBox()

        @property
        def recording(self) -> bool:
            return self._replay_box.recording

        @recording.setter
        def recording(self, flag: bool) -> None:
            self._replay_box.recording = bool(flag)

        def clear_capture(self) -> None:
            self._replay_box.clear()

        def captured_bytes(self) -> int:
            return self._replay_box.nbytes()

        def __call__(
            self,
            inputs: mx.array,
            mask: Optional[mx.array] = None,
            cache: Optional[Any] = None,
        ) -> mx.array:
            B, S, _ = inputs.shape

            if self.sharding_group is not None:
                from mlx.nn.layers.distributed import sum_gradients

                inputs = sum_gradients(self.sharding_group)(inputs)

            qkv, z, a, b = fused_gdn_in_proj_forward(self, inputs)

            if cache is not None and cache[0] is not None:
                conv_state = cache[0]
            else:
                conv_state = mx.zeros(
                    (B, self.conv_kernel_size - 1, self.conv_dim),
                    dtype=inputs.dtype,
                )

            if mask is not None:
                qkv = mx.where(mask[..., None], qkv, 0)

            if self._replay_box.recording:
                self._replay_box.qkv.append(qkv)
                self._replay_box.a.append(a)
                self._replay_box.b.append(b)

            conv_input = mx.concatenate([conv_state, qkv], axis=1)
            if cache is not None:
                n_keep = self.conv_kernel_size - 1
                if cache.lengths is not None:
                    ends = mx.clip(cache.lengths, 0, S)
                    positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                    cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
                else:
                    cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

            q, k, v = gdn_post_conv_qkv(self, conv_input)

            state = cache[1] if cache is not None else None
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

            out = gdn_apply_norm_gated(self, out, z)
            out = self.out_proj(out.reshape(B, S, -1))

            if self.sharding_group is not None:
                out = mx.distributed.all_sum(out, group=self.sharding_group)

            return out

        def replay_from_anchor(
            self,
            anchor_conv: Optional[mx.array],
            anchor_state: Optional[mx.array],
            accepted_count: int,
            cache: Any,
        ) -> list[mx.array]:
            """Restore ``cache`` to anchor and replay the first ``accepted_count`` captured steps.

            Uses immutable anchor references directly (zero copy). Returns newly produced MLX
            arrays to be evaluated (synchronously or asynchronously) by the caller.
            """
            if accepted_count == 0:
                cache[0] = anchor_conv
                cache[1] = anchor_state
                return [x for x in (cache[0], cache[1]) if x is not None]

            if not self._replay_box.qkv:
                raise RuntimeError(
                    "ReplayGatedDeltaNet.replay_from_anchor called with empty capture buffer; "
                    "ensure snapshot() or restore_anchor() armed recording before the verify pass."
                )

            qkv_all = (
                self._replay_box.qkv[0]
                if len(self._replay_box.qkv) == 1
                else mx.concatenate(self._replay_box.qkv, axis=1)
            )
            a_all = (
                self._replay_box.a[0]
                if len(self._replay_box.a) == 1
                else mx.concatenate(self._replay_box.a, axis=1)
            )
            b_all = (
                self._replay_box.b[0]
                if len(self._replay_box.b) == 1
                else mx.concatenate(self._replay_box.b, axis=1)
            )

            captured_len = int(qkv_all.shape[1])
            if accepted_count > captured_len:
                raise ValueError(
                    f"accepted_count ({accepted_count}) exceeds captured steps ({captured_len})"
                )

            qkv_acc = qkv_all[:, :accepted_count, :]
            a_acc = a_all[:, :accepted_count, :]
            b_acc = b_all[:, :accepted_count, :]
            B, S, _ = qkv_acc.shape

            if anchor_conv is not None:
                conv_state = anchor_conv
            else:
                conv_state = mx.zeros(
                    (B, self.conv_kernel_size - 1, self.conv_dim),
                    dtype=qkv_acc.dtype,
                )

            conv_input = mx.concatenate([conv_state, qkv_acc], axis=1)
            n_keep = self.conv_kernel_size - 1
            new_conv = mx.contiguous(conv_input[:, -n_keep:, :])
            q, k, v = gdn_post_conv_qkv(self, conv_input)

            _, new_state = gated_delta_update(
                q,
                k,
                v,
                a_acc,
                b_acc,
                self.A_log,
                self.dt_bias,
                anchor_state,
                None,
                use_kernel=not self.training,
            )

            cache[0] = new_conv
            cache[1] = new_state
            return [new_conv, new_state]

    _REPLAY_GDN_CLS_CACHE[target_base] = ReplayGatedDeltaNet
    return ReplayGatedDeltaNet


def __getattr__(name: str) -> Any:
    if name == "ReplayGatedDeltaNet":
        return _make_replay_gdn_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _iter_mtp_caches(mtp_cache: Any) -> list[Any]:
    if mtp_cache is None:
        return []
    if isinstance(mtp_cache, (list, tuple)):
        return [c for c in mtp_cache if c is not None]
    return [mtp_cache]


class _InstallDescriptor:
    """Allows both ``ReplaySSM.install(model)`` and ``ssm.install(model)``."""

    def __get__(self, instance: Optional[ReplaySSM], owner: type[ReplaySSM]):
        if instance is None:

            def _cls_install(model: Any) -> ReplaySSM:
                ssm = owner()
                return ssm._install_on(model)

            return _cls_install

        def _inst_install(model: Any) -> ReplaySSM:
            return instance._install_on(model)

        return _inst_install


class ReplaySSM:
    """Unified GDN zero-copy anchor + input-ring async replay + KV-trim rollback controller."""

    install = _InstallDescriptor()

    def __init__(self, model: Optional[Any] = None) -> None:
        self._linear_layers: list[tuple[int, Any]] = []
        self._kv_layer_indices: list[int] = []
        self._anchor_gdn: dict[int, tuple[Optional[mx.array], Optional[mx.array]]] = {}
        self._anchor_kv_offsets: dict[int, int] = {}
        self._anchor_mtp_offsets: list[int] = []
        self._has_anchor: bool = False
        self._anchor_copied: bool = False
        self._pending_rollback: list[mx.array] = []
        if model is not None:
            self._install_on(model)

    def _install_on(self, model: Any) -> ReplaySSM:
        replay_cls = _make_replay_gdn_class()
        layers = model.model.language_model.layers if hasattr(model, "model") else model.layers
        self._linear_layers = []
        self._kv_layer_indices = []
        for idx, layer in enumerate(layers):
            if getattr(layer, "is_linear", False):
                gdn = layer.linear_attn
                if not getattr(gdn, "_is_replay_gdn", False):
                    gdn = replay_cls(gdn)
                    layer.linear_attn = gdn
                self._linear_layers.append((idx, gdn))
            else:
                self._kv_layer_indices.append(idx)
        return self

    @property
    def linear_layer_indices(self) -> list[int]:
        return [idx for idx, _ in self._linear_layers]

    @property
    def kv_layer_indices(self) -> list[int]:
        return list(self._kv_layer_indices)

    def _set_recording(self, flag: bool, *, clear: bool = False) -> None:
        for _, mod in self._linear_layers:
            if clear:
                mod.clear_capture()
            mod.recording = flag

    def snapshot(
        self,
        cache: list[Any],
        mtp_cache: Any = None,
        *,
        copy_anchor: bool = False,
    ) -> None:
        """Snapshot verified GDN states & KV offsets and arm capture mode.

        When ``copy_anchor=False`` (default), stores zero-copy immutable Python references
        ``(c[0], c[1])`` with ``0 B`` allocation and zero ``mx.eval`` barriers.
        """
        self._anchor_gdn = {}
        self._anchor_copied = bool(copy_anchor)
        if copy_anchor:
            self.wait_rollback()
            to_eval: list[mx.array] = []
            for idx, _ in self._linear_layers:
                c = cache[idx]
                conv_cp = mx.array(c[0]) if c[0] is not None else None
                state_cp = mx.array(c[1]) if c[1] is not None else None
                self._anchor_gdn[idx] = (conv_cp, state_cp)
                if conv_cp is not None:
                    to_eval.append(conv_cp)
                if state_cp is not None:
                    to_eval.append(state_cp)
            if to_eval:
                mx.eval(*to_eval)
        else:
            for idx, _ in self._linear_layers:
                c = cache[idx]
                self._anchor_gdn[idx] = (c[0], c[1])

        self._anchor_kv_offsets = {
            idx: int(cache[idx].offset) for idx in self._kv_layer_indices
        }
        self._anchor_mtp_offsets = [int(c.offset) for c in _iter_mtp_caches(mtp_cache)]
        self._has_anchor = True
        self._set_recording(True, clear=True)

    def restore_anchor(self, cache: list[Any], mtp_cache: Any = None) -> None:
        """Restore ``cache`` (and optional ``mtp_cache``) to the saved anchor."""
        if not self._has_anchor:
            raise RuntimeError("ReplaySSM.restore_anchor() called before snapshot()")

        self.wait_rollback()
        for idx, _ in self._linear_layers:
            conv_a, state_a = self._anchor_gdn[idx]
            c = cache[idx]
            c[0] = conv_a
            c[1] = state_a

        for idx, saved_off in self._anchor_kv_offsets.items():
            c = cache[idx]
            delta = int(c.offset) - saved_off
            if delta > 0:
                c.trim(delta)
            elif delta < 0:
                raise RuntimeError(
                    f"KV cache layer {idx} offset ({c.offset}) < anchor offset ({saved_off})"
                )

        mtp_list = _iter_mtp_caches(mtp_cache)
        if mtp_list and len(mtp_list) == len(self._anchor_mtp_offsets):
            for c, saved_off in zip(mtp_list, self._anchor_mtp_offsets):
                delta = int(c.offset) - saved_off
                if delta > 0:
                    c.trim(delta)

        self._set_recording(True, clear=True)

    def _clear_anchor_only(self) -> None:
        self._set_recording(False, clear=True)
        self._anchor_gdn.clear()
        self._anchor_kv_offsets.clear()
        self._anchor_mtp_offsets.clear()
        self._has_anchor = False
        self._anchor_copied = False

    def rollback_async(
        self,
        cache: list[Any],
        accepted_count: int,
        total_verified: int,
        mtp_cache: Any = None,
    ) -> list[mx.array]:
        """Trim KV caches in O(1), launch non-blocking ``mx.async_eval`` GDN replay, and clear anchor."""
        if not self._has_anchor:
            raise RuntimeError("ReplaySSM.rollback_async() called before snapshot()")
        if accepted_count < 0 or accepted_count > total_verified:
            raise ValueError(
                f"Invalid rollback counts: accepted_count={accepted_count}, total_verified={total_verified}"
            )

        self._set_recording(False, clear=False)
        to_eval: list[mx.array] = []
        try:
            if accepted_count == total_verified:
                self._pending_rollback = []
                return []

            trim_n = total_verified - accepted_count
            for idx in self._kv_layer_indices:
                c = cache[idx]
                c.trim(trim_n)

            mtp_list = _iter_mtp_caches(mtp_cache)
            if mtp_list and len(mtp_list) == len(self._anchor_mtp_offsets):
                for c, saved_off in zip(mtp_list, self._anchor_mtp_offsets):
                    target_off = saved_off + accepted_count
                    delta = int(c.offset) - target_off
                    if delta > 0:
                        c.trim(delta)
            elif mtp_list:
                for c in mtp_list:
                    c.trim(trim_n)

            for idx, mod in self._linear_layers:
                conv_a, state_a = self._anchor_gdn[idx]
                to_eval.extend(mod.replay_from_anchor(conv_a, state_a, accepted_count, cache[idx]))
            if to_eval:
                mx.async_eval(*to_eval)
            self._pending_rollback = list(to_eval)
            return to_eval
        finally:
            self._clear_anchor_only()

    def wait_rollback(self) -> None:
        """Synchronize any in-flight ``rollback_async()`` arrays (idempotent)."""
        if self._pending_rollback:
            pending = self._pending_rollback
            self._pending_rollback = []
            mx.eval(*pending)

    def rollback(
        self,
        cache: list[Any],
        accepted_count: int,
        total_verified: int,
        mtp_cache: Any = None,
    ) -> None:
        """Synchronously roll back ``cache`` (and optional ``mtp_cache``) to ``accepted_count``."""
        self.rollback_async(
            cache,
            accepted_count=accepted_count,
            total_verified=total_verified,
            mtp_cache=mtp_cache,
        )
        self.wait_rollback()

    def clear(self) -> None:
        """Disarm capture and release anchor, captured input buffers, and pending rollback refs."""
        self._clear_anchor_only()
        self._pending_rollback.clear()

    def memory_bytes(self) -> int:
        """Return extra byte count held by copied GDN anchors and captured input buffers."""
        total = 0
        if self._anchor_copied:
            for conv_a, state_a in self._anchor_gdn.values():
                if conv_a is not None:
                    total += int(conv_a.nbytes)
                if state_a is not None:
                    total += int(state_a.nbytes)
        for _, mod in self._linear_layers:
            total += mod.captured_bytes()
        return total
