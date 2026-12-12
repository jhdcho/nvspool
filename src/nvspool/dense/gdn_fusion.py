"""Load-time ``GatedDeltaNet`` ``in_proj`` fusion (-144 GEMVs/pass, +0.00 GiB RAM) + compiled helpers.

Concatenates ``in_proj_{qkv, z, a, b}`` along ``axis=0`` into ONE fused ``nn.QuantizedLinear``
(or ``nn.Linear``) at load time and deletes the 4 originals (+0.00 GiB net weight RAM, zero
offline re-pack), plus attaches shapeless-compiled elementwise post-conv and gated-norm helpers.

All ``mlx_lm.models.qwen3_5`` imports are performed lazily so this module imports cleanly
even on ``mlx-lm == 0.31.3``.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn

_IN_PROJ_NAMES: tuple[str, str, str, str] = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
)

# Shared compiled-kernel cache keyed by static head_k_dim / eps so all GDN layers
# share a single compiled Metal graph across every sequence length S (512, 6, 1)
# without freezing B/S or triggering `Split cannot infer output shapes` in shapeless mode.
_POST_CONV_COMPILED_CACHE: dict[int, Callable[..., Any]] = {}
_NORM_GATED_COMPILED_CACHE: dict[float, Callable[..., Any]] = {}
_FUSED_GDN_CLS_CACHE: dict[type, type] = {}


def _import_recurrent_ops() -> tuple[Any, Any]:
    try:
        from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk

        return gated_delta_update, normalize_qk
    except ImportError as exc:
        raise RuntimeError(
            "GatedDeltaNet fusion requires mlx-lm >= 0.33 (with mlx_lm.layers.recurrent / PR #2140)."
        ) from exc


def _import_qwen35_gdn_class() -> type:
    try:
        from mlx_lm.models.qwen3_5.layers import GatedDeltaNet

        return GatedDeltaNet
    except ImportError as exc:
        raise RuntimeError(
            "Qwen3.5/3.8 dense GatedDeltaNet requires mlx-lm >= 0.33 (with mlx_lm.models.qwen3_5 / PR #2140)."
        ) from exc


def _is_gpu_default_device() -> bool:
    try:
        return mx.default_device() == mx.gpu
    except Exception:
        return False


def get_post_conv_fn(
    *,
    key_dim: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    use_compile: bool = True,
) -> Callable[[mx.array], tuple[mx.array, mx.array, mx.array]]:
    """Return ``(raw_conv_out) -> (q, k, v)`` applying ``silu -> split -> reshape -> normalize_qk``.

    Slices and reshapes ``raw_conv`` outside ``mx.compile(shapeless=True)`` (zero-copy views) so
    neither ``mx.split`` nor dynamic ``(B, S)`` shapes ever fail shape inference in shapeless mode,
    while compiling the elementwise ``silu`` + ``rms_norm`` + scaling chain into one fused graph.
    """
    inv_scale = float(head_k_dim**-0.5)
    inv_scale_sq = inv_scale**2
    rms_eps = 1e-6 * inv_scale_sq
    k_split1 = int(key_dim)
    k_split2 = int(2 * key_dim)
    nkh = int(num_k_heads)
    nvh = int(num_v_heads)
    hkd = int(head_k_dim)
    hvd = int(head_v_dim)

    def _elem_silu_norm_qk(
        q_raw: mx.array, k_raw: mx.array, v_raw: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        q = inv_scale_sq * mx.fast.rms_norm(nn.silu(q_raw), None, rms_eps)
        k = inv_scale * mx.fast.rms_norm(nn.silu(k_raw), None, rms_eps)
        v = nn.silu(v_raw)
        return q, k, v

    if use_compile:
        elem_fn = _POST_CONV_COMPILED_CACHE.get(hkd)
        if elem_fn is None:
            elem_fn = partial(mx.compile, shapeless=True)(_elem_silu_norm_qk)
            _POST_CONV_COMPILED_CACHE[hkd] = elem_fn
    else:
        elem_fn = _elem_silu_norm_qk

    def _post_conv_wrapper(raw_conv: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        B, S, _ = raw_conv.shape
        q_raw = raw_conv[..., :k_split1].reshape(B, S, nkh, hkd)
        k_raw = raw_conv[..., k_split1:k_split2].reshape(B, S, nkh, hkd)
        v_raw = raw_conv[..., k_split2:].reshape(B, S, nvh, hvd)
        return elem_fn(q_raw, k_raw, v_raw)

    return _post_conv_wrapper


def get_rms_norm_gated_fn(
    *,
    eps: float,
    use_compile: bool = True,
) -> Callable[[mx.array, mx.array, mx.array], mx.array]:
    """Return compiled ``RMSNormGated(out, z, weight)`` matching stock gated RMS norm."""
    eps_f = float(eps)

    def _norm_gated_impl(out: mx.array, z: mx.array, weight: mx.array) -> mx.array:
        x = mx.fast.rms_norm(out, weight, eps_f)
        gate = nn.silu(z.astype(mx.float32))
        return (gate * x.astype(mx.float32)).astype(out.dtype)

    if not use_compile:
        return _norm_gated_impl

    fn = _NORM_GATED_COMPILED_CACHE.get(eps_f)
    if fn is None:
        fn = partial(mx.compile, shapeless=True)(_norm_gated_impl)
        _NORM_GATED_COMPILED_CACHE[eps_f] = fn
    return fn


class _GdnFusionBox:
    """Plain Python container kept outside MLX ``nn.Module`` parameter tracking."""

    __slots__ = ("splits", "post_conv_fn", "norm_gated_fn", "compile_elementwise")

    def __init__(
        self,
        splits: tuple[int, int, int],
        *,
        post_conv_fn: Optional[Callable[..., Any]] = None,
        norm_gated_fn: Optional[Callable[..., Any]] = None,
        compile_elementwise: bool = False,
    ) -> None:
        self.splits = splits
        self.post_conv_fn = post_conv_fn
        self.norm_gated_fn = norm_gated_fn
        self.compile_elementwise = bool(compile_elementwise)


def fused_gdn_in_proj_forward(
    gdn: Any,
    inputs: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Execute fused ``in_proj_fused`` (or fallback unfused 4 projections) returning ``(qkv, z, a, b)``."""
    B, S, _ = inputs.shape
    if "in_proj_fused" in gdn:
        fused = gdn.in_proj_fused(inputs)
        splits = getattr(gdn, "_fused_splits", None)
        if splits is None:
            box = getattr(gdn, "_gdn_fusion_box", None)
            splits = (
                box.splits
                if box is not None
                else (
                    gdn.conv_dim,
                    gdn.conv_dim + gdn.value_dim,
                    gdn.conv_dim + gdn.value_dim + gdn.num_v_heads,
                )
            )
        qkv, z_flat, a, b = mx.split(fused, list(splits), axis=-1)
        z = z_flat.reshape(B, S, gdn.num_v_heads, gdn.head_v_dim)
        return qkv, z, a, b

    qkv = gdn.in_proj_qkv(inputs)
    z = gdn.in_proj_z(inputs).reshape(B, S, gdn.num_v_heads, gdn.head_v_dim)
    a = gdn.in_proj_a(inputs)
    b = gdn.in_proj_b(inputs)
    return qkv, z, a, b


def gdn_post_conv_qkv(
    gdn: Any,
    conv_input: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Run ``conv1d -> silu -> split -> reshape -> normalize_qk``, using compiled helper if attached."""
    raw_conv = gdn.conv1d(conv_input)
    box = getattr(gdn, "_gdn_fusion_box", None)
    if box is not None and box.post_conv_fn is not None:
        return box.post_conv_fn(raw_conv)

    _, normalize_qk = _import_recurrent_ops()
    B, S, _ = raw_conv.shape
    conv_out = nn.silu(raw_conv)
    q, k, v = [
        t.reshape(B, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
            [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
            [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
        )
    ]
    q, k = normalize_qk(q, k, inv_scale=gdn.head_k_dim**-0.5, eps=1e-6)
    return q, k, v


def gdn_apply_norm_gated(gdn: Any, out: mx.array, z: mx.array) -> mx.array:
    """Apply ``gdn.norm(out, z)``, using compiled helper when attached."""
    box = getattr(gdn, "_gdn_fusion_box", None)
    if box is not None and box.norm_gated_fn is not None and hasattr(gdn.norm, "weight"):
        return box.norm_gated_fn(out, z, gdn.norm.weight)
    return gdn.norm(out, z)


def _make_fused_gdn_class(base_cls: type) -> type:
    cached = _FUSED_GDN_CLS_CACHE.get(base_cls)
    if cached is not None:
        return cached

    gated_delta_update, _ = _import_recurrent_ops()

    class FusedGatedDeltaNet(base_cls):  # type: ignore[misc, valid-type]
        """Drop-in ``GatedDeltaNet`` subclass executing fused ``in_proj_fused``."""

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

    _FUSED_GDN_CLS_CACHE[base_cls] = FusedGatedDeltaNet
    return FusedGatedDeltaNet


def _module_nbytes(mod: nn.Module) -> int:
    total = 0
    for k in ("weight", "scales", "biases", "bias"):
        if k in mod and mod[k] is not None:
            total += int(mod[k].nbytes)
    return total


def _build_fused_linear(mods: list[nn.Module]) -> Optional[nn.Module]:
    """Concatenate 4 compatible ``nn.QuantizedLinear`` or ``nn.Linear`` modules along ``axis=0``."""
    if all(type(m) is nn.QuantizedLinear for m in mods):
        bits = int(mods[0].bits)
        group_size = int(mods[0].group_size)
        mode = str(mods[0].mode)
        in_pack = int(mods[0].weight.shape[1])
        has_biases_q = all(("biases" in m and m["biases"] is not None) for m in mods)
        no_biases_q = all(("biases" not in m or m["biases"] is None) for m in mods)
        has_bias = all(("bias" in m and m["bias"] is not None) for m in mods)
        no_bias = all(("bias" not in m or m["bias"] is None) for m in mods)
        if not (has_biases_q or no_biases_q) or not (has_bias or no_bias):
            return None
        for m in mods[1:]:
            if (
                int(m.bits) != bits
                or int(m.group_size) != group_size
                or str(m.mode) != mode
                or int(m.weight.shape[1]) != in_pack
            ):
                return None

        w = mx.concatenate([m.weight for m in mods], axis=0)
        s = mx.concatenate([m.scales for m in mods], axis=0)
        b_q = mx.concatenate([m.biases for m in mods], axis=0) if has_biases_q else None
        bias_arr = mx.concatenate([m.bias for m in mods], axis=0) if has_bias else None

        in_dims = (in_pack * 32) // bits
        out_dims = int(w.shape[0])
        fused = nn.QuantizedLinear(
            in_dims,
            out_dims,
            bias=has_bias,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        fused.weight = w
        fused.scales = s
        if b_q is not None:
            fused.biases = b_q
        elif "biases" in fused:
            del fused["biases"]
        if bias_arr is not None:
            fused.bias = bias_arr
        return fused

    if all(type(m) is nn.Linear for m in mods):
        in_dims = int(mods[0].weight.shape[1])
        has_bias = all(("bias" in m and m["bias"] is not None) for m in mods)
        no_bias = all(("bias" not in m or m["bias"] is None) for m in mods)
        if not (has_bias or no_bias):
            return None
        for m in mods[1:]:
            if int(m.weight.shape[1]) != in_dims:
                return None

        w = mx.concatenate([m.weight for m in mods], axis=0)
        bias_arr = mx.concatenate([m.bias for m in mods], axis=0) if has_bias else None
        fused_dense = nn.Linear(in_dims, int(w.shape[0]), bias=has_bias)
        fused_dense.weight = w
        if bias_arr is not None:
            fused_dense.bias = bias_arr
        return fused_dense

    return None


def fuse_gdn_in_proj(
    model: Any,
    *,
    compile_elementwise: bool = True,
) -> dict[str, Any]:
    """Fuse ``in_proj_{qkv,z,a,b}`` into 1 ``in_proj_fused`` across all linear GDN layers.

    Deletes the 4 original ``in_proj_*`` modules so net weight RAM delta is ``0 B``, and calls
    ``mx.eval`` + ``mx.clear_cache()`` every 8 layers to avoid peak-RAM spikes during fusion.
    Works identically before or after ``ReplaySSM.install(model)``.
    """
    gdn_base_cls = _import_qwen35_gdn_class()
    fused_cls = _make_fused_gdn_class(gdn_base_cls)
    layers = model.model.language_model.layers if hasattr(model, "model") else model.layers
    effective_compile = bool(compile_elementwise) and _is_gpu_default_device()

    fused_layers = 0
    skipped_layers = 0
    already_fused_layers = 0
    deleted_modules = 0
    bytes_before = 0
    bytes_after = 0
    pending_eval: list[Any] = []

    for layer in layers:
        if not getattr(layer, "is_linear", False):
            continue
        gdn = layer.linear_attn

        splits = (
            int(gdn.conv_dim),
            int(gdn.conv_dim + gdn.value_dim),
            int(gdn.conv_dim + gdn.value_dim + gdn.num_v_heads),
        )
        post_conv_fn = (
            get_post_conv_fn(
                key_dim=gdn.key_dim,
                num_k_heads=gdn.num_k_heads,
                num_v_heads=gdn.num_v_heads,
                head_k_dim=gdn.head_k_dim,
                head_v_dim=gdn.head_v_dim,
                use_compile=effective_compile,
            )
            if effective_compile
            else None
        )
        norm_gated_fn = (
            get_rms_norm_gated_fn(eps=gdn.layer_norm_epsilon, use_compile=effective_compile)
            if effective_compile
            else None
        )

        if "in_proj_fused" in gdn:
            gdn._fused_splits = splits
            gdn._gdn_fusion_box = _GdnFusionBox(
                splits,
                post_conv_fn=post_conv_fn,
                norm_gated_fn=norm_gated_fn,
                compile_elementwise=effective_compile,
            )
            already_fused_layers += 1
            continue

        if not all(name in gdn for name in _IN_PROJ_NAMES):
            skipped_layers += 1
            continue

        mods = [gdn[name] for name in _IN_PROJ_NAMES]
        orig_bytes = sum(_module_nbytes(m) for m in mods)
        fused = _build_fused_linear(mods)
        if fused is None:
            skipped_layers += 1
            continue

        bytes_before += orig_bytes
        bytes_after += _module_nbytes(fused)

        gdn.in_proj_fused = fused
        gdn._fused_splits = splits
        gdn._gdn_fusion_box = _GdnFusionBox(
            splits,
            post_conv_fn=post_conv_fn,
            norm_gated_fn=norm_gated_fn,
            compile_elementwise=effective_compile,
        )

        for name in _IN_PROJ_NAMES:
            del gdn[name]
            deleted_modules += 1

        if type(gdn) is gdn_base_cls:
            layer.linear_attn = fused_cls(gdn)

        fused_layers += 1
        pending_eval.append(fused.parameters())
        if len(pending_eval) >= 8:
            mx.eval(*pending_eval)
            pending_eval.clear()
            mx.clear_cache()

    if pending_eval:
        mx.eval(*pending_eval)
        pending_eval.clear()
        mx.clear_cache()

    return {
        "fused_layers": fused_layers,
        "already_fused_layers": already_fused_layers,
        "skipped_layers": skipped_layers,
        "deleted_modules": deleted_modules,
        "compile_elementwise": effective_compile,
        "net_weight_bytes_delta": bytes_after - bytes_before,
    }
