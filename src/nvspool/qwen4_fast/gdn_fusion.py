"""Load-time Qwen4 GatedDeltaNet ``in_proj`` fusion (``-90`` GEMV launches/pass, ``+0 B`` RAM).

In ``Qwen4-35B-A3B`` (``core.safetensors``), all 30 linear ``GatedDeltaNet`` layers share
identical ``(bits=4, group_size=64, mode="affine")`` and ``in_dim=2048`` across 4 input
projections (``in_proj_qkv``, ``in_proj_z``, ``in_proj_a``, ``in_proj_b``).

Load-time ``axis=0`` concatenation builds one fused ``nn.QuantizedLinear`` (``[12352, 2048]``)
and deletes the 4 originals (``+0 B`` net weight RAM, zero offline re-pack), cutting
120 GEMVs -> 30 GEMVs per forward pass.

Preserves exact ``mlx_lm.models.qwen4_exp.layers.GatedDeltaNet`` geometry and keeps
slices/reshapes outside ``@partial(mx.compile, shapeless=True)`` so dynamic ``S=1`` decode
and ``S>1`` prefill share one compiled graph without shape-capture errors.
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

# Shared compiled-kernel caches keyed by static scalar geometry/activation so all 30 GDN
# layers reuse a single compiled Metal graph across every sequence length S.
_POST_CONV_COMPILED_CACHE: dict[int, Callable[..., Any]] = {}
_NORM_GATED_COMPILED_CACHE: dict[tuple[float, str], Callable[..., Any]] = {}
_RECURRENT_OPS: Optional[tuple[Any, Any]] = None


def _get_recurrent_ops() -> tuple[Any, Any]:
    """Lazily import ``gated_delta_update`` and ``normalize_qk`` from ``mlx_lm.layers.recurrent``."""
    global _RECURRENT_OPS
    if _RECURRENT_OPS is None:
        try:
            from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
        except ImportError as exc:
            raise RuntimeError(
                "nvspool.qwen4_fast requires an mlx-lm build with Qwen4 support "
                "(mlx_lm.layers.recurrent / mlx_lm.models.qwen4_exp, e.g. mlx-lm PR #2140)."
            ) from exc
        _RECURRENT_OPS = (gated_delta_update, normalize_qk)
    return _RECURRENT_OPS


def _is_gpu_default_device() -> bool:
    try:
        return mx.default_device() == mx.gpu
    except Exception:
        return False


def _keep_last(x: mx.array, *, n: int, lengths: mx.array | None) -> mx.array:
    """Exact match for ``mlx_lm.models.qwen4_exp.layers._keep_last``."""
    if lengths is None:
        return mx.contiguous(x[:, -n:])
    positions = mx.clip(lengths, 0, x.shape[1] - n)[:, None] + mx.arange(n)
    if x.ndim == 3:
        positions = positions[..., None]
    return mx.take_along_axis(x, positions, axis=1)


def get_post_conv_fn(
    *,
    key_dim: int,
    n_k: int,
    n_v: int,
    dk: int,
    dv: int,
    use_compile: bool = True,
) -> Callable[[mx.array], tuple[mx.array, mx.array, mx.array]]:
    """Return ``(raw_conv_out) -> (q, k, v)`` applying ``silu -> split -> reshape -> normalize_qk``.

    Slices and ``.reshape(B, S, ...)`` stay outside ``@partial(mx.compile, shapeless=True)``
    (zero-copy views), compiling only the pure elementwise ``silu -> rms_norm`` chain so
    dynamic ``(B, S)`` never fails shape inference.
    """
    inv_scale = float(dk**-0.5)
    inv_scale_sq = inv_scale**2
    rms_eps = 1e-6 * inv_scale_sq
    k_split1 = int(key_dim)
    k_split2 = int(2 * key_dim)
    nkh = int(n_k)
    nvh = int(n_v)
    hkd = int(dk)
    hvd = int(dv)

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
    activation: str = "silu",
    use_compile: bool = True,
) -> Callable[[mx.array, mx.array, mx.array], mx.array]:
    """Return compiled ``RMSNormGated(out, gate, weight)`` matching ``qwen4_exp`` bit-for-bit."""
    eps_f = float(eps)
    act_name = str(activation)
    act_fn = mx.sigmoid if act_name == "sigmoid" else nn.silu

    def _norm_gated_impl(x: mx.array, gate: mx.array, weight: mx.array) -> mx.array:
        out = mx.fast.rms_norm(x, weight, eps=eps_f)
        return (out * act_fn(gate.astype(mx.float32))).astype(x.dtype)

    if not use_compile:
        return _norm_gated_impl

    key = (eps_f, act_name)
    fn = _NORM_GATED_COMPILED_CACHE.get(key)
    if fn is None:
        fn = partial(mx.compile, shapeless=True)(_norm_gated_impl)
        _NORM_GATED_COMPILED_CACHE[key] = fn
    return fn


class _Qwen4GdnFusionBox:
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


def _fused_gdn_call(
    self: Any,
    x: mx.array,
    mask: mx.array | None = None,
    cache: Any | None = None,
) -> mx.array:
    """Drop-in ``qwen4_exp`` ``GatedDeltaNet.__call__`` executing fused ``in_proj_fused``."""
    gated_delta_update, normalize_qk = _get_recurrent_ops()
    B, S, _ = x.shape

    box = getattr(self, "_gdn_fusion_box", None)
    splits = getattr(self, "_fused_splits", None)
    if splits is None:
        splits = (
            box.splits
            if box is not None
            else (
                int(self.conv_dim),
                int(self.conv_dim + self.value_dim),
                int(self.conv_dim + self.value_dim + self.n_v),
            )
        )

    fused = self.in_proj_fused(x)
    mixed_qkv, z_flat, a, b = mx.split(fused, list(splits), axis=-1)
    z = z_flat.reshape(B, S, self.n_v, self.dv)

    conv_state = (
        cache[0]
        if (cache is not None and cache[0] is not None)
        else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype)
    )
    if mask is not None:
        mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
    if cache is not None:
        n_keep = self.conv_kernel_size - 1
        cache[0] = _keep_last(conv_input, n=n_keep, lengths=cache.lengths)

    raw_conv = self.conv1d(conv_input)
    if box is not None and box.post_conv_fn is not None:
        q, k, v = box.post_conv_fn(raw_conv)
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

    if box is not None and box.norm_gated_fn is not None and hasattr(self.norm, "weight"):
        normed = box.norm_gated_fn(out, z, self.norm.weight)
    else:
        normed = self.norm(out, gate=z)
    return self.out_proj(normed.reshape(B, S, -1))


_FUSED_CLASSES: dict[type, type] = {}


def _attach_fused_subclass(gdn: nn.Module) -> None:
    """Attach an instance-level subclass of ``type(gdn)`` without mutating upstream classes."""
    base = type(gdn)
    if getattr(base, "_is_qwen4_fused_gdn", False):
        return
    cls = _FUSED_CLASSES.get(base)
    if cls is None:
        cls = type(
            f"Fused{base.__name__}",
            (base,),
            {"__call__": _fused_gdn_call, "_is_qwen4_fused_gdn": True},
        )
        _FUSED_CLASSES[base] = cls
    gdn.__class__ = cls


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


def _resolve_layers(model: Any) -> list[Any]:
    """Locate decoder layers across ``qwen4_exp`` (``model.layers``, ``model.model.layers``, etc.)."""
    if hasattr(model, "layers") and isinstance(model.layers, list):
        return model.layers
    inner = getattr(model, "model", None)
    if inner is not None:
        if hasattr(inner, "layers") and isinstance(inner.layers, list):
            return inner.layers
        lm = getattr(inner, "language_model", None)
        if lm is not None and hasattr(lm, "layers") and isinstance(lm.layers, list):
            return lm.layers
    raise AttributeError(f"Could not locate decoder layers list on model of type {type(model).__name__}")


def fuse_qwen4_gdn_in_proj(
    model: Any,
    *,
    compile_elementwise: bool = True,
) -> dict[str, Any]:
    """Fuse ``in_proj_{qkv,z,a,b}`` into one ``in_proj_fused`` across all ``linear_attn`` layers.

    Deletes the 4 original ``in_proj_*`` modules (``+0 B`` net weight RAM delta), evaluates and
    clears MLX cache every 8 layers to avoid peak-RAM spikes during load, and attaches
    shapeless compiled elementwise helpers when ``compile_elementwise=True`` on GPU
    (auto-disabling cleanly on CPU).
    """
    layers = _resolve_layers(model)
    effective_compile = bool(compile_elementwise) and _is_gpu_default_device()

    fused_layers = 0
    already_fused_layers = 0
    skipped_layers = 0
    deleted_modules = 0
    bytes_before = 0
    bytes_after = 0
    pending_eval: list[Any] = []

    for layer in layers:
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            continue

        n_k = int(gdn.n_k)
        n_v = int(gdn.n_v)
        dk = int(gdn.dk)
        dv = int(gdn.dv)
        key_dim = int(gdn.key_dim)
        value_dim = int(getattr(gdn, "value_dim", n_v * dv))
        conv_dim = int(gdn.conv_dim)
        splits = (conv_dim, conv_dim + value_dim, conv_dim + value_dim + n_v)

        norm_eps = float(getattr(gdn.norm, "eps", 1e-6))
        norm_act = str(getattr(gdn.norm, "activation", "silu"))

        post_conv_fn = (
            get_post_conv_fn(
                key_dim=key_dim,
                n_k=n_k,
                n_v=n_v,
                dk=dk,
                dv=dv,
                use_compile=effective_compile,
            )
            if effective_compile
            else None
        )
        norm_gated_fn = (
            get_rms_norm_gated_fn(
                eps=norm_eps,
                activation=norm_act,
                use_compile=effective_compile,
            )
            if effective_compile
            else None
        )

        if "in_proj_fused" in gdn:
            object.__setattr__(gdn, "_fused_splits", splits)
            object.__setattr__(
                gdn,
                "_gdn_fusion_box",
                _Qwen4GdnFusionBox(
                    splits,
                    post_conv_fn=post_conv_fn,
                    norm_gated_fn=norm_gated_fn,
                    compile_elementwise=effective_compile,
                ),
            )
            _attach_fused_subclass(gdn)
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
        object.__setattr__(gdn, "_fused_splits", splits)
        object.__setattr__(
            gdn,
            "_gdn_fusion_box",
            _Qwen4GdnFusionBox(
                splits,
                post_conv_fn=post_conv_fn,
                norm_gated_fn=norm_gated_fn,
                compile_elementwise=effective_compile,
            ),
        )

        for name in _IN_PROJ_NAMES:
            del gdn[name]
            deleted_modules += 1

        _attach_fused_subclass(gdn)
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
