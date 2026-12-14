"""Native ``Qwen4-35B-A3B`` 1-layer Multi-Token Prediction (MTP) head and convention lock.

Loads the pre-sanitized affine Q4 ``g64`` sidecar ``mtp_q4.safetensors`` (~0.45 GiB, produced
by ``nvspool.qwen4_fast.mtp_fetch``) with ``strict=True``, preserving ``layers.0.mlp.gate``
and 1D norms in BF16 while keeping ``switch_mlp`` (256 experts) and linear projections in Q4 g64.

Implements the exact Qwen4 MTP forward equations:
  1. ``e = fc_embedding(pre_fc_norm_embedding(emb))`` (``[B, S, H]``)
  2. ``h_s = pre_fc_norm_hidden(prev_residual).reshape(B, S, hc, H)`` (``[B, S, 4, H]``)
  3. ``r_in = (fc_hidden(h_s) + e[:, :, None, :]).reshape(B, S, hc * H)`` (``[B, S, 4*H]``)
  4. ``r_mtp = layers[0](r_in, mask=..., conv_mask=None, cache=mtp_cache, ids=ids)``
  5. ``y_mtp = hyper_connection_mixer(r_mtp)`` (``[B, S, H]``)

All ``mlx_lm.models.qwen4_exp`` imports are lazy so this module imports cleanly on older
``mlx-lm`` installations.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import time
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from nvspool.dense.fr_spec import (
    FRSpecLMHead,
    build_fr_spec_permutation,
    load_fr_spec,
    save_fr_spec,
)


def _require_qwen4_exp() -> dict[str, Any]:
    """Lazily import ``mlx_lm.models.qwen4_exp`` primitives with a helpful error message."""
    try:
        from mlx_lm.layers.attention import create_attention_mask
        from mlx_lm.layers.recurrent import create_ssm_mask
        from mlx_lm.models.cache import CacheList, KVCache
        from mlx_lm.models.qwen4_exp.config import ModelArgs as Qwen4ModelArgs
        from mlx_lm.models.qwen4_exp.config import TextArgs as Qwen4TextArgs
        from mlx_lm.models.qwen4_exp.layers import DecoderLayer, GatedResidual, RMSNorm
    except ImportError as exc:
        raise RuntimeError(
            "Qwen4MTPHead requires an mlx-lm build with Qwen4 support "
            "(mlx_lm.models.qwen4_exp, e.g. mlx-lm PR #2140)."
        ) from exc

    return {
        "create_attention_mask": create_attention_mask,
        "create_ssm_mask": create_ssm_mask,
        "CacheList": CacheList,
        "KVCache": KVCache,
        "Qwen4ModelArgs": Qwen4ModelArgs,
        "Qwen4TextArgs": Qwen4TextArgs,
        "DecoderLayer": DecoderLayer,
        "GatedResidual": GatedResidual,
        "RMSNorm": RMSNorm,
    }


def _resolve_mtp_weights_file(weights_path: str | Path) -> Path:
    p = Path(weights_path)
    if p.is_dir():
        for name in ("mtp_q4.safetensors", "mtp.safetensors", "model.safetensors"):
            cand = p / name
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            f"No mtp_q4.safetensors, mtp.safetensors, or model.safetensors found in {p}"
        )
    if not p.is_file():
        raise FileNotFoundError(f"MTP weights file not found: {p}")
    return p


def _coerce_text_args(text_args: Any) -> Any:
    """Convert ``Qwen4TextArgs``, ``Qwen4ModelArgs``, config dict, or ``config.json`` path -> ``Qwen4TextArgs``."""
    q4 = _require_qwen4_exp()
    Qwen4TextArgs = q4["Qwen4TextArgs"]
    Qwen4ModelArgs = q4["Qwen4ModelArgs"]

    if isinstance(text_args, Qwen4TextArgs):
        return text_args
    if isinstance(text_args, Qwen4ModelArgs):
        return text_args.text
    if hasattr(text_args, "text") and isinstance(text_args.text, Qwen4TextArgs):
        return text_args.text
    if isinstance(text_args, (str, Path)):
        p = Path(text_args)
        if p.is_dir():
            p = p / "config.json"
        cfg = json.loads(p.read_text(encoding="utf-8"))
        return _coerce_text_args(cfg)
    if isinstance(text_args, dict):
        if "text_config" in text_args and isinstance(text_args["text_config"], dict):
            return Qwen4TextArgs.from_dict(text_args["text_config"])
        return Qwen4TextArgs.from_dict(text_args)
    raise TypeError(f"Unsupported text_args type: {type(text_args).__name__}")


def _make_mtp_layer_args(text_args: Any) -> Any:
    """Build a lightweight 1-layer full-attention (QSA, no PLE) copy of ``text_args`` for ``mtp.layers.0``."""
    mtp_args = copy.copy(text_args)
    mtp_args.num_hidden_layers = 1
    mtp_args.layer_types = ["full_attention"]
    mtp_args.ple_layer_ids = []
    return mtp_args


def _infer_quant_params(
    weights: dict[str, mx.array],
    hidden_size: int,
    manifest_hint: Optional[dict[str, Any]] = None,
) -> tuple[int, int, str]:
    """Infer ``(bits, group_size, mode)`` from sidecar ``scales``/``weight`` shapes or manifest."""
    if manifest_hint and isinstance(manifest_hint.get("quant"), dict):
        q = manifest_hint["quant"]
        if "bits" in q and "group_size" in q:
            return int(q["bits"]), int(q["group_size"]), str(q.get("mode", "affine"))

    for key in ("fc_embedding", "fc_hidden"):
        s_key = f"{key}.scales"
        w_key = f"{key}.weight"
        if s_key in weights and w_key in weights:
            s_cols = int(weights[s_key].shape[-1])
            w_cols = int(weights[w_key].shape[-1])
            if s_cols > 0 and hidden_size % s_cols == 0:
                group_size = hidden_size // s_cols
                bits = (w_cols * 32) // hidden_size
                return int(bits), int(group_size), "affine"

    return 4, 64, "affine"


class _OrigNormBox:
    """Non-``nn.Module`` holder for original pre-FC norm weights so ``parameters()`` adds 0 extra arrays."""

    __slots__ = ("emb_weight", "hidden_weight")

    def __init__(self, emb_weight: mx.array, hidden_weight: mx.array) -> None:
        self.emb_weight = emb_weight
        self.hidden_weight = hidden_weight


class Qwen4MTPHead(nn.Module):
    """Standalone ``Qwen4-35B-A3B`` 1-layer Multi-Token Prediction (MTP) head."""

    def __init__(
        self,
        text_args: Any,
        weights_path: str | Path | None = None,
        *,
        hidden_norm_group_size: Optional[int | str] = "hidden",
        pre_fc_norm_offset: float = 0.0,
        weights: Optional[dict[str, mx.array]] = None,
        expert_bits: Optional[int] = None,
        expert_group_size: int = 128,
    ) -> None:
        super().__init__()
        q4 = _require_qwen4_exp()
        t_args = _coerce_text_args(text_args)
        mtp_args = _make_mtp_layer_args(t_args)

        self.text_args = t_args
        self.hc = int(t_args.hc_count)
        self.d = int(t_args.hidden_size)
        self.hc_dim = self.hc * self.d
        self.rms_norm_eps = float(t_args.rms_norm_eps)

        if hidden_norm_group_size == "hidden":
            gs: Optional[int] = self.d
        elif hidden_norm_group_size is None:
            gs = None
        else:
            gs = int(hidden_norm_group_size)
        if gs is not None and (gs <= 0 or (self.hc_dim % gs) != 0):
            raise ValueError(
                f"hidden_norm_group_size ({gs}) must divide hc_dim ({self.hc_dim})"
            )
        self.hidden_norm_group_size: Optional[int] = gs
        self.pre_fc_norm_offset: float = 0.0

        RMSNorm = q4["RMSNorm"]
        DecoderLayer = q4["DecoderLayer"]
        GatedResidual = q4["GatedResidual"]

        self.pre_fc_norm_embedding = RMSNorm(self.d, group_size=None, eps=self.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(
            self.hc_dim,
            group_size=self.hidden_norm_group_size,
            eps=self.rms_norm_eps,
        )
        self.fc_embedding = nn.Linear(self.d, self.d, bias=False)
        self.fc_hidden = nn.Linear(self.d, self.d, bias=False)
        self.layers = [DecoderLayer(mtp_args, layer_idx=0)]
        self.hyper_connection_mixer = GatedResidual(mtp_args, use_combine=False)

        manifest_hint: Optional[dict[str, Any]] = None
        loaded_weights: Optional[dict[str, mx.array]] = None
        if weights is not None:
            loaded_weights = dict(weights)
        elif weights_path is not None:
            w_file = _resolve_mtp_weights_file(weights_path)
            man_file = w_file.parent / "mtp_manifest.json"
            if man_file.is_file():
                try:
                    manifest_hint = json.loads(man_file.read_text(encoding="utf-8"))
                except Exception:
                    manifest_hint = None
            loaded_weights = mx.load(str(w_file))

        if loaded_weights is not None:
            if loaded_weights and all(k.startswith("mtp.") for k in loaded_weights):
                loaded_weights = {k[len("mtp.") :]: v for k, v in loaded_weights.items()}

            if any(k.endswith(".scales") for k in loaded_weights):
                bits, group_size, mode = _infer_quant_params(
                    loaded_weights, self.d, manifest_hint=manifest_hint
                )
                nn.quantize(
                    self,
                    group_size=group_size,
                    bits=bits,
                    mode=mode,
                    class_predicate=lambda p, m: (
                        hasattr(m, "to_quantized") and f"{p}.scales" in loaded_weights
                    ),
                )

            self.load_weights(list(loaded_weights.items()), strict=True)

        orig_emb = mx.array(self.pre_fc_norm_embedding.weight)
        orig_hid = mx.array(self.pre_fc_norm_hidden.weight)
        mx.eval(orig_emb, orig_hid)
        object.__setattr__(self, "_orig_pre_fc_norms", _OrigNormBox(orig_emb, orig_hid))

        if float(pre_fc_norm_offset) != 0.0:
            self.set_convention(
                hidden_norm_group_size=self.hidden_norm_group_size,
                pre_fc_norm_offset=float(pre_fc_norm_offset),
            )

        if expert_bits is not None and int(expert_bits) in (2, 3):
            self._requantize_experts(bits=int(expert_bits), group_size=int(expert_group_size))

        self.eval()
        mx.eval(self.parameters())

    def _requantize_experts(self, *, bits: int, group_size: int = 128) -> None:
        """Re-quantize MTP drafter's 256 routed experts to lower bits (lossless: trunk verifies)."""
        sw = getattr(getattr(self.layers[0], "mlp", None), "switch_mlp", None)
        if sw is None:
            return
        for pname in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(sw, pname, None)
            if proj is None or not hasattr(proj, "weight"):
                continue
            if hasattr(proj, "scales") and hasattr(proj, "bits"):
                w_bf16 = mx.dequantize(
                    proj.weight,
                    proj.scales,
                    getattr(proj, "biases", None),
                    group_size=int(proj.group_size),
                    bits=int(proj.bits),
                    mode=str(getattr(proj, "mode", "affine")),
                )
            else:
                w_bf16 = proj.weight
            q = mx.quantize(w_bf16, group_size=int(group_size), bits=int(bits), mode="affine")
            proj.weight = q[0]
            proj.scales = q[1]
            if len(q) > 2:
                proj.biases = q[2]
            proj.bits = int(bits)
            proj.group_size = int(group_size)
            proj.mode = "affine"
            mx.eval(proj.weight, proj.scales, *( [proj.biases] if len(q) > 2 else [] ))
            del w_bf16
        mx.clear_cache()

    @classmethod
    def from_safetensors(
        cls,
        weights_path: str | Path,
        text_args: Any,
        *,
        hidden_norm_group_size: Optional[int | str] = "hidden",
        pre_fc_norm_offset: float = 0.0,
    ) -> Qwen4MTPHead:
        """Load ``Qwen4MTPHead`` with ``strict=True`` from a ``mtp_q4.safetensors`` file or directory."""
        return cls(
            text_args=text_args,
            weights_path=weights_path,
            hidden_norm_group_size=hidden_norm_group_size,
            pre_fc_norm_offset=pre_fc_norm_offset,
        )

    def set_convention(
        self,
        *,
        hidden_norm_group_size: Optional[int],
        pre_fc_norm_offset: float = 0.0,
    ) -> None:
        """Idempotently update ``pre_fc_norm_hidden.group_size`` and pre-FC norm ``(1+w)`` offset."""
        gs = None if hidden_norm_group_size is None else int(hidden_norm_group_size)
        if gs is not None and (gs <= 0 or (self.hc_dim % gs) != 0):
            raise ValueError(
                f"hidden_norm_group_size ({gs}) must divide hc_dim ({self.hc_dim})"
            )
        off = float(pre_fc_norm_offset)
        box: _OrigNormBox = self._orig_pre_fc_norms

        self.hidden_norm_group_size = gs
        self.pre_fc_norm_hidden.group_size = gs
        self.pre_fc_norm_offset = off

        if off == 0.0:
            self.pre_fc_norm_embedding.weight = mx.array(box.emb_weight)
            self.pre_fc_norm_hidden.weight = mx.array(box.hidden_weight)
        else:
            self.pre_fc_norm_embedding.weight = (
                box.emb_weight.astype(mx.float32) + off
            ).astype(box.emb_weight.dtype)
            self.pre_fc_norm_hidden.weight = (
                box.hidden_weight.astype(mx.float32) + off
            ).astype(box.hidden_weight.dtype)
        mx.eval(self.pre_fc_norm_embedding.weight, self.pre_fc_norm_hidden.weight)

    def make_cache(
        self,
        *,
        kv_bits: Optional[int] = None,
        kv_group_size: int = 64,
        compact_indexer: bool = False,
    ) -> Any:
        """Create QSA ``CacheList(kv_cache, idx_cache)`` for ``mtp.layers[0]``."""
        q4 = _require_qwen4_exp()
        if kv_bits is not None:
            from mlx_lm.models.cache import QuantizedKVCache

            kv_c: Any = QuantizedKVCache(group_size=int(kv_group_size), bits=int(kv_bits))
        else:
            kv_c = q4["KVCache"]()
        if compact_indexer:
            from nvspool.qwen4_fast.qsa_compact import CompactQSAIndexerCache

            idx_c: Any = CompactQSAIndexerCache(
                compress_ratio=int(getattr(self.text_args, "indexer_compress_ratio", 4))
            )
        else:
            idx_c = q4["KVCache"]()
        return q4["CacheList"](kv_c, idx_c)

    def step(
        self,
        emb: mx.array,
        prev_residual: mx.array,
        mtp_cache: Any = None,
        *,
        ids: Optional[mx.array] = None,
    ) -> tuple[mx.array, mx.array]:
        """Advance MTP by ``S`` steps from ``(emb(x_{t+1}), prev_residual R_t)`` -> ``(r_mtp, y_mtp)``."""
        create_attention_mask = _require_qwen4_exp()["create_attention_mask"]
        B, S, _ = emb.shape
        e = self.fc_embedding(self.pre_fc_norm_embedding(emb))
        h_s = self.pre_fc_norm_hidden(prev_residual).reshape(B, S, self.hc, self.d)
        r_in = (self.fc_hidden(h_s) + e[:, :, None, :]).reshape(B, S, self.hc_dim)

        mask = (
            create_attention_mask(r_in, cache=mtp_cache[0])
            if mtp_cache is not None
            else create_attention_mask(r_in)
        )
        r_mtp = self.layers[0](r_in, mask=mask, conv_mask=None, cache=mtp_cache, ids=ids)
        y_mtp = self.hyper_connection_mixer(r_mtp)
        return r_mtp, y_mtp


def _unwrap_model(runtime_or_model: Any) -> Any:
    if isinstance(runtime_or_model, nn.Module):
        return runtime_or_model
    return getattr(runtime_or_model, "model", runtime_or_model)


def _resolve_inner_text_model(model: Any) -> Any:
    inner = getattr(model, "language_model", model)
    inner = getattr(inner, "model", inner)
    inner = getattr(inner, "language_model", inner)
    return inner


def _fallback_forward_with_residual(
    model: Any,
    ids: mx.array,
    cache: list[Any],
) -> tuple[mx.array, mx.array]:
    q4 = _require_qwen4_exp()
    inner = _resolve_inner_text_model(model)
    h = inner.embed_tokens(ids)
    if cache is None:
        cache = [None] * len(inner.layers)

    first_attn = getattr(inner, "first_attention", None)
    first_lin = getattr(inner, "first_linear", None)
    attn_cache = cache[first_attn] if first_attn is not None else None
    mask = q4["create_attention_mask"](h, cache=attn_cache[0] if attn_cache is not None else None)
    conv_mask = q4["create_ssm_mask"](h, cache=cache[first_lin]) if first_lin is not None else None

    h = mx.tile(h, (1, 1, int(inner.hc)))
    for layer, c in zip(inner.layers, cache, strict=True):
        h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)

    y = inner.hyper_connection_mixer(h)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        lm_head = getattr(getattr(model, "language_model", model), "lm_head")
    logits = lm_head(y)
    return logits, h


def lock_qwen4_mtp_convention(
    runtime: Any,
    mtp: Qwen4MTPHead,
    probe_ids: Sequence[int],
    *,
    min_top1: float = 0.55,
    save_lock_path: Optional[str | Path] = None,
    chunk: int = 512,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Self-verifying convention probe testing ``pre_fc_norm_hidden`` group_size and ``(1+w)`` offset."""
    ids_list = [int(t) for t in probe_ids]
    if len(ids_list) < 3:
        raise ValueError(f"lock_qwen4_mtp_convention requires at least 3 probe_ids; got {len(ids_list)}")

    t0 = time.perf_counter()
    model = _unwrap_model(runtime)
    inner = _resolve_inner_text_model(model)
    lm_head = getattr(model, "lm_head", None) or getattr(
        getattr(model, "language_model", model), "lm_head"
    )
    embed_fn = inner.embed_tokens

    try:
        from nvspool.qwen4_fast.mtp_decode import forward_with_residual as fwd_with_res
    except Exception:
        fwd_with_res = _fallback_forward_with_residual

    cache = runtime.make_cache() if hasattr(runtime, "make_cache") else model.make_cache()
    if hasattr(runtime, "begin_request"):
        runtime.begin_request(len(ids_list))

    seq_in = ids_list[:-1]
    r_chunks: list[mx.array] = []
    trunk_preds: list[int] = []
    pos = 0
    while pos < len(seq_in):
        sl = seq_in[pos : pos + int(chunk)]
        if hasattr(runtime, "begin_chunk") and len(sl) > 1:
            runtime.begin_chunk(pos, len(sl))
        elif hasattr(runtime, "begin_token"):
            runtime.begin_token(pos)
        arr = mx.array([sl], dtype=mx.int32)
        logits_or_arg, r_chunk = fwd_with_res(model, arr, cache)
        preds_c = mx.argmax(logits_or_arg[0], axis=-1) if logits_or_arg.ndim == 3 else logits_or_arg[0]
        mx.eval(preds_c, r_chunk)
        trunk_preds.extend(int(x) for x in preds_c.tolist())
        r_chunks.append(r_chunk)
        if hasattr(runtime, "end_token") and len(sl) == 1:
            runtime.end_token()
        pos += len(sl)

    if hasattr(runtime, "end_request"):
        try:
            runtime.end_request()
        except Exception:
            pass
    del cache
    mx.clear_cache()

    r_all = r_chunks[0] if len(r_chunks) == 1 else mx.concatenate(r_chunks, axis=1)
    r_mtp_in = r_all[:, :-1, :]
    shifted_ids = mx.array([ids_list[1:-1]], dtype=mx.int32)
    emb_in = embed_fn(shifted_ids)
    mx.eval(r_mtp_in, emb_in)

    gold_trunk = trunk_preds[1:]
    gold_input = ids_list[2:]
    n_pos = len(gold_trunk)

    trials: list[dict[str, Any]] = []
    best_trial: Optional[dict[str, Any]] = None

    for gs in (None, mtp.d):
        for off in (0.0, -1.0, 1.0):
            mtp.set_convention(hidden_norm_group_size=gs, pre_fc_norm_offset=off)
            m_cache = mtp.make_cache()
            _, y_mtp = mtp.step(emb_in, r_mtp_in, m_cache, ids=shifted_ids)
            if hasattr(lm_head, "full_argmax"):
                mtp_preds_mx = lm_head.full_argmax(y_mtp)[0]
            else:
                mtp_preds_mx = mx.argmax(lm_head(y_mtp)[0], axis=-1)
            mx.eval(mtp_preds_mx)
            preds_list = [int(x) for x in mtp_preds_mx.tolist()]
            del m_cache

            hits_trunk = sum(int(p == g) for p, g in zip(preds_list, gold_trunk))
            hits_input = sum(int(p == g) for p, g in zip(preds_list, gold_input))
            top1_trunk = hits_trunk / max(1, n_pos)
            top1_input = hits_input / max(1, n_pos)

            rec = {
                "hidden_norm_group_size": gs,
                "pre_fc_norm_offset": off,
                "top1_vs_trunk": round(top1_trunk, 6),
                "top1_vs_input": round(top1_input, 6),
                "hits_trunk": hits_trunk,
                "hits_input": hits_input,
                "positions": n_pos,
            }
            trials.append(rec)
            if best_trial is None or (
                rec["top1_vs_trunk"] > best_trial["top1_vs_trunk"]
                or (
                    rec["top1_vs_trunk"] == best_trial["top1_vs_trunk"]
                    and abs(off) < abs(best_trial["pre_fc_norm_offset"])
                )
            ):
                best_trial = rec

    assert best_trial is not None
    mtp.set_convention(
        hidden_norm_group_size=best_trial["hidden_norm_group_size"],
        pre_fc_norm_offset=best_trial["pre_fc_norm_offset"],
    )
    mx.clear_cache()

    best_top1 = float(best_trial["top1_vs_trunk"])
    passed = best_top1 >= float(min_top1)
    result: dict[str, Any] = {
        "best_top1": best_top1,
        "best_top1_vs_input": float(best_trial["top1_vs_input"]),
        "hidden_norm_group_size": best_trial["hidden_norm_group_size"],
        "pre_fc_norm_offset": best_trial["pre_fc_norm_offset"],
        "min_top1": float(min_top1),
        "positions": n_pos,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "trials": trials,
        "passed": passed,
    }

    if save_lock_path is not None:
        lp = Path(save_lock_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        if lp.is_file():
            try:
                existing = json.loads(lp.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    existing["convention_lock"] = result
                    payload = existing
                else:
                    payload = result
            except Exception:
                payload = result
        else:
            payload = result
        tmp = lp.with_suffix(lp.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, lp)

    if raise_on_fail and not passed:
        raise RuntimeError(
            f"MTP convention probe failed: best 1-step top-1 agreement {best_top1:.4f} < {min_top1:.4f} "
            f"(trials={trials})"
        )
    return result


def attach_qwen4_fr_spec(
    runtime_or_model: Any,
    *,
    tokenizer: Any = None,
    fr_spec_path: Optional[str | Path] = None,
    shortlist_size: int = 32768,
    cal_token_ids: Sequence[int] = (),
    tokenizer_json_path: Optional[str | Path] = None,
) -> FRSpecLMHead:
    """Attach optional Prompt-Dynamic BPE ``FRSpecLMHead`` reusing ``nvspool.dense.fr_spec``."""
    model = _unwrap_model(runtime_or_model)
    tok = tokenizer if tokenizer is not None else getattr(runtime_or_model, "tokenizer", None)

    lm_head = getattr(model, "lm_head", None)
    lm_owner = model
    if lm_head is None and hasattr(model, "language_model"):
        lm_owner = model.language_model
        lm_head = getattr(lm_owner, "lm_head", None)
    if lm_head is None:
        raise AttributeError(f"Could not locate `lm_head` on {type(model).__name__}")

    if isinstance(lm_head, FRSpecLMHead):
        return lm_head

    vocab_size = int(lm_head.weight.shape[0])
    eff_shortlist = min(max(1, int(shortlist_size)), vocab_size)

    tok_json = Path(tokenizer_json_path) if tokenizer_json_path is not None else None
    if tok_json is None:
        root = getattr(runtime_or_model, "root", None)
        if root is not None:
            cand = Path(root) / "tokenizer.json"
            if cand.is_file():
                tok_json = cand

    target_p = Path(fr_spec_path) if fr_spec_path is not None else None
    if target_p is not None and target_p.is_file():
        perm = load_fr_spec(target_p)
    else:
        perm = build_fr_spec_permutation(
            tok,
            cal_token_ids,
            vocab_size=vocab_size,
            shortlist_size=eff_shortlist,
            tokenizer_json_path=tok_json,
        )
        if target_p is not None:
            save_fr_spec(perm, target_p)

    fr_head = FRSpecLMHead(lm_head, perm)
    lm_owner.lm_head = fr_head
    return fr_head
