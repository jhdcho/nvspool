"""1-sync Fixed-Depth Lazy-Catchup MTP Speculative Decode Engine for ``qwen4-35b``.

Provides:
- ``forward_with_residual(model, ids, cache, *, return_argmax_only=False)``:
  Single-pass ``Qwen4ExpModel`` trunk forward capturing pre-mixer 4-stream residual
  ``R_t [B, S, hc*H]`` with zero duplicate trunk compute.
- ``apply_repetition_penalty``, ``top_p_probs``, ``sample_from_logits``:
  Fast O(V) top-p nucleus filtering and repetition/presence penalty helpers for
  lossless Leviathan/Chen speculative rejection sampling and non-MTP parity.
- ``qwen4_mtp_prefill_with_sync(...)``:
  Chunked streaming prefill keeping ``mtp_cache`` synchronized across prompt chunks using
  only ``[1, 1, hc*H]`` carry RAM.
- ``qwen4_mtp_draft_and_verify_step(...)``:
  1-sync per draft step, lazy ``pending_mtp_catchup`` fusion into Step 0, Fixed ``D=5``
  default (``adaptive_depth=False``), async ``Qwen4ReplaySSM`` rollback, and exact
  lossless speculative rejection sampling when ``temperature > 0.0`` (preserving the
  zero-overhead greedy ``argmax`` fast path when ``temperature <= 0.0``).
- ``qwen4_mtp_decode_loop(...)``:
  Full greedy or stochastic speculative decode loop with clean ``wait_rollback()`` teardown.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import numpy as np

from nvspool.qwen4_fast.replay_ssm import Qwen4ReplaySSM, _cache_offset

_MASK_OPS: Optional[tuple[Any, Any]] = None
_TOP_P_FAST_K: int = 1024


def _get_mask_ops() -> tuple[Any, Any]:
    global _MASK_OPS
    if _MASK_OPS is None:
        try:
            from mlx_lm.layers.attention import create_attention_mask
            from mlx_lm.layers.recurrent import create_ssm_mask
        except ImportError:
            from mlx_lm.models.base import create_attention_mask, create_ssm_mask
        _MASK_OPS = (create_attention_mask, create_ssm_mask)
    return _MASK_OPS


def apply_repetition_penalty(
    logits_1d: np.ndarray,
    recent_tokens: Optional[Sequence[int]],
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
) -> np.ndarray:
    """Apply Keskar repetition penalty (>1.0) and/or additive presence penalty to 1D fp32 logits."""
    rep = float(repetition_penalty)
    pres = float(presence_penalty)
    if not recent_tokens or (rep <= 1.0 and pres == 0.0):
        return np.asarray(logits_1d, dtype=np.float32)

    z = np.array(logits_1d, dtype=np.float32, copy=True)
    vocab = z.shape[0]
    u_ids = np.unique(np.asarray(recent_tokens, dtype=np.int64))
    u_ids = u_ids[(u_ids >= 0) & (u_ids < vocab)]
    if u_ids.size == 0:
        return z

    vals = z[u_ids]
    if rep > 1.0:
        vals = np.where(vals > 0.0, vals / rep, vals * rep)
    if pres != 0.0:
        vals = vals - pres
    z[u_ids] = vals
    return z


def top_p_probs(
    logits_1d: np.ndarray,
    temperature: float,
    top_p: float = 1.0,
) -> np.ndarray:
    """Compute exact ``top_p``-filtered softmax probability vector in ``float32``.

    Uses an O(V) ``argpartition`` fast path over the top 1024 tokens whenever their
    cumulative mass reaches ``top_p``, falling back to full exact sort for flat distributions.
    """
    z = np.nan_to_num(
        np.asarray(logits_1d, dtype=np.float32),
        nan=-1e9,
        posinf=1e4,
        neginf=-1e9,
    )
    vocab = z.shape[0]
    temp = float(temperature)
    p_cut = float(top_p)

    if temp <= 0.0 or p_cut <= 0.0:
        out = np.zeros(vocab, dtype=np.float32)
        out[int(np.argmax(z))] = 1.0
        return out

    scaled = (z - float(np.max(z))) / max(temp, 1e-6)
    probs = np.exp(np.maximum(scaled, -88.0), dtype=np.float32)
    total = float(probs.sum(dtype=np.float64))
    if not np.isfinite(total) or total <= 0.0:
        out = np.zeros(vocab, dtype=np.float32)
        out[int(np.argmax(z))] = 1.0
        return out
    probs = (probs / total).astype(np.float32, copy=False)

    if p_cut >= 1.0:
        return probs

    k_fast = min(_TOP_P_FAST_K, vocab)
    if k_fast < vocab:
        part_idx = np.argpartition(probs, -k_fast)[-k_fast:]
        part_vals = probs[part_idx]
        if float(part_vals.sum(dtype=np.float64)) >= p_cut:
            order = np.argsort(-part_vals, kind="mergesort")
            sorted_idx = part_idx[order]
            sorted_vals = part_vals[order]
            csum = np.cumsum(sorted_vals, dtype=np.float64)
            cut = int(np.searchsorted(csum, p_cut, side="left"))
            keep = min(cut + 1, sorted_idx.shape[0])
            keep_ids = sorted_idx[:keep]
            keep_vals = sorted_vals[:keep]
            keep_sum = float(keep_vals.sum(dtype=np.float64))
            filtered = np.zeros(vocab, dtype=np.float32)
            filtered[keep_ids] = (keep_vals / max(keep_sum, 1e-12)).astype(np.float32)
            return filtered

    order = np.argsort(-probs, kind="mergesort")
    sorted_vals = probs[order]
    csum = np.cumsum(sorted_vals, dtype=np.float64)
    cut = int(np.searchsorted(csum, p_cut, side="left"))
    keep = min(cut + 1, vocab)
    keep_ids = order[:keep]
    keep_vals = sorted_vals[:keep]
    keep_sum = float(keep_vals.sum(dtype=np.float64))
    filtered = np.zeros(vocab, dtype=np.float32)
    filtered[keep_ids] = (keep_vals / max(keep_sum, 1e-12)).astype(np.float32)
    return filtered


def _sample_categorical(probs: np.ndarray, rng: np.random.Generator) -> int:
    cdf = np.cumsum(probs, dtype=np.float64)
    total = float(cdf[-1])
    if not np.isfinite(total) or total <= 0.0:
        return int(np.argmax(probs))
    u = float(rng.random()) * total
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, probs.shape[0] - 1)


def sample_from_logits(
    logits_1d: mx.array | np.ndarray,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    recent_tokens: Optional[Sequence[int]] = None,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Sample (or greedy-select when ``temperature <= 0``) one token ID from 1D logits."""
    if isinstance(logits_1d, mx.array):
        z_mx = logits_1d.reshape(-1).astype(mx.float32)
        mx.eval(z_mx)
        z_np = np.asarray(z_mx, dtype=np.float32)
    else:
        z_np = np.asarray(logits_1d, dtype=np.float32).reshape(-1)

    z_pen = apply_repetition_penalty(
        z_np,
        recent_tokens,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
    )
    if float(temperature) <= 0.0:
        return int(np.argmax(z_pen))
    gen = rng if rng is not None else np.random.default_rng()
    probs = top_p_probs(z_pen, temperature=float(temperature), top_p=float(top_p))
    return _sample_categorical(probs, gen)


def _resolve_inner_model(model: Any) -> Any:
    """Resolve ``Qwen4ExpModel`` inner trunk from a ``qwen4_exp.model.Model`` wrapper."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers") and hasattr(inner, "hyper_connection_mixer"):
        return inner
    if hasattr(model, "layers") and hasattr(model, "hyper_connection_mixer"):
        return model
    lm = getattr(model, "language_model", None)
    if lm is not None:
        lm_inner = getattr(lm, "model", lm)
        if hasattr(lm_inner, "layers") and hasattr(lm_inner, "hyper_connection_mixer"):
            return lm_inner
    raise AttributeError(
        f"Could not locate Qwen4ExpModel trunk on model of type {type(model).__name__}"
    )


def _resolve_lm_head(model: Any, inner: Any) -> tuple[Any, bool]:
    args = getattr(model, "args", None)
    text_args = getattr(args, "text", args) if args is not None else None
    is_tied = bool(getattr(text_args, "tie_word_embeddings", False))
    if is_tied or not hasattr(model, "lm_head"):
        return inner.embed_tokens, True
    return model.lm_head, False


def forward_with_residual(
    model: Any,
    ids: mx.array,
    cache: list[Any] | None = None,
    *,
    return_argmax_only: bool = False,
    compute_logits: bool = True,
    logits_last_only: bool = False,
) -> tuple[Optional[mx.array], mx.array]:
    """Run ``qwen4_exp`` trunk once and return ``(logits_or_argmax_or_None, R_t)``.

    During multi-chunk prompt prefill, callers pass ``compute_logits=is_last_chunk`` and
    ``logits_last_only=True`` to skip intermediate-chunk ``hyper_connection_mixer`` +
    ``lm_head`` projections (saving ``[1, chunk, vocab]`` bandwidth and memory per chunk).
    """
    create_attention_mask, create_ssm_mask = _get_mask_ops()
    inner = _resolve_inner_model(model)
    h = inner.embed_tokens(ids)
    if cache is None:
        cache = [None] * len(inner.layers)

    attn_cache = cache[inner.first_attention]
    mask = create_attention_mask(
        h, cache=attn_cache[0] if attn_cache is not None else None
    )
    conv_mask = create_ssm_mask(h, cache=cache[inner.first_linear])

    h = mx.tile(h, (1, 1, inner.hc))
    for layer, c in zip(inner.layers, cache, strict=True):
        h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)

    r_t = h
    if not compute_logits:
        return None, r_t

    r_for_head = r_t[:, -1:, :] if logits_last_only else r_t
    y = inner.hyper_connection_mixer(r_for_head)

    lm_head, is_tied = _resolve_lm_head(model, inner)
    if is_tied:
        logits = lm_head.as_linear(y)
        out = mx.argmax(logits, axis=-1) if return_argmax_only else logits
        return out, r_t

    if return_argmax_only:
        if hasattr(lm_head, "full_argmax"):
            return lm_head.full_argmax(y), r_t
        return mx.argmax(lm_head(y), axis=-1), r_t
    return lm_head(y), r_t


def _draft_token_and_prob_mx(
    lm_head_or_frspec: Any,
    y_mtp: mx.array,
    *,
    return_prob: bool,
) -> tuple[mx.array, Optional[mx.array]]:
    """Compute lazy ``(tok_id_mx, p_max_mx | None)`` with zero ``mx.eval`` inside."""
    if hasattr(lm_head_or_frspec, "draft_argmax_mx"):
        if return_prob:
            tok_mx, prob_mx = lm_head_or_frspec.draft_argmax_mx(y_mtp, return_prob=True)
            return tok_mx, prob_mx
        return lm_head_or_frspec.draft_argmax_mx(y_mtp, return_prob=False), None
    if hasattr(lm_head_or_frspec, "draft_argmax") and not return_prob:
        return mx.array(int(lm_head_or_frspec.draft_argmax(y_mtp)), dtype=mx.int32), None

    logits_d = lm_head_or_frspec(y_mtp)
    last_z = logits_d[0, -1]
    tok_mx = mx.argmax(last_z, axis=-1)
    if not return_prob:
        return tok_mx, None
    z_f32 = last_z.astype(mx.float32)
    z_max = mx.max(z_f32, axis=-1)
    p_max = mx.exp(z_max - mx.logsumexp(z_f32, axis=-1))
    return tok_mx, p_max


def _draft_sample_probs(
    lm_head_or_frspec: Any,
    y_mtp: mx.array,
    *,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    presence_penalty: float,
    recent_tokens: Optional[Sequence[int]],
    rng: np.random.Generator,
) -> tuple[int, float, np.ndarray]:
    """Sample one draft token and return ``(d_tok, p_conf, q_full_fp32)`` for rejection sampling."""
    if hasattr(lm_head_or_frspec, "draft_logits_effective") and hasattr(
        lm_head_or_frspec, "_tables"
    ):
        t = lm_head_or_frspec._tables
        z_eff_mx = lm_head_or_frspec.draft_logits_effective(y_mtp).reshape(-1).astype(mx.float32)
        mx.eval(z_eff_mx)
        z_eff = np.asarray(z_eff_mx, dtype=np.float32)
        id_map_mx = t.eff_id_map_mx if t.eff_id_map_mx is not None else t.short_id_map_mx
        id_map = np.asarray(id_map_mx, dtype=np.int32)
        vocab_size = int(getattr(lm_head_or_frspec, "vocab_size", 0) or t.perm_to_orig_mx.shape[0])

        if recent_tokens and (repetition_penalty > 1.0 or presence_penalty != 0.0):
            recent_set = set(int(x) for x in recent_tokens)
            local_hits = [i for i, orig_id in enumerate(id_map.tolist()) if orig_id in recent_set]
            if local_hits:
                z_eff = apply_repetition_penalty(
                    z_eff,
                    local_hits,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                )

        if float(temperature) <= 0.0:
            local_idx = int(np.argmax(z_eff))
            d_tok = int(id_map[local_idx])
            q_full = np.zeros(vocab_size, dtype=np.float32)
            q_full[d_tok] = 1.0
            return d_tok, 1.0, q_full

        q_sub = top_p_probs(z_eff, temperature=float(temperature), top_p=float(top_p))
        local_idx = _sample_categorical(q_sub, rng)
        d_tok = int(id_map[local_idx])
        p_conf = float(q_sub[local_idx])
        q_full = np.zeros(vocab_size, dtype=np.float32)
        q_full[id_map] = q_sub
        return d_tok, p_conf, q_full

    z_mx = lm_head_or_frspec(y_mtp)[0, -1].astype(mx.float32)
    mx.eval(z_mx)
    z_np = apply_repetition_penalty(
        np.asarray(z_mx, dtype=np.float32),
        recent_tokens,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
    )
    if float(temperature) <= 0.0:
        d_tok = int(np.argmax(z_np))
        q_full = np.zeros(z_np.shape[0], dtype=np.float32)
        q_full[d_tok] = 1.0
        return d_tok, 1.0, q_full

    q_full = top_p_probs(z_np, temperature=float(temperature), top_p=float(top_p))
    d_tok = _sample_categorical(q_full, rng)
    p_conf = float(q_full[d_tok])
    return d_tok, p_conf, q_full


def qwen4_mtp_prefill_with_sync(
    model: Any,
    mtp: Any,
    token_ids: Sequence[int],
    cache: list[Any],
    mtp_cache: Any,
    *,
    chunk: int = 512,
    pos0: int = 0,
    embed_fn: Optional[Callable[[mx.array], mx.array]] = None,
    begin_chunk_fn: Optional[Callable[[int, int], None]] = None,
    end_chunk_fn: Optional[Callable[[int, int], None]] = None,
    return_logits: bool = False,
) -> tuple[int, mx.array, dict[str, Any]]:
    """Chunked prefill keeping ``mtp_cache`` synchronized on ``(R_t, embed(x_{t+1}))`` for ``t < T-1``."""
    ids_list = [int(t) for t in token_ids]
    n = len(ids_list)
    if n <= 0:
        raise ValueError("qwen4_mtp_prefill_with_sync requires at least 1 token")

    inner = _resolve_inner_model(model)
    if embed_fn is None:
        embed_fn = inner.embed_tokens

    t0 = time.perf_counter()
    carry_r: Optional[mx.array] = None
    last_out: Optional[mx.array] = None
    step = max(1, int(chunk))

    pos = 0
    while pos < n:
        end = min(pos + step, n)
        sl = ids_list[pos:end]
        sl_len = len(sl)
        is_last_chunk = end >= n
        abs_pos = int(pos0) + pos
        ids_mx = mx.array([sl], dtype=mx.int32)

        if begin_chunk_fn is not None:
            begin_chunk_fn(abs_pos, sl_len)
        try:
            out_chunk, r_chunk = forward_with_residual(
                model,
                ids_mx,
                cache,
                return_argmax_only=(not return_logits),
                compute_logits=is_last_chunk,
                logits_last_only=True,
            )
            cache_states = [c.state for c in cache if hasattr(c, "state")]
            if out_chunk is not None:
                mx.eval(out_chunk, r_chunk, cache_states)
            else:
                mx.eval(r_chunk, cache_states)
        finally:
            if end_chunk_fn is not None:
                end_chunk_fn(abs_pos, sl_len)

        if mtp is not None and mtp_cache is not None:
            if carry_r is None:
                if sl_len >= 2:
                    emb_sync = embed_fn(mx.array([sl[1:]], dtype=mx.int32))
                    r_sync = r_chunk[:, :-1, :]
                    r_m, y_m = mtp.step(emb_sync, r_sync, mtp_cache)
                    mx.eval(r_m, y_m)
            else:
                emb_sync = embed_fn(ids_mx)
                r_sync = (
                    mx.concatenate([carry_r, r_chunk[:, :-1, :]], axis=1)
                    if sl_len > 1
                    else carry_r
                )
                r_m, y_m = mtp.step(emb_sync, r_sync, mtp_cache)
                mx.eval(r_m, y_m)

        carry_r = r_chunk[:, -1:, :]
        if out_chunk is not None:
            last_out = out_chunk
        pos = end

    assert carry_r is not None and last_out is not None
    if return_logits:
        first_tok = int(mx.argmax(last_out[0, -1]).item())
    else:
        first_tok = int(last_out[0, -1].item())

    elapsed = time.perf_counter() - t0
    stats: dict[str, Any] = {
        "prompt_tokens": n,
        "prefill_seconds": elapsed,
        "prefill_tok_s": n / max(elapsed, 1e-9),
        "mtp_cache_offset": _cache_offset(mtp_cache),
    }
    if return_logits:
        stats["last_logits"] = last_out[:, -1:, :]
    return first_tok, carry_r, stats


def qwen4_mtp_draft_and_verify_step(
    *,
    last_token: int,
    last_residual: mx.array,
    cache: list[Any],
    mtp_cache: Any,
    mtp: Any,
    replay_ssm: Qwen4ReplaySSM,
    model: Any,
    embed_fn: Optional[Callable[[mx.array], mx.array]] = None,
    lm_head_or_frspec: Optional[Any] = None,
    num_draft: int = 5,
    max_draft_depth: int = 5,
    adaptive_depth: bool = False,
    svip_tau: float = 0.45,
    svip_extend_tau: float = 0.92,
    pending_mtp_catchup: Optional[tuple[mx.array, mx.array]] = None,
    defer_mtp_catchup: bool = True,
    async_rollback: bool = True,
    begin_verify_fn: Optional[Callable[[int], None]] = None,
    end_verify_fn: Optional[Callable[[], None]] = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    recent_tokens: Optional[Sequence[int]] = None,
    rep_window: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    """Run one pipelined Qwen4 MTP speculative draft + trunk verify + ``Qwen4ReplaySSM`` rollback step."""
    inner = _resolve_inner_model(model)
    if embed_fn is None:
        embed_fn = inner.embed_tokens
    if lm_head_or_frspec is None:
        lm_head, is_tied = _resolve_lm_head(model, inner)
        lm_head_or_frspec = lm_head.as_linear if is_tied else lm_head

    d = int(num_draft)
    tok0 = int(last_token)
    temp = float(temperature)
    p_cut = float(top_p)
    rep_pen = float(repetition_penalty)
    pres_pen = float(presence_penalty)
    use_sampling = temp > 0.0
    use_penalties = rep_pen > 1.0 or pres_pen != 0.0
    use_full_logits = use_sampling or use_penalties
    gen_rng: Optional[np.random.Generator] = None
    if use_sampling:
        gen_rng = rng if rng is not None else np.random.default_rng(seed)

    win_len: Optional[int] = max(1, int(rep_window)) if rep_window is not None else None
    base_recent: list[int] = [int(t) for t in recent_tokens] if (use_penalties and recent_tokens) else []
    if use_penalties:
        base_recent.append(tok0)

    def _recent_window(extra: Sequence[int] = ()) -> Optional[list[int]]:
        if not use_penalties:
            return None
        seq = base_recent + list(extra) if extra else base_recent
        if win_len is not None and len(seq) > win_len:
            return seq[-win_len:]
        return seq

    if d <= 0:
        replay_ssm.wait_rollback()
        t_v0 = time.perf_counter()
        if begin_verify_fn is not None:
            begin_verify_fn(1)
        try:
            out_mx, r_trunk = forward_with_residual(
                model,
                mx.array([[tok0]], dtype=mx.int32),
                cache,
                return_argmax_only=(not use_full_logits),
            )
            mx.eval(out_mx, r_trunk)
        finally:
            if end_verify_fn is not None:
                end_verify_fn()
        verify_s = time.perf_counter() - t_v0
        if not use_full_logits:
            next_tok = int(out_mx[0, 0].item())
        else:
            next_tok = sample_from_logits(
                out_mx[0, 0],
                temperature=temp,
                top_p=p_cut,
                repetition_penalty=rep_pen,
                presence_penalty=pres_pen,
                recent_tokens=_recent_window(),
                rng=gen_rng,
            )
        next_res = r_trunk[:, -1:, :]
        if mtp is not None and mtp_cache is not None:
            emb0 = embed_fn(mx.array([[tok0]], dtype=mx.int32))
            if pending_mtp_catchup is not None:
                c_emb, c_r = pending_mtp_catchup
                emb_in = mx.concatenate([c_emb, emb0], axis=1)
                r_in = mx.concatenate([c_r, last_residual], axis=1)
            else:
                emb_in, r_in = emb0, last_residual
            r_m, y_m = mtp.step(emb_in, r_in, mtp_cache)
            mx.eval(r_m, y_m)
        return {
            "accepted_tokens": [next_tok],
            "next_tok": next_tok,
            "last_residual": next_res,
            "pending_mtp_catchup": None,
            "drafted": 0,
            "accepted_draft": 0,
            "emitted": 1,
            "mtp_draft_seconds": 0.0,
            "verify_seconds": verify_s,
            "rollback_seconds": 0.0,
        }

    t_d0 = time.perf_counter()
    anchor_mtp_off = _cache_offset(mtp_cache)
    catchup_len = int(pending_mtp_catchup[0].shape[1]) if pending_mtp_catchup is not None else 0
    draft_limit = max(d, int(max_draft_depth)) if adaptive_depth else d

    draft_tokens: list[int] = []
    draft_q_vecs: list[np.ndarray] = []
    tok_in = tok0
    r_in = last_residual

    for step_idx in range(draft_limit):
        tok_mx_in = mx.array([[tok_in]], dtype=mx.int32)
        emb = embed_fn(tok_mx_in)
        if step_idx == 0 and pending_mtp_catchup is not None:
            c_emb, c_r = pending_mtp_catchup
            emb_step = mx.concatenate([c_emb, emb], axis=1)
            r_step = mx.concatenate([c_r, r_in], axis=1)
            r_mtp_all, y_mtp_all = mtp.step(emb_step, r_step, mtp_cache)
            r_mtp = r_mtp_all[:, -1:, :]
            y_mtp = y_mtp_all[:, -1:, :]
        else:
            r_mtp, y_mtp = mtp.step(emb, r_in, mtp_cache, ids=tok_mx_in)

        if not use_full_logits:
            tok_mx, prob_mx = _draft_token_and_prob_mx(
                lm_head_or_frspec, y_mtp, return_prob=bool(adaptive_depth)
            )
            if prob_mx is not None:
                mx.eval(tok_mx, prob_mx)
                d_tok = int(tok_mx.item())
                p_max = float(prob_mx.item())
            else:
                mx.eval(tok_mx)
                d_tok = int(tok_mx.item())
                p_max = 1.0
        else:
            step_recent = _recent_window(draft_tokens)
            d_tok, p_max, q_vec = _draft_sample_probs(
                lm_head_or_frspec,
                y_mtp,
                temperature=temp,
                top_p=p_cut,
                repetition_penalty=rep_pen,
                presence_penalty=pres_pen,
                recent_tokens=step_recent,
                rng=gen_rng if gen_rng is not None else np.random.default_rng(),
            )
            draft_q_vecs.append(q_vec)

        draft_tokens.append(d_tok)
        tok_in = d_tok
        r_in = r_mtp

        if adaptive_depth:
            if step_idx >= 1 and p_max < float(svip_tau):
                break
            if (step_idx + 1) >= d and p_max < float(svip_extend_tau):
                break

    actual_d = len(draft_tokens)
    draft_s = time.perf_counter() - t_d0

    replay_ssm.wait_rollback()
    replay_ssm.snapshot(cache, mtp_cache=None)

    verify_tokens = [tok0, *draft_tokens]
    total_verified = len(verify_tokens)
    t_v0 = time.perf_counter()
    if begin_verify_fn is not None:
        begin_verify_fn(total_verified)
    try:
        out_mx, r_trunk = forward_with_residual(
            model,
            mx.array([verify_tokens], dtype=mx.int32),
            cache,
            return_argmax_only=(not use_full_logits),
        )
        mx.eval(out_mx, r_trunk)
    finally:
        if end_verify_fn is not None:
            end_verify_fn()
    verify_s = time.perf_counter() - t_v0

    if not use_full_logits:
        target_preds = [int(x) for x in out_mx[0].tolist()]
        n_match = 0
        for j in range(actual_d):
            if draft_tokens[j] == target_preds[j]:
                n_match += 1
            else:
                break
        next_tok = int(target_preds[n_match])
    else:
        z_target_all = np.asarray(out_mx[0].astype(mx.float32), dtype=np.float32)
        if not use_sampling:
            n_match = 0
            next_tok = -1
            for j in range(actual_d):
                z_j = apply_repetition_penalty(
                    z_target_all[j],
                    _recent_window(draft_tokens[:j]) or (),
                    repetition_penalty=rep_pen,
                    presence_penalty=pres_pen,
                )
                t_pred = int(np.argmax(z_j))
                if draft_tokens[j] == t_pred:
                    n_match += 1
                else:
                    next_tok = t_pred
                    break
            if next_tok < 0:
                z_bonus = apply_repetition_penalty(
                    z_target_all[actual_d],
                    _recent_window(draft_tokens) or (),
                    repetition_penalty=rep_pen,
                    presence_penalty=pres_pen,
                )
                next_tok = int(np.argmax(z_bonus))
        else:
            assert gen_rng is not None
            n_match = 0
            next_tok = -1
            for j in range(actual_d):
                z_j = (
                    apply_repetition_penalty(
                        z_target_all[j],
                        _recent_window(draft_tokens[:j]) or (),
                        repetition_penalty=rep_pen,
                        presence_penalty=pres_pen,
                    )
                    if use_penalties
                    else z_target_all[j]
                )
                p_j = top_p_probs(z_j, temperature=temp, top_p=p_cut)
                q_j = draft_q_vecs[j]
                d_j = draft_tokens[j]
                p_d = float(p_j[d_j])
                q_d = float(q_j[d_j])

                if p_d >= q_d or float(gen_rng.random()) < (p_d / max(q_d, 1e-12)):
                    n_match += 1
                else:
                    residual = np.maximum(0.0, p_j - q_j)
                    res_sum = float(residual.sum(dtype=np.float64))
                    if res_sum > 1e-12 and np.isfinite(res_sum):
                        next_tok = _sample_categorical(
                            (residual / res_sum).astype(np.float32, copy=False),
                            gen_rng,
                        )
                    else:
                        next_tok = _sample_categorical(p_j, gen_rng)
                    break

            if next_tok < 0:
                z_bonus = (
                    apply_repetition_penalty(
                        z_target_all[actual_d],
                        _recent_window(draft_tokens) or (),
                        repetition_penalty=rep_pen,
                        presence_penalty=pres_pen,
                    )
                    if use_penalties
                    else z_target_all[actual_d]
                )
                p_bonus = top_p_probs(z_bonus, temperature=temp, top_p=p_cut)
                next_tok = _sample_categorical(p_bonus, gen_rng)

    emitted_tokens = draft_tokens[:n_match] + [next_tok]
    next_residual = r_trunk[:, n_match : n_match + 1, :]

    t_rb0 = time.perf_counter()
    accepted_in_cache = n_match + 1
    if async_rollback:
        replay_ssm.rollback_async(
            cache,
            accepted_count=accepted_in_cache,
            total_verified=total_verified,
            mtp_cache=None,
        )
    else:
        replay_ssm.rollback(
            cache,
            accepted_count=accepted_in_cache,
            total_verified=total_verified,
            mtp_cache=None,
        )

    next_pending_catchup: Optional[tuple[mx.array, mx.array]] = None
    if mtp_cache is not None:
        keep_off = anchor_mtp_off + catchup_len + 1
        trim_mtp = _cache_offset(mtp_cache) - keep_off
        if trim_mtp > 0:
            mtp_cache.trim(trim_mtp)
        if n_match > 0:
            acc_embs = embed_fn(mx.array([draft_tokens[:n_match]], dtype=mx.int32))
            acc_r = r_trunk[:, :n_match, :]
            if defer_mtp_catchup:
                next_pending_catchup = (acc_embs, acc_r)
            else:
                r_m, y_m = mtp.step(acc_embs, acc_r, mtp_cache)
                mx.eval(r_m, y_m)
    rollback_s = time.perf_counter() - t_rb0

    return {
        "accepted_tokens": emitted_tokens,
        "next_tok": next_tok,
        "last_residual": next_residual,
        "pending_mtp_catchup": next_pending_catchup,
        "drafted": actual_d,
        "accepted_draft": n_match,
        "emitted": len(emitted_tokens),
        "mtp_draft_seconds": draft_s,
        "verify_seconds": verify_s,
        "rollback_seconds": rollback_s,
    }


def qwen4_mtp_decode_loop(
    *,
    first_token: int,
    last_residual: mx.array,
    cache: list[Any],
    mtp_cache: Any,
    mtp: Any,
    replay_ssm: Qwen4ReplaySSM,
    model: Any,
    max_new: int,
    eos_ids: Optional[set[int]] = None,
    embed_fn: Optional[Callable[[mx.array], mx.array]] = None,
    lm_head_or_frspec: Optional[Any] = None,
    num_draft: int = 5,
    max_draft_depth: int = 5,
    adaptive_depth: bool = False,
    svip_tau: float = 0.45,
    svip_extend_tau: float = 0.92,
    defer_mtp_catchup: bool = True,
    async_rollback: bool = True,
    begin_verify_fn: Optional[Callable[[int], None]] = None,
    end_verify_fn: Optional[Callable[[], None]] = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    repetition_context_size: int = 128,
    prompt_tokens: Optional[Sequence[int]] = None,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    """Full greedy or stochastic speculative decode loop returning token IDs and MTP telemetry."""
    eos = set(eos_ids) if eos_ids else set()
    limit = int(max_new)
    out_ids: list[int] = []
    temp = float(temperature)
    gen_rng: Optional[np.random.Generator] = (
        (rng if rng is not None else np.random.default_rng(seed)) if temp > 0.0 else None
    )
    use_penalties = float(repetition_penalty) > 1.0 or float(presence_penalty) != 0.0
    rep_win = max(1, int(repetition_context_size))
    prompt_tail: list[int] = (
        [int(t) for t in prompt_tokens[-rep_win:]] if (use_penalties and prompt_tokens) else []
    )

    t_dec0 = time.perf_counter()
    cycles = 0
    total_drafted = 0
    total_accepted_draft = 0
    total_draft_s = 0.0
    total_verify_s = 0.0
    total_rollback_s = 0.0

    try:
        if limit <= 0:
            return {
                "token_ids": [],
                "gen_tokens": 0,
                "decode_seconds": 0.0,
                "decode_tok_s": 0.0,
                "mean_accepted_length": 0.0,
                "cycles": 0,
                "total_drafted": 0,
                "total_accepted_draft": 0,
                "mtp_step_ms": 0.0,
                "verify_ms": 0.0,
                "rollback_ms": 0.0,
            }

        tok = int(first_token)
        if tok in eos:
            return {
                "token_ids": [],
                "gen_tokens": 0,
                "decode_seconds": time.perf_counter() - t_dec0,
                "decode_tok_s": 0.0,
                "mean_accepted_length": 0.0,
                "cycles": 0,
                "total_drafted": 0,
                "total_accepted_draft": 0,
                "mtp_step_ms": 0.0,
                "verify_ms": 0.0,
                "rollback_ms": 0.0,
            }

        out_ids.append(tok)
        res = last_residual
        pending_catchup: Optional[tuple[mx.array, mx.array]] = None

        while len(out_ids) < limit:
            remaining = limit - len(out_ids)
            step_d = min(int(num_draft), max(0, remaining - 1))
            step_max_d = min(int(max_draft_depth), max(0, remaining - 1))

            recent_slice: Optional[list[int]] = None
            if use_penalties:
                hist = prompt_tail + out_ids[:-1]
                recent_slice = hist[-rep_win:] if len(hist) > rep_win else hist

            step_out = qwen4_mtp_draft_and_verify_step(
                last_token=tok,
                last_residual=res,
                cache=cache,
                mtp_cache=mtp_cache,
                mtp=mtp,
                replay_ssm=replay_ssm,
                model=model,
                embed_fn=embed_fn,
                lm_head_or_frspec=lm_head_or_frspec,
                num_draft=step_d,
                max_draft_depth=step_max_d,
                adaptive_depth=bool(adaptive_depth and step_max_d >= 2),
                svip_tau=svip_tau,
                svip_extend_tau=svip_extend_tau,
                pending_mtp_catchup=pending_catchup,
                defer_mtp_catchup=defer_mtp_catchup,
                async_rollback=async_rollback,
                begin_verify_fn=begin_verify_fn,
                end_verify_fn=end_verify_fn,
                temperature=temp,
                top_p=float(top_p),
                repetition_penalty=float(repetition_penalty),
                presence_penalty=float(presence_penalty),
                recent_tokens=recent_slice,
                rep_window=rep_win,
                rng=gen_rng,
            )
            cycles += 1
            total_drafted += int(step_out["drafted"])
            total_accepted_draft += int(step_out["accepted_draft"])
            total_draft_s += float(step_out["mtp_draft_seconds"])
            total_verify_s += float(step_out["verify_seconds"])
            total_rollback_s += float(step_out["rollback_seconds"])

            stopped_eos = False
            for t_new in step_out["accepted_tokens"]:
                if t_new in eos:
                    stopped_eos = True
                    break
                out_ids.append(int(t_new))
                if len(out_ids) >= limit:
                    break
            if stopped_eos or len(out_ids) >= limit:
                break

            tok = int(step_out["next_tok"])
            res = step_out["last_residual"]
            pending_catchup = step_out["pending_mtp_catchup"]
    finally:
        replay_ssm.wait_rollback()

    dec_s = time.perf_counter() - t_dec0
    n_gen = len(out_ids)
    mean_al = (total_accepted_draft + cycles) / max(1, cycles) if cycles > 0 else 1.0
    mtp_step_ms = (total_draft_s * 1000.0) / max(1, total_drafted)
    verify_ms = (total_verify_s * 1000.0) / max(1, cycles)
    rollback_ms = (total_rollback_s * 1000.0) / max(1, cycles)

    return {
        "token_ids": out_ids,
        "gen_tokens": n_gen,
        "decode_seconds": dec_s,
        "decode_tok_s": n_gen / max(dec_s, 1e-9),
        "mean_accepted_length": mean_al,
        "cycles": cycles,
        "total_drafted": total_drafted,
        "total_accepted_draft": total_accepted_draft,
        "mtp_draft_seconds": total_draft_s,
        "verify_seconds": total_verify_s,
        "rollback_seconds": total_rollback_s,
        "mtp_step_ms": mtp_step_ms,
        "verify_ms": verify_ms,
        "rollback_ms": rollback_ms,
    }
