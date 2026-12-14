"""Standalone Qwen3.5/3.8 1-layer Multi-Token Prediction (MTP) head and pipelined driver.

Features:
- 1-sync draft loop evaluating only scalar ``(d_tok, p_max)`` per draft step while keeping
  MTP hidden states lazy.
- Lazy ``pending_mtp_catchup`` fusion merging accepted-draft MTP catchup into the next
  cycle's Step 0.
- Overlapped ``ReplaySSM.rollback_async()`` hidden behind MTP drafting, synchronized right
  before backbone verification via ``wait_rollback()``.
- Lossless SVIP adaptive depth (``svip_tau=0.45``, ``svip_extend_tau=0.92``, ``max_draft_depth=7``).

All ``mlx_lm.models.qwen3_5`` imports are lazy so this module imports cleanly on
``mlx-lm == 0.31.3``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.cache import KVCache, QuantizedKVCache

from nvspool.dense.replay_ssm import ReplaySSM

try:
    from mlx_lm.layers.attention import create_attention_mask
except ImportError:
    from mlx_lm.models.base import create_attention_mask


def _import_qwen35_decoder_layer() -> type:
    try:
        from mlx_lm.models.qwen3_5.layers import DecoderLayer

        return DecoderLayer
    except ImportError as exc:
        raise RuntimeError(
            "Qwen35MTPHead requires mlx-lm >= 0.33 (with mlx_lm.models.qwen3_5 / PR #2140)."
        ) from exc


def _resolve_mtp_weights_file(weights_path: str | Path) -> Path:
    p = Path(weights_path)
    if p.is_dir():
        for name in ("mtp.safetensors", "model.safetensors"):
            cand = p / name
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"No mtp.safetensors or model.safetensors found in {p}")
    if not p.is_file():
        raise FileNotFoundError(f"MTP weights file not found: {p}")
    return p


class Qwen35MTPHead(nn.Module):
    """Standalone Qwen3.5/3.8 1-layer Multi-Token Prediction (MTP) head."""

    def __init__(
        self,
        text_args: Any,
        weights_path: str | Path,
        *,
        emb_first: bool = True,
        use_post_norm: bool = True,
    ) -> None:
        super().__init__()
        decoder_layer_cls = _import_qwen35_decoder_layer()

        self.hidden_size = int(text_args.hidden_size)
        self.emb_first = bool(emb_first)
        self.use_post_norm = bool(use_post_norm)

        weights_file = _resolve_mtp_weights_file(weights_path)
        weights = mx.load(str(weights_file))
        if weights and all(k.startswith("mtp.") for k in weights):
            weights = {k.removeprefix("mtp."): v for k, v in weights.items()}

        self.pre_fc_norm_embedding = nn.RMSNorm(text_args.hidden_size, eps=text_args.rms_norm_eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(text_args.hidden_size, eps=text_args.rms_norm_eps)

        # Single full-attention DecoderLayer: layer_idx = full_attention_interval - 1 => is_linear == False
        fa_idx = max(0, int(text_args.full_attention_interval) - 1)
        layer = decoder_layer_cls(text_args, layer_idx=fa_idx)

        if "fc.scales" in weights:
            in_dim = text_args.hidden_size * 2
            fc_scales_last = int(weights["fc.scales"].shape[-1])
            fc_weight_last = int(weights["fc.weight"].shape[-1])
            group_size = in_dim // fc_scales_last
            bits = (fc_weight_last * 32) // in_dim
            self.fc = nn.QuantizedLinear(
                in_dim,
                text_args.hidden_size,
                bias=False,
                group_size=group_size,
                bits=bits,
                mode="affine",
            )
            nn.quantize(layer, group_size=group_size, bits=bits, mode="affine")
        else:
            self.fc = nn.Linear(text_args.hidden_size * 2, text_args.hidden_size, bias=False)

        self.layers = [layer]
        self.norm = nn.RMSNorm(text_args.hidden_size, eps=text_args.rms_norm_eps)

        self.load_weights(list(weights.items()), strict=True)
        self.eval()
        mx.eval(self.parameters())

    def make_cache(self, kv_bits: int | None = None, kv_group_size: int = 64) -> Any:
        """Create a 1-layer KV cache matching the main runtime's KV precision."""
        if kv_bits is not None:
            return QuantizedKVCache(group_size=kv_group_size, bits=int(kv_bits))
        return KVCache()

    def step(
        self,
        emb: mx.array,
        prev_hidden: mx.array,
        cache: Any,
        *,
        emb_first: Optional[bool] = None,
    ) -> tuple[mx.array, mx.array]:
        """Advance MTP by ``S`` positions given ``(emb(token_{t+1}), hidden(position_t))``.

        Returns ``(pre_norm_hidden, post_norm_hidden)``.
        """
        use_emb_first = self.emb_first if emb_first is None else bool(emb_first)
        e = self.pre_fc_norm_embedding(emb)
        h = self.pre_fc_norm_hidden(prev_hidden)
        cat = mx.concatenate([e, h], axis=-1) if use_emb_first else mx.concatenate([h, e], axis=-1)
        x = self.fc(cat)
        mask = create_attention_mask(x, cache)
        out = self.layers[0](x, mask=mask, cache=cache)
        return out, self.norm(out)


def _extract_model_fns(model_or_rt: Any):
    """Extract ``(model, embed_fn, lm_head_fn, forward_with_hidden_fn, make_cache_fn)`` uniformly."""
    if hasattr(model_or_rt, "forward_with_hidden") and hasattr(model_or_rt, "model"):
        rt = model_or_rt
        lm = rt.model.model.language_model

        def _lm_head(h: mx.array) -> mx.array:
            return rt.model.lm_head(h)

        return rt.model, lm.embed_tokens, _lm_head, rt.forward_with_hidden, rt.make_cache

    model = model_or_rt
    lm = model.model.language_model
    from mlx_lm.layers.recurrent import create_ssm_mask

    def _fwd_hidden(tokens: mx.array, cache: list[Any]) -> tuple[mx.array, mx.array, mx.array]:
        h = lm.embed_tokens(tokens)
        fa_mask = create_attention_mask(h, cache[lm.fa_idx]) if lm.fa_idx is not None else None
        ssm_mask = create_ssm_mask(h, cache[lm.ssm_idx]) if lm.ssm_idx is not None else None
        for layer, c in zip(lm.layers, cache):
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=mask, cache=c)
        h_post = lm.norm(h)
        logits = model.lm_head(h_post)
        return logits, h, h_post

    return model, lm.embed_tokens, model.lm_head, _fwd_hidden, model.make_cache


def _draft_token_and_prob_mx(
    lm_head_fn: Any,
    mtp_post: mx.array,
    *,
    return_prob: bool,
) -> tuple[mx.array, Optional[mx.array]]:
    """Compute lazy ``(tok_id_mx, p_max_mx | None)`` with zero ``mx.eval`` inside."""
    if hasattr(lm_head_fn, "draft_argmax_mx"):
        if return_prob:
            tok_mx, prob_mx = lm_head_fn.draft_argmax_mx(mtp_post, return_prob=True)
            return tok_mx, prob_mx
        return lm_head_fn.draft_argmax_mx(mtp_post, return_prob=False), None
    if hasattr(lm_head_fn, "draft_argmax") and not return_prob:
        return mx.array(int(lm_head_fn.draft_argmax(mtp_post)), dtype=mx.int32), None
    logits_d = lm_head_fn(mtp_post)
    last_z = logits_d[0, -1]
    tok_mx = mx.argmax(last_z, axis=-1)
    if not return_prob:
        return tok_mx, None
    z_f32 = last_z.astype(mx.float32)
    z_max = mx.max(z_f32, axis=-1)
    p_max = mx.exp(z_max - mx.logsumexp(z_f32, axis=-1))
    return tok_mx, p_max


def mtp_draft_and_verify_step(
    *,
    mtp: Qwen35MTPHead,
    replay_ssm: ReplaySSM,
    cache: list[Any],
    mtp_cache: Any = None,
    last_token: Optional[int] = None,
    last_hidden: Optional[mx.array] = None,
    num_draft: Optional[int] = None,
    model: Any = None,
    embed_fn: Optional[Callable[[mx.array], mx.array]] = None,
    lm_head_fn: Optional[Callable[[mx.array], mx.array]] = None,
    forward_with_hidden_fn: Optional[
        Callable[[mx.array, list[Any]], tuple[mx.array, mx.array, mx.array]]
    ] = None,
    forward_with_hidden_argmax_fn: Optional[
        Callable[[mx.array, list[Any]], tuple[mx.array, mx.array, mx.array]]
    ] = None,
    cur_tok: Optional[int] = None,
    cur_hidden: Optional[mx.array] = None,
    draft_depth: Optional[int] = None,
    adaptive_depth: bool = False,
    svip_tau: float = 0.45,
    svip_extend_tau: float = 0.92,
    max_draft_depth: int = 7,
    pending_mtp_catchup: Optional[tuple[mx.array, mx.array]] = None,
    defer_mtp_catchup: bool = False,
    async_rollback: bool = True,
) -> dict[str, Any]:
    """Run one pipelined MTP speculative draft + main-model verify + ``ReplaySSM`` rollback step."""
    tok0 = last_token if last_token is not None else cur_tok
    h0 = last_hidden if last_hidden is not None else cur_hidden
    d = num_draft if num_draft is not None else (draft_depth if draft_depth is not None else 5)
    if tok0 is None or h0 is None:
        raise ValueError("mtp_draft_and_verify_step requires last_token and last_hidden")

    if model is not None:
        _, m_embed, m_lm_head, m_fwd, _ = _extract_model_fns(model)
        if embed_fn is None:
            embed_fn = m_embed
        if lm_head_fn is None:
            lm_head_fn = m_lm_head
        if forward_with_hidden_fn is None:
            forward_with_hidden_fn = m_fwd
    if embed_fn is None or lm_head_fn is None or (
        forward_with_hidden_fn is None and forward_with_hidden_argmax_fn is None
    ):
        raise ValueError(
            "mtp_draft_and_verify_step requires either `model` or explicit "
            "`embed_fn`, `lm_head_fn`, and `forward_with_hidden_fn`/`forward_with_hidden_argmax_fn`"
        )

    def _run_verify(verify_arr: mx.array) -> tuple[list[int], mx.array, mx.array]:
        if forward_with_hidden_argmax_fn is not None:
            preds_mx, hp, hpo = forward_with_hidden_argmax_fn(verify_arr, cache)
            mx.eval(preds_mx, hp, hpo)
            return [int(x) for x in preds_mx[0].tolist()], hp, hpo
        assert forward_with_hidden_fn is not None
        logits, hp, hpo = forward_with_hidden_fn(verify_arr, cache)
        preds_mx = mx.argmax(logits[0], axis=-1)
        mx.eval(preds_mx, hp, hpo)
        return [int(x) for x in preds_mx.tolist()], hp, hpo

    if d <= 0:
        if hasattr(replay_ssm, "wait_rollback"):
            replay_ssm.wait_rollback()
        preds, h_pre, h_post = _run_verify(mx.array([[int(tok0)]], dtype=mx.int32))
        next_tok = int(preds[0])
        next_h = h_post[:, -1:, :] if mtp.use_post_norm else h_pre[:, -1:, :]
        if mtp_cache is not None:
            emb0 = embed_fn(mx.array([[int(tok0)]], dtype=mx.int32))
            if pending_mtp_catchup is not None:
                c_emb, c_h = pending_mtp_catchup
                emb_in = mx.concatenate([c_emb, emb0], axis=1)
                h_in_s = mx.concatenate([c_h, h0], axis=1)
            else:
                emb_in, h_in_s = emb0, h0
            _, mtp_post = mtp.step(emb_in, h_in_s, mtp_cache)
            mx.eval(mtp_post)
        return {
            "accepted_tokens": [next_tok],
            "next_tok": next_tok,
            "last_hidden": next_h,
            "drafted": 0,
            "accepted_draft": 0,
            "emitted": 1,
            "pending_mtp_catchup": None,
        }

    # 1. Draft speculative tokens with MTP head (overlapped while prior cycle's async GDN rollback runs).
    anchor_mtp_offset = int(mtp_cache.offset) if mtp_cache is not None else 0
    catchup_len = int(pending_mtp_catchup[0].shape[1]) if pending_mtp_catchup is not None else 0
    draft_limit = max(int(d), int(max_draft_depth)) if adaptive_depth else int(d)

    draft_tokens: list[int] = []
    tok_in = int(tok0)
    h_in = h0
    for step_idx in range(draft_limit):
        emb = embed_fn(mx.array([[tok_in]], dtype=mx.int32))
        if step_idx == 0 and pending_mtp_catchup is not None:
            c_emb, c_h = pending_mtp_catchup
            emb_step = mx.concatenate([c_emb, emb], axis=1)
            h_step = mx.concatenate([c_h, h_in], axis=1)
            mtp_pre_all, mtp_post_all = mtp.step(emb_step, h_step, mtp_cache)
            mtp_pre = mtp_pre_all[:, -1:, :]
            mtp_post = mtp_post_all[:, -1:, :]
        else:
            mtp_pre, mtp_post = mtp.step(emb, h_in, mtp_cache)

        tok_mx, prob_mx = _draft_token_and_prob_mx(
            lm_head_fn, mtp_post, return_prob=adaptive_depth
        )
        if prob_mx is not None:
            mx.eval(tok_mx, prob_mx)
            d_tok = int(tok_mx.item())
            p_max = float(prob_mx.item())
        else:
            mx.eval(tok_mx)
            d_tok = int(tok_mx.item())
            p_max = 1.0

        draft_tokens.append(d_tok)
        tok_in = d_tok
        h_in = mtp_post if mtp.use_post_norm else mtp_pre

        if adaptive_depth:
            if step_idx >= 1 and p_max < float(svip_tau):
                break
            if (step_idx + 1) >= int(d) and p_max < float(svip_extend_tau):
                break

    actual_d = len(draft_tokens)

    # 2. Synchronize any prior async GDN rollback, then take zero-copy immutable ref snapshot.
    if hasattr(replay_ssm, "wait_rollback"):
        replay_ssm.wait_rollback()
    replay_ssm.snapshot(cache, mtp_cache=None)

    # 3. Verify [tok0, d_0, ..., d_{actual_d-1}] in ONE batched main-model forward pass.
    verify_tokens = [int(tok0), *draft_tokens]
    total_verified = len(verify_tokens)
    target_preds, h_pre, h_post = _run_verify(mx.array([verify_tokens], dtype=mx.int32))

    # 4. Find longest matching draft prefix.
    n_match = 0
    for j in range(actual_d):
        if draft_tokens[j] == target_preds[j]:
            n_match += 1
        else:
            break

    next_tok = int(target_preds[n_match])
    emitted_tokens = draft_tokens[:n_match] + [next_tok]
    h_sel = h_post if mtp.use_post_norm else h_pre
    next_hidden = h_sel[:, n_match : n_match + 1, :]

    # 5. Launch async (or sync) rollback of main cache to accepted_count = n_match + 1.
    accepted_in_cache = n_match + 1
    if async_rollback and hasattr(replay_ssm, "rollback_async"):
        replay_ssm.rollback_async(
            cache, accepted_count=accepted_in_cache, total_verified=total_verified, mtp_cache=None
        )
    else:
        replay_ssm.rollback(
            cache, accepted_count=accepted_in_cache, total_verified=total_verified, mtp_cache=None
        )

    # 6. Re-align mtp_cache to anchor_mtp_offset + catchup_len + 1; defer catchup if enabled.
    next_pending_catchup: Optional[tuple[mx.array, mx.array]] = None
    if mtp_cache is not None:
        keep_offset = anchor_mtp_offset + catchup_len + 1
        trim_mtp = int(mtp_cache.offset) - keep_offset
        if trim_mtp > 0:
            mtp_cache.trim(trim_mtp)
        if n_match > 0:
            acc_embs = embed_fn(mx.array([draft_tokens[:n_match]], dtype=mx.int32))
            acc_h = h_sel[:, :n_match, :]
            if defer_mtp_catchup:
                next_pending_catchup = (acc_embs, acc_h)
            else:
                _, mtp_catchup = mtp.step(acc_embs, acc_h, mtp_cache)
                mx.eval(mtp_catchup)

    return {
        "accepted_tokens": emitted_tokens,
        "next_tok": next_tok,
        "last_hidden": next_hidden,
        "drafted": actual_d,
        "accepted_draft": n_match,
        "emitted": len(emitted_tokens),
        "pending_mtp_catchup": next_pending_catchup,
    }
