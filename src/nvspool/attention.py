"""Bounded-memory attention for prefill (fix for milestone 3's footprint misses).

Measured 2026-11-17: mx.fast.scaled_dot_product_attention (mlx 0.32.2) is fused at
head_dim 128 but at head_dim 256, which Qwen3.6-35B-A3B's full-attention layers use,
it materializes the scores, about 1.6-1.8 bytes per element of [heads x queries x keys]
on its own and about 3-4 inside the model. A prefill chunk of C tokens at context L
therefore needs about 16 x C x L x 3.5 bytes in each full-attention layer: 2.7 GB extra
at C = 2,048, L = 20,000, and 18 GB at C = 16,384.

`install(budget_mb)` replaces the function the qwen3_next attention calls (a module
global, patched at runtime; site-packages is not edited). Calls with more than one
query whose scores would exceed the budget are split into blocks of query rows, each
block attending only to the keys it can see. Every query row's softmax is computed over
the same keys as before, so the result is the same up to kernel rounding. Single-token
decode and small chunks go to the stock function unchanged.

Off unless installed. Runs launched without it measure the stock path.

Gemma 4 and GLM-4.7-Flash (added 2026-11-18, after t3-long at 20k went over 10 GB):
- Gemma 4's full-attention layers have head_dim 512 and go through gemma4_text's module
  global, patched the same way (`blocked_sdpa`).
- GLM-4.7-Flash (MLA) builds its rope scores [heads x queries x keys] in the model code,
  masks them with mx.where (a second copy) and passes them to SDPA as an additive mask, so
  patching SDPA alone would not bound anything. `glm_attention` replaces
  Glm4MoeLiteAttention.__call__ and does the same arithmetic one block of query rows at a
  time, against all keys (masked keys as in stock).
For these two families the first chunk of a prompt (no earlier keys) always goes to stock:
its scores are bounded by chunk^2 anyway, and one-chunk prompts stay bit-identical to stock
mlx-lm (T3 part 1). Blocking changes rounding only, as above.
"""

import importlib

import mlx.core as mx
from mlx_lm.models import gemma4_text, glm4_moe_lite, qwen3_next

try:
    from mlx_lm.layers.attention import quantized_scaled_dot_product_attention as _QUANT_SDPA
except ImportError:
    from mlx_lm.models.base import quantized_scaled_dot_product_attention as _QUANT_SDPA


def _layers_mod(pkg):
    """mlx-lm >=0.32 (#2082) moved layer definitions into <model>.layers; fall back to <model>."""
    try:
        return importlib.import_module(f"{pkg.__name__}.layers")
    except ImportError:
        return pkg


_QWEN_MOD = _layers_mod(qwen3_next)
_GEMMA_MOD = _layers_mod(gemma4_text)
_GLM_MOD = _layers_mod(glm4_moe_lite)
_STOCK = getattr(_QWEN_MOD, "scaled_dot_product_attention", None)
_STOCK_GEMMA = getattr(_GEMMA_MOD, "scaled_dot_product_attention", None)
_STOCK_GLM_CALL = getattr(getattr(_GLM_MOD, "Glm4MoeLiteAttention", None), "__call__", None)
STATE = {"budget": None, "calls": 0, "blocked_calls": 0, "blocks": 0}
BYTES_PER_SCORE = 4          # sizing assumption, above the 1.6-1.8 B measured for the kernel alone
QUANT_BYTES_PER_SCORE = 12   # qmm + mx.where + fp32 softmax peak for QuantizedKVCache SDPA
MIN_ROWS = 16


def blocked_sdpa(queries, keys, values, cache, scale, mask, sinks=None, _first_chunk_stock=False):
    STATE["calls"] += 1
    budget = STATE["budget"]
    B, H, Lq, D = queries.shape
    is_quant = hasattr(cache, "bits") and isinstance(keys, tuple)
    Lk = keys[0].shape[2] if is_quant else keys.shape[2]
    bps = QUANT_BYTES_PER_SCORE if is_quant else BYTES_PER_SCORE
    if (budget is None or Lq == 1 or sinks is not None
            or B * H * Lq * Lk * bps <= budget or (_first_chunk_stock and Lk <= Lq)):
        return _STOCK(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
    rows = max(MIN_ROWS, budget // max(1, B * H * Lk * bps))
    if rows >= Lq:
        return _STOCK(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
    off = Lk - Lq                      # queries are the last Lq positions of the keys
    outs = []
    for a in range(0, Lq, rows):
        b = min(a + rows, Lq)
        if isinstance(mask, str):      # "causal", aligned to the end of the keys
            end, m = off + b, mask
        elif mask is None:
            end, m = Lk, None
        elif getattr(mask, "ndim", 0) >= 2 and mask.shape[-2] == 1:
            end, m = Lk, mask
        else:
            end, m = Lk, mask[..., a:b, :]
        if is_quant:
            k_sub = tuple(t[:, :, :end] for t in keys)
            v_sub = tuple(t[:, :, :end] for t in values)
            o = _QUANT_SDPA(
                queries[:, :, a:b], k_sub, v_sub, scale=scale, mask=m,
                group_size=cache.group_size, bits=cache.bits)
        else:
            o = mx.fast.scaled_dot_product_attention(
                queries[:, :, a:b], keys[:, :, :end], values[:, :, :end], scale=scale, mask=m)
        mx.eval(o)                     # this block's scores are freed before the next block
        outs.append(o)
        STATE["blocks"] += 1
    STATE["blocked_calls"] += 1
    return mx.concatenate(outs, axis=2)


def gemma_sdpa(queries, keys, values, cache, scale, mask, sinks=None):
    return blocked_sdpa(queries, keys, values, cache, scale, mask, sinks, _first_chunk_stock=True)


def glm_attention(self, x, mask=None, cache=None):
    """Glm4MoeLiteAttention.__call__ (mlx-lm 0.31.3), with the prompt-chunk scores built and used
    one block of query rows at a time once they would exceed the budget."""
    B, L, D = x.shape
    budget = STATE["budget"]
    Lk = L + (cache.offset if cache is not None else 0)
    if (budget is None or L == 1 or Lk <= L or mask is None
            or self.num_heads * L * Lk * BYTES_PER_SCORE <= budget):
        return _STOCK_GLM_CALL(self, x, mask=mask, cache=cache)
    STATE["calls"] += 1
    if self.q_lora_rank is None:
        q = self.q_proj(x)
    else:
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
    q = q.reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
    q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
    compressed_kv = self.kv_a_proj_with_mqa(x)
    compressed_kv, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
    k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
    kv_latent = self.kv_a_layernorm(compressed_kv)
    offset = cache.offset if cache is not None else 0
    q_pe = self.rope(q_pe, offset)
    k_pe = self.rope(k_pe, offset)
    kv_latent = mx.expand_dims(kv_latent, axis=1)
    if cache is not None:
        kv_latent, k_pe = cache.update_and_fetch(kv_latent, k_pe)
    k = self.embed_q(kv_latent, transpose=False)
    v = self.unembed_out(kv_latent)
    mx.eval(k, v)
    Lk = k_pe.shape[2]
    rows = max(MIN_ROWS, budget // (self.num_heads * Lk * BYTES_PER_SCORE))
    q_pe = q_pe * self.scale
    k_pe_t = k_pe.swapaxes(-1, -2)
    outs = []
    for a in range(0, L, rows):
        b = min(a + rows, L)
        pe = q_pe[:, :, a:b] @ k_pe_t
        pe = mx.where(mask[..., a:b, :], pe, mx.array(mx.finfo(pe.dtype).min, pe.dtype))
        o = mx.fast.scaled_dot_product_attention(q_nope[:, :, a:b], k, v, scale=self.scale, mask=pe)
        mx.eval(o)
        outs.append(o)
        STATE["blocks"] += 1
    STATE["blocked_calls"] += 1
    output = mx.concatenate(outs, axis=2).transpose(0, 2, 1, 3).reshape(B, L, -1)
    return self.o_proj(output)


def install(budget_mb=256):
    """Bound prefill attention scores to about budget_mb per call (Qwen3.6, Gemma 4, GLM-4.7-Flash).
    None or 0 restores stock."""
    if budget_mb:
        STATE["budget"] = int(budget_mb * 2**20)
        if _STOCK is not None:
            _QWEN_MOD.scaled_dot_product_attention = blocked_sdpa
        if _STOCK_GEMMA is not None:
            _GEMMA_MOD.scaled_dot_product_attention = gemma_sdpa
        if _STOCK_GLM_CALL is not None:
            _GLM_MOD.Glm4MoeLiteAttention.__call__ = glm_attention
    else:
        STATE["budget"] = None
        if _STOCK is not None:
            _QWEN_MOD.scaled_dot_product_attention = _STOCK
        if _STOCK_GEMMA is not None:
            _GEMMA_MOD.scaled_dot_product_attention = _STOCK_GEMMA
        if _STOCK_GLM_CALL is not None:
            _GLM_MOD.Glm4MoeLiteAttention.__call__ = _STOCK_GLM_CALL
    return STATE


def stats():
    return {k: STATE[k] for k in ("budget", "calls", "blocked_calls", "blocks")}
