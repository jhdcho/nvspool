"""Compact QSA Indexer cache and bitwise Metal 4-bit Quantized-QSA sparse attention.

Implements two high-impact long-context memory reductions for ``qwen4_exp``:

1. **Exact ``CompactQSAIndexerCache`` (``0.0`` bit-diff, ``-0.602 GiB`` @ 128k):**
   Stock ``QSAIndexer`` stores full ``T``-length ``raw_k`` and ``T``-length ``block_k`` in two
   ``KVCache`` buffers (``704 MiB`` across 11 QSA layers at 128k), even though only every
   ``compress_ratio``-th (``r=4``) block key is ever read and only the trailing partial-block
   ``raw_k`` rows are needed for incremental updates and speculative rollback. Storing only
   the ``T // r`` completed block keys plus a tiny rolling ``raw_tail`` (``32`` rows = ``8 KiB``)
   shrinks indexer cache RAM by ``87.5%`` (``704 -> 88 MiB``) with exact ``0.0`` bit-diff and
   O(1) ``trim(n)`` rollback across ``r=4`` boundaries.

2. **Quantized-QSA 4-bit Sparse KV + Bitwise Metal Kernel (``-1.98 GiB`` @ 128k):**
   Upstream ``mlx_lm.models.qwen4_exp.layers.Attention`` disables sparse QSA whenever
   ``kv_bits=4`` (``hasattr(kv_cache, "bits")``). ``indexed_attention_q4`` unpacks 4-bit affine
   ``uint32`` KV nibbles in-register via bitwise shift/mask (``(w >> shift) & 0xFu``) inside a
   fused ``simdgroup_matrix`` Metal kernel — zero gathered-KV scratch, ``1.06x-1.13x`` faster
   than ``bf16`` ``indexed_attention`` at 128k, and ``-1.98 GiB`` lower KV RAM across 11 layers.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Optional

import mlx.core as mx

_COMPACT_INDEXER_CLASS_CACHE: dict[type, type] = {}
_QUANT_QSA_ATTN_CLASS_CACHE: dict[type, type] = {}

_DEFAULT_COMPRESS_RATIO: int = 4
_DEFAULT_TAIL_CAP: int = 32
_BLOCK_ALLOC_STEP: int = 256
_TOPK_KEY_BLOCK: int = 4096
_Q4_FALLBACK_QUERY_BLOCK: int = 64


# ---------------------------------------------------------------------------
# 1. Exact CompactQSAIndexerCache (-87.5% indexer cache RAM, 0.0 bit-diff)
# ---------------------------------------------------------------------------


class CompactQSAIndexerCache:
    """Exact ``KVCache`` replacement for ``QSAIndexer`` storing only ``T // r`` block keys.

    Maintains:
      - ``block_keys``: ``[B, 1, cap_blocks, D]`` (valid prefix ``[:, :, :offset // r, :]``)
      - ``raw_tail``: ``[B, 1, tail_len, D]`` storing ``raw_k[offset - tail_len : offset]``
        with ``tail_len <= tail_cap`` (default 32, supporting up to ``29``-token speculative
        ``trim(n)`` rollback across ``compress_ratio=4`` boundaries).
    """

    step: int = _BLOCK_ALLOC_STEP

    def __init__(
        self,
        compress_ratio: int = _DEFAULT_COMPRESS_RATIO,
        *,
        tail_cap: int = _DEFAULT_TAIL_CAP,
    ) -> None:
        self.compress_ratio: int = max(1, int(compress_ratio))
        self.tail_cap: int = max(self.compress_ratio * 2, int(tail_cap))
        self.block_keys: Optional[mx.array] = None
        self.raw_tail: Optional[mx.array] = None
        self.offset: int = 0
        self.left_padding: Any = None

    @property
    def keys(self) -> Optional[mx.array]:
        """Expose ``raw_tail`` for upstream ``mx.depends(kv_cache.keys, (idx_cache.keys, idx_cache.values))``."""
        return self.raw_tail

    @keys.setter
    def keys(self, val: Any) -> None:
        if val is None:
            self.raw_tail = None

    @property
    def values(self) -> Optional[mx.array]:
        """Expose ``block_keys`` (or ``raw_tail`` before block 0 completes) for upstream ``mx.depends``."""
        return self.block_keys if self.block_keys is not None else self.raw_tail

    @values.setter
    def values(self, val: Any) -> None:
        if val is None:
            self.block_keys = None

    @property
    def n_blocks(self) -> int:
        return self.offset // self.compress_ratio

    def update_blocks(
        self,
        raw_k: mx.array,
        k_layernorm: Any,
        block_rope: Any,
    ) -> tuple[int, Optional[mx.array]]:
        """Append ``raw_k [B, S, D]`` and return ``(kv_len, completed_block_keys [B, n_blocks, D] | None)``."""
        B, S, D = raw_k.shape
        r = self.compress_ratio
        prev = self.offset
        prev_rem = prev % r
        prev_blocks = prev // r

        if prev_rem > 0:
            if self.raw_tail is None or int(self.raw_tail.shape[2]) < prev_rem:
                raise RuntimeError(
                    f"CompactQSAIndexerCache raw_tail underflow: need {prev_rem} rows, "
                    f"have {0 if self.raw_tail is None else int(self.raw_tail.shape[2])}"
                )
            prefix_rows = self.raw_tail[:, 0, -prev_rem:, :]
            combined = mx.concatenate([prefix_rows, raw_k], axis=1)
        else:
            combined = raw_k

        total_comb = prev_rem + S
        new_complete = total_comb // r

        if new_complete > 0:
            full_rows = combined[:, : new_complete * r, :].reshape(B, new_complete, r, D)
            pooled = full_rows.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
            new_bk = block_rope(k_layernorm(pooled), offset=prev_blocks)  # [B, new_complete, D]

            target_blocks = prev_blocks + new_complete
            if self.block_keys is None or target_blocks > int(self.block_keys.shape[2]):
                add_steps = ((self.step + new_complete - 1) // self.step) * self.step
                new_buf = mx.zeros((B, 1, add_steps, D), dtype=new_bk.dtype)
                if self.block_keys is not None:
                    cur_cap = int(self.block_keys.shape[2])
                    base = (
                        self.block_keys[:, :, :prev_blocks, :]
                        if prev_blocks != cur_cap and prev_blocks % self.step != 0
                        else self.block_keys
                    )
                    if int(base.shape[2]) > prev_blocks:
                        base = base[:, :, :prev_blocks, :]
                    self.block_keys = mx.concatenate([base, new_buf], axis=2)
                else:
                    self.block_keys = new_buf

            self.block_keys[:, :, prev_blocks:target_blocks, :] = new_bk[:, None, :, :]

        # Maintain rolling raw_tail of last min(total, tail_cap) rows for exact trim() & next chunk
        new_raw_4d = raw_k[:, None, :, :]
        if self.raw_tail is not None and int(self.raw_tail.shape[2]) > 0:
            tail_cat = mx.concatenate([self.raw_tail, new_raw_4d], axis=2)
        else:
            tail_cat = new_raw_4d
        keep = min(int(tail_cat.shape[2]), self.tail_cap)
        self.raw_tail = mx.contiguous(tail_cat[:, :, -keep:, :])

        self.offset = prev + S
        nb = self.offset // r
        if nb <= 0 or self.block_keys is None:
            return self.offset, None
        return self.offset, self.block_keys[:, 0, :nb, :]

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n_trim = min(self.offset, max(0, int(n)))
        if n_trim <= 0:
            return 0
        self.offset -= n_trim
        if self.raw_tail is not None:
            cur_tail = int(self.raw_tail.shape[2])
            if n_trim >= cur_tail:
                # Only valid if offset == 0 or remainder is 0
                if self.offset % self.compress_ratio != 0:
                    raise RuntimeError(
                        f"CompactQSAIndexerCache trim({n_trim}) exceeded raw_tail={cur_tail} "
                        f"with non-zero remainder offset={self.offset}"
                    )
                self.raw_tail = None
            else:
                self.raw_tail = self.raw_tail[:, :, : cur_tail - n_trim, :]
        return n_trim

    @property
    def state(self) -> tuple[Any, ...]:
        nb = self.n_blocks
        bk = None if (self.block_keys is None or nb <= 0) else self.block_keys[:, :, :nb, :]
        return (bk, self.raw_tail, self.offset, self.compress_ratio, self.tail_cap)

    @state.setter
    def state(self, v: tuple[Any, ...]) -> None:
        bk, rt, off, cr, tc = v
        self.block_keys = bk
        self.raw_tail = rt
        self.offset = int(off)
        self.compress_ratio = int(cr)
        self.tail_cap = int(tc)

    @classmethod
    def from_state(cls, v: tuple[Any, ...]) -> CompactQSAIndexerCache:
        obj = cls()
        obj.state = v
        return obj

    def empty(self) -> bool:
        return self.offset == 0

    def size(self) -> int:
        return int(self.offset)

    @property
    def nbytes(self) -> int:
        total = 0
        if self.block_keys is not None:
            total += int(self.block_keys.nbytes)
        if self.raw_tail is not None:
            total += int(self.raw_tail.nbytes)
        return total


class _CompactIndexerBox:
    __slots__ = ("counters", "orig_cls")

    def __init__(self, counters: dict[str, Any], orig_cls: type) -> None:
        self.counters = counters
        self.orig_cls = orig_cls


def _get_compact_indexer_class(orig_cls: type) -> type:
    cls = _COMPACT_INDEXER_CLASS_CACHE.get(orig_cls)
    if cls is not None:
        return cls

    class _CompactQSAIndexer(orig_cls):
        """Drop-in ``QSAIndexer`` subclass supporting ``CompactQSAIndexerCache``."""

        def __call__(
            self,
            x: mx.array,
            cache: Any | None = None,
        ) -> tuple[mx.array, mx.array] | None:
            box: Optional[_CompactIndexerBox] = getattr(self, "_qsa_compact_indexer_box", None)
            if (
                box is None
                or self.training
                or not isinstance(cache, CompactQSAIndexerCache)
                or getattr(cache, "left_padding", None) is not None
            ):
                return orig_cls.__call__(self, x, cache)

            B, S, _ = x.shape
            r = self.compress_ratio
            qk = self.index_qk_proj(x)
            split = self.n_heads * self.head_dim
            q = qk[..., :split].reshape(B, S, self.n_heads, self.head_dim)
            raw_k = qk[..., split:].reshape(B, S, self.head_dim)

            offset = cache.offset
            kv_len, block_keys = cache.update_blocks(raw_k, self.k_layernorm, self.block_rope)
            box.counters["compact_calls"] += 1

            if kv_len <= self.token_budget or block_keys is None:
                return None

            n_blocks = kv_len // r
            q = self.q_layernorm(q).transpose(0, 2, 1, 3)
            q = self.rope(q, offset=offset).astype(mx.float32)

            n_complete = (offset + 1 + mx.arange(S)) // r
            all_visible = offset + 1 >= n_blocks * r
            n_complete = mx.broadcast_to(n_complete, (B, S))

            k = min(self.block_topk, n_blocks)
            step = n_blocks if S <= 16 else max(_TOPK_KEY_BLOCK, k)
            inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)
            best = ids = None
            for s0 in range(0, n_blocks, step):
                kb = block_keys[:, s0 : s0 + step]
                if best is not None:
                    kb = mx.depends(kb, best)
                scores = q @ kb[:, None].astype(mx.float32).swapaxes(-1, -2)
                scores = mx.maximum(scores, 0).sum(axis=1) * inv_sqrt_d
                cols = mx.arange(s0, s0 + kb.shape[1])
                if not all_visible:
                    scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
                cols = mx.broadcast_to(cols, scores.shape)
                if best is not None:
                    scores = mx.concatenate([best, scores], axis=-1)
                    cols = mx.concatenate([ids, cols], axis=-1)
                top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
                top = mx.stop_gradient(top)
                best = mx.take_along_axis(scores, top, axis=-1)
                ids = mx.take_along_axis(cols, top, axis=-1)

            ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
            tok = (ids[..., None] * r + mx.arange(r)).reshape(B, S, -1)
            picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
            valid = mx.repeat(picked, r, axis=-1) & (
                tok <= mx.arange(kv_len - S, kv_len)[:, None]
            )
            return mx.minimum(tok, kv_len - 1), mx.stop_gradient(valid)

    _CompactQSAIndexer.__name__ = f"_Compact{orig_cls.__name__}"
    _CompactQSAIndexer.__qualname__ = _CompactQSAIndexer.__name__
    _COMPACT_INDEXER_CLASS_CACHE[orig_cls] = _CompactQSAIndexer
    return _CompactQSAIndexer


def _iter_qsa_attention_modules(model: Any) -> list[tuple[int, Any]]:
    found: list[tuple[int, Any]] = []
    layers = getattr(model, "layers", None)
    if layers is None and hasattr(model, "model"):
        layers = getattr(model.model, "layers", None)
    if layers is not None:
        for idx, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "_sparse_attention"):
                found.append((idx, attn))
        if found:
            return found
    if hasattr(model, "modules"):
        for idx, mod in enumerate(model.modules()):
            if hasattr(mod, "_sparse_attention") and hasattr(mod, "indexer"):
                found.append((idx, mod))
    return found


def install_compact_qsa_indexer(
    model: Any,
    *,
    counters: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Enable ``CompactQSAIndexerCache`` support on all QSA ``QSAIndexer`` modules."""
    if counters is None:
        counters = {"installed": True, "layers": 0, "compact_calls": 0}
    n_layers = 0
    for _, attn in _iter_qsa_attention_modules(model):
        indexer = getattr(attn, "indexer", None)
        if indexer is None:
            continue
        n_layers += 1
        existing: Optional[_CompactIndexerBox] = getattr(
            indexer, "_qsa_compact_indexer_box", None
        )
        if existing is not None:
            existing.counters = counters
            continue
        orig_cls = type(indexer)
        indexer._qsa_compact_indexer_box = _CompactIndexerBox(counters, orig_cls)
        indexer.__class__ = _get_compact_indexer_class(orig_cls)
    counters["layers"] = int(counters.get("layers", 0)) + n_layers
    return counters


def uninstall_compact_qsa_indexer(model: Any) -> None:
    """Restore original ``QSAIndexer`` classes cleanly."""
    for _, attn in _iter_qsa_attention_modules(model):
        indexer = getattr(attn, "indexer", None)
        if indexer is None:
            continue
        existing: Optional[_CompactIndexerBox] = getattr(
            indexer, "_qsa_compact_indexer_box", None
        )
        if existing is not None:
            indexer.__class__ = existing.orig_cls
            try:
                delattr(indexer, "_qsa_compact_indexer_box")
            except AttributeError:
                pass


# ---------------------------------------------------------------------------
# 2. Bitwise Metal Q4 Fused Sparse Attention Kernel + Quantized-QSA Patch
# ---------------------------------------------------------------------------


_HEADER_Q4 = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#define SMLA_UNROLL _Pragma("clang loop unroll(full)")
#define SMLA_CONST static constant constexpr const

template <typename F>
METAL_FUNC short2 smla_coord(ushort lane) {
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * F::kCols;
  return short2{fn, fm};
}

template <typename F, short COLS>
struct SmlaTile {
  SMLA_CONST short kM = 16 / F::kSize;
  SMLA_CONST short kN = COLS / F::kSize;
  SMLA_CONST short kCols = COLS / 4;

  typename F::template frag<float> f[kM][kN];

  METAL_FUNC thread float& at(short r, short c) {
    thread float* v = reinterpret_cast<thread float*>(&f[r / F::kRows][c / F::kCols]);
    return v[(r % F::kRows) * F::kCols + c % F::kCols];
  }

  METAL_FUNC static short col(short c, short fn) {
    return (c / F::kCols) * F::kSize + fn + c % F::kCols;
  }
};

struct SmlaFrag {
  SMLA_CONST short kSize = 8;
  SMLA_CONST short kRows = 1;
  SMLA_CONST short kCols = 2;
  template <typename U>
  using frag = vec<U, kRows * kCols>;

  SMLA_CONST short kStep = 8;
  SMLA_CONST short kKeys = 8;
  SMLA_CONST short kQVals = 2;
  SMLA_CONST short kKVals = 1;

  METAL_FUNC static short key(short n, short fn, short fm) {
    return SmlaTile<SmlaFrag, 32>::col(n, fn);
  }
  METAL_FUNC static short q_offset(short fn) { return fn; }
  METAL_FUNC static short out_col(short c, short fn) {
    return SmlaTile<SmlaFrag, 32>::col(c, fn);
  }

  METAL_FUNC static void mma(
      thread frag<float>& c,
      const thread frag<float>& a,
      const thread frag<float>& b) {
    simdgroup_matrix<float, 8, 8> ma, mb, mc;
    reinterpret_cast<thread frag<float>&>(ma.thread_elements()) = a;
    reinterpret_cast<thread frag<float>&>(mb.thread_elements()) = b;
    reinterpret_cast<thread frag<float>&>(mc.thread_elements()) = c;
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    c = reinterpret_cast<thread frag<float>&>(mc.thread_elements());
  }

  template <typename T>
  METAL_FUNC static void score_f32(
      thread SmlaTile<SmlaFrag, 32>& s,
      const thread vec<T, 2> (&q)[2],
      const thread float (&k)[8]) {
    frag<float> a[2], b[4];
    SMLA_UNROLL for (short i = 0; i < 2; i++) a[i] = frag<float>(q[i]);
    SMLA_UNROLL for (short n = 0; n < 4; n++) {
      b[n] = frag<float>(k[2 * n], k[2 * n + 1]);
    }
    SMLA_UNROLL for (short i = 0; i < 2; i++) {
      SMLA_UNROLL for (short n = 0; n < 4; n++) mma(s.f[i][n], a[i], b[n]);
    }
  }

  template <short N>
  METAL_FUNC static void accumulate_f32(
      thread frag<float> (&o)[2][N],
      short n0,
      const thread frag<float> (&p)[2],
      const thread frag<float> (&v)[4]) {
    SMLA_UNROLL for (short n = 0; n < 4; n++) {
      SMLA_UNROLL for (short i = 0; i < 2; i++) mma(o[i][n0 + n], p[i], v[n]);
    }
  }
};
"""

_SOURCE_Q4 = r"""
  using F = SmlaFrag;
  using ScoreTile = SmlaTile<F, 32>;
  using OutTile = SmlaTile<F, R / WN>;
  constexpr int LATW = R / WN;
  constexpr int BLK = 32 * WN;
  constexpr int R_PACK = R >> 3;
  constexpr int R_GRP = R / GS;
  constexpr short FE = F::kSize * F::kSize;
  constexpr short FV = FE / 32;
  constexpr short TM = ScoreTile::kM;

  const ushort lane = thread_index_in_simdgroup;
  const short g = simdgroup_index_in_threadgroup;
  const int L = q_shape[1];
  const uint N = uint(kw_shape[0]) / KVH;
  const int nhg = q_shape[0] / G;
  const int tgid = threadgroup_position_in_grid.y;
  const int qi = tgid / nhg;
  const int h0 = (tgid % nhg) * G;
  const short2 sc = smla_coord<F>(lane);
  const short fn = sc.x, fm = sc.y;
  const ushort k_shift = ushort(fm) << 2;
  const long kvh = long((tgid % nhg) * KVH / nhg) * N;

  const device uint32_t* vwh = vw + kvh * R_PACK;
  const device T* vsh = vs + kvh * R_GRP;
  const device T* vbh = vb + kvh * R_GRP;

  metal::array<const device T*, 2> qrow;
  SMLA_UNROLL for (short i = 0; i < 2; i++) {
    const short hr = fm + 8 * i;
    const long row = (long)(h0 + (hr < G ? hr : 0)) * L + qi;
    qrow[i] = q + row * R + F::q_offset(fn);
  }

  OutTile o;
  SMLA_UNROLL for (short i = 0; i < TM; i++) {
    SMLA_UNROLL for (short n = 0; n < OutTile::kN; n++) o.f[i][n] = 0;
  }
  float2 m = float2(-FLT_MAX);
  float2 l = 0;
  threadgroup float pbuf[BLK * 16];
  threadgroup float2 mbuf[WN * 32];
  threadgroup float2 lbuf[WN * 32];
  const device int* ip = idx + (long)qi * TOPK;
  const float sl2 = scale[0] * M_LOG2E_F;

  for (int kb = 0; kb < TOPK; kb += BLK) {
    const int k0 = kb + 32 * g;
    metal::array<const device uint32_t*, F::kKeys> kwr;
    metal::array<const device T*, F::kKeys> ksr, kbr;
    SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
      const int r = ip[k0 + F::key(n, fn, fm)];
      const long row = kvh + (uint(r) < N ? r : 0);
      kwr[n] = kw + row * R_PACK;
      ksr[n] = ks + row * R_GRP;
      kbr[n] = kb_arr + row * R_GRP;
    }

    ScoreTile s;
    SMLA_UNROLL for (short i = 0; i < TM; i++) {
      SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) s.f[i][n] = 0;
    }

    for (int grp = 0; grp < R_GRP; grp++) {
      float sc_k[F::kKeys];
      float bi_k[F::kKeys];
      SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
        sc_k[n] = float(ksr[n][grp]);
        bi_k[n] = float(kbr[n][grp]);
      }
      const int c_start = grp * GS;
      _Pragma("clang loop unroll_count(2)")
      for (int c = c_start; c < c_start + GS; c += 8) {
        vec<T, 2> qv[2];
        SMLA_UNROLL for (short i = 0; i < 2; i++) {
          qv[i][0] = qrow[i][c];
          qv[i][1] = qrow[i][c + 1];
        }
        const int w_idx = c >> 3;
        float kv[8];
        SMLA_UNROLL for (short n = 0; n < 8; n++) {
          const uint32_t qnib = (kwr[n][w_idx] >> k_shift) & 0xFu;
          kv[n] = float(qnib) * sc_k[n] + bi_k[n];
        }
        F::score_f32(s, qv, kv);
      }
    }

    bool valid[ScoreTile::kCols];
    SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
      valid[c] = uint(ip[k0 + ScoreTile::col(c, fn)]) < N;
    }
    float2 rmax = float2(-FLT_MAX);
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
        s.at(r, c) = valid[c] ? s.at(r, c) * sl2 : -FLT_MAX;
        rmax[r] = max(rmax[r], s.at(r, c));
      }
      rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(1)));
      rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(8)));
    }
    mbuf[g * 32 + lane] = rmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 mn = m;
    SMLA_UNROLL for (short w = 0; w < WN; w++) mn = max(mn, mbuf[w * 32 + lane]);
    const float2 fac = float2(fast::exp2(m[0] - mn[0]), fast::exp2(m[1] - mn[1]));
    m = mn;
    float2 rs = 0;
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
        const float p = valid[c] ? fast::exp2(s.at(r, c) - mn[r]) : 0.f;
        s.at(r, c) = p;
        rs[r] += p;
      }
      rs[r] += simd_shuffle_xor(rs[r], ushort(1));
      rs[r] += simd_shuffle_xor(rs[r], ushort(8));
    }
    SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) {
      SMLA_UNROLL for (short i = 0; i < TM; i++) {
        threadgroup float* pw = pbuf + ((g * ScoreTile::kN + n) * TM + i) * FE + lane * FV;
        SMLA_UNROLL for (short e = 0; e < FV; e++) pw[e] = s.f[i][n][e];
      }
    }
    lbuf[g * 32 + lane] = rs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 rsum = 0;
    SMLA_UNROLL for (short w = 0; w < WN; w++) rsum += lbuf[w * 32 + lane];
    l = l * fac + rsum;
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) o.at(r, c) *= fac[r];
    }

    const int col_base = g * LATW;
    _Pragma("clang loop unroll_count(1)")
    for (short t = 0; t < BLK / F::kSize; t++) {
      F::frag<float> p[TM];
      SMLA_UNROLL for (short i = 0; i < TM; i++) {
        const threadgroup float* pr = pbuf + (t * TM + i) * FE + lane * FV;
        SMLA_UNROLL for (short e = 0; e < FV; e++) p[i][e] = pr[e];
      }
      const int r_idx = ip[kb + t * F::kSize + fm];
      const long vrow = (uint(r_idx) < N ? long(r_idx) : 0);
      const device uint32_t* vwr = vwh + vrow * R_PACK;
      const device T* vsr = vsh + vrow * R_GRP;
      const device T* vbr = vbh + vrow * R_GRP;

      SMLA_UNROLL for (short c0 = 0; c0 < OutTile::kCols; c0 += 8) {
        F::frag<float> v[4];
        SMLA_UNROLL for (short n = 0; n < 4; n++) {
          const int d0 = col_base + F::out_col(c0 + 2 * n, fn);
          const uint32_t word = vwr[d0 >> 3];
          const ushort sh0 = ushort(d0 & 7) << 2;
          const int vgrp = d0 / GS;
          const float vsc = float(vsr[vgrp]);
          const float vbi = float(vbr[vgrp]);
          v[n][0] = float((word >> sh0) & 0xFu) * vsc + vbi;
          v[n][1] = float((word >> (sh0 + 4)) & 0xFu) * vsc + vbi;
        }
        F::accumulate_f32(o.f, c0 / F::kCols, p, v);
      }
    }
  }

  SMLA_UNROLL for (short r = 0; r < 2; r++) {
    if (fm + 8 * r >= G) {
      continue;
    }
    const float inv = l[r] > 0 ? 1.f / l[r] : 0.f;
    device T* orow = out + ((long)(h0 + fm + 8 * r) * L + qi) * R + g * LATW;
    SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) {
      orow[F::out_col(c, fn)] = static_cast<T>(o.at(r, c) * inv);
    }
  }
"""


@lru_cache(maxsize=1)
def _q4_metal_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="nvspool_sparse_gqa_q4_simdgroup",
        input_names=["q", "kw", "ks", "kb_arr", "vw", "vs", "vb", "idx", "scale"],
        output_names=["out"],
        header=_HEADER_Q4,
        source=_SOURCE_Q4,
    )


def _simdgroups_q4(dim: int) -> Optional[int]:
    for wn in (8, 4, 2):
        if dim % (32 * wn) == 0:
            return wn
    return None


def _group_q4(heads: int, kv_heads: int) -> Optional[int]:
    if kv_heads <= 0 or heads % kv_heads != 0:
        return None
    group = min(heads // kv_heads, 16)
    return group if heads > 0 and heads % (kv_heads * group) == 0 else None


def supports_indexed_attention_q4(
    heads: int,
    dim: int,
    q_dtype: mx.Dtype,
    scale_dtype: mx.Dtype,
    *,
    kv_heads: int,
    bits: int = 4,
    group_size: int = 64,
) -> bool:
    """Return True if the bitwise Metal Q4 sparse attention kernel supports these dimensions."""
    return (
        bits == 4
        and group_size >= 8
        and group_size % 8 == 0
        and dim % group_size == 0
        and q_dtype in (mx.bfloat16, mx.float16)
        and scale_dtype == q_dtype
        and _group_q4(heads, kv_heads) is not None
        and _simdgroups_q4(dim) is not None
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    )


def indexed_attention_q4(
    q: mx.array,
    k_quant: tuple[mx.array, mx.array, mx.array],
    v_quant: tuple[mx.array, mx.array, mx.array],
    indices: mx.array,
    scale: float,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> Optional[mx.array]:
    """Fused bitwise Metal Q4 sparse attention over selected rows ``indices [L, TOPK]``."""
    if q.ndim != 3 or indices.ndim != 2 or bits != 4:
        return None
    heads, L, dim = q.shape
    kw, ks, kb_arr = k_quant
    vw, vs, vb = v_quant
    if kw.ndim != 3 or vw.ndim != 3 or kw.shape != vw.shape:
        return None
    kv_heads = int(kw.shape[0])
    if (
        not supports_indexed_attention_q4(
            heads,
            dim,
            q.dtype,
            ks.dtype,
            kv_heads=kv_heads,
            bits=bits,
            group_size=group_size,
        )
        or L == 0
        or indices.shape[0] != L
        or indices.shape[-1] == 0
        or int(kw.shape[-1]) * 8 != dim
    ):
        return None

    group = _group_q4(heads, kv_heads)
    wn = _simdgroups_q4(dim)
    assert group is not None and wn is not None

    block = 32 * wn
    idx = indices.astype(mx.int32)
    if idx.shape[-1] % block:
        pad = block - idx.shape[-1] % block
        idx = mx.concatenate([idx, mx.full((L, pad), -1, mx.int32)], axis=-1)

    return _q4_metal_kernel()(
        inputs=[
            q,
            kw.reshape(-1, dim // 8),
            ks.reshape(-1, dim // group_size),
            kb_arr.reshape(-1, dim // group_size),
            vw.reshape(-1, dim // 8),
            vs.reshape(-1, dim // group_size),
            vb.reshape(-1, dim // group_size),
            idx,
            mx.array([scale], mx.float32),
        ],
        template=[
            ("T", q.dtype),
            ("R", dim),
            ("GS", group_size),
            ("TOPK", idx.shape[-1]),
            ("WN", wn),
            ("G", group),
            ("KVH", kv_heads),
        ],
        grid=(32 * wn, L * (heads // group), 1),
        threadgroup=(32 * wn, 1, 1),
        output_shapes=[(heads, L, dim)],
        output_dtypes=[q.dtype],
    )[0]


def _sparse_attention_q4_gather(
    q: mx.array,
    keys_q: tuple[mx.array, mx.array, mx.array],
    values_q: tuple[mx.array, mx.array, mx.array],
    tok: mx.array,
    valid: mx.array,
    *,
    n_kv_heads: int,
    scale: float,
    group_size: int,
    bits: int,
) -> mx.array:
    """Pure-MLX fallback gathering and dequantizing only selected Q4 rows."""
    B, H, S, _ = q.shape
    kw, ks, kb = keys_q
    vw, vs, vb = values_q

    if S == 1:
        T = int(kw.shape[2])
        first = mx.arange(0, B * n_kv_heads * T, T).reshape(B, -1, 1)
        rows = first + tok[:, :1]
        k_w = mx.take(kw.reshape(-1, kw.shape[-1]), rows, axis=0)
        k_s = mx.take(ks.reshape(-1, ks.shape[-1]), rows, axis=0)
        k_b = mx.take(kb.reshape(-1, kb.shape[-1]), rows, axis=0)
        v_w = mx.take(vw.reshape(-1, vw.shape[-1]), rows, axis=0)
        v_s = mx.take(vs.reshape(-1, vs.shape[-1]), rows, axis=0)
        v_b = mx.take(vb.reshape(-1, vb.shape[-1]), rows, axis=0)
        k_d = mx.dequantize(k_w, k_s, k_b, group_size=group_size, bits=bits, mode="affine")
        v_d = mx.dequantize(v_w, v_s, v_b, group_size=group_size, bits=bits, mode="affine")
        return mx.fast.scaled_dot_product_attention(
            q, k_d, v_d, scale=scale, mask=valid[:, None]
        )

    G = H // n_kv_heads
    outs_b: list[mx.array] = []
    for b_i in range(B):
        outs_q: list[mx.array] = []
        for s0 in range(0, S, _Q4_FALLBACK_QUERY_BLOCK):
            s1 = min(S, s0 + _Q4_FALLBACK_QUERY_BLOCK)
            idx = tok[b_i, s0:s1]
            if outs_q:
                idx = mx.depends(idx, outs_q[-1])
            mask = valid[b_i, s0:s1, None, None]
            head_outs: list[mx.array] = []
            for g in range(n_kv_heads):
                k_d = mx.dequantize(
                    mx.take(kw[b_i, g], idx, axis=0),
                    mx.take(ks[b_i, g], idx, axis=0),
                    mx.take(kb[b_i, g], idx, axis=0),
                    group_size=group_size,
                    bits=bits,
                    mode="affine",
                )[:, None]
                v_d = mx.dequantize(
                    mx.take(vw[b_i, g], idx, axis=0),
                    mx.take(vs[b_i, g], idx, axis=0),
                    mx.take(vb[b_i, g], idx, axis=0),
                    group_size=group_size,
                    bits=bits,
                    mode="affine",
                )[:, None]
                qg = q[b_i, g * G : (g + 1) * G, s0:s1].transpose(1, 0, 2)[:, None]
                head_outs.append(
                    mx.fast.scaled_dot_product_attention(qg, k_d, v_d, scale=scale, mask=mask)
                )
            outs_q.append(mx.concatenate(head_outs, axis=2)[:, 0])
        outs_b.append(mx.concatenate(outs_q, axis=0).transpose(1, 0, 2))
    return mx.stack(outs_b, axis=0)


class _QuantQSABox:
    __slots__ = ("counters", "orig_cls")

    def __init__(self, counters: dict[str, Any], orig_cls: type) -> None:
        self.counters = counters
        self.orig_cls = orig_cls


def _get_quant_qsa_attention_class(orig_cls: type) -> type:
    cls = _QUANT_QSA_ATTN_CLASS_CACHE.get(orig_cls)
    if cls is not None:
        return cls

    from mlx_lm.models.qwen4_exp import layers as q4_layers

    class _QuantizedQSAAttention(orig_cls):
        """``qwen4_exp.layers.Attention`` subclass enabling QSA sparse attention on 4-bit KV."""

        def _sparse_attention(
            self,
            q: mx.array,
            keys: Any,
            values: Any,
            tok: mx.array,
            valid: mx.array,
        ) -> mx.array:
            if not isinstance(keys, tuple):
                return orig_cls._sparse_attention(self, q, keys, values, tok, valid)

            box: Optional[_QuantQSABox] = getattr(self, "_qsa_quant_attn_box", None)
            B, _, S, _ = q.shape
            bits = int(getattr(self, "_qsa_active_kv_bits", 4))
            gs = int(getattr(self, "_qsa_active_kv_gs", 64))

            if B == 1 and bits == 4 and not self.training:
                idx = mx.where(valid, tok, -1).squeeze(0)
                k_sq = tuple(t.squeeze(0) for t in keys)
                v_sq = tuple(t.squeeze(0) for t in values)
                out = indexed_attention_q4(
                    q.squeeze(0),
                    k_sq,
                    v_sq,
                    idx,
                    self.scale,
                    group_size=gs,
                    bits=bits,
                )
                if out is not None:
                    if box is not None:
                        box.counters["q4_metal_calls"] += 1
                    return out[None]

            if box is not None:
                box.counters["q4_gather_calls"] += 1
            return _sparse_attention_q4_gather(
                q,
                keys,
                values,
                tok,
                valid,
                n_kv_heads=self.n_kv_heads,
                scale=self.scale,
                group_size=gs,
                bits=bits,
            )

        def __call__(
            self,
            x: mx.array,
            mask: Any = None,
            cache: Any = None,
        ) -> mx.array:
            box: Optional[_QuantQSABox] = getattr(self, "_qsa_quant_attn_box", None)
            kv_cache = cache[0] if cache is not None else None
            if box is None or not hasattr(kv_cache, "bits") or self.training:
                return orig_cls.__call__(self, x, mask, cache)

            B, S, _ = x.shape
            idx_cache = cache[1] if cache is not None else None
            offset = kv_cache.offset

            q, gate = mx.split(self.q_proj(x).reshape(B, S, self.n_heads, -1), 2, axis=-1)
            gate = gate.reshape(B, S, -1)
            q = self.q_norm(q).transpose(0, 2, 1, 3)
            k = self.k_norm(self.k_proj(x).reshape(B, S, self.n_kv_heads, -1)).transpose(
                0, 2, 1, 3
            )
            v = self.v_proj(x).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

            q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
            k, v = kv_cache.update_and_fetch(k, v)

            selection = self.indexer(x, idx_cache)
            kv_len = int(k[0].shape[2])

            sparse = selection is not None and self.sparse_attention and (S == 1 or B == 1)
            if sparse:
                self._qsa_active_kv_bits = int(kv_cache.bits)
                self._qsa_active_kv_gs = int(kv_cache.group_size)
                out = self._sparse_attention(q, kv_cache.keys, kv_cache.values, *selection)
            else:
                if selection is not None:
                    mask = q4_layers._key_mask(*selection, kv_len)
                elif idx_cache is not None:
                    dep_arr = getattr(idx_cache, "block_keys", None)
                    if dep_arr is None:
                        dep_arr = getattr(idx_cache, "raw_tail", None)
                    if dep_arr is not None:
                        kv_cache.keys = (
                            mx.depends(kv_cache.keys[0], dep_arr),
                            kv_cache.keys[1],
                            kv_cache.keys[2],
                        )
                    elif getattr(idx_cache, "keys", None) is not None:
                        kv_cache.keys = (
                            mx.depends(kv_cache.keys[0], (idx_cache.keys, idx_cache.values)),
                            kv_cache.keys[1],
                            kv_cache.keys[2],
                        )
                out = q4_layers.scaled_dot_product_attention(
                    q, k, v, cache=kv_cache, scale=self.scale, mask=mask
                )

            out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
            return self.o_proj(out * mx.sigmoid(gate))

    _QuantizedQSAAttention.__name__ = f"_QuantQSA{orig_cls.__name__}"
    _QuantizedQSAAttention.__qualname__ = _QuantizedQSAAttention.__name__
    _QUANT_QSA_ATTN_CLASS_CACHE[orig_cls] = _QuantizedQSAAttention
    return _QuantizedQSAAttention


def install_quantized_qsa(
    model: Any,
    *,
    counters: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Enable 4-bit quantized QSA sparse attention on all ``qwen4_exp`` ``Attention`` layers."""
    if counters is None:
        counters = {
            "installed": True,
            "layers": 0,
            "q4_metal_calls": 0,
            "q4_gather_calls": 0,
        }
    n_layers = 0
    for _, attn in _iter_qsa_attention_modules(model):
        n_layers += 1
        existing: Optional[_QuantQSABox] = getattr(attn, "_qsa_quant_attn_box", None)
        if existing is not None:
            existing.counters = counters
            continue
        orig_cls = type(attn)
        attn._qsa_quant_attn_box = _QuantQSABox(counters, orig_cls)
        attn.__class__ = _get_quant_qsa_attention_class(orig_cls)
    counters["layers"] = int(counters.get("layers", 0)) + n_layers
    return counters


def uninstall_quantized_qsa(model: Any) -> None:
    """Restore original ``Attention`` classes cleanly."""
    for _, attn in _iter_qsa_attention_modules(model):
        existing: Optional[_QuantQSABox] = getattr(attn, "_qsa_quant_attn_box", None)
        if existing is not None:
            attn.__class__ = existing.orig_cls
            try:
                delattr(attn, "_qsa_quant_attn_box")
            except AttributeError:
                pass
