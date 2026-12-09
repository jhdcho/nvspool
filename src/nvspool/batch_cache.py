"""Safe cross-family batch cache utilities (merge, extend, filter, extract, sizing).

Wraps mlx_lm.models.cache (`KVCache`, `BatchKVCache`, `RotatingKVCache`,
`BatchRotatingKVCache`, `ArraysCache`, `CacheList`) so continuous batching works
identically across Qwen3.6, Qwen4 (including ArraysCache(4) with optional None
slots and PLE cache[3]), Gemma 4 (sliding + global KV), and GLM-4.7-Flash (MLA).
"""

import mlx.core as mx
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    CacheList,
    KVCache,
    RotatingKVCache,
)


def _merge_arrays(caches):
    """Merge a list of single-sequence ArraysCache objects safely.

    Fixes upstream mlx-lm's ArraysCache.merge() which calls next(iter(...))
    without a default and raises StopIteration when a slot (such as slot 2 in
    Qwen4's 4-slot ArraysCache) is None across every cache in the batch.
    """
    n_state = len(caches[0].cache)
    B = len(caches)
    out = ArraysCache(n_state)
    if all(c.empty() for c in caches):
        out.left_padding = mx.array([0] * B)
        return out

    for e in range(n_state):
        c_init = next((c[e] for c in caches if c[e] is not None), None)
        if c_init is None:
            out[e] = None
            continue
        shape = list(c_init.shape)
        shape[0] = B
        buf = mx.zeros(shape, c_init.dtype)
        for i, c in enumerate(caches):
            if c[e] is not None:
                buf[i : i + 1] = c[e]
        out[e] = buf
    return out


def _extract_arrays(cache, idx):
    """Extract slot idx from a batched ArraysCache safely (preserving None slots)."""
    out = ArraysCache(len(cache.cache))
    out.cache = [mx.contiguous(c[idx : idx + 1]) if c is not None else None for c in cache.cache]
    return out


def _to_batch_one(layer_cache):
    """Convert a single-sequence layer cache into its batch-capable counterpart (B=1)."""
    if isinstance(layer_cache, (BatchKVCache, BatchRotatingKVCache)):
        return layer_cache
    if isinstance(layer_cache, KVCache):
        return BatchKVCache.merge([layer_cache])
    if isinstance(layer_cache, RotatingKVCache):
        return BatchRotatingKVCache.merge([layer_cache])
    if isinstance(layer_cache, ArraysCache):
        return _merge_arrays([layer_cache])
    if isinstance(layer_cache, CacheList):
        return CacheList(*[_to_batch_one(c) for c in layer_cache.caches])
    raise TypeError(f"unsupported cache type for batching: {type(layer_cache).__name__}")


def _merge_one(layer_caches):
    first = layer_caches[0]
    if isinstance(first, KVCache):
        return BatchKVCache.merge(layer_caches)
    if isinstance(first, RotatingKVCache):
        return BatchRotatingKVCache.merge(layer_caches)
    if isinstance(first, ArraysCache):
        return _merge_arrays(layer_caches)
    if isinstance(first, CacheList):
        n = len(first.caches)
        return CacheList(*[_merge_one([c.caches[j] for c in layer_caches]) for j in range(n)])
    if isinstance(first, (BatchKVCache, BatchRotatingKVCache)):
        out = first
        for extra in layer_caches[1:]:
            out.extend(extra)
        return out
    raise TypeError(f"unsupported cache type for merge: {type(first).__name__}")


def _extend_one(dst, src):
    if isinstance(dst, CacheList):
        for d, s in zip(dst.caches, src.caches):
            _extend_one(d, s)
        return
    if isinstance(src, (KVCache, RotatingKVCache)):
        src = _to_batch_one(src)
    dst.extend(src)


def _filter_one(layer_cache, keep_mx):
    if isinstance(layer_cache, CacheList):
        for c in layer_cache.caches:
            _filter_one(c, keep_mx)
        return
    layer_cache.filter(keep_mx)


def _extract_one(layer_cache, idx):
    if isinstance(layer_cache, CacheList):
        return CacheList(*[_extract_one(c, idx) for c in layer_cache.caches])
    if isinstance(layer_cache, ArraysCache):
        return _extract_arrays(layer_cache, idx)
    return layer_cache.extract(idx)


def to_batch_cache(single_cache):
    """Upgrade a single-sequence model cache (list[layer_cache]) to B=1 batch form."""
    return [_to_batch_one(c) for c in single_cache]


def merge_caches(caches_list):
    """Merge B single-sequence model caches into one batched model cache."""
    if not caches_list:
        raise ValueError("caches_list must be non-empty")
    if len(caches_list) == 1:
        return to_batch_cache(caches_list[0])
    n_layers = len(caches_list[0])
    return [_merge_one([mc[l] for mc in caches_list]) for l in range(n_layers)]


def extend_batch_cache(batch_cache, single_or_batch_cache):
    """In-place append a newly prefilled sequence cache onto an active batch cache."""
    if len(batch_cache) != len(single_or_batch_cache):
        raise ValueError("cache layer count mismatch")
    for dst, src in zip(batch_cache, single_or_batch_cache):
        _extend_one(dst, src)
    return batch_cache


def filter_batch_cache(batch_cache, keep_indices):
    """In-place keep only the specified slot indices in an active batch cache."""
    keep_mx = mx.array([int(i) for i in keep_indices], dtype=mx.int32)
    for c in batch_cache:
        _filter_one(c, keep_mx)
    return batch_cache


def extract_single_cache(batch_cache, idx):
    """Extract slot idx from a batch cache as a standalone single-sequence cache."""
    return [_extract_one(c, int(idx)) for c in batch_cache]


def _layer_bytes(c):
    if isinstance(c, CacheList):
        return sum(_layer_bytes(x) for x in c.caches)
    return int(c.nbytes)


def _layer_padding_waste_bytes(c):
    if isinstance(c, CacheList):
        return sum(_layer_padding_waste_bytes(x) for x in c.caches)
    if isinstance(c, (BatchKVCache, BatchRotatingKVCache)) and c.keys is not None and c.left_padding is not None:
        pad_tokens = int(mx.maximum(c.left_padding, 0).sum().item())
        if pad_tokens <= 0:
            return 0
        # keys: [B, H, L, Dk], values: [B, H, L, Dv]
        bpt = (c.keys.shape[1] * c.keys.shape[3] * c.keys.dtype.size
               + c.values.shape[1] * c.values.shape[3] * c.values.dtype.size)
        return pad_tokens * bpt
    return 0


def batch_cache_bytes(cache):
    """Total live bytes across all layers of a single or batched model cache."""
    return sum(_layer_bytes(c) for c in cache)


def batch_padding_waste_bytes(cache):
    """Total left-padding KV bytes wasted across all BatchKVCache layers."""
    return sum(_layer_padding_waste_bytes(c) for c in cache)


def _collect_arrays(obj, out):
    if obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_arrays(item, out)
    elif isinstance(obj, mx.array):
        out.append(obj)


def eval_cache(cache):
    """Evaluate every non-None MLX array inside a model cache."""
    arrs = []
    for c in cache:
        _collect_arrays(c.state, arrs)
        if hasattr(c, "left_padding") and isinstance(c.left_padding, mx.array):
            arrs.append(c.left_padding)
        if hasattr(c, "offset") and isinstance(c.offset, mx.array):
            arrs.append(c.offset)
        if hasattr(c, "lengths") and isinstance(c.lengths, mx.array):
            arrs.append(c.lengths)
    if arrs:
        mx.eval(arrs)
