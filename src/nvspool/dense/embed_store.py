"""Disk-backed ``embed_tokens`` store with ``F_NOCACHE`` + bounded LRU cache.

Streams packed quantized embedding rows (``embed.bin``) directly from NVMe via
``O_RDONLY`` + ``F_NOCACHE`` ``os.pread`` (zero OS page-cache bloat, zero disk writes),
maintaining a bounded ``OrderedDict`` LRU cache (default 16 MiB), optional L1
``VocabBitset`` hot-row admission gating, and exact I/O statistics.
"""

from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import threading
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nvspool.store import NP_DTYPE, _open_nocache


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    """Read exactly ``nbytes`` starting at ``offset`` via ``os.pread``."""
    chunks: list[bytes] = []
    done = 0
    while done < nbytes:
        chunk = os.pread(fd, nbytes - done, offset + done)
        if not chunk:
            raise IOError(f"Short embed.bin read at offset {offset + done} (wanted {nbytes}, got {done})")
        chunks.append(chunk)
        done += len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


class EmbedStore:
    """``F_NOCACHE`` ``O_RDONLY`` row reader + bounded ``OrderedDict`` LRU for ``embed.bin``."""

    def __init__(
        self,
        store_dir: str | Path,
        embed_meta: dict[str, Any],
        *,
        cache_mb: int = 16,
        hot_bitset: Any = None,
    ) -> None:
        self.root = Path(store_dir)
        self.meta = dict(embed_meta)
        self.file_name = str(embed_meta.get("file", "embed.bin"))
        self.path = self.root / self.file_name
        self.vocab_size = int(embed_meta["vocab_size"])
        self.hidden_size = int(embed_meta["hidden_size"])
        self.bits = int(embed_meta.get("bits", 4))
        self.group_size = int(embed_meta.get("group_size", 64))
        self.mode = str(embed_meta.get("mode", "affine"))
        self.row_bytes = int(embed_meta["row_bytes"])
        self.parts: list[dict[str, Any]] = list(embed_meta["parts"])

        if self.vocab_size <= 0 or self.hidden_size <= 0 or self.row_bytes <= 0:
            raise ValueError(
                f"Invalid embed metadata: vocab={self.vocab_size}, hidden={self.hidden_size}, "
                f"row_bytes={self.row_bytes}"
            )

        self.fd: int | None = _open_nocache(self.path, os.O_RDONLY)

        # Account for raw row bytes + Python OrderedDict entry overhead (~96 B)
        per_entry = self.row_bytes + 96
        self.cache_mb = max(0, int(cache_mb))
        self.cache_cap = (self.cache_mb * (1 << 20)) // per_entry if self.cache_mb > 0 else 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self.hot_bitset: Any = hot_bitset
        self._lock = threading.Lock()
        self.stats: dict[str, Any] = {
            "lookups": 0,
            "hits": 0,
            "misses": 0,
            "bytes": 0,
            "read_seconds": 0.0,
            "hot_gate_admitted": 0,
            "hot_gate_bypassed": 0,
        }
        self._closed = False

    def set_hot_bitset(self, hot_bitset: Any) -> None:
        """Attach or replace an optional L1 ``VocabBitset`` LRU hot-row admission gate."""
        with self._lock:
            self.hot_bitset = hot_bitset

    def read_row_bytes(self, row: int) -> bytes:
        """Read one packed row directly from disk (bypasses LRU cache)."""
        if self._closed or self.fd is None:
            raise RuntimeError("EmbedStore is closed")
        r = int(row)
        if r < 0 or r >= self.vocab_size:
            raise IndexError(f"Token id {r} out of bounds for vocab_size={self.vocab_size}")
        return _pread_exact(self.fd, self.row_bytes, r * self.row_bytes)

    def _fetch_rows_raw(self, unique_rows: np.ndarray) -> np.ndarray:
        """Fetch raw packed bytes ``[len(unique_rows), row_bytes]`` using LRU + coalesced pread."""
        if self._closed or self.fd is None:
            raise RuntimeError("EmbedStore is closed")

        n = len(unique_rows)
        row_bytes = self.row_bytes
        out = np.empty((n, row_bytes), dtype=np.uint8)
        misses: list[tuple[int, int]] = []
        hits = 0

        if self.cache_cap > 0:
            with self._lock:
                cache = self._cache
                for i, r in enumerate(unique_rows):
                    ri = int(r)
                    raw = cache.get(ri)
                    if raw is not None:
                        cache.move_to_end(ri)
                        out[i] = np.frombuffer(raw, dtype=np.uint8)
                        hits += 1
                    else:
                        misses.append((i, ri))
        else:
            misses = [(i, int(r)) for i, r in enumerate(unique_rows)]

        nbytes = 0
        t0 = time.perf_counter()
        if misses:
            if len(misses) > 1:
                misses.sort(key=lambda pair: pair[1])
            fetched: list[tuple[int, bytes]] = []
            fd = self.fd
            idx = 0
            total_misses = len(misses)
            # Coalesce adjacent contiguous row IDs into a single forward pread (0 extra bytes read).
            while idx < total_misses:
                run_start = idx
                start_row = misses[idx][1]
                end_row = start_row
                idx += 1
                while idx < total_misses and misses[idx][1] == end_row + 1:
                    end_row += 1
                    idx += 1
                run_len = idx - run_start
                span_bytes = run_len * row_bytes
                raw_span = _pread_exact(fd, span_bytes, start_row * row_bytes)
                nbytes += span_bytes
                if run_len == 1:
                    out_pos, ri = misses[run_start]
                    out[out_pos] = np.frombuffer(raw_span, dtype=np.uint8)
                    if self.cache_cap > 0:
                        fetched.append((ri, raw_span))
                else:
                    span_view = np.frombuffer(raw_span, dtype=np.uint8).reshape(run_len, row_bytes)
                    for k in range(run_len):
                        out_pos, ri = misses[run_start + k]
                        out[out_pos] = span_view[k]
                        if self.cache_cap > 0:
                            fetched.append((ri, raw_span[k * row_bytes : (k + 1) * row_bytes]))

            if self.cache_cap > 0 and fetched:
                with self._lock:
                    cache = self._cache
                    cap = self.cache_cap
                    bitset = self.hot_bitset
                    admitted = 0
                    bypassed = 0
                    for ri, raw in fetched:
                        if bitset is not None and len(cache) >= cap and not bitset.contains(ri):
                            bypassed += 1
                            continue
                        cache[ri] = raw
                        cache.move_to_end(ri)
                        admitted += 1
                        if len(cache) > cap:
                            cache.popitem(last=False)
                    self.stats["hot_gate_admitted"] += admitted
                    self.stats["hot_gate_bypassed"] += bypassed

        elapsed = time.perf_counter() - t0
        with self._lock:
            self.stats["lookups"] += n
            self.stats["hits"] += hits
            self.stats["misses"] += len(misses)
            self.stats["bytes"] += nbytes
            self.stats["read_seconds"] += elapsed
        return out

    def _infer_output_dtype(self) -> mx.Dtype:
        for p in self.parts:
            if p["part"] in ("scales", "weight"):
                dt = p["dtype"]
                if dt == "BF16":
                    return mx.bfloat16
                if dt == "F16":
                    return mx.float16
                if dt == "F32":
                    return mx.float32
        return mx.bfloat16

    def lookup(self, ids: mx.array | np.ndarray) -> mx.array:
        """Look up embeddings for token IDs of arbitrary shape ``(*shape)`` -> ``(*shape, hidden_size)``."""
        if isinstance(ids, mx.array):
            mx.eval(ids)
            ids_np = np.asarray(ids, dtype=np.int64)
        else:
            ids_np = np.asarray(ids, dtype=np.int64)

        orig_shape = ids_np.shape
        if ids_np.size == 0:
            return mx.zeros((*orig_shape, self.hidden_size), dtype=self._infer_output_dtype())

        flat = ids_np.reshape(-1)
        min_id = int(flat.min())
        max_id = int(flat.max())
        if min_id < 0 or max_id >= self.vocab_size:
            raise IndexError(
                f"Token ids range [{min_id}, {max_id}] out of bounds for vocab_size={self.vocab_size}"
            )

        uniq, inv = np.unique(flat, return_inverse=True)
        raw = self._fetch_rows_raw(uniq)
        u = raw.shape[0]

        tensors: dict[str, mx.array] = {}
        for p in self.parts:
            sl = np.ascontiguousarray(raw[:, p["offset"] : p["offset"] + p["nbytes"]]).view(
                NP_DTYPE[p["dtype"]]
            )
            t = mx.array(sl.reshape(u, *p["shape"]))
            if p["dtype"] == "BF16":
                t = t.view(mx.bfloat16)
            tensors[p["part"]] = t

        if "scales" in tensors:
            kw: dict[str, Any] = {"group_size": self.group_size, "bits": self.bits}
            if self.mode != "affine":
                kw["mode"] = self.mode
            deq = mx.dequantize(
                tensors["weight"],
                scales=tensors["scales"],
                biases=tensors.get("biases"),
                **kw,
            )
        else:
            deq = tensors["weight"]

        gathered = deq[mx.array(inv.astype(np.uint32))]
        return gathered.reshape(*orig_shape, self.hidden_size)

    def reset_stats(self) -> None:
        with self._lock:
            self.stats = {
                "lookups": 0,
                "hits": 0,
                "misses": 0,
                "bytes": 0,
                "read_seconds": 0.0,
                "hot_gate_admitted": 0,
                "hot_gate_bypassed": 0,
            }

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            s = dict(self.stats)
            s["cache_entries"] = len(self._cache)
            s["cache_cap"] = self.cache_cap
            s["hot_bitset_bytes"] = int(self.hot_bitset.nbytes) if self.hot_bitset is not None else 0
            return s

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
            self._cache.clear()

    def __enter__(self) -> EmbedStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class DiskEmbedTokens(nn.Module):
    """Drop-in replacement for ``model.model.language_model.embed_tokens`` backed by ``EmbedStore``.

    Holds zero MLX weight parameters (``self.parameters() == {}``) so ``nn.quantize`` and
    ``model.load_weights(core_weights, strict=True)`` cleanly skip ``embed_tokens``.
    """

    def __init__(self, store: EmbedStore) -> None:
        super().__init__()
        self._embed_store = store
        self.num_embeddings = store.vocab_size
        self.dims = store.hidden_size

    def __call__(self, x: mx.array) -> mx.array:
        return self._embed_store.lookup(x)

    def as_linear(self, x: mx.array) -> mx.array:
        raise NotImplementedError(
            "DiskEmbedTokens does not support tied lm_head via as_linear(); "
            "use untied lm_head."
        )
