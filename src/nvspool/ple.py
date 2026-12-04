"""Disk-streamed Per-Layer Embedding (PLE) n-gram tables for Qwen4 MoE.

Qwen4-35B-A3B stores 16 huge n-gram hash embedding tables (~10M rows x 128 dim each,
~11.5 GB at 4-bit) inside layer 1's PLE block, yet each token reads only 1 row per head
(16 rows = 1.15 KB total at 4-bit). Streaming those rows from disk with a bounded LRU
row cache cuts resident memory by ~11.5 GB while staying bit-identical to the resident
table.

Supports both NVSpool layouts:
- "packed" (`ple.bin`): each row stores its parts (weight, scales, biases) back to back
  so one row is one pread call (72 bytes at 4-bit g64 d=128).
- "source" (indexed checkpoint): reads each part straight from the checkpoint's
  safetensors files with zero extra disk copy.
"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import threading
import time

import numpy as np

from nvspool.store import NP_DTYPE, _open_nocache, _pread_full


def _keep_last(x, n, lengths):
    """Last `n` steps of `x`; matches mlx_lm.models.qwen4_exp.layers._keep_last."""
    import mlx.core as mx

    if lengths is None:
        return mx.contiguous(x[:, -n:])
    positions = mx.clip(lengths, 0, x.shape[1] - n)[:, None] + mx.arange(n)
    if x.ndim == 3:
        positions = positions[..., None]
    return mx.take_along_axis(x, positions, axis=1)


def _open_ple(path):
    """Open a PLE backing file, honouring NVSPOOL_PLE_NOCACHE (default 1 = F_NOCACHE)."""
    if os.environ.get("NVSPOOL_PLE_NOCACHE", "1") == "0":
        return os.open(path, os.O_RDONLY)
    return _open_nocache(path)


def _pread_exact(fd, nbytes, offset):
    chunks = []
    done = 0
    while done < nbytes:
        chunk = os.pread(fd, nbytes - done, offset + done)
        if not chunk:
            raise IOError(f"short PLE read at {offset + done}")
        chunks.append(chunk)
        done += len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


class PleStore:
    """pread-based row reader + bounded LRU cache for offloaded PLE n-gram tables."""

    def __init__(self, packed, man, threads=8, cache_mb=64):
        self.root = Path(packed)
        self.man = man
        self.layout = man.get("layout", "packed")
        self.layers = {L["layer"]: L for L in man.get("ple_layers", ())}
        self.fd = None
        self.src_fds = {}
        if self.layout == "source":
            src = Path(man["source"])
            files = {
                p["file"]
                for L in self.layers.values()
                for h in L["heads"]
                for p in h["parts"]
            }
            self.src_fds = {name: _open_ple(src / name) for name in sorted(files)}
        else:
            ple_file = (man.get("ple_file") or {}).get("file", "ple.bin")
            self.fd = _open_ple(self.root / ple_file)

        total_heads = sum(len(L["heads"]) for L in self.layers.values())
        max_row = max((h["row_bytes"] for L in self.layers.values() for h in L["heads"]), default=72)
        # Account for bytes payload + Python dict/tuple overhead (~96 B per entry)
        per_entry = max_row + 96
        cap_total = max(0, int(cache_mb * 2**20) // per_entry) if cache_mb else 0
        self.head_cap = max(1024, cap_total // max(1, total_heads)) if cap_total else 0
        self._caches = {
            (layer, h["head"]): OrderedDict()
            for layer, L in self.layers.items()
            for h in L["heads"]
        }
        self._locks = {k: threading.Lock() for k in self._caches}
        max_workers = max(1, min(max(threads, 8), max(1, total_heads)))
        self.pool = ThreadPoolExecutor(max_workers=max_workers)
        self.stats = {"lookups": 0, "hits": 0, "misses": 0, "bytes": 0, "read_seconds": 0.0}
        self._stats_lock = threading.Lock()

    def read_row_bytes(self, layer, head, row):
        """Read a single row's raw packed bytes (parts concatenated in manifest order)."""
        h = self.layers[layer]["heads"][head]
        r = int(row)
        if self.layout != "source":
            return _pread_exact(self.fd, h["row_bytes"], h["offset"] + r * h["row_bytes"])
        buf = bytearray(h["row_bytes"])
        for p in h["parts"]:
            per = p["nbytes"]
            buf[p["offset"]:p["offset"] + per] = _pread_exact(
                self.src_fds[p["file"]], per, p["src_start"] + r * per
            )
        return bytes(buf)

    def _fetch_head_raw(self, layer, h_meta, unique_rows):
        """Return contiguous uint8 array [len(unique_rows), row_bytes] for one head."""
        head = h_meta["head"]
        row_bytes = h_meta["row_bytes"]
        n = len(unique_rows)
        out = np.empty((n, row_bytes), dtype=np.uint8)
        cache = self._caches[(layer, head)]
        lock = self._locks[(layer, head)]
        misses = []
        hits = 0
        if self.head_cap:
            with lock:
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
            # Sort ascending by row offset so multi-row prefill reads sweep forward on disk.
            if len(misses) > 1:
                misses.sort(key=lambda pair: pair[1])
            fetched = []
            if self.layout != "source":
                base = h_meta["offset"]
                fd = self.fd
                for i, ri in misses:
                    raw = _pread_exact(fd, row_bytes, base + ri * row_bytes)
                    out[i] = np.frombuffer(raw, dtype=np.uint8)
                    nbytes += row_bytes
                    if self.head_cap:
                        fetched.append((ri, raw))
            else:
                parts = h_meta["parts"]
                fds = self.src_fds
                for i, ri in misses:
                    buf = bytearray(row_bytes)
                    for p in parts:
                        per = p["nbytes"]
                        buf[p["offset"]:p["offset"] + per] = _pread_exact(
                            fds[p["file"]], per, p["src_start"] + ri * per
                        )
                    raw = bytes(buf)
                    out[i] = np.frombuffer(raw, dtype=np.uint8)
                    nbytes += row_bytes
                    if self.head_cap:
                        fetched.append((ri, raw))
            if self.head_cap and fetched:
                with lock:
                    cap = self.head_cap
                    for ri, raw in fetched:
                        cache[ri] = raw
                        cache.move_to_end(ri)
                        if len(cache) > cap:
                            cache.popitem(last=False)
        elapsed = time.perf_counter() - t0
        with self._stats_lock:
            self.stats["lookups"] += n
            self.stats["hits"] += hits
            self.stats["misses"] += len(misses)
            self.stats["bytes"] += nbytes
            self.stats["read_seconds"] += elapsed
        return out

    def lookup(self, layer, rows_np):
        """Look up rows_np [B, S, H] int64 and return concatenated mx.array [B, S, ple_embed_dim]."""
        import mlx.core as mx

        L = self.layers[layer]
        heads = L["heads"]
        B, S, H = rows_np.shape
        flat = rows_np.reshape(-1, H)

        uniq_invs = [np.unique(flat[:, h], return_inverse=True) for h in range(H)]
        if H > 1:
            raws = list(self.pool.map(
                lambda args: self._fetch_head_raw(layer, args[0], args[1]),
                [(heads[h], uniq_invs[h][0]) for h in range(H)],
            ))
        else:
            raws = [self._fetch_head_raw(layer, heads[0], uniq_invs[0][0])]

        pieces = []
        for h, raw in enumerate(raws):
            h_meta = heads[h]
            u = raw.shape[0]
            tensors = {}
            for p in h_meta["parts"]:
                a = np.ascontiguousarray(raw[:, p["offset"]:p["offset"] + p["nbytes"]]).view(NP_DTYPE[p["dtype"]])
                t = mx.array(a.reshape(u, *p["shape"]))
                if p["dtype"] == "BF16":
                    t = t.view(mx.bfloat16)
                tensors[p["part"]] = t
            if "scales" in tensors:
                kw = {"group_size": h_meta["group_size"], "bits": h_meta["bits"]}
                mode = h_meta.get("mode", "affine")
                if mode != "affine":
                    kw["mode"] = mode
                deq = mx.dequantize(
                    tensors["weight"],
                    scales=tensors["scales"],
                    biases=tensors.get("biases"),
                    **kw,
                )
            else:
                deq = tensors["weight"]
            inv = uniq_invs[h][1]
            pieces.append(deq[mx.array(inv.astype(np.uint32))].reshape(B, S, -1))
        return mx.concatenate(pieces, axis=-1)

    def reset_stats(self):
        with self._stats_lock:
            self.stats = {"lookups": 0, "hits": 0, "misses": 0, "bytes": 0, "read_seconds": 0.0}

    def close(self):
        self.pool.shutdown()
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        for fd in self.src_fds.values():
            os.close(fd)
        self.src_fds.clear()
        for c in self._caches.values():
            c.clear()


def _make_disk_ngram_class():
    import mlx.core as mx
    import mlx.nn as nn

    class DiskNGramEmbedding(nn.Module):
        """Drop-in replacement for qwen4_exp.layers.NGramEmbedding backed by PleStore.

        Holds zero MLX weight parameters so nn.quantize and load_weights(strict=True)
        skip the offloaded n-gram tables while keeping hash constants and cache[3]
        behaviour identical to stock NGramEmbedding.
        """

        def __init__(self, stock, store, layer):
            super().__init__()
            self.ngram_size = stock.ngram_size
            self.heads_per_ngram = stock.heads_per_ngram
            self.ngram_heads = stock.ngram_heads
            self.eos_token_id = stock.eos_token_id
            self.head_vocab_sizes = list(stock.head_vocab_sizes)
            self._mults = stock._mults
            self._sizes = stock._sizes
            self._offsets = stock._offsets
            self._ple_store = store
            self._ple_layer = int(layer)

        def _ngram_tokens(self, history):
            n, eos = self.ngram_size, self.eos_token_id
            new = history.shape[1] - (n - 1)
            tokens = [history[:, n - 1 :], history[:, n - 2 : n - 2 + new]]
            for s in range(2, n):
                older = history[:, n - 1 - s : n - 1 - s + new]
                tokens.append(mx.where(tokens[-1] == eos, eos, older))
            return tokens

        def __call__(self, ids, cache=None):
            n, eos = self.ngram_size, self.eos_token_id
            if cache is not None and cache[3] is not None:
                prev = cache[3] ^ eos
            else:
                prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
            history = mx.concatenate([prev, ids], axis=1)
            if cache is not None:
                cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos

            tokens = self._ngram_tokens(history.astype(mx.int64))
            mixed = tokens[0] * self._mults[0]
            rows = []
            for s in range(1, n):
                mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
                lo = (s - 1) * self.heads_per_ngram
                rows.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
            rows = mx.concatenate(rows, axis=-1)
            mx.eval(rows)
            return self._ple_store.lookup(self._ple_layer, np.asarray(rows, dtype=np.int64))

    return DiskNGramEmbedding


_DISK_NGRAM_CLS = None


def DiskNGramEmbedding(stock, store, layer):
    global _DISK_NGRAM_CLS
    if _DISK_NGRAM_CLS is None:
        _DISK_NGRAM_CLS = _make_disk_ngram_class()
    return _DISK_NGRAM_CLS(stock, store, layer)
