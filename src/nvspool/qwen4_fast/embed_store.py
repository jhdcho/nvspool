"""Disk-backed ``embed_tokens`` store with zero-copy ``source`` and packed ``embed.bin`` layouts.

Offloads the quantized ``model.embed_tokens`` table (~0.27 GiB on ``Qwen4-35B-A3B``) from
unified RAM using ``O_RDONLY`` + ``F_NOCACHE`` ``os.pread`` (zero OS page-cache bloat,
0 B written during inference), a bounded 16 MiB ``OrderedDict`` LRU, and an L1d
``nvspool.dense.bitwise_vocab.VocabBitset`` fast-hit gate.

Supports two layouts:
  - ``layout="source"`` (default, ``+0 B`` extra disk): reads exact byte offsets directly from
    ``store_dir/core.safetensors`` via ``nvspool.inspect.read_header()`` + ``F_NOCACHE`` ``os.pread``.
  - ``layout="packed"`` (optional sidecar): reads interleaved rows from ``embed.bin`` created via
    ``pack_embed_sidecar(store_dir, out_path)`` in a single ``pread`` per missing row.
"""

from __future__ import annotations

from collections import OrderedDict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nvspool.dense.bitwise_vocab import VocabBitset
from nvspool.inspect import read_header
from nvspool.store import F_NOCACHE, NP_DTYPE, _open_nocache

_EMBED_PREFIX_CANDIDATES: tuple[str, ...] = (
    "model.embed_tokens",
    "model.language_model.embed_tokens",
    "language_model.model.embed_tokens",
    "embed_tokens",
)

_DTYPE_ITEMSIZE: dict[str, int] = {
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U16": 2,
    "BF16": 2,
    "F16": 2,
    "U8": 1,
    "I8": 1,
}

_NOCACHE_WRITE_CHUNK: int = 4 * 1024 * 1024  # 4 MiB chunks


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    """Read exactly ``nbytes`` starting at ``offset`` via ``os.pread``."""
    chunks: list[bytes] = []
    done = 0
    while done < nbytes:
        chunk = os.pread(fd, nbytes - done, offset + done)
        if not chunk:
            raise IOError(
                f"Short embed read at offset {offset + done} (wanted {nbytes}, got {done})"
            )
        chunks.append(chunk)
        done += len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _find_embed_prefix(header: dict[str, Any]) -> str:
    for prefix in _EMBED_PREFIX_CANDIDATES:
        if f"{prefix}.weight" in header:
            return prefix
    for key in header:
        if key.endswith("embed_tokens.weight"):
            return key[: -len(".weight")]
    raise KeyError("Could not find `embed_tokens.weight` in core.safetensors header")


def _infer_embed_spec_from_core(store_dir: Path) -> dict[str, Any]:
    """Parse ``core.safetensors`` header (+ ``config.json``) to extract exact ``embed_tokens`` layout."""
    core_path = store_dir / "core.safetensors"
    if not core_path.is_file():
        raise FileNotFoundError(f"core.safetensors not found in {store_dir}")

    data_start, header = read_header(core_path)
    prefix = _find_embed_prefix(header)
    w_info = header[f"{prefix}.weight"]
    w_dtype = str(w_info["dtype"])
    w_shape = [int(d) for d in w_info["shape"]]
    if len(w_shape) != 2:
        raise ValueError(f"Expected 2D embed weight, got shape={w_shape}")
    vocab_size, w_cols = w_shape

    config_path = store_dir / "config.json"
    cfg: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    quant_cfg = cfg.get("quantization") if isinstance(cfg.get("quantization"), dict) else {}

    s_key = f"{prefix}.scales"
    b_key = f"{prefix}.biases"
    is_quantized = s_key in header

    if is_quantized:
        s_info = header[s_key]
        s_dtype = str(s_info["dtype"])
        s_shape = [int(d) for d in s_info["shape"]]
        s_cols = s_shape[1]

        mod_q = quant_cfg.get(prefix) if isinstance(quant_cfg.get(prefix), dict) else None
        if mod_q is None:
            for alt in _EMBED_PREFIX_CANDIDATES:
                if isinstance(quant_cfg.get(alt), dict):
                    mod_q = quant_cfg[alt]
                    break

        hidden_size = int(text_cfg.get("hidden_size", 0))
        if mod_q is not None and "bits" in mod_q and "group_size" in mod_q:
            bits = int(mod_q["bits"])
            group_size = int(mod_q["group_size"])
            mode = str(mod_q.get("mode", quant_cfg.get("mode", "affine")))
            if hidden_size <= 0:
                hidden_size = s_cols * group_size
        else:
            if hidden_size <= 0:
                bits = int(quant_cfg.get("bits", 4))
                group_size = int(quant_cfg.get("group_size", 64))
                hidden_size = s_cols * group_size
            else:
                group_size = hidden_size // s_cols
                bits = (w_cols * 32) // hidden_size
            mode = str(quant_cfg.get("mode", "affine"))

        w_row_bytes = w_cols * _DTYPE_ITEMSIZE[w_dtype]
        s_row_bytes = s_cols * _DTYPE_ITEMSIZE[s_dtype]
        parts: list[dict[str, Any]] = [
            {
                "part": "weight",
                "key": f"{prefix}.weight",
                "dtype": w_dtype,
                "shape": [w_cols],
                "offset": 0,
                "nbytes": w_row_bytes,
                "source_offset": int(data_start + w_info["data_offsets"][0]),
            },
            {
                "part": "scales",
                "key": s_key,
                "dtype": s_dtype,
                "shape": [s_cols],
                "offset": w_row_bytes,
                "nbytes": s_row_bytes,
                "source_offset": int(data_start + s_info["data_offsets"][0]),
            },
        ]
        row_bytes = w_row_bytes + s_row_bytes
        if b_key in header:
            b_info = header[b_key]
            b_dtype = str(b_info["dtype"])
            b_cols = int(b_info["shape"][1])
            b_row_bytes = b_cols * _DTYPE_ITEMSIZE[b_dtype]
            parts.append(
                {
                    "part": "biases",
                    "key": b_key,
                    "dtype": b_dtype,
                    "shape": [b_cols],
                    "offset": row_bytes,
                    "nbytes": b_row_bytes,
                    "source_offset": int(data_start + b_info["data_offsets"][0]),
                }
            )
            row_bytes += b_row_bytes
    else:
        hidden_size = w_cols
        bits = 0
        group_size = 0
        mode = "dense"
        w_row_bytes = w_cols * _DTYPE_ITEMSIZE[w_dtype]
        parts = [
            {
                "part": "weight",
                "key": f"{prefix}.weight",
                "dtype": w_dtype,
                "shape": [w_cols],
                "offset": 0,
                "nbytes": w_row_bytes,
                "source_offset": int(data_start + w_info["data_offsets"][0]),
            }
        ]
        row_bytes = w_row_bytes

    return {
        "prefix": prefix,
        "core_file": str(core_path),
        "vocab_size": int(vocab_size),
        "hidden_size": int(hidden_size),
        "quantized": is_quantized,
        "bits": int(bits),
        "group_size": int(group_size),
        "mode": mode,
        "row_bytes": int(row_bytes),
        "parts": parts,
    }


def pack_embed_sidecar(
    store_dir: str | Path,
    out_path: str | Path,
    *,
    chunk_rows: int = 4096,
) -> dict[str, Any]:
    """Pack ``model.embed_tokens`` rows from ``core.safetensors`` into a row-major ``embed.bin`` sidecar.

    Streams in ``chunk_rows`` slices and writes via ``O_WRONLY`` + ``F_NOCACHE`` + atomic
    ``os.replace`` so packing never pollutes the OS page cache. Also writes a sibling
    ``.meta.json`` descriptor alongside ``out_path``.
    """
    root = Path(store_dir)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    spec = _infer_embed_spec_from_core(root)

    vocab_size = spec["vocab_size"]
    row_bytes = spec["row_bytes"]
    parts = spec["parts"]
    core_path = Path(spec["core_file"])

    tmp_path = target.with_suffix(target.suffix + f".{os.getpid()}.tmp")
    hasher = hashlib.sha256()

    src_fd = _open_nocache(core_path, os.O_RDONLY)
    dst_fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    ok = False
    try:
        try:
            fcntl.fcntl(dst_fd, F_NOCACHE, 1)
        except OSError:
            pass

        dst_off = 0
        for start in range(0, vocab_size, max(1, int(chunk_rows))):
            n = min(int(chunk_rows), vocab_size - start)
            buf = np.empty((n, row_bytes), dtype=np.uint8)
            for p in parts:
                p_nbytes = int(p["nbytes"])
                p_off = int(p["offset"])
                src_off = int(p["source_offset"]) + start * p_nbytes
                raw = _pread_exact(src_fd, n * p_nbytes, src_off)
                buf[:, p_off : p_off + p_nbytes] = np.frombuffer(raw, dtype=np.uint8).reshape(n, p_nbytes)
            chunk_bytes = buf.tobytes()
            hasher.update(chunk_bytes)

            mv = memoryview(chunk_bytes)
            written = 0
            while written < len(mv):
                end = min(written + _NOCACHE_WRITE_CHUNK, len(mv))
                w = os.pwrite(dst_fd, mv[written:end], dst_off + written)
                if w <= 0:
                    raise OSError(f"Short sidecar pwrite at {dst_off + written}")
                written += w
            dst_off += len(mv)
        ok = True
    finally:
        os.close(src_fd)
        os.close(dst_fd)
        if not ok:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    os.replace(tmp_path, target)

    meta = {
        "schema_version": 1,
        "layout": "packed",
        "file": target.name,
        "prefix": spec["prefix"],
        "vocab_size": spec["vocab_size"],
        "hidden_size": spec["hidden_size"],
        "quantized": spec["quantized"],
        "bits": spec["bits"],
        "group_size": spec["group_size"],
        "mode": spec["mode"],
        "row_bytes": spec["row_bytes"],
        "parts": [
            {
                "part": p["part"],
                "dtype": p["dtype"],
                "shape": p["shape"],
                "offset": p["offset"],
                "nbytes": p["nbytes"],
            }
            for p in parts
        ],
        "sha256": hasher.hexdigest(),
        "total_bytes": int(vocab_size * row_bytes),
    }
    meta_path = target.with_suffix(".meta.json")
    meta_tmp = meta_path.with_suffix(meta_path.suffix + ".tmp")
    meta_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(meta_tmp, meta_path)

    meta["path"] = str(target)
    meta["meta_path"] = str(meta_path)
    return meta


def _raw_to_mx(raw_u8: np.ndarray, dtype_code: str, shape: tuple[int, ...]) -> mx.array:
    """Convert contiguous uint8 buffer slice to an MLX array with exact dtype and shape."""
    if dtype_code == "BF16":
        u16 = np.ascontiguousarray(raw_u8).view(np.uint16).reshape(shape)
        return mx.array(u16).view(mx.bfloat16)
    np_dt = NP_DTYPE[dtype_code]
    arr = np.ascontiguousarray(raw_u8).view(np_dt).reshape(shape)
    return mx.array(arr)


class Qwen4EmbedStore:
    """``F_NOCACHE`` ``O_RDONLY`` row reader + 16 MiB LRU + ``VocabBitset`` L1d fast-hit gate."""

    def __init__(
        self,
        store_dir: str | Path,
        *,
        layout: str = "source",
        cache_mb: int = 16,
        sidecar_path: Optional[str | Path] = None,
        hot_bitset: Optional[VocabBitset] = None,
    ) -> None:
        if layout not in ("source", "packed"):
            raise ValueError(f"Unsupported embed layout {layout!r}; expected 'source' or 'packed'")

        self.root = Path(store_dir)
        self.layout = str(layout)

        if self.layout == "source":
            spec = _infer_embed_spec_from_core(self.root)
            self.path = Path(spec["core_file"])
        else:
            self.path = Path(sidecar_path) if sidecar_path is not None else (self.root / "embed.bin")
            if not self.path.is_file():
                raise FileNotFoundError(f"Packed embed sidecar not found: {self.path}")
            meta_path = self.path.with_suffix(".meta.json")
            if meta_path.is_file():
                spec = json.loads(meta_path.read_text(encoding="utf-8"))
            else:
                spec = _infer_embed_spec_from_core(self.root)

        self.vocab_size = int(spec["vocab_size"])
        self.hidden_size = int(spec["hidden_size"])
        self.quantized = bool(spec.get("quantized", int(spec.get("bits", 0)) > 0))
        self.bits = int(spec.get("bits", 4))
        self.group_size = int(spec.get("group_size", 64))
        self.mode = str(spec.get("mode", "affine"))
        self.row_bytes = int(spec["row_bytes"])
        self.parts: list[dict[str, Any]] = list(spec["parts"])
        self._parts_by_name: dict[str, dict[str, Any]] = {str(p["part"]): p for p in self.parts}

        if self.vocab_size <= 0 or self.hidden_size <= 0 or self.row_bytes <= 0:
            raise ValueError(
                f"Invalid embed spec: vocab={self.vocab_size}, hidden={self.hidden_size}, "
                f"row_bytes={self.row_bytes}"
            )

        self.fd: Optional[int] = _open_nocache(self.path, os.O_RDONLY)

        per_entry = self.row_bytes + 96
        self.cache_mb = max(0, int(cache_mb))
        self.cache_cap = (self.cache_mb * (1 << 20)) // per_entry if self.cache_mb > 0 else 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()

        self.resident_bitset = VocabBitset(vocab_size=self.vocab_size)
        self.hot_bitset: Optional[VocabBitset] = hot_bitset
        self._lock = threading.Lock()
        self.stats: dict[str, Any] = {
            "lookups": 0,
            "hits": 0,
            "misses": 0,
            "bytes": 0,
            "read_seconds": 0.0,
            "bitset_fast_hits": 0,
        }
        self._closed = False

    def set_hot_bitset(self, hot_bitset: Optional[VocabBitset]) -> None:
        """Attach an optional admission-gate ``VocabBitset`` restricting LRU admission."""
        with self._lock:
            self.hot_bitset = hot_bitset

    def _read_row_from_disk(self, row: int) -> bytes:
        assert self.fd is not None
        if self.layout == "packed":
            return _pread_exact(self.fd, self.row_bytes, row * self.row_bytes)

        chunks: list[bytes] = []
        for p in self.parts:
            p_nbytes = int(p["nbytes"])
            src_off = int(p["source_offset"]) + row * p_nbytes
            chunks.append(_pread_exact(self.fd, p_nbytes, src_off))
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def _fetch_rows_raw(self, unique_rows: np.ndarray) -> np.ndarray:
        """Fetch raw packed bytes ``[len(unique_rows), row_bytes]`` via bitset + LRU + ascending pread."""
        if self._closed or self.fd is None:
            raise RuntimeError("Qwen4EmbedStore is closed")

        n = len(unique_rows)
        row_bytes = self.row_bytes
        out = np.empty((n, row_bytes), dtype=np.uint8)
        misses: list[tuple[int, int]] = []
        hits = 0
        bitset_hits = 0

        if self.cache_cap > 0:
            with self._lock:
                cache = self._cache
                res_bs = self.resident_bitset
                for i, r in enumerate(unique_rows):
                    ri = int(r)
                    if ri < 0 or ri >= self.vocab_size:
                        raise IndexError(f"Token id {ri} out of bounds for vocab_size={self.vocab_size}")
                    if res_bs.contains(ri):
                        raw = cache.get(ri)
                        if raw is not None:
                            cache.move_to_end(ri)
                            out[i] = np.frombuffer(raw, dtype=np.uint8)
                            hits += 1
                            bitset_hits += 1
                            continue
                    misses.append((i, ri))
        else:
            for i, r in enumerate(unique_rows):
                ri = int(r)
                if ri < 0 or ri >= self.vocab_size:
                    raise IndexError(f"Token id {ri} out of bounds for vocab_size={self.vocab_size}")
                misses.append((i, ri))

        bytes_read = 0
        read_s = 0.0
        if misses:
            misses.sort(key=lambda pair: pair[1])
            fetched_rows: list[tuple[int, int, bytes]] = []
            t0 = time.perf_counter()
            if self.layout == "packed":
                for out_idx, ri in misses:
                    raw = _pread_exact(self.fd, row_bytes, ri * row_bytes)
                    bytes_read += row_bytes
                    fetched_rows.append((out_idx, ri, raw))
            else:
                part_bufs = [bytearray(row_bytes) for _ in misses]
                for p in self.parts:
                    p_nbytes = int(p["nbytes"])
                    p_off = int(p["offset"])
                    p_src = int(p["source_offset"])
                    for m_i, (_, ri) in enumerate(misses):
                        raw_p = _pread_exact(self.fd, p_nbytes, p_src + ri * p_nbytes)
                        part_bufs[m_i][p_off : p_off + p_nbytes] = raw_p
                        bytes_read += p_nbytes
                for m_i, (out_idx, ri) in enumerate(misses):
                    fetched_rows.append((out_idx, ri, bytes(part_bufs[m_i])))
            read_s = time.perf_counter() - t0

            for out_idx, _, raw in fetched_rows:
                out[out_idx] = np.frombuffer(raw, dtype=np.uint8)

            if self.cache_cap > 0:
                with self._lock:
                    cache = self._cache
                    res_bs = self.resident_bitset
                    hot_bs = self.hot_bitset
                    cap = self.cache_cap
                    for _, ri, raw in fetched_rows:
                        if hot_bs is not None and not hot_bs.contains(ri):
                            continue
                        cache[ri] = raw
                        cache.move_to_end(ri)
                        res_bs.set(ri)
                        while len(cache) > cap:
                            evicted_id, _ = cache.popitem(last=False)
                            res_bs.clear(evicted_id)

        with self._lock:
            self.stats["lookups"] += n
            self.stats["hits"] += hits
            self.stats["misses"] += len(misses)
            self.stats["bytes"] += bytes_read
            self.stats["read_seconds"] += read_s
            self.stats["bitset_fast_hits"] += bitset_hits

        return out

    def lookup(self, token_ids: mx.array | np.ndarray | list[int]) -> mx.array:
        """Look up and dequantize embeddings for arbitrary-shape ``token_ids``."""
        if isinstance(token_ids, mx.array):
            mx.eval(token_ids)
            ids_np = np.asarray(token_ids, dtype=np.int64)
        else:
            ids_np = np.asarray(token_ids, dtype=np.int64)

        orig_shape = ids_np.shape
        flat = ids_np.reshape(-1)
        if flat.size == 0:
            out_dtype = mx.bfloat16
            if "scales" in self._parts_by_name and self._parts_by_name["scales"]["dtype"] == "F16":
                out_dtype = mx.float16
            elif "scales" in self._parts_by_name and self._parts_by_name["scales"]["dtype"] == "F32":
                out_dtype = mx.float32
            elif not self.quantized and self._parts_by_name["weight"]["dtype"] == "F32":
                out_dtype = mx.float32
            return mx.zeros((*orig_shape, self.hidden_size), dtype=out_dtype)

        uniq, inv = np.unique(flat, return_inverse=True)
        raw_rows = self._fetch_rows_raw(uniq)
        n_u = len(uniq)

        w_spec = self._parts_by_name["weight"]
        w_off, w_n = int(w_spec["offset"]), int(w_spec["nbytes"])
        w_mx = _raw_to_mx(raw_rows[:, w_off : w_off + w_n], str(w_spec["dtype"]), (n_u, *w_spec["shape"]))

        if self.quantized:
            s_spec = self._parts_by_name["scales"]
            s_off, s_n = int(s_spec["offset"]), int(s_spec["nbytes"])
            s_mx = _raw_to_mx(raw_rows[:, s_off : s_off + s_n], str(s_spec["dtype"]), (n_u, *s_spec["shape"]))

            b_mx: Optional[mx.array] = None
            if "biases" in self._parts_by_name:
                b_spec = self._parts_by_name["biases"]
                b_off, b_n = int(b_spec["offset"]), int(b_spec["nbytes"])
                b_mx = _raw_to_mx(
                    raw_rows[:, b_off : b_off + b_n], str(b_spec["dtype"]), (n_u, *b_spec["shape"])
                )

            uniq_emb = mx.dequantize(
                w_mx,
                scales=s_mx,
                biases=b_mx,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
        else:
            uniq_emb = w_mx

        if n_u == flat.size and np.array_equal(inv, np.arange(n_u, dtype=inv.dtype)):
            return uniq_emb.reshape(*orig_shape, self.hidden_size)
        gathered = uniq_emb[mx.array(inv.astype(np.int32))]
        return gathered.reshape(*orig_shape, self.hidden_size)

    def get_stats(self) -> dict[str, Any]:
        """Return I/O and LRU hit counters."""
        with self._lock:
            return {
                "lookups": int(self.stats["lookups"]),
                "hits": int(self.stats["hits"]),
                "misses": int(self.stats["misses"]),
                "bytes": int(self.stats["bytes"]),
                "read_seconds": float(self.stats["read_seconds"]),
                "bitset_fast_hits": int(self.stats["bitset_fast_hits"]),
            }

    def reset_stats(self) -> None:
        with self._lock:
            self.stats = {
                "lookups": 0,
                "hits": 0,
                "misses": 0,
                "bytes": 0,
                "read_seconds": 0.0,
                "bitset_fast_hits": 0,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.fd is not None:
                try:
                    os.close(self.fd)
                except OSError:
                    pass
                self.fd = None
            self._cache.clear()
            self.resident_bitset.clear_all()

    def __enter__(self) -> Qwen4EmbedStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Qwen4DiskEmbedTokens(nn.Module):
    """Drop-in ``nn.Module`` replacing ``model.embed_tokens`` with zero MLX weight parameters."""

    def __init__(self, store: Qwen4EmbedStore) -> None:
        super().__init__()
        object.__setattr__(self, "store", store)

    def __call__(self, x: mx.array) -> mx.array:
        return self.store.lookup(x)

    def get_stats(self) -> dict[str, Any]:
        return self.store.get_stats()

    def reset_stats(self) -> None:
        self.store.reset_stats()

    def close(self) -> None:
        self.store.close()
