"""NVMe Hybrid GDN+PLE+QSA Prefix State Cache and Idle Sleep for ``qwen4-35b``.

Persists exact turn/prefix checkpoints of a heterogeneous ``qwen4_exp`` model:
- 29x GDN linear-attention layers: ``ArraysCache(size=2)`` (``cache[0]`` bf16 conv, ``cache[1]`` fp32 recurrent)
- 1x Layer-1 GDN+PLE layer: ``ArraysCache(size=4)`` (``cache[0..1]`` GDN, ``cache[2]`` PLE short-conv bf16,
  ``cache[3]`` PLE n-gram token history in ``int32`` or ``int64``)
- 10x QSA full-attention layers: ``CacheList(KVCache(), KVCache())`` (``caches[0]`` main bf16 KV,
  ``caches[1]`` QSA indexer bf16 KV)

Guarantees:
- Lossless default (``gdn_dtype="fp32"``): bit-exact (``max_abs_diff == 0.0``) round-trip across all layers.
- Main-thread MLX detachment (``_detach_mx_to_numpy``): every tensor is evaluated and copied into an
  owned C-contiguous host ``np.ndarray`` on the calling thread before submission to the background
  writer, ensuring zero ``libmlx`` calls ever execute off-thread.
- ``F_NOCACHE`` ``O_WRONLY`` write and single-read 16 KB-aligned ``O_RDONLY`` restore bypass the
  macOS Unified Buffer Cache (UBC).
- Bounded LRU quota (``max_cache_gb``, default 16.0 GiB) and Idle Sleep (``save_and_sleep`` / ``wake_from_sleep``).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import threading
import time
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import numpy as np

from nvspool.inspect import PAGE
from nvspool.store import NP_DTYPE, _aligned, _open_nocache, _pread_full

_F_NOCACHE: int = getattr(fcntl, "F_NOCACHE", 48)
_NOCACHE_WRITE_CHUNK: int = 4 * 1024 * 1024  # 4 MiB pwrite chunks
_NOCACHE_READ_CHUNK: int = 64 * 1024 * 1024  # 64 MiB preadv chunks (avoids macOS >2 GiB EINVAL)


def _pread_chunked(
    fd: int,
    buf: np.ndarray,
    offset: int = 0,
    *,
    chunk_bytes: int = _NOCACHE_READ_CHUNK,
) -> int:
    """Read ``buf`` via bounded ``os.preadv`` chunks (avoids Darwin ``INT32_MAX`` 2 GiB ``EINVAL``)."""
    view = memoryview(buf)
    if view.format != "B":
        view = view.cast("B")
    total = len(view)
    done = 0
    step = max(PAGE, int(chunk_bytes))
    while done < total:
        end = min(done + step, total)
        n = os.preadv(fd, [view[done:end]], offset + done)
        if n <= 0:
            raise IOError(f"short read at {offset + done}/{total}")
        done += n
    return done

_MX_TO_CODE: dict[mx.Dtype, str] = {
    mx.uint64: "U64",
    mx.int64: "I64",
    mx.uint32: "U32",
    mx.int32: "I32",
    mx.uint16: "U16",
    mx.int16: "I16",
    mx.uint8: "U8",
    mx.int8: "I8",
    mx.bool_: "BOOL",
    mx.bfloat16: "BF16",
    mx.float16: "F16",
    mx.float32: "F32",
}

_CODE_TO_NP: dict[str, Any] = {
    **NP_DTYPE,
    "I64": np.int64,
    "U64": np.uint64,
    "I16": np.int16,
    "BOOL": np.bool_,
}

_CODE_ITEMSIZE: dict[str, int] = {
    "U64": 8,
    "I64": 8,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U16": 2,
    "I16": 2,
    "BF16": 2,
    "BF16_RNE_F32": 2,
    "F16": 2,
    "U8": 1,
    "I8": 1,
    "BOOL": 1,
}


def fp32_to_bf16_rne_u16(arr_f32: np.ndarray) -> np.ndarray:
    """Convert a float32 NumPy array to raw bf16 ``uint16`` via exact bitwise IEEE-754 RNE."""
    f32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    round_bias = np.uint64(0x7FFF) + ((u32.astype(np.uint64) >> np.uint64(16)) & np.uint64(1))
    rounded = ((u32.astype(np.uint64) + round_bias) >> np.uint64(16)).astype(np.uint16)
    if np.any(is_nan):
        nan_bf16 = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
        rounded = np.where(is_nan, nan_bf16, rounded)
    return np.ascontiguousarray(rounded)


def bf16_u16_to_fp32(arr_u16: np.ndarray) -> np.ndarray:
    """Restore raw bf16 ``uint16`` back to ``float32`` via exact zero-extended shift ``u32 << 16``."""
    u16 = np.ascontiguousarray(arr_u16, dtype=np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def compute_model_fingerprint(store_dir: str | Path) -> str:
    """Compute a stable SHA-256 fingerprint for a packed ``qwen4-35b`` store directory."""
    root = Path(os.path.realpath(str(store_dir)))
    h = hashlib.sha256()
    found = False
    for name in ("manifest.json", "config.json"):
        p = root / name
        if p.is_file():
            h.update(name.encode("utf-8"))
            h.update(b"\x00")
            h.update(p.read_bytes())
            h.update(b"\x00")
            found = True
    if not found:
        h.update(str(root).encode("utf-8"))
    return h.hexdigest()[:32]


def compute_prefix_hash(
    model_fingerprint: str,
    prefix_tokens: Sequence[int],
    *,
    gdn_dtype: str = "fp32",
) -> str:
    """Compute deterministic SHA-256 prefix key over ``(model_fingerprint, gdn_dtype, prefix_tokens)``."""
    h = hashlib.sha256()
    h.update(str(model_fingerprint).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(gdn_dtype).encode("utf-8"))
    h.update(b"\x00")
    n = len(prefix_tokens)
    if n > 0:
        h.update(struct.pack(f"<{n}I", *(int(t) for t in prefix_tokens)))
    return h.hexdigest()


def _align_up(n: int, align: int = PAGE) -> int:
    return ((n + align - 1) // align) * align


def _estimate_plan_sizes(
    tensor_plan: Sequence[tuple[str, str, list[int], Any, Optional[int], dict[str, Any]]]
) -> tuple[int, int]:
    """Compute exact ``(payload_bytes, padded_bytes)`` for ``tensor_plan`` without copying data."""
    offset = 0
    for _, code, shape, _, _, _ in tensor_plan:
        pad = (-offset) % 16
        offset += pad
        n_elem = 1
        for d in shape:
            n_elem *= int(d)
        offset += n_elem * _CODE_ITEMSIZE[code]
    padded = max(PAGE, _align_up(offset, PAGE))
    return offset, padded


def _prepare_mx_snapshot(
    arr: mx.array,
    *,
    force_bf16_rne: bool = False,
    kv_slice_len: Optional[int] = None,
) -> tuple[str, list[int], mx.array, Optional[int]]:
    """Prepare a zero-copy MLX view descriptor on the main thread before detachment."""
    shape = [int(d) for d in arr.shape]
    if kv_slice_len is not None:
        shape[-2] = int(kv_slice_len)

    if force_bf16_rne and arr.dtype == mx.float32:
        return "BF16_RNE_F32", shape, arr, kv_slice_len

    code = _MX_TO_CODE.get(arr.dtype)
    if code is None:
        raise TypeError(f"Unsupported cache tensor dtype: {arr.dtype}")
    view = arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr
    return code, shape, view, kv_slice_len


def _detach_mx_to_numpy(
    code: str,
    view: mx.array | np.ndarray,
    kv_slice_len: Optional[int] = None,
) -> np.ndarray:
    """Detach an evaluated MLX array into an owned C-contiguous host NumPy copy on the main thread.

    Calling ``np.asarray(mx_array)`` from a background worker thread invokes MLX's C++ buffer
    protocol, which races with concurrent main-thread MLX execution. Detaching on the main
    thread guarantees zero MLX calls ever execute off-thread.
    """
    if isinstance(view, np.ndarray):
        np_arr = view
    elif code == "BF16_RNE_F32":
        np_arr = np.asarray(view, dtype=np.float32)
    elif code == "BF16":
        np_arr = np.asarray(view, dtype=np.uint16)
    else:
        np_arr = np.asarray(view)
    if kv_slice_len is not None:
        np_arr = np_arr[..., :kv_slice_len, :]
    return np.array(np_arr, copy=True, order="C")


def _detached_to_bytes(code: str, np_arr: np.ndarray) -> bytes:
    """Serialize an already-detached host ``np.ndarray`` to contiguous raw bytes (pure NumPy)."""
    if not isinstance(np_arr, np.ndarray):
        raise TypeError(
            f"Background serializer received non-NumPy tensor ({type(np_arr).__name__}); "
            "all MLX arrays must be detached via _detach_mx_to_numpy() on the main thread."
        )
    if code == "BF16_RNE_F32":
        return fp32_to_bf16_rne_u16(np_arr).tobytes()
    return np.ascontiguousarray(np_arr).tobytes()


def _bytes_view_to_mx(buf: np.ndarray, entry: dict[str, Any]) -> mx.array:
    off = int(entry["offset"])
    nbytes = int(entry["nbytes"])
    shape = tuple(int(d) for d in entry["shape"])
    code = str(entry["dtype"])
    raw = np.ascontiguousarray(buf[off : off + nbytes])

    if code == "BF16_RNE_F32":
        u16 = raw.view(np.uint16).reshape(shape)
        return mx.array(bf16_u16_to_fp32(u16))
    if code == "BF16":
        u16 = raw.view(np.uint16).reshape(shape)
        return mx.array(u16).view(mx.bfloat16)
    np_dt = _CODE_TO_NP.get(code)
    if np_dt is None:
        raise TypeError(f"Unsupported serialized tensor dtype code: {code!r}")
    return mx.array(raw.view(np_dt).reshape(shape))


def _detached_to_bytes_view(code: str, np_arr: np.ndarray) -> memoryview:
    """Return a 1D byte ``memoryview`` for an already-detached host ``np.ndarray`` without extra copies."""
    if not isinstance(np_arr, np.ndarray):
        raise TypeError(
            f"Background serializer received non-NumPy tensor ({type(np_arr).__name__}); "
            "all MLX arrays must be detached via _detach_mx_to_numpy() on the main thread."
        )
    if code == "BF16_RNE_F32":
        return memoryview(np.ascontiguousarray(fp32_to_bf16_rne_u16(np_arr))).cast("B")
    return memoryview(np.ascontiguousarray(np_arr)).cast("B")


class _AtomicNoCacheWriter:
    """Stream chunks directly to an ``F_NOCACHE`` temp file while computing SHA-256 incrementally."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
        self._fd: Optional[int] = None
        self._hasher = hashlib.sha256()
        self.bytes_written = 0

    def __enter__(self) -> _AtomicNoCacheWriter:
        fd = os.open(str(self.tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            pass
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except OSError:
            pass
        self._fd = fd
        return self

    def write(self, data: bytes | bytearray | memoryview) -> int:
        assert self._fd is not None
        mv = memoryview(data)
        if mv.format != "B":
            mv = mv.cast("B")
        total = len(mv)
        pos = 0
        while pos < total:
            end = min(pos + _NOCACHE_WRITE_CHUNK, total)
            chunk = mv[pos:end]
            n = os.pwrite(self._fd, chunk, self.bytes_written)
            if n <= 0:
                raise OSError(f"Short pwrite to {self.tmp} at offset {self.bytes_written}")
            self._hasher.update(chunk[:n])
            self.bytes_written += n
            pos += n
        return total

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        fd = self._fd
        self._fd = None
        if fd is not None:
            os.close(fd)
        if exc_type is None:
            os.replace(self.tmp, self.path)
        else:
            try:
                os.unlink(self.tmp)
            except OSError:
                pass


def _write_atomic_nocache(path: Path, data: bytes | memoryview) -> None:
    """Atomically write ``data`` to ``path`` via ``O_WRONLY`` + ``F_NOCACHE`` + 4 MiB ``os.pwrite`` chunks."""
    with _AtomicNoCacheWriter(path) as w:
        w.write(data)


def _ensure_private_dir(path: Path) -> None:
    """Create ``path`` (if missing) and restrict permissions to owner-only (``0700``)."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _write_atomic_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    ok = False
    try:
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            pass
        with os.fdopen(fd, "wb") as f:
            fd = -1
            f.write(data)
        ok = True
    finally:
        if fd >= 0:
            os.close(fd)
        if not ok:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    os.replace(tmp, path)


def _write_atomic_json(path: Path, obj: Any) -> None:
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _write_atomic_bytes(path, payload)


class _WakeDescriptor:
    """Allows both ``Qwen4PrefixStateCache.wake_from_sleep(...)`` and ``psc.wake_from_sleep(...)``."""

    def __get__(
        self,
        instance: Optional[Qwen4PrefixStateCache],
        owner: type[Qwen4PrefixStateCache],
    ):
        def _wake(
            store_dir: str | Path,
            cache_root: str | Path,
            prefix_hash: str,
            **rt_kwargs: Any,
        ) -> tuple[Any, dict[str, Any]]:
            return owner._wake_from_sleep_impl(
                store_dir,
                cache_root,
                prefix_hash,
                existing_cache=instance,
                **rt_kwargs,
            )

        return _wake


class Qwen4PrefixStateCache:
    """NVMe-backed heterogeneous ``qwen4_exp`` prefix state cache with ``F_NOCACHE`` I/O and Idle Sleep."""

    wake_from_sleep = _WakeDescriptor()

    def __init__(
        self,
        cache_root: str | Path,
        *,
        model_fingerprint: str,
        max_cache_gb: float = 16.0,
    ) -> None:
        self.root = Path(cache_root)
        _ensure_private_dir(self.root)
        self.model_fingerprint = str(model_fingerprint)
        self.max_cache_bytes = int(float(max_cache_gb) * (1 << 30))
        self.index_path = self.root / "index.json"
        self._index: dict[str, dict[str, Any]] = self._load_index()
        self._tokens_mem: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._pending_futures: dict[str, list[Future[dict[str, Any]]]] = {}
        self.stats: dict[str, Any] = {
            "saves": 0,
            "async_saves": 0,
            "restores": 0,
            "bytes_written": 0,
            "bytes_read": 0,
            "save_seconds": 0.0,
            "restore_seconds": 0.0,
        }

    def _load_index(self) -> dict[str, dict[str, Any]]:
        if not self.index_path.is_file():
            return {}
        try:
            doc = json.loads(self.index_path.read_text(encoding="utf-8"))
            entries = doc.get("entries") if isinstance(doc, dict) else None
            if isinstance(entries, dict):
                return entries
            if isinstance(doc, dict):
                return doc
        except Exception:
            pass
        return {}

    def _flush_index(self) -> None:
        _write_atomic_json(
            self.index_path,
            {
                "schema_version": 2,
                "family": "qwen4_exp",
                "entries": self._index,
            },
        )

    def _load_entry_tokens(self, prefix_hash: str) -> Optional[np.ndarray]:
        cached = self._tokens_mem.get(prefix_hash)
        if cached is not None:
            return cached
        tok_path = self.root / prefix_hash / "tokens.bin"
        if not tok_path.is_file():
            return None
        arr = np.frombuffer(tok_path.read_bytes(), dtype=np.uint32).copy()
        self._tokens_mem[prefix_hash] = arr
        return arr

    def _evict_lru(self, *, protect_hash: Optional[str] = None) -> None:
        if self.max_cache_bytes <= 0:
            return
        total = sum(int(e.get("bytes", 0)) for e in self._index.values())
        if total <= self.max_cache_bytes:
            return
        ordered = sorted(
            self._index.items(),
            key=lambda kv: float(kv[1].get("last_used_at", kv[1].get("created_at", 0.0))),
        )
        for ph, info in ordered:
            if total <= self.max_cache_bytes:
                break
            if ph == protect_hash:
                continue
            entry_dir = self.root / ph
            if entry_dir.exists():
                shutil.rmtree(entry_dir, ignore_errors=True)
            total -= int(info.get("bytes", 0))
            self._index.pop(ph, None)
            self._tokens_mem.pop(ph, None)

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="q4-psc-nocache")
        return self._executor

    def _finalize_save(
        self,
        *,
        t0: float,
        prefix_hash: str,
        tokens_list: list[int],
        tokens_arr: np.ndarray,
        gdn_dtype: str,
        kv_bits_seen: Optional[int],
        kv_group_size_seen: Optional[int],
        num_layers: int,
        next_token_id: Optional[int],
        detached_plan: list[tuple[str, str, list[int], np.ndarray, Optional[int], dict[str, Any]]],
        async_write: bool,
    ) -> dict[str, Any]:
        """Serialize already-detached pure-NumPy host arrays and persist via ``F_NOCACHE`` ``os.pwrite``."""
        entry_dir = self.root / prefix_hash
        _ensure_private_dir(entry_dir)
        tokens_sha256 = hashlib.sha256(tokens_arr.tobytes()).hexdigest()

        state_path = entry_dir / "state.bin"
        tokens_path = entry_dir / "tokens.bin"
        meta_path = entry_dir / "meta.json"

        offset = 0
        tensors_meta: list[dict[str, Any]] = []
        with _AtomicNoCacheWriter(state_path) as writer:
            for name, code, shape, np_arr, _, extra in detached_plan:
                pad = (-offset) % 16
                if pad:
                    writer.write(b"\x00" * pad)
                    offset += pad
                mv = _detached_to_bytes_view(code, np_arr)
                n = len(mv)
                rec: dict[str, Any] = {
                    "name": name,
                    "dtype": code,
                    "shape": shape,
                    "offset": offset,
                    "nbytes": n,
                }
                if extra:
                    rec.update(extra)
                tensors_meta.append(rec)
                writer.write(mv)
                offset += n

            payload_bytes = offset
            padded_bytes = max(PAGE, _align_up(payload_bytes, PAGE))
            if padded_bytes > payload_bytes:
                writer.write(b"\x00" * (padded_bytes - payload_bytes))
            state_sha256 = writer.hexdigest()

        _write_atomic_bytes(tokens_path, tokens_arr.tobytes())

        now = time.time()
        meta: dict[str, Any] = {
            "schema_version": 2,
            "family": "qwen4_exp",
            "prefix_hash": prefix_hash,
            "model_fingerprint": self.model_fingerprint,
            "token_len": len(tokens_list),
            "tokens_sha256": tokens_sha256,
            "gdn_dtype": gdn_dtype,
            "kv_bits": kv_bits_seen,
            "kv_group_size": kv_group_size_seen,
            "num_layers": num_layers,
            "next_token_id": int(next_token_id) if next_token_id is not None else None,
            "page_bytes": PAGE,
            "payload_bytes": payload_bytes,
            "padded_bytes": padded_bytes,
            "state_sha256": state_sha256,
            "tensors": tensors_meta,
            "created_at": now,
        }
        _write_atomic_json(meta_path, meta)

        elapsed = time.perf_counter() - t0
        with self._lock:
            self._tokens_mem[prefix_hash] = tokens_arr
            self._index[prefix_hash] = {
                "model_fingerprint": self.model_fingerprint,
                "token_len": len(tokens_list),
                "tokens_sha256": tokens_sha256,
                "gdn_dtype": gdn_dtype,
                "kv_bits": kv_bits_seen,
                "kv_group_size": kv_group_size_seen,
                "bytes": padded_bytes,
                "created_at": now,
                "last_used_at": now,
            }
            self._evict_lru(protect_hash=prefix_hash)
            self._flush_index()
            self.stats["saves"] += 1
            if async_write:
                self.stats["async_saves"] += 1
            self.stats["bytes_written"] += padded_bytes
            self.stats["save_seconds"] += elapsed

        return {
            "prefix_hash": prefix_hash,
            "token_len": len(tokens_list),
            "bytes_written": padded_bytes,
            "bytes": padded_bytes,
            "payload_bytes": payload_bytes,
            "gdn_dtype": gdn_dtype,
            "state_sha256": state_sha256,
            "save_seconds": elapsed,
            "async_submitted": bool(async_write),
            "async_write": bool(async_write),
            "path": str(state_path),
        }

    def save(
        self,
        prefix_tokens: Sequence[int],
        cache: list[Any],
        *,
        next_token_id: Optional[int] = None,
        gdn_dtype: str = "fp32",
        async_write: bool = False,
    ) -> dict[str, Any]:
        """Serialize a heterogeneous ``qwen4_exp`` cache at an explicit turn boundary via ``F_NOCACHE``."""
        if gdn_dtype not in ("fp32", "bf16"):
            raise ValueError(f"gdn_dtype must be 'fp32' or 'bf16'; got {gdn_dtype!r}")
        if not prefix_tokens:
            raise ValueError("prefix_tokens must be non-empty")

        t0 = time.perf_counter()
        tokens_list = [int(t) for t in prefix_tokens]
        prefix_hash = compute_prefix_hash(
            self.model_fingerprint, tokens_list, gdn_dtype=gdn_dtype
        )
        tokens_arr = np.asarray(tokens_list, dtype=np.uint32)

        mx_plan: list[tuple[str, str, list[int], mx.array, Optional[int], dict[str, Any]]] = []
        views_to_eval: list[mx.array] = []

        def _plan_tensor(
            name: str,
            arr: mx.array,
            *,
            extra: Optional[dict[str, Any]] = None,
            force_bf16_rne: bool = False,
            kv_slice_len: Optional[int] = None,
        ) -> None:
            code, shape, view, slice_len = _prepare_mx_snapshot(
                arr, force_bf16_rne=force_bf16_rne, kv_slice_len=kv_slice_len
            )
            views_to_eval.append(view)
            mx_plan.append((name, code, shape, view, slice_len, dict(extra or {})))

        kv_bits_seen: Optional[int] = None
        kv_group_size_seen: Optional[int] = None
        use_bf16_rne = gdn_dtype == "bf16"

        def _plan_kv_obj(
            c_obj: Any,
            *,
            layer_idx: int,
            sub_idx: Optional[int],
        ) -> None:
            nonlocal kv_bits_seen, kv_group_size_seen
            kv_off = int(getattr(c_obj, "offset", 0))
            if kv_off <= 0:
                return
            prefix = f"qsa.{layer_idx}.{sub_idx}" if sub_idx is not None else f"kv.{layer_idx}"
            if hasattr(c_obj, "block_keys") and hasattr(c_obj, "compress_ratio"):
                cr = int(c_obj.compress_ratio)
                tc = int(getattr(c_obj, "tail_cap", 32))
                nb = kv_off // cr
                bk = c_obj.block_keys
                rt = c_obj.raw_tail
                if bk is not None and nb > 0:
                    extra = {
                        "kind": "cachelist_compact_indexer",
                        "layer": layer_idx,
                        "sub_idx": sub_idx,
                        "role": "block_keys",
                        "kv_offset": kv_off,
                        "compress_ratio": cr,
                        "tail_cap": tc,
                    }
                    _plan_tensor(f"{prefix}.block_keys", bk, kv_slice_len=nb, extra=extra)
                if rt is not None and int(rt.shape[2]) > 0:
                    extra = {
                        "kind": "cachelist_compact_indexer",
                        "layer": layer_idx,
                        "sub_idx": sub_idx,
                        "role": "raw_tail",
                        "kv_offset": kv_off,
                        "compress_ratio": cr,
                        "tail_cap": tc,
                    }
                    _plan_tensor(f"{prefix}.raw_tail", rt, extra=extra)
                return
            if getattr(c_obj, "keys", None) is None:
                return
            if hasattr(c_obj, "max_size") and hasattr(c_obj, "_idx"):
                rot_len = min(kv_off, int(c_obj.keys.shape[2]))
                kind = "cachelist_rotating_kv_dense" if sub_idx is not None else "rotating_kv_dense"
                for role, arr in (("k", c_obj.keys), ("v", c_obj.values)):
                    extra = {
                        "kind": kind,
                        "layer": layer_idx,
                        "role": role,
                        "kv_offset": kv_off,
                        "max_size": int(c_obj.max_size),
                        "keep": int(getattr(c_obj, "keep", 0)),
                        "rot_idx": int(getattr(c_obj, "_idx", 0)),
                    }
                    if sub_idx is not None:
                        extra["sub_idx"] = sub_idx
                    _plan_tensor(
                        f"{prefix}.{role}",
                        arr,
                        kv_slice_len=rot_len,
                        extra=extra,
                    )
                return
            if hasattr(c_obj, "bits"):
                kv_bits_seen = int(c_obj.bits)
                kv_group_size_seen = int(c_obj.group_size)
                kind = "cachelist_kv_quant" if sub_idx is not None else "kv_quant"
                for role, tup in (("k", c_obj.keys), ("v", c_obj.values)):
                    for part_i, arr in enumerate(tup):
                        extra: dict[str, Any] = {
                            "kind": kind,
                            "layer": layer_idx,
                            "role": role,
                            "part": part_i,
                            "kv_offset": kv_off,
                            "bits": int(c_obj.bits),
                            "group_size": int(c_obj.group_size),
                        }
                        if sub_idx is not None:
                            extra["sub_idx"] = sub_idx
                        _plan_tensor(
                            f"{prefix}.{role}.{part_i}",
                            arr,
                            kv_slice_len=kv_off,
                            extra=extra,
                        )
            else:
                kind = "cachelist_kv_dense" if sub_idx is not None else "kv_dense"
                for role, arr in (("k", c_obj.keys), ("v", c_obj.values)):
                    extra = {
                        "kind": kind,
                        "layer": layer_idx,
                        "role": role,
                        "kv_offset": kv_off,
                    }
                    if sub_idx is not None:
                        extra["sub_idx"] = sub_idx
                    _plan_tensor(
                        f"{prefix}.{role}",
                        arr,
                        kv_slice_len=kv_off,
                        extra=extra,
                    )

        for idx, c in enumerate(cache):
            if hasattr(c, "caches"):
                for sub_i, sub_c in enumerate(c.caches):
                    if hasattr(sub_c, "cache") and not hasattr(sub_c, "keys"):
                        n_slots = len(sub_c.cache)
                        for slot_i, arr in enumerate(sub_c.cache):
                            if arr is None:
                                continue
                            _plan_tensor(
                                f"cachelist_arrays.{idx}.{sub_i}.{slot_i}",
                                arr,
                                extra={
                                    "kind": "cachelist_arrays_slot",
                                    "layer": idx,
                                    "sub_idx": sub_i,
                                    "slot": slot_i,
                                    "num_slots": n_slots,
                                },
                            )
                    else:
                        _plan_kv_obj(sub_c, layer_idx=idx, sub_idx=sub_i)
            elif hasattr(c, "cache") and not hasattr(c, "keys"):
                n_slots = len(c.cache)
                for slot_i, arr in enumerate(c.cache):
                    if arr is None:
                        continue
                    _plan_tensor(
                        f"arrays.{idx}.{slot_i}",
                        arr,
                        force_bf16_rne=(use_bf16_rne and slot_i == 1 and arr.dtype == mx.float32),
                        extra={
                            "kind": "arrays_slot",
                            "layer": idx,
                            "slot": slot_i,
                            "num_slots": n_slots,
                        },
                    )
            else:
                _plan_kv_obj(c, layer_idx=idx, sub_idx=None)

        if views_to_eval:
            mx.eval(*views_to_eval)
        detached_plan: list[tuple[str, str, list[int], np.ndarray, Optional[int], dict[str, Any]]] = [
            (name, code, shape, _detach_mx_to_numpy(code, view, slice_len), None, extra)
            for (name, code, shape, view, slice_len, extra) in mx_plan
        ]
        views_to_eval.clear()
        mx_plan.clear()

        kwargs: dict[str, Any] = {
            "t0": t0,
            "prefix_hash": prefix_hash,
            "tokens_list": tokens_list,
            "tokens_arr": tokens_arr,
            "gdn_dtype": gdn_dtype,
            "kv_bits_seen": kv_bits_seen,
            "kv_group_size_seen": kv_group_size_seen,
            "num_layers": len(cache),
            "next_token_id": next_token_id,
            "detached_plan": detached_plan,
            "async_write": bool(async_write),
        }

        if not async_write:
            return self._finalize_save(**kwargs)

        payload_bytes, padded_bytes = _estimate_plan_sizes(detached_plan)
        executor = self._get_executor()
        fut = executor.submit(self._finalize_save, **kwargs)
        with self._lock:
            self._pending_futures.setdefault(prefix_hash, []).append(fut)

        elapsed_queue = time.perf_counter() - t0
        return {
            "prefix_hash": prefix_hash,
            "token_len": len(tokens_list),
            "bytes_written": padded_bytes,
            "bytes": padded_bytes,
            "payload_bytes": payload_bytes,
            "gdn_dtype": gdn_dtype,
            "save_seconds": elapsed_queue,
            "queued_seconds": elapsed_queue,
            "async_submitted": True,
            "async_write": True,
            "path": str(self.root / prefix_hash / "state.bin"),
        }

    def flush_pending(
        self,
        prefix_hash: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        """Wait for pending background ``save(..., async_write=True)`` job(s) to finish."""
        if prefix_hash is not None:
            with self._lock:
                futs = self._pending_futures.pop(prefix_hash, [])
            for fut in futs:
                fut.result(timeout=timeout)
            return

        with self._lock:
            all_futs: list[Future[dict[str, Any]]] = []
            for futs in self._pending_futures.values():
                all_futs.extend(futs)
            self._pending_futures.clear()
        for fut in all_futs:
            fut.result(timeout=timeout)

    def restore(
        self,
        prefix_hash: str,
        template_cache: list[Any],
    ) -> dict[str, Any]:
        """Restore a cached heterogeneous ``qwen4_exp`` snapshot via a single 16 KB-aligned ``F_NOCACHE`` read."""
        self.flush_pending(prefix_hash)
        entry_dir = self.root / prefix_hash
        meta_path = entry_dir / "meta.json"
        state_path = entry_dir / "state.bin"
        if not meta_path.is_file() or not state_path.is_file():
            raise FileNotFoundError(f"Qwen4PrefixStateCache snapshot not found: {entry_dir}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model_fingerprint") != self.model_fingerprint:
            raise ValueError(
                f"Model fingerprint mismatch: snapshot={meta.get('model_fingerprint')!r}, "
                f"runtime={self.model_fingerprint!r}"
            )
        if int(meta["num_layers"]) != len(template_cache):
            raise ValueError(
                f"Layer count mismatch: snapshot={meta['num_layers']}, template_cache={len(template_cache)}"
            )

        t0 = time.perf_counter()
        file_bytes = int(meta["padded_bytes"])
        buf = _aligned(file_bytes, PAGE)
        fd = _open_nocache(state_path, os.O_RDONLY)
        try:
            bytes_read = int(_pread_chunked(fd, buf, 0))
        finally:
            os.close(fd)

        for c in template_cache:
            if hasattr(c, "caches"):
                for sub_c in c.caches:
                    if hasattr(sub_c, "cache") and not hasattr(sub_c, "keys"):
                        for si in range(len(sub_c.cache)):
                            sub_c.cache[si] = None
                        sub_c.lengths = None
                        sub_c.left_padding = None
                    else:
                        sub_c.keys = None
                        sub_c.values = None
                        sub_c.offset = 0
                        if hasattr(sub_c, "_idx"):
                            sub_c._idx = 0
            elif hasattr(c, "cache") and not hasattr(c, "keys"):
                for si in range(len(c.cache)):
                    c.cache[si] = None
                c.lengths = None
                c.left_padding = None
            elif hasattr(c, "keys"):
                c.keys = None
                c.values = None
                c.offset = 0
                if hasattr(c, "_idx"):
                    c._idx = 0

        cachelist_dense_parts: dict[tuple[int, int], dict[str, Any]] = {}
        cachelist_rotating_parts: dict[tuple[int, int], dict[str, Any]] = {}
        cachelist_quant_parts: dict[tuple[int, int, str], dict[int, mx.array]] = {}
        cachelist_quant_meta: dict[tuple[int, int], tuple[int, int, int]] = {}
        cachelist_compact_parts: dict[tuple[int, int], dict[str, Any]] = {}
        kv_dense_parts: dict[int, dict[str, Any]] = {}
        rotating_kv_parts: dict[int, dict[str, Any]] = {}
        kv_quant_parts: dict[tuple[int, str], dict[int, mx.array]] = {}
        kv_quant_meta: dict[int, tuple[int, int, int]] = {}
        to_eval: list[mx.array] = []

        for entry in meta["tensors"]:
            kind = str(entry["kind"])
            arr = _bytes_view_to_mx(buf, entry)
            to_eval.append(arr)

            if kind == "arrays_slot":
                layer_i = int(entry["layer"])
                slot_i = int(entry["slot"])
                c = template_cache[layer_i]
                if not hasattr(c, "cache") or slot_i >= len(c.cache):
                    raise ValueError(
                        f"Layer {layer_i} template cache mismatch for arrays_slot[{slot_i}]"
                    )
                c[slot_i] = arr
                c.lengths = None
                c.left_padding = None
            elif kind == "cachelist_arrays_slot":
                layer_i = int(entry["layer"])
                sub_i = int(entry["sub_idx"])
                slot_i = int(entry["slot"])
                sub_c = template_cache[layer_i].caches[sub_i]
                if not hasattr(sub_c, "cache") or slot_i >= len(sub_c.cache):
                    raise ValueError(
                        f"Layer {layer_i}[{sub_i}] template cache mismatch for cachelist_arrays_slot[{slot_i}]"
                    )
                sub_c[slot_i] = arr
                sub_c.lengths = None
                sub_c.left_padding = None
            elif kind == "cachelist_kv_dense":
                layer_i = int(entry["layer"])
                sub_i = int(entry["sub_idx"])
                role = str(entry["role"])
                d = cachelist_dense_parts.setdefault(
                    (layer_i, sub_i), {"kv_offset": int(entry["kv_offset"])}
                )
                d[role] = arr
            elif kind == "cachelist_rotating_kv_dense":
                layer_i = int(entry["layer"])
                sub_i = int(entry["sub_idx"])
                role = str(entry["role"])
                d = cachelist_rotating_parts.setdefault(
                    (layer_i, sub_i),
                    {
                        "kv_offset": int(entry["kv_offset"]),
                        "max_size": int(entry["max_size"]),
                        "keep": int(entry.get("keep", 0)),
                        "rot_idx": int(entry.get("rot_idx", 0)),
                    },
                )
                d[role] = arr
            elif kind == "cachelist_kv_quant":
                layer_i = int(entry["layer"])
                sub_i = int(entry["sub_idx"])
                role = str(entry["role"])
                part_i = int(entry["part"])
                cachelist_quant_parts.setdefault((layer_i, sub_i, role), {})[part_i] = arr
                cachelist_quant_meta[(layer_i, sub_i)] = (
                    int(entry["kv_offset"]),
                    int(entry["bits"]),
                    int(entry["group_size"]),
                )
            elif kind == "cachelist_compact_indexer":
                layer_i = int(entry["layer"])
                sub_i = int(entry["sub_idx"])
                role = str(entry["role"])
                d = cachelist_compact_parts.setdefault(
                    (layer_i, sub_i),
                    {
                        "kv_offset": int(entry["kv_offset"]),
                        "compress_ratio": int(entry.get("compress_ratio", 4)),
                        "tail_cap": int(entry.get("tail_cap", 32)),
                    },
                )
                d[role] = arr
            elif kind == "kv_dense":
                layer_i = int(entry["layer"])
                role = str(entry["role"])
                d = kv_dense_parts.setdefault(layer_i, {"kv_offset": int(entry["kv_offset"])})
                d[role] = arr
            elif kind == "rotating_kv_dense":
                layer_i = int(entry["layer"])
                role = str(entry["role"])
                d = rotating_kv_parts.setdefault(
                    layer_i,
                    {
                        "kv_offset": int(entry["kv_offset"]),
                        "max_size": int(entry["max_size"]),
                        "keep": int(entry.get("keep", 0)),
                        "rot_idx": int(entry.get("rot_idx", 0)),
                    },
                )
                d[role] = arr
            elif kind == "kv_quant":
                layer_i = int(entry["layer"])
                role = str(entry["role"])
                part_i = int(entry["part"])
                kv_quant_parts.setdefault((layer_i, role), {})[part_i] = arr
                kv_quant_meta[layer_i] = (
                    int(entry["kv_offset"]),
                    int(entry["bits"]),
                    int(entry["group_size"]),
                )

        for (layer_i, sub_i), d in cachelist_dense_parts.items():
            sub_c = template_cache[layer_i].caches[sub_i]
            sub_c.keys = d["k"]
            sub_c.values = d["v"]
            sub_c.offset = int(d["kv_offset"])

        for (layer_i, sub_i), d in cachelist_rotating_parts.items():
            sub_c = template_cache[layer_i].caches[sub_i]
            sub_c.keys = d["k"]
            sub_c.values = d["v"]
            sub_c.offset = int(d["kv_offset"])
            sub_c.max_size = int(d["max_size"])
            sub_c.keep = int(d["keep"])
            sub_c._idx = int(d["rot_idx"])

        for (layer_i, sub_i), (kv_off, bits, gs) in cachelist_quant_meta.items():
            sub_c = template_cache[layer_i].caches[sub_i]
            k_dict = cachelist_quant_parts[(layer_i, sub_i, "k")]
            v_dict = cachelist_quant_parts[(layer_i, sub_i, "v")]
            sub_c.keys = tuple(k_dict[i] for i in range(len(k_dict)))
            sub_c.values = tuple(v_dict[i] for i in range(len(v_dict)))
            sub_c.offset = kv_off
            sub_c.bits = bits
            sub_c.group_size = gs

        for (layer_i, sub_i), d in cachelist_compact_parts.items():
            sub_c = template_cache[layer_i].caches[sub_i]
            sub_c.block_keys = d.get("block_keys")
            sub_c.raw_tail = d.get("raw_tail")
            sub_c.offset = int(d["kv_offset"])
            if hasattr(sub_c, "compress_ratio"):
                sub_c.compress_ratio = int(d["compress_ratio"])
            if hasattr(sub_c, "tail_cap"):
                sub_c.tail_cap = int(d["tail_cap"])

        for layer_i, d in kv_dense_parts.items():
            c = template_cache[layer_i]
            c.keys = d["k"]
            c.values = d["v"]
            c.offset = int(d["kv_offset"])

        for layer_i, d in rotating_kv_parts.items():
            c = template_cache[layer_i]
            c.keys = d["k"]
            c.values = d["v"]
            c.offset = int(d["kv_offset"])
            c.max_size = int(d["max_size"])
            c.keep = int(d["keep"])
            c._idx = int(d["rot_idx"])

        for layer_i, (kv_off, bits, gs) in kv_quant_meta.items():
            c = template_cache[layer_i]
            k_dict = kv_quant_parts[(layer_i, "k")]
            v_dict = kv_quant_parts[(layer_i, "v")]
            c.keys = tuple(k_dict[i] for i in range(len(k_dict)))
            c.values = tuple(v_dict[i] for i in range(len(v_dict)))
            c.offset = kv_off
            c.bits = bits
            c.group_size = gs

        if to_eval:
            mx.eval(*to_eval)
        del buf

        elapsed = time.perf_counter() - t0
        with self._lock:
            if prefix_hash in self._index:
                self._index[prefix_hash]["last_used_at"] = time.time()
            self.stats["restores"] += 1
            self.stats["bytes_read"] += bytes_read
            self.stats["restore_seconds"] += elapsed

        return {
            "prefix_hash": prefix_hash,
            "cache": template_cache,
            "prefix_len": int(meta["token_len"]),
            "next_token_id": meta.get("next_token_id"),
            "bytes_read": bytes_read,
            "restore_seconds": elapsed,
            "gdn_dtype": str(meta.get("gdn_dtype", "fp32")),
        }

    def match_longest_prefix(
        self,
        prompt_tokens: Sequence[int],
        *,
        gdn_dtype: Optional[str] = "fp32",
    ) -> tuple[Optional[str], int]:
        """Return ``(prefix_hash, matched_len)`` for the longest exact cached prefix, or ``(None, 0)``."""
        if self._pending_futures:
            self.flush_pending()
        n_prompt = len(prompt_tokens)
        with self._lock:
            if n_prompt == 0 or not self._index:
                return None, 0
            index_items = list(self._index.items())

        prompt_arr = np.asarray(prompt_tokens, dtype=np.uint32)
        candidates = [
            (int(info["token_len"]), ph)
            for ph, info in index_items
            if info.get("model_fingerprint") == self.model_fingerprint
            and (gdn_dtype is None or info.get("gdn_dtype", "fp32") == gdn_dtype)
            and 0 < int(info.get("token_len", 0)) <= n_prompt
        ]
        if not candidates:
            return None, 0

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        for tok_len, ph in candidates:
            saved_toks = self._load_entry_tokens(ph)
            if saved_toks is None or len(saved_toks) != tok_len:
                continue
            if np.array_equal(saved_toks, prompt_arr[:tok_len]):
                return ph, tok_len
        return None, 0

    def save_and_sleep(
        self,
        runtime: Any,
        prefix_tokens: Sequence[int],
        cache: list[Any],
        *,
        next_token_id: Optional[int] = None,
        gdn_dtype: str = "fp32",
    ) -> str:
        """Persist prefix snapshot synchronously to NVMe and release all runtime memory."""
        info = self.save(
            prefix_tokens,
            cache,
            next_token_id=next_token_id,
            gdn_dtype=gdn_dtype,
            async_write=False,
        )
        if runtime is not None:
            if hasattr(runtime, "close"):
                runtime.close()
            for attr, empty_val in (("model", None), ("pooled", {}), ("blocks", {})):
                if hasattr(runtime, attr):
                    try:
                        setattr(runtime, attr, empty_val)
                    except Exception:
                        pass
        gc.collect()
        mx.clear_cache()
        return str(info["prefix_hash"])

    @classmethod
    def _wake_from_sleep_impl(
        cls,
        store_dir: str | Path,
        cache_root: str | Path,
        prefix_hash: str,
        *,
        existing_cache: Optional[Qwen4PrefixStateCache] = None,
        **rt_kwargs: Any,
    ) -> tuple[Any, dict[str, Any]]:
        """Cold-load ``Qwen4FastRuntime`` (or custom ``runtime_factory``) and restore ``prefix_hash``."""
        kwargs = dict(rt_kwargs)
        runtime_factory: Optional[Callable[..., Any]] = kwargs.pop("runtime_factory", None)
        explicit_fp: Optional[str] = kwargs.pop("model_fingerprint", None)

        if runtime_factory is None:
            from nvspool.qwen4_fast.runtime import Qwen4FastRuntime

            runtime_factory = Qwen4FastRuntime

        t_wake0 = time.perf_counter()
        rt = runtime_factory(store_dir, **kwargs)
        t_loaded = time.perf_counter()

        fp = (
            explicit_fp
            or getattr(rt, "model_fingerprint", None)
            or (existing_cache.model_fingerprint if existing_cache is not None else None)
            or compute_model_fingerprint(store_dir)
        )
        psc = (
            existing_cache
            if existing_cache is not None and existing_cache.model_fingerprint == fp
            else cls(cache_root, model_fingerprint=fp)
        )
        trunk_cache = rt.make_cache() if hasattr(rt, "make_cache") else rt.model.make_cache()
        meta_path = psc.root / prefix_hash / "meta.json"
        snap_meta: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                snap_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                snap_meta = {}

        snap_num_layers = snap_meta.get("num_layers")
        mtp_cache: Any = None
        if snap_num_layers is not None and int(snap_num_layers) == len(trunk_cache) + 1:
            if hasattr(rt, "make_mtp_cache") and getattr(rt, "mtp", None) is not None:
                mtp_cache = rt.make_mtp_cache()
            else:
                from mlx_lm.models.cache import KVCache, QuantizedKVCache

                mtp_layer_idx = len(trunk_cache)
                mtp_entries = [
                    t for t in (snap_meta.get("tensors") or ()) if int(t.get("layer", -1)) == mtp_layer_idx
                ]
                has_cachelist = any(str(t.get("kind", "")).startswith("cachelist_kv_") for t in mtp_entries)
                if has_cachelist:
                    from mlx_lm.models.cache import CacheList

                    sub_count = max((int(t.get("sub_idx", 0)) for t in mtp_entries), default=1) + 1
                    subs = []
                    for sub_i in range(sub_count):
                        sub_rec = next((t for t in mtp_entries if int(t.get("sub_idx", -1)) == sub_i), None)
                        if sub_rec and sub_rec.get("kind") == "cachelist_kv_quant":
                            subs.append(
                                QuantizedKVCache(
                                    group_size=int(sub_rec.get("group_size") or 64),
                                    bits=int(sub_rec.get("bits") or 4),
                                )
                            )
                        else:
                            subs.append(KVCache())
                    mtp_cache = CacheList(*subs)
                else:
                    kv_rec = next((t for t in mtp_entries if t.get("kind") == "kv_quant"), None)
                    if kv_rec is not None:
                        mtp_cache = QuantizedKVCache(
                            group_size=int(kv_rec.get("group_size") or 64),
                            bits=int(kv_rec.get("bits") or 4),
                        )
                    else:
                        mtp_cache = KVCache()
            template_cache = [*trunk_cache, mtp_cache]
        else:
            template_cache = trunk_cache

        restored = psc.restore(prefix_hash, template_cache)
        if mtp_cache is not None:
            restored["cache"] = trunk_cache
            restored["mtp_cache"] = mtp_cache
        else:
            restored["mtp_cache"] = None
        restored["load_seconds"] = t_loaded - t_wake0
        restored["wake_seconds"] = time.perf_counter() - t_wake0
        return rt, restored

    def close(self) -> None:
        """Flush all pending async writes and shut down the background writer thread cleanly."""
        try:
            self.flush_pending()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

    def __enter__(self) -> Qwen4PrefixStateCache:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if self._executor is not None:
                self.close()
        except Exception:
            pass

    def reset_stats(self) -> None:
        with self._lock:
            self.stats = {
                "saves": 0,
                "async_saves": 0,
                "restores": 0,
                "bytes_written": 0,
                "bytes_read": 0,
                "save_seconds": 0.0,
                "restore_seconds": 0.0,
            }

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            s = dict(self.stats)
            s["entries"] = len(self._index)
            s["pending_writes"] = sum(len(v) for v in self._pending_futures.values())
            s["total_cached_bytes"] = sum(int(e.get("bytes", 0)) for e in self._index.values())
            return s
