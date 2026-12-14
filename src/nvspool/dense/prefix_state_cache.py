"""NVMe Hybrid GDN+KV Prefix State Cache + Dual-Tier Idle Sleep.

Persists exact turn/prefix checkpoints of a hybrid ``qwen3_5`` model (GDN ``ArraysCache`` +
Full-Attn ``KVCache``/``QuantizedKVCache`` + optional MTP ``KVCache`` & boundary hidden state)
into 16 KB-aligned ``state.bin`` files keyed by ``SHA-256(model_fingerprint + gdn_dtype + prefix_tokens)``.

Guarantees:
- **Lossless default (``gdn_dtype="fp32"``):** bit-exact (``max_abs_diff == 0.0``) GDN + KV state.
- **Opt-in bitwise ``bf16`` RNE (``gdn_dtype="bf16"``):** exact IEEE-754 RNE shift
  ``((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16)`` / restore ``u32 << 16``, halving GDN state.
- **Thread-safe ``async_write=True``:** materializes and detaches every tensor into an owned
  host ``np.ndarray`` copy via ``_detach_mx_to_numpy()`` on the calling (MLX) thread before
  submitting to ``ThreadPoolExecutor``, so the background ``F_NOCACHE`` ``os.pwrite`` worker
  executes zero MLX C++/Python calls.
- **``F_NOCACHE`` ``O_RDONLY`` single-read restore:** reads ``state.bin`` directly into a
  16 KB-aligned buffer with zero OS page-cache bloat and zero disk writes during restore/decode.
- **Bounded LRU quota (``max_cache_gb``, default ``16.0 GiB``).**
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
from typing import Any, Optional, Sequence

import mlx.core as mx
import numpy as np

from nvspool import sysmem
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
    mx.uint32: "U32",
    mx.uint16: "U16",
    mx.uint8: "U8",
    mx.int32: "I32",
    mx.int8: "I8",
    mx.bfloat16: "BF16",
    mx.float16: "F16",
    mx.float32: "F32",
}

_CODE_ITEMSIZE: dict[str, int] = {
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U16": 2,
    "BF16": 2,
    "BF16_RNE_F32": 2,
    "F16": 2,
    "U8": 1,
    "I8": 1,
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
    tensor_plan: list[tuple[str, str, list[int], Any, Optional[int], dict[str, Any]]]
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
    """Prepare an evaluated MLX view on the calling thread for NumPy serialization."""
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
    """Detach an evaluated MLX array into an owned host NumPy copy on the calling (MLX) thread.

    Calling ``np.asarray(mx_array)`` from a background thread invokes MLX's C++ buffer protocol
    ``mlx::core::array::eval()``, which races with concurrent main-thread Metal GPU decode.
    Detaching on the calling thread guarantees zero MLX calls execute on the background I/O thread.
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


def _snapshot_to_bytes(
    code: str,
    view: mx.array | np.ndarray,
    kv_slice_len: Optional[int] = None,
) -> bytes:
    """Convert an already-detached NumPy (or evaluated MLX) snapshot to contiguous raw bytes."""
    if isinstance(view, np.ndarray):
        if code == "BF16_RNE_F32":
            return fp32_to_bf16_rne_u16(view).tobytes()
        return np.ascontiguousarray(view).tobytes()

    if code == "BF16_RNE_F32":
        np_arr = np.asarray(view, dtype=np.float32)
        if kv_slice_len is not None:
            np_arr = np_arr[..., :kv_slice_len, :]
        return fp32_to_bf16_rne_u16(np_arr).tobytes()

    if code == "BF16":
        np_arr = np.asarray(view, dtype=np.uint16)
    else:
        np_arr = np.asarray(view)
    if kv_slice_len is not None:
        np_arr = np_arr[..., :kv_slice_len, :]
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
    np_dt = NP_DTYPE[code]
    return mx.array(raw.view(np_dt).reshape(shape))


def _snapshot_to_bytes_view(
    code: str,
    view: mx.array | np.ndarray,
    kv_slice_len: Optional[int] = None,
) -> memoryview:
    """Return a 1D byte ``memoryview`` for a detached NumPy (or evaluated MLX) snapshot without extra copies."""
    if isinstance(view, np.ndarray):
        if code == "BF16_RNE_F32":
            return memoryview(np.ascontiguousarray(fp32_to_bf16_rne_u16(view))).cast("B")
        return memoryview(np.ascontiguousarray(view)).cast("B")

    if code == "BF16_RNE_F32":
        np_arr = np.asarray(view, dtype=np.float32)
        if kv_slice_len is not None:
            np_arr = np_arr[..., :kv_slice_len, :]
        return memoryview(np.ascontiguousarray(fp32_to_bf16_rne_u16(np_arr))).cast("B")

    if code == "BF16":
        np_arr = np.asarray(view, dtype=np.uint16)
    else:
        np_arr = np.asarray(view)
    if kv_slice_len is not None:
        np_arr = np_arr[..., :kv_slice_len, :]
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
    """Atomically write ``data`` to ``path`` via ``O_WRONLY`` + ``F_NOCACHE`` + 4 MiB ``os.pwrite``."""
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
    """Allows both ``PrefixStateCache.wake_from_sleep(...)`` and ``psc.wake_from_sleep(...)``."""

    def __get__(self, instance: Optional[PrefixStateCache], owner: type[PrefixStateCache]):
        def _wake(
            store_dir: str | Path,
            cache_root: str | Path,
            prefix_hash: str,
            **runtime_kwargs: Any,
        ) -> tuple[Any, dict[str, Any]]:
            return owner._wake_from_sleep_impl(
                store_dir,
                cache_root,
                prefix_hash,
                existing_cache=instance,
                **runtime_kwargs,
            )

        return _wake


class PrefixStateCache:
    """NVMe-backed hybrid GDN+KV prefix state cache with ``F_NOCACHE`` restore and Idle Sleep."""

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
        self._pending_futures: dict[str, Future[dict[str, Any]]] = {}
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
                "schema_version": 1,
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
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="psc-nocache")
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
        has_mtp_cache: bool,
        has_last_hidden: bool,
        next_token_id: Optional[int],
        tensor_plan: list[tuple[str, str, list[int], Any, Optional[int], dict[str, Any]]],
        async_write: bool,
    ) -> dict[str, Any]:
        """Serialize pre-snapshotted tensors and persist via ``F_NOCACHE`` ``os.pwrite``."""
        entry_dir = self.root / prefix_hash
        _ensure_private_dir(entry_dir)
        tokens_sha256 = hashlib.sha256(tokens_arr.tobytes()).hexdigest()

        state_path = entry_dir / "state.bin"
        tokens_path = entry_dir / "tokens.bin"
        meta_path = entry_dir / "meta.json"

        offset = 0
        tensors_meta: list[dict[str, Any]] = []
        with _AtomicNoCacheWriter(state_path) as writer:
            for name, code, shape, view, kv_slice_len, extra in tensor_plan:
                pad = (-offset) % 16
                if pad:
                    writer.write(b"\x00" * pad)
                    offset += pad
                mv = _snapshot_to_bytes_view(code, view, kv_slice_len)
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
            "schema_version": 1,
            "prefix_hash": prefix_hash,
            "model_fingerprint": self.model_fingerprint,
            "token_len": len(tokens_list),
            "tokens_sha256": tokens_sha256,
            "gdn_dtype": gdn_dtype,
            "kv_bits": kv_bits_seen,
            "kv_group_size": kv_group_size_seen,
            "num_layers": num_layers,
            "has_mtp_cache": has_mtp_cache,
            "has_last_hidden": has_last_hidden,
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
            "gdn_dtype": gdn_dtype,
            "payload_bytes": payload_bytes,
            "bytes": padded_bytes,
            "state_sha256": state_sha256,
            "save_seconds": elapsed,
            "async_write": async_write,
            "path": str(state_path),
        }

    def save(
        self,
        prefix_tokens: Sequence[int],
        cache: list[Any],
        *,
        mtp_cache: Any = None,
        last_hidden: Optional[tuple[mx.array, mx.array]] = None,
        next_token_id: Optional[int] = None,
        gdn_dtype: str = "fp32",
        async_write: bool = False,
    ) -> dict[str, Any]:
        """Serialize hybrid GDN+KV cache at an explicit turn/prefix boundary via ``F_NOCACHE``.

        When ``async_write=True``, materializes and detaches every tensor into an owned host
        ``np.ndarray`` copy on the calling thread before submitting to ``ThreadPoolExecutor``
        so the background I/O thread never touches ``libmlx.dylib``.
        """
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

        tensor_plan: list[tuple[str, str, list[int], Any, Optional[int], dict[str, Any]]] = []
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
            tensor_plan.append((name, code, shape, view, slice_len, dict(extra or {})))

        gdn_indices: list[int] = []
        kv_indices: list[int] = []
        kv_bits_seen: Optional[int] = None
        kv_group_size_seen: Optional[int] = None

        for idx, c in enumerate(cache):
            if hasattr(c, "cache") and not hasattr(c, "keys"):
                gdn_indices.append(idx)
            else:
                kv_indices.append(idx)

        for idx in gdn_indices:
            c = cache[idx]
            if c[0] is not None:
                _plan_tensor(f"gdn.{idx}.conv", c[0], extra={"kind": "gdn_conv", "layer": idx})

        use_bf16_rne = gdn_dtype == "bf16"
        for idx in gdn_indices:
            c = cache[idx]
            if c[1] is not None:
                _plan_tensor(
                    f"gdn.{idx}.state",
                    c[1],
                    extra={"kind": "gdn_state", "layer": idx},
                    force_bf16_rne=use_bf16_rne,
                )

        for idx in kv_indices:
            c = cache[idx]
            kv_off = int(getattr(c, "offset", 0))
            if kv_off <= 0 or getattr(c, "keys", None) is None:
                continue
            if hasattr(c, "bits"):
                kv_bits_seen = int(c.bits)
                kv_group_size_seen = int(c.group_size)
                for role, tup in (("k", c.keys), ("v", c.values)):
                    for part_i, arr in enumerate(tup):
                        _plan_tensor(
                            f"kv.{idx}.{role}.{part_i}",
                            arr,
                            kv_slice_len=kv_off,
                            extra={
                                "kind": "kv_quant",
                                "layer": idx,
                                "role": role,
                                "part": part_i,
                                "kv_offset": kv_off,
                                "bits": int(c.bits),
                                "group_size": int(c.group_size),
                            },
                        )
            else:
                for role, arr in (("k", c.keys), ("v", c.values)):
                    _plan_tensor(
                        f"kv.{idx}.{role}",
                        arr,
                        kv_slice_len=kv_off,
                        extra={
                            "kind": "kv_dense",
                            "layer": idx,
                            "role": role,
                            "kv_offset": kv_off,
                        },
                    )

        has_mtp_cache = False
        if mtp_cache is not None and getattr(mtp_cache, "keys", None) is not None:
            m_off = int(getattr(mtp_cache, "offset", 0))
            if m_off > 0:
                has_mtp_cache = True
                if hasattr(mtp_cache, "bits"):
                    for role, tup in (("k", mtp_cache.keys), ("v", mtp_cache.values)):
                        for part_i, arr in enumerate(tup):
                            _plan_tensor(
                                f"mtp.{role}.{part_i}",
                                arr,
                                kv_slice_len=m_off,
                                extra={
                                    "kind": "mtp_quant",
                                    "role": role,
                                    "part": part_i,
                                    "kv_offset": m_off,
                                    "bits": int(mtp_cache.bits),
                                    "group_size": int(mtp_cache.group_size),
                                },
                            )
                else:
                    for role, arr in (("k", mtp_cache.keys), ("v", mtp_cache.values)):
                        _plan_tensor(
                            f"mtp.{role}",
                            arr,
                            kv_slice_len=m_off,
                            extra={"kind": "mtp_dense", "role": role, "kv_offset": m_off},
                        )

        has_last_hidden = False
        if last_hidden is not None:
            h_pre, h_post = last_hidden
            _plan_tensor("last_h_pre", h_pre, extra={"kind": "last_h_pre"})
            _plan_tensor("last_h_post", h_post, extra={"kind": "last_h_post"})
            has_last_hidden = True

        if views_to_eval:
            mx.eval(*views_to_eval)
        if async_write:
            tensor_plan = [
                (name, code, shape, _detach_mx_to_numpy(code, view, kv_slice_len), None, extra)
                for (name, code, shape, view, kv_slice_len, extra) in tensor_plan
            ]

        kwargs = {
            "t0": t0,
            "prefix_hash": prefix_hash,
            "tokens_list": tokens_list,
            "tokens_arr": tokens_arr,
            "gdn_dtype": gdn_dtype,
            "kv_bits_seen": kv_bits_seen,
            "kv_group_size_seen": kv_group_size_seen,
            "num_layers": len(cache),
            "has_mtp_cache": has_mtp_cache,
            "has_last_hidden": has_last_hidden,
            "next_token_id": next_token_id,
            "tensor_plan": tensor_plan,
            "async_write": bool(async_write),
        }

        if not async_write:
            return self._finalize_save(**kwargs)

        payload_bytes, padded_bytes = _estimate_plan_sizes(tensor_plan)
        executor = self._get_executor()
        fut = executor.submit(self._finalize_save, **kwargs)
        with self._lock:
            self._pending_futures[prefix_hash] = fut

        return {
            "prefix_hash": prefix_hash,
            "token_len": len(tokens_list),
            "gdn_dtype": gdn_dtype,
            "payload_bytes": payload_bytes,
            "bytes": padded_bytes,
            "async_write": True,
            "queued_seconds": time.perf_counter() - t0,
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
                fut = self._pending_futures.pop(prefix_hash, None)
            if fut is not None:
                fut.result(timeout=timeout)
            return

        with self._lock:
            items = list(self._pending_futures.items())
            self._pending_futures.clear()
        for _, fut in items:
            fut.result(timeout=timeout)

    def restore(
        self,
        prefix_hash: str,
        template_cache: list[Any],
        *,
        mtp_cache: Any = None,
    ) -> dict[str, Any]:
        """Restore a cached GDN+KV snapshot via a single 16 KB-aligned ``F_NOCACHE`` read."""
        self.flush_pending(prefix_hash)
        entry_dir = self.root / prefix_hash
        meta_path = entry_dir / "meta.json"
        state_path = entry_dir / "state.bin"
        if not meta_path.is_file() or not state_path.is_file():
            raise FileNotFoundError(f"PrefixStateCache snapshot not found: {entry_dir}")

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

        kv_quant_parts: dict[tuple[int, str], dict[int, mx.array]] = {}
        kv_quant_meta: dict[int, tuple[int, int, int]] = {}
        kv_dense_parts: dict[int, dict[str, Any]] = {}
        mtp_quant_parts: dict[str, dict[int, mx.array]] = {}
        mtp_quant_meta: Optional[tuple[int, int, int]] = None
        mtp_dense_parts: dict[str, Any] = {}
        h_pre: Optional[mx.array] = None
        h_post: Optional[mx.array] = None
        to_eval: list[mx.array] = []

        for entry in meta["tensors"]:
            kind = entry["kind"]
            arr = _bytes_view_to_mx(buf, entry)
            to_eval.append(arr)

            if kind == "gdn_conv":
                layer_i = int(entry["layer"])
                template_cache[layer_i][0] = arr
                template_cache[layer_i].lengths = None
                template_cache[layer_i].left_padding = None
            elif kind == "gdn_state":
                layer_i = int(entry["layer"])
                template_cache[layer_i][1] = arr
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
            elif kind == "kv_dense":
                layer_i = int(entry["layer"])
                role = str(entry["role"])
                d = kv_dense_parts.setdefault(layer_i, {"kv_offset": int(entry["kv_offset"])})
                d[role] = arr
            elif kind == "mtp_quant":
                role = str(entry["role"])
                part_i = int(entry["part"])
                mtp_quant_parts.setdefault(role, {})[part_i] = arr
                mtp_quant_meta = (
                    int(entry["kv_offset"]),
                    int(entry["bits"]),
                    int(entry["group_size"]),
                )
            elif kind == "mtp_dense":
                role = str(entry["role"])
                mtp_dense_parts["kv_offset"] = int(entry["kv_offset"])
                mtp_dense_parts[role] = arr
            elif kind == "last_h_pre":
                h_pre = arr
            elif kind == "last_h_post":
                h_post = arr

        for layer_i, (kv_off, bits, gs) in kv_quant_meta.items():
            c = template_cache[layer_i]
            k_dict = kv_quant_parts[(layer_i, "k")]
            v_dict = kv_quant_parts[(layer_i, "v")]
            c.keys = tuple(k_dict[i] for i in range(len(k_dict)))
            c.values = tuple(v_dict[i] for i in range(len(v_dict)))
            c.offset = kv_off
            c.bits = bits
            c.group_size = gs

        for layer_i, d in kv_dense_parts.items():
            c = template_cache[layer_i]
            c.keys = d["k"]
            c.values = d["v"]
            c.offset = int(d["kv_offset"])

        if mtp_cache is not None:
            if mtp_quant_meta is not None:
                m_off, m_bits, m_gs = mtp_quant_meta
                mtp_cache.keys = tuple(mtp_quant_parts["k"][i] for i in range(len(mtp_quant_parts["k"])))
                mtp_cache.values = tuple(mtp_quant_parts["v"][i] for i in range(len(mtp_quant_parts["v"])))
                mtp_cache.offset = m_off
                mtp_cache.bits = m_bits
                mtp_cache.group_size = m_gs
            elif mtp_dense_parts:
                mtp_cache.keys = mtp_dense_parts["k"]
                mtp_cache.values = mtp_dense_parts["v"]
                mtp_cache.offset = int(mtp_dense_parts["kv_offset"])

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
            "mtp_cache": mtp_cache,
            "last_hidden": (h_pre, h_post) if (h_pre is not None and h_post is not None) else None,
            "next_token_id": meta.get("next_token_id"),
            "prefix_len": int(meta["token_len"]),
            "bytes_read": bytes_read,
            "restore_seconds": elapsed,
            "gdn_dtype": str(meta["gdn_dtype"]),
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
        mtp_cache: Any = None,
        last_hidden: Optional[tuple[mx.array, mx.array]] = None,
        next_token_id: Optional[int] = None,
        gdn_dtype: str = "fp32",
    ) -> str:
        """Save prefix snapshot to NVMe and close the runtime for deep sleep."""
        info = self.save(
            prefix_tokens,
            cache,
            mtp_cache=mtp_cache,
            last_hidden=last_hidden,
            next_token_id=next_token_id,
            gdn_dtype=gdn_dtype,
        )
        runtime.close()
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
        existing_cache: Optional[PrefixStateCache] = None,
        **runtime_kwargs: Any,
    ) -> tuple[Any, dict[str, Any]]:
        """Cold-load ``DenseRuntime`` from ``store_dir`` and restore ``prefix_hash``."""
        from nvspool.dense.runtime import DenseRuntime

        t_wake0 = time.perf_counter()
        rt = DenseRuntime(store_dir, **runtime_kwargs)
        t_loaded = time.perf_counter()

        psc = (
            existing_cache
            if existing_cache is not None and existing_cache.model_fingerprint == rt.model_fingerprint
            else cls(cache_root, model_fingerprint=rt.model_fingerprint)
        )
        template_cache = rt.make_cache()
        mtp_cache = rt.mtp.make_cache(kv_bits=rt.kv_bits) if rt.mtp is not None else None
        restored = psc.restore(prefix_hash, template_cache, mtp_cache=mtp_cache)
        restored["load_seconds"] = t_loaded - t_wake0
        restored["wake_seconds"] = time.perf_counter() - t_wake0
        return rt, restored

    def wake_warm_daemon(
        self,
        runtime: Any,
        prefix_hash: str,
        *,
        run_first_token: bool = False,
    ) -> dict[str, Any]:
        """Warm-daemon wake: reload weights on a warm runtime + ``F_NOCACHE`` prefix restore."""
        self.flush_pending(prefix_hash)
        t_total0 = time.perf_counter()

        wake_info = runtime.wake_weights()
        wake_weights_s = float(wake_info["wake_weights_s"])

        template_cache = runtime.make_cache()
        mtp_cache = runtime.mtp.make_cache(kv_bits=runtime.kv_bits) if runtime.mtp is not None else None

        ru_before = sysmem.rusage()
        restored = self.restore(prefix_hash, template_cache, mtp_cache=mtp_cache)
        ru_after = sysmem.rusage()

        restore_s = float(restored["restore_seconds"])
        bytes_read = int(restored["bytes_read"])
        kernel_disk_bytes_read = max(
            0,
            int(ru_after.get("disk_bytes_read", 0)) - int(ru_before.get("disk_bytes_read", 0)),
        )
        nocache_parity_pct = abs(kernel_disk_bytes_read - bytes_read) / max(1, bytes_read) * 100.0

        first_tok_s = 0.0
        first_tok_id: Optional[int] = None
        if run_first_token and restored.get("next_token_id") is not None:
            t_ft0 = time.perf_counter()
            tok_in = mx.array([[int(restored["next_token_id"])]], dtype=mx.int32)
            logits, _, _ = runtime.forward_with_hidden(tok_in, template_cache, logits_last_only=True)
            mx.eval(logits)
            first_tok_id = int(mx.argmax(logits[0, -1]).item())
            first_tok_s = time.perf_counter() - t_ft0

        total_wake_s = time.perf_counter() - t_total0
        return {
            "prefix_hash": prefix_hash,
            "wake_weights_s": wake_weights_s,
            "restore_s": restore_s,
            "first_tok_s": first_tok_s,
            "first_tok_id": first_tok_id,
            "total_wake_s": total_wake_s,
            "bytes_read": bytes_read,
            "kernel_disk_bytes_read": kernel_disk_bytes_read,
            "nocache_parity_pct": nocache_parity_pct,
            "phys_footprint_gib": wake_info.get("phys_footprint_gib"),
            "restored": restored,
        }

    def close(self) -> None:
        """Flush all pending async writes and shut down the background writer thread cleanly."""
        try:
            self.flush_pending()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

    def __enter__(self) -> PrefixStateCache:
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
            s["pending_writes"] = len(self._pending_futures)
            s["total_cached_bytes"] = sum(int(e.get("bytes", 0)) for e in self._index.values())
            return s
