"""Lossless 4-bit dense checkpoint packer and BPE FR-Spec builder.

Streams weights layer-by-layer from a read-only 4-bit MLX checkpoint into a self-contained
dense store directory:
  - ``manifest.json`` (``schema_version=1``, ``architecture="dense"``, SHA-256 checksums)
  - ``config.json`` (vision_config stripped) & tokenizer files (``nvspool.store.COPY_FILES``)
  - ``embed.bin`` (packed row-major quantized ``embed_tokens``, ``F_NOCACHE`` ready)
  - ``core.safetensors`` (lossless canonical weights excluding ``embed_tokens`` and vision)
  - optional ``mtp.safetensors`` (copied from ``mtp_checkpoint`` when supplied)
  - optional ``fr_spec_<shortlist>.npz`` (data-free BPE merge-rank permutation)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import time
from typing import Any, NamedTuple

import mlx.core as mx
import numpy as np

from nvspool.dense.fr_spec import build_fr_spec_permutation, load_fr_spec, save_fr_spec
from nvspool.inspect import SKIP_MTP_PREFIXES, SKIP_PREFIXES, read_header
from nvspool.store import COPY_FILES, NP_DTYPE, _open_nocache, _pread_full

_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")

_MX_TO_SAFETENSOR_DTYPE: dict[mx.Dtype, str] = {
    mx.uint32: "U32",
    mx.uint16: "U16",
    mx.uint8: "U8",
    mx.int32: "I32",
    mx.int16: "I16",
    mx.int8: "I8",
    mx.int64: "I64",
    mx.bfloat16: "BF16",
    mx.float16: "F16",
    mx.float32: "F32",
}


class _TensorLoc(NamedTuple):
    canonical_key: str
    raw_key: str
    file_name: str
    data_start: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]


def _canonicalize_key(raw_key: str) -> str | None:
    """Map raw checkpoint keys to canonical ``qwen3_5.Model`` parameter names; None if skipped."""
    if raw_key.startswith(SKIP_PREFIXES) or raw_key.startswith(SKIP_MTP_PREFIXES):
        return None
    k = raw_key
    if k.startswith("language_model.model."):
        k = "model.language_model." + k[len("language_model.model.") :]
    elif k.startswith("language_model."):
        k = k[len("language_model.") :]
    elif k.startswith(("model.layers.", "model.embed_tokens.", "model.norm.")):
        k = "model.language_model." + k[len("model.") :]
    return k


def _canonicalize_module_path(raw_path: str) -> str:
    """Map raw per-module quantization override keys to canonical module paths."""
    k = raw_path
    if k.startswith("language_model.model."):
        return "model.language_model." + k[len("language_model.model.") :]
    if k == "language_model.lm_head":
        return "lm_head"
    if k.startswith("language_model."):
        return k[len("language_model.") :]
    if k == "model.embed_tokens" or k == "model.norm" or k.startswith(("model.layers.", "model.embed_tokens.", "model.norm.")):
        return "model.language_model." + k[len("model.") :]
    return k


class _SourceCheckpointIndex:
    """Header-only index over a read-only safetensors checkpoint (single-file or sharded)."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.root = Path(checkpoint_dir)
        cfg_path = self.root / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in checkpoint {self.root}")
        self.config: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.text_config: dict[str, Any] = self.config.get("text_config", self.config)
        self.quant_cfg: dict[str, Any] = (
            self.config.get("quantization")
            or self.config.get("quantization_config")
            or {"bits": 4, "group_size": 64, "mode": "affine"}
        )
        self.default_bits = int(self.quant_cfg.get("bits", 4))
        self.default_group_size = int(self.quant_cfg.get("group_size", 64))
        self.default_mode = str(self.quant_cfg.get("mode", "affine"))
        self._canon_quant_overrides: dict[str, dict[str, Any]] = {}
        for qk, qv in self.quant_cfg.items():
            if isinstance(qv, dict):
                self._canon_quant_overrides[qk] = qv
                self._canon_quant_overrides[_canonicalize_module_path(qk)] = qv
        self.num_layers = int(self.text_config["num_hidden_layers"])
        self.hidden_size = int(self.text_config["hidden_size"])
        self.vocab_size = int(self.text_config["vocab_size"])

        self.tensors: dict[str, _TensorLoc] = {}
        self.layer_keys: dict[int, list[str]] = {i: [] for i in range(self.num_layers)}
        self.other_keys: list[str] = []

        st_files = sorted(
            p for p in self.root.glob("*.safetensors") if p.name not in ("mtp.safetensors", "mtp_q4.safetensors")
        )
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in {self.root}")

        for sf in st_files:
            data_base, header = read_header(sf)
            for raw_k, info in header.items():
                ck = _canonicalize_key(raw_k)
                if ck is None:
                    continue
                a, b = info["data_offsets"]
                loc = _TensorLoc(
                    canonical_key=ck,
                    raw_key=raw_k,
                    file_name=sf.name,
                    data_start=data_base + int(a),
                    nbytes=int(b - a),
                    dtype=str(info["dtype"]),
                    shape=tuple(int(d) for d in info["shape"]),
                )
                self.tensors[ck] = loc
                m = _LAYER_RE.match(ck)
                if m:
                    l_idx = int(m.group(1))
                    if 0 <= l_idx < self.num_layers:
                        self.layer_keys[l_idx].append(ck)
                else:
                    self.other_keys.append(ck)

        self._fds: dict[str, int] = {}

    def _get_fd(self, file_name: str) -> int:
        fd = self._fds.get(file_name)
        if fd is None:
            fd = _open_nocache(self.root / file_name, os.O_RDONLY)
            self._fds[file_name] = fd
        return fd

    def read_bytes(self, loc: _TensorLoc, rel_offset: int = 0, nbytes: int | None = None) -> np.ndarray:
        n = loc.nbytes if nbytes is None else nbytes
        buf = np.empty(n, dtype=np.uint8)
        _pread_full(self._get_fd(loc.file_name), buf, loc.data_start + rel_offset)
        return buf

    def read_tensor(self, canonical_key: str) -> mx.array:
        loc = self.tensors[canonical_key]
        raw = self.read_bytes(loc)
        np_dt = NP_DTYPE[loc.dtype]
        arr = np.ascontiguousarray(raw.view(np_dt).reshape(loc.shape))
        t = mx.array(arr)
        if loc.dtype == "BF16":
            t = t.view(mx.bfloat16)
        return t

    def quant_spec_for(self, mod_path: str) -> tuple[int, int, str]:
        """Resolve per-module quantization overrides (if present in config.json) or defaults."""
        overrides = self._canon_quant_overrides.get(mod_path) or self._canon_quant_overrides.get(
            _canonicalize_module_path(mod_path)
        )
        if isinstance(overrides, dict):
            return (
                int(overrides.get("bits", self.default_bits)),
                int(overrides.get("group_size", self.default_group_size)),
                str(overrides.get("mode", self.default_mode)),
            )
        return self.default_bits, self.default_group_size, self.default_mode

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def __enter__(self) -> _SourceCheckpointIndex:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _mx_to_safetensor_bytes(arr: mx.array) -> tuple[str, list[int], bytes]:
    mx.eval(arr)
    dt_str = _MX_TO_SAFETENSOR_DTYPE.get(arr.dtype)
    if dt_str is None:
        raise TypeError(f"Unsupported safetensors dtype {arr.dtype}")
    if arr.dtype == mx.bfloat16:
        raw_np = np.ascontiguousarray(np.asarray(arr.view(mx.uint16), dtype=np.uint16))
    else:
        raw_np = np.ascontiguousarray(np.asarray(arr))
    return dt_str, [int(d) for d in arr.shape], raw_np.tobytes()


class _StreamingSafetensorsWriter:
    """Write tensors sequentially into a ``.safetensors`` file with bounded RAM and exact SHA-256."""

    def __init__(self, out_path: Path) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_path = self.out_path.with_suffix(self.out_path.suffix + ".payload.tmp")
        self._tmp = open(self._tmp_path, "wb")
        self._entries: dict[str, dict[str, Any]] = {}
        self._offset = 0

    def add(self, key: str, tensor: mx.array) -> None:
        dt_str, shape, payload = _mx_to_safetensor_bytes(tensor)
        n = len(payload)
        self._tmp.write(payload)
        self._entries[key] = {
            "dtype": dt_str,
            "shape": shape,
            "data_offsets": [self._offset, self._offset + n],
        }
        self._offset += n

    def finalize(self) -> dict[str, Any]:
        self._tmp.close()
        head = json.dumps(self._entries, separators=(",", ":")).encode("utf-8")
        head += b" " * ((-len(head)) % 8)
        prefix = struct.pack("<Q", len(head)) + head

        hasher = hashlib.sha256()
        hasher.update(prefix)
        with open(self.out_path, "wb") as dst, open(self._tmp_path, "rb") as src:
            dst.write(prefix)
            while True:
                chunk = src.read(16 * 1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
                hasher.update(chunk)
        self._tmp_path.unlink(missing_ok=True)
        return {
            "file": self.out_path.name,
            "bytes": int(self._offset),
            "file_bytes": int(self.out_path.stat().st_size),
            "tensors": int(len(self._entries)),
            "sha256": hasher.hexdigest(),
        }

    def abort(self) -> None:
        try:
            self._tmp.close()
        except Exception:
            pass
        self._tmp_path.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_embed_bin(
    src: _SourceCheckpointIndex,
    out_dir: Path,
    *,
    chunk_rows: int = 32768,
) -> dict[str, Any]:
    """Stream ``model.language_model.embed_tokens.*`` row-major into ``embed.bin`` with SHA-256."""
    prefix = "model.language_model.embed_tokens"
    present: list[tuple[str, _TensorLoc]] = []
    for p in ("weight", "scales", "biases"):
        k = f"{prefix}.{p}"
        if k in src.tensors:
            present.append((p, src.tensors[k]))
    if not present or present[0][0] != "weight":
        raise KeyError(f"Missing {prefix}.weight in checkpoint {src.root}")

    vocab_size = int(present[0][1].shape[0])
    parts_meta: list[dict[str, Any]] = []
    within = 0
    for p_name, loc in present:
        if loc.shape[0] != vocab_size:
            raise ValueError(f"Embed part {p_name} row count {loc.shape[0]} != {vocab_size}")
        if loc.nbytes % vocab_size != 0:
            raise ValueError(f"Embed part {p_name} nbytes {loc.nbytes} not divisible by {vocab_size}")
        per_row = loc.nbytes // vocab_size
        parts_meta.append(
            {
                "part": p_name,
                "dtype": loc.dtype,
                "shape": [int(d) for d in loc.shape[1:]],
                "offset": int(within),
                "nbytes": int(per_row),
            }
        )
        within += per_row

    row_bytes = within
    embed_path = out_dir / "embed.bin"
    hasher = hashlib.sha256()

    fd = _open_nocache(embed_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    file_off = 0
    try:
        for r0 in range(0, vocab_size, chunk_rows):
            cnt = min(chunk_rows, vocab_size - r0)
            block = np.empty((cnt, row_bytes), dtype=np.uint8)
            for (_p_name, loc), pm in zip(present, parts_meta):
                per = pm["nbytes"]
                raw = src.read_bytes(loc, rel_offset=r0 * per, nbytes=cnt * per)
                block[:, pm["offset"] : pm["offset"] + per] = raw.reshape(cnt, per)
            mv = memoryview(block.reshape(-1))
            written = 0
            while written < len(mv):
                n_w = os.pwrite(fd, mv[written:], file_off + written)
                if n_w <= 0:
                    raise OSError(f"Short write to {embed_path} at offset {file_off + written}")
                written += n_w
            hasher.update(mv)
            file_off += len(mv)
    finally:
        os.close(fd)

    has_scales = any(p["part"] == "scales" for p in parts_meta)
    bits, gs, mode = src.quant_spec_for(prefix)
    return {
        "file": "embed.bin",
        "layout": "packed",
        "vocab_size": int(vocab_size),
        "hidden_size": int(src.hidden_size),
        "bits": int(bits if has_scales else 16),
        "group_size": int(gs if has_scales else 0),
        "mode": str(mode if has_scales else "none"),
        "row_bytes": int(row_bytes),
        "total_bytes": int(file_off),
        "parts": parts_meta,
        "sha256": hasher.hexdigest(),
    }


def _copy_config_and_tokenizer(src_root: Path, out_dir: Path) -> None:
    for name in COPY_FILES:
        src_f = src_root / name
        if not src_f.is_file():
            continue
        if name == "config.json":
            cfg_doc = json.loads(src_f.read_text(encoding="utf-8"))
            cfg_doc.pop("vision_config", None)
            (out_dir / "config.json").write_text(
                json.dumps(cfg_doc, indent=2) + "\n", encoding="utf-8"
            )
        else:
            shutil.copy2(src_f, out_dir / name)


def _copy_mtp_checkpoint(mtp_checkpoint: str | Path, out_dir: Path) -> dict[str, Any]:
    mtp_p = Path(mtp_checkpoint)
    if mtp_p.is_file() and mtp_p.suffix == ".safetensors":
        src_file = mtp_p
    else:
        src_file = mtp_p / "model.safetensors"
        if not src_file.is_file():
            candidates = sorted(mtp_p.glob("*.safetensors"))
            if not candidates:
                raise FileNotFoundError(f"No .safetensors found in mtp_checkpoint {mtp_p}")
            src_file = candidates[0]
    dst_file = out_dir / "mtp.safetensors"
    shutil.copy2(src_file, dst_file)
    return {
        "file": "mtp.safetensors",
        "bytes": int(dst_file.stat().st_size),
        "sha256": _sha256_file(dst_file),
        "emb_first": True,
        "use_post_norm": True,
    }


def _load_tokenizer_best_effort(store_dir: Path) -> Any:
    if not any((store_dir / n).is_file() for n in ("tokenizer.json", "tokenizer_config.json", "vocab.json")):
        return None
    try:
        from mlx_lm import tokenizer_utils

        fn = getattr(tokenizer_utils, "load", None) or getattr(tokenizer_utils, "load_tokenizer", None)
        return fn(store_dir) if fn is not None else None
    except Exception:
        return None


def pack_dense_checkpoint(
    checkpoint: str | Path,
    out: str | Path,
    *,
    mtp_checkpoint: str | Path | None = None,
    fr_spec_shortlist: int = 32768,
    embed_cache_mb: int = 16,
    overwrite: bool = False,
    log: Any = print,
) -> dict[str, Any]:
    """Pack a 4-bit MLX dense checkpoint into a self-contained ``nvspool`` dense store."""
    t0 = time.perf_counter()
    out_dir = Path(out)
    if (out_dir / "manifest.json").exists() and not overwrite:
        raise FileExistsError(
            f"{out_dir / 'manifest.json'} already exists; pass overwrite=True to replace."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    with _SourceCheckpointIndex(checkpoint) as src:
        _copy_config_and_tokenizer(src.root, out_dir)

        mtp_meta: dict[str, Any] = {"file": None, "emb_first": True, "use_post_norm": True}
        if mtp_checkpoint is not None:
            mtp_meta = _copy_mtp_checkpoint(mtp_checkpoint, out_dir)
            if log:
                log(f"[dense.pack] mtp.safetensors: {mtp_meta['bytes'] / (1 << 20):.2f} MiB")

        embed_meta = _write_embed_bin(src, out_dir)
        if log:
            log(
                f"[dense.pack] embed.bin: {embed_meta['vocab_size']} rows x "
                f"{embed_meta['row_bytes']} B = {embed_meta['total_bytes'] / (1 << 20):.2f} MiB"
            )

        quantization_map: dict[str, dict[str, Any]] = {}
        core_writer = _StreamingSafetensorsWriter(out_dir / "core.safetensors")
        try:
            # 1. Non-layer tensors (norm, lm_head; embed_tokens goes to embed.bin)
            other_qmods: set[str] = set()
            for ck in sorted(src.other_keys):
                if ck.startswith("model.language_model.embed_tokens."):
                    continue
                if ck.endswith(".weight") and f"{ck[:-7]}.scales" in src.tensors:
                    other_qmods.add(ck[:-7])

            for ck in sorted(src.other_keys):
                if ck.startswith("model.language_model.embed_tokens."):
                    continue
                core_writer.add(ck, src.read_tensor(ck))

            for full_mod in sorted(other_qmods):
                bits, gs, mode = src.quant_spec_for(full_mod)
                quantization_map[full_mod] = {
                    "bits": int(bits),
                    "group_size": int(gs),
                    "mode": str(mode),
                    "wrapper": "none",
                }

            # 2. Stream decoder layers 0 .. num_layers - 1
            for l_idx in range(src.num_layers):
                qmods: set[str] = set()
                keys_l = sorted(src.layer_keys[l_idx])
                for ck in keys_l:
                    if ck.endswith(".weight") and f"{ck[:-7]}.scales" in src.tensors:
                        qmods.add(ck[:-7])
                for ck in keys_l:
                    core_writer.add(ck, src.read_tensor(ck))
                for full_mod in sorted(qmods):
                    bits, gs, mode = src.quant_spec_for(full_mod)
                    quantization_map[full_mod] = {
                        "bits": int(bits),
                        "group_size": int(gs),
                        "mode": str(mode),
                        "wrapper": "none",
                    }
                mx.clear_cache()

            core_meta = core_writer.finalize()
        except Exception:
            core_writer.abort()
            raise

        fr_spec_meta: dict[str, Any] | None = None
        if fr_spec_shortlist > 0:
            eff_shortlist = min(int(fr_spec_shortlist), int(src.vocab_size))
            tok = _load_tokenizer_best_effort(out_dir)
            perm = build_fr_spec_permutation(
                tok,
                cal_token_ids=(),
                vocab_size=src.vocab_size,
                shortlist_size=eff_shortlist,
                tokenizer_json_path=out_dir / "tokenizer.json",
            )
            fr_name = f"fr_spec_{eff_shortlist}.npz"
            fr_path = save_fr_spec(perm, out_dir / fr_name)
            fr_spec_meta = {
                "file": fr_name,
                "shortlist_size": int(eff_shortlist),
                "vocab_size": int(src.vocab_size),
                "bytes": int(fr_path.stat().st_size),
                "sha256": _sha256_file(fr_path),
            }
            if log:
                log(
                    f"[dense.pack] {fr_name}: shortlist={eff_shortlist}/{src.vocab_size} "
                    f"({fr_spec_meta['bytes'] / (1 << 20):.2f} MiB)"
                )

        manifest: dict[str, Any] = {
            "schema_version": 1,
            "architecture": "dense",
            "format": "lossless_q4",
            "embed_cache_mb": int(embed_cache_mb),
            "core": core_meta,
            "embed": embed_meta,
            "mtp": mtp_meta,
            "fr_spec": fr_spec_meta,
            "quantization_map": quantization_map,
            "pack_seconds": round(time.perf_counter() - t0, 3),
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        if log:
            log(
                f"[dense.pack] done in {manifest['pack_seconds']:.2f}s: "
                f"core={core_meta['file_bytes'] / (1 << 30):.3f} GiB"
            )
        return manifest


def verify_dense_store(store_dir: str | Path) -> dict[str, Any]:
    """Verify integrity (SHA-256 checksums, embed layout, and FR-Spec bijection) of a dense store."""
    root = Path(store_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {"passed": False, "error": f"Missing {manifest_path}"}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("architecture") != "dense":
        return {
            "passed": False,
            "error": f"Unsupported manifest schema/architecture: {manifest.get('schema_version')}/{manifest.get('architecture')}",
        }

    checks: dict[str, bool] = {}

    core = manifest.get("core") or {}
    core_path = root / str(core.get("file", "core.safetensors"))
    checks["core_sha256"] = core_path.is_file() and _sha256_file(core_path) == core.get("sha256")

    embed = manifest.get("embed") or {}
    if embed:
        embed_path = root / str(embed.get("file", "embed.bin"))
        expected_size = int(embed["vocab_size"]) * int(embed["row_bytes"])
        checks["embed_size"] = embed_path.is_file() and embed_path.stat().st_size == expected_size
        checks["embed_sha256"] = embed_path.is_file() and _sha256_file(embed_path) == embed.get("sha256")

    mtp = manifest.get("mtp") or {}
    if mtp.get("file"):
        mtp_path = root / str(mtp["file"])
        checks["mtp_sha256"] = mtp_path.is_file() and _sha256_file(mtp_path) == mtp.get("sha256")

    fr_spec = manifest.get("fr_spec")
    if isinstance(fr_spec, dict) and fr_spec.get("file"):
        fr_path = root / str(fr_spec["file"])
        sha_ok = fr_path.is_file() and _sha256_file(fr_path) == fr_spec.get("sha256")
        bijection_ok = False
        if sha_ok:
            try:
                load_fr_spec(fr_path)
                bijection_ok = True
            except Exception:
                bijection_ok = False
        checks["fr_spec"] = sha_ok and bijection_ok

    passed = bool(checks) and all(checks.values())
    return {"passed": passed, "checks": checks, "store_dir": str(root)}
