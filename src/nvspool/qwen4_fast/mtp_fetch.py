"""HTTP-Range extractor and MLX Q4 g64 quantizer for official ``Qwen/Qwen4-35B-A3B`` MTP weights.

Fetches ONLY the 31 ``mtp.*`` tensors (~1.60 GiB BF16) via HTTP Range requests from
``Qwen/Qwen4-35B-A3B`` (never downloading full 4 GB shards or the 70 GB checkpoint), applies
the ``qwen4_exp`` checkpoint sanitization transforms, and quantizes linear & SwitchLinear
layers to MLX affine Q4 ``group_size=64`` (keeping ``mlp.gate`` and 1D norms in BF16) into a
compact ``~0.45 GiB`` ``mtp_q4.safetensors`` sidecar.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import time
from typing import Any, Callable, Optional
import urllib.request

import mlx.core as mx
import numpy as np

REPO = "Qwen/Qwen4-35B-A3B"
SHARDS = (
    "model-00031-of-00033.safetensors",
    "model-00032-of-00033.safetensors",
    "model-00033-of-00033.safetensors",
)
_FOLD_ONE_SUFFIXES = (
    ".hc_norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".q_layernorm.weight",
    ".k_layernorm.weight",
)


def _http_range(
    url: str,
    start: int,
    end: int,
    *,
    retries: int = 4,
    log: Callable[[str], None] = print,
) -> bytes:
    """Fetch inclusive byte range ``[start, end]`` with retry."""
    expected = end - start + 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "nvspool-mtp-fetch/0.1",
                },
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                status = getattr(r, "status", None)
                if status is None:
                    status = r.getcode()
                if status != 206:
                    raise IOError(
                        f"Range request expected HTTP 206 Partial Content, got HTTP {status} for bytes={start}-{end}"
                    )
                content_range = r.headers.get("Content-Range", "")
                expected_prefix = f"bytes {start}-{end}/"
                if not content_range.lower().startswith(expected_prefix):
                    raise IOError(
                        f"Range request Content-Range mismatch: got {content_range!r}, expected prefix {expected_prefix!r}"
                    )
                buf = bytearray()
                while len(buf) < expected:
                    chunk = r.read(min(8 * 1024 * 1024, expected - len(buf)))
                    if not chunk:
                        break
                    buf.extend(chunk)
                if len(buf) == expected:
                    return bytes(buf)
                raise IOError(f"short read {len(buf)} != {expected}")
        except Exception as exc:
            if attempt + 1 >= retries:
                raise
            log(f"  retry {attempt + 1}/{retries} after {exc}")
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _bf16_bytes_to_mx(raw: bytes, shape: list[int]) -> mx.array:
    arr_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    return mx.array(arr_u16).view(mx.bfloat16)


def fetch_raw_mtp_tensors(
    repo: str = REPO,
    *,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """HTTP-Range fetch only the 31 official ``mtp.*`` BF16 tensors from ``repo``."""
    raw_tensors: dict[str, mx.array] = {}
    meta: dict[str, Any] = {"repo": repo, "shards": {}, "norm_means_raw": {}}
    total_bytes = 0
    t0 = time.perf_counter()

    with mx.stream(mx.cpu):
        for shard in SHARDS:
            url = f"https://huggingface.co/{repo}/resolve/main/{shard}"
            hdr_len = struct.unpack("<Q", _http_range(url, 0, 7, log=log))[0]
            hdr = json.loads(_http_range(url, 8, 8 + hdr_len - 1, log=log).decode("utf-8"))
            data_base = 8 + hdr_len
            mtp_items = sorted(
                ((k, v) for k, v in hdr.items() if k.startswith("mtp.")),
                key=lambda kv: kv[1]["data_offsets"][0],
            )
            log(f"Fetching {len(mtp_items)} MTP tensors from {shard}...")
            meta["shards"][shard] = len(mtp_items)

            groups: list[list[tuple[str, dict[str, Any]]]] = []
            for item in mtp_items:
                if not groups:
                    groups.append([item])
                else:
                    prev_end = groups[-1][-1][1]["data_offsets"][1]
                    cur_start = item[1]["data_offsets"][0]
                    if cur_start - prev_end <= 1024 * 1024:
                        groups[-1].append(item)
                    else:
                        groups.append([item])

            for grp in groups:
                g0 = grp[0][1]["data_offsets"][0]
                g1 = grp[-1][1]["data_offsets"][1]
                span = g1 - g0
                t_g = time.perf_counter()
                blob = _http_range(url, data_base + g0, data_base + g1 - 1, log=log)
                total_bytes += span
                dt = time.perf_counter() - t_g
                log(
                    f"  range [{g0}..{g1}] ({span / 1e6:.2f} MB) in {dt:.2f}s "
                    f"({span / 1e6 / max(dt, 1e-6):.1f} MB/s) -> {len(grp)} tensors"
                )
                for k, info in grp:
                    o0, o1 = info["data_offsets"]
                    t_bytes = blob[o0 - g0 : o1 - g0]
                    if info["dtype"] != "BF16":
                        raise ValueError(f"Unexpected dtype {info['dtype']} for {k}")
                    arr = _bf16_bytes_to_mx(t_bytes, info["shape"])
                    raw_tensors[k] = arr
                    if "norm" in k:
                        meta["norm_means_raw"][k] = round(
                            float(mx.mean(arr.astype(mx.float32)).item()), 6
                        )

    meta["downloaded_bytes"] = total_bytes
    meta["download_seconds"] = round(time.perf_counter() - t0, 2)
    return raw_tensors, meta


def sanitize_and_quantize_mtp(
    raw: dict[str, mx.array],
    *,
    bits: int = 4,
    group_size: int = 64,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Sanitize raw HF ``mtp.*`` BF16 tensors and quantize linear/switch_mlp weights to Q4 g64.

    Keeps ``layers.0.mlp.gate.weight`` and all 1D norm tensors in BF16.
    """
    with mx.stream(mx.cpu):
        # 1. Strip `mtp.` prefix
        w = {
            (k[len("mtp.") :] if k.startswith("mtp.") else k): v
            for k, v in raw.items()
        }

        # 2. Split experts.gate_up_proj -> switch_mlp.{gate_proj,up_proj}.weight
        gu = w.pop("layers.0.mlp.experts.gate_up_proj")
        mid = gu.shape[-2] // 2
        w["layers.0.mlp.switch_mlp.gate_proj.weight"] = gu[:, :mid, :]
        w["layers.0.mlp.switch_mlp.up_proj.weight"] = gu[:, mid:, :]
        w["layers.0.mlp.switch_mlp.down_proj.weight"] = w.pop("layers.0.mlp.experts.down_proj")

        # 3. Merge block_inject_weight into input_mix_weight_down for attn & mlp HC
        for hc_prefix in ("layers.0.attn_hyper_connection", "layers.0.mlp_hyper_connection"):
            inj_k = f"{hc_prefix}.block_inject_weight.weight"
            down_k = f"{hc_prefix}.input_mix_weight_down.weight"
            w[down_k] = mx.concatenate([w[down_k], w.pop(inj_k)], axis=-2)

        # 4. Fold (1 + w) on confirmed _FOLD_ONE norms (matching qwen4_exp/checkpoint.py)
        folded_keys: list[str] = []
        for k in list(w.keys()):
            if k.endswith(_FOLD_ONE_SUFFIXES):
                w[k] = (w[k].astype(mx.float32) + 1.0).astype(mx.bfloat16)
                folded_keys.append(k)

        # Check pre_fc_norm_* means: fold 1+w only if mean is near 0.0 (< 0.5)
        pre_fc_folded: dict[str, bool] = {}
        for k in ("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight"):
            mval = float(mx.mean(w[k].astype(mx.float32)).item())
            if mval < 0.5:
                w[k] = (w[k].astype(mx.float32) + 1.0).astype(mx.bfloat16)
                pre_fc_folded[k] = True
                folded_keys.append(k)
            else:
                pre_fc_folded[k] = False

        # 5. Quantize all 2D/3D linear weights to affine Q4 g64 EXCEPT mlp.gate.weight & 1D norms
        out: dict[str, mx.array] = {}
        quantized_keys: list[str] = []
        bf16_keys: list[str] = []
        for k, v in sorted(w.items()):
            should_quant = (
                v.ndim >= 2
                and v.shape[-1] % group_size == 0
                and k != "layers.0.mlp.gate.weight"
            )
            if should_quant:
                q_w, scales, biases = mx.quantize(v, group_size=group_size, bits=bits, mode="affine")
                mx.eval(q_w, scales, biases)
                base = k[: -len(".weight")] if k.endswith(".weight") else k
                out[f"{base}.weight"] = q_w
                out[f"{base}.scales"] = scales
                out[f"{base}.biases"] = biases
                quantized_keys.append(base)
            else:
                mx.eval(v)
                out[k] = v
                bf16_keys.append(k)

    info = {
        "bits": int(bits),
        "group_size": int(group_size),
        "mode": "affine",
        "folded_one_keys": sorted(folded_keys),
        "pre_fc_folded": pre_fc_folded,
        "quantized_modules": quantized_keys,
        "bf16_tensors": bf16_keys,
        "output_tensor_count": len(out),
    }
    return out, info


def fetch_and_quantize_qwen4_mtp(
    out_dir: str | Path,
    *,
    repo: str = REPO,
    bits: int = 4,
    group_size: int = 64,
    overwrite: bool = False,
    fetch_fn: Optional[Callable[[str], tuple[dict[str, mx.array], dict[str, Any]]]] = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Fetch official ``Qwen4-35B-A3B`` MTP weights via HTTP Range and write ``mtp_q4.safetensors``.

    Skips download if ``<out_dir>/mtp_q4.safetensors`` already exists unless ``overwrite=True``.
    Writes atomically via a temporary file + ``os.replace``.
    """
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_file = target_dir / "mtp_q4.safetensors"
    manifest_file = target_dir / "mtp_manifest.json"

    if out_file.exists() and not overwrite:
        log(f"MTP sidecar already present: {out_file}")
        if manifest_file.is_file():
            try:
                man = json.loads(manifest_file.read_text(encoding="utf-8"))
                man["skipped"] = True
                return man
            except Exception:
                pass
        return {
            "file": str(out_file),
            "size_bytes": out_file.stat().st_size,
            "skipped": True,
        }

    if fetch_fn is not None:
        raw, fetch_meta = fetch_fn(repo)
    else:
        raw, fetch_meta = fetch_raw_mtp_tensors(repo=repo, log=log)

    q_tensors, q_info = sanitize_and_quantize_mtp(raw, bits=bits, group_size=group_size)
    del raw

    tmp_file = target_dir / f".mtp_q4.{os.getpid()}.safetensors"
    try:
        mx.save_safetensors(str(tmp_file), q_tensors)
        os.replace(tmp_file, out_file)
    finally:
        if tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass

    size_bytes = out_file.stat().st_size
    sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
    manifest = {
        "file": out_file.name,
        "size_bytes": size_bytes,
        "size_gib": round(size_bytes / 1024**3, 4),
        "sha256": sha,
        "fetch": fetch_meta,
        "quant": q_info,
        "skipped": False,
    }
    tmp_man = manifest_file.with_suffix(manifest_file.suffix + f".{os.getpid()}.tmp")
    tmp_man.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_man, manifest_file)
    log(
        f"MTP sidecar ready: {out_file} "
        f"({size_bytes / 1024**2:.1f} MiB / {size_bytes / 1024**3:.3f} GiB, sha256={sha[:16]}...)"
    )
    return manifest
