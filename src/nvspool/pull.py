"""Download or locate an MLX 4-bit checkpoint and prepare it for NVSpool.

    nvspool pull qwen36-35b                         # download (or reuse verified local copy) + fast pack + verify
    nvspool pull gemma4-26b --storage shared        # download + index (~1.3 GB, keeps standard format)
    nvspool pull qwen36-35b --find                  # search LM Studio / HF cache for an existing copy
    nvspool pull qwen36-35b --download-only         # download standard checkpoint only (no pack/index)
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

from nvspool import storage
from nvspool.profile import home, resolve


def _default_search_roots():
    h = Path.home()
    return [
        home() / "downloads",
        h / ".lmstudio" / "models",
        h / ".cache" / "lm-studio" / "models",
        h / ".cache" / "huggingface" / "hub",
    ]


def _read_config(cfg_path):
    try:
        return json.loads(Path(cfg_path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _config_model_types(cfg):
    found = set()
    if isinstance(cfg.get("model_type"), str):
        found.add(cfg["model_type"])
    tc = cfg.get("text_config")
    if isinstance(tc, dict) and isinstance(tc.get("model_type"), str):
        found.add(tc["model_type"])
    return found


def _is_supported_4bit(cfg):
    """Verify MLX 4-bit affine quantization before auto-reusing an existing local checkpoint."""
    q = cfg.get("quantization") or cfg.get("quantization_config")
    if not isinstance(q, dict):
        return False
    return q.get("bits") == 4


def _identity_slug(repo_id):
    """Core checkpoint name used to avoid reusing a different size or fine-tune of the same family.

    e.g. 'mlx-community/Qwen3.6-35B-A3B-4bit' -> 'qwen3.6-35b-a3b'
         'mlx-community/gemma-4-26b-a4b-it-4bit' -> 'gemma-4-26b-a4b-it'
         'mlx-community/GLM-4.7-Flash-4bit' -> 'glm-4.7-flash'
    """
    name = (repo_id or "").rsplit("/", 1)[-1].lower()
    for suffix in ("-mlx-4bit", "-4bit-text", "-4bit"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name


def _path_matches_identity(path, profile):
    slug = _identity_slug(profile.repo)
    if not slug:
        return False
    norm_path = re.sub(r"[^a-z0-9.]+", "-", str(path).lower())
    norm_slug = re.sub(r"[^a-z0-9.]+", "-", slug)
    return norm_slug in norm_path


def _is_complete_checkpoint(d):
    """Require an indexed sharded checkpoint (`model.safetensors.index.json`) with every shard present,
    since `store.verify()` reads `model.safetensors.index.json`."""
    d = Path(d)
    if not (d / "config.json").is_file() or storage.kind(d) is not None:
        return False
    idx = d / "model.safetensors.index.json"
    if not idx.is_file():
        return False
    try:
        shards = set(json.loads(idx.read_text()).get("weight_map", {}).values())
        return bool(shards) and all((d / s).exists() for s in shards)
    except (OSError, json.JSONDecodeError):
        return False


def find_existing(profile, search_roots=None):
    """Search standard local model folders (LM Studio, Hugging Face cache, $NVSPOOL_HOME/downloads)
    for a verified 4-bit indexed checkpoint matching `profile`'s family and checkpoint identity."""
    want = set(profile.model_types or ())
    if not want:
        return []
    roots = [Path(r).expanduser() for r in (search_roots if search_roots is not None else _default_search_roots())]
    found, seen = [], set()
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            depth = len(Path(dirpath).relative_to(root).parts)
            if depth > 4:
                dirnames[:] = []
                continue
            dirnames[:] = [x for x in sorted(dirnames) if x not in (".git", "blobs", "refs", ".no_exist")]
            if "config.json" not in filenames:
                continue
            p = Path(dirpath)
            if not _path_matches_identity(p, profile):
                continue
            cfg = _read_config(p / "config.json")
            if cfg is None or not (want & _config_model_types(cfg)) or not _is_supported_4bit(cfg):
                continue
            if not _is_complete_checkpoint(p):
                continue
            key = str(p.resolve())
            if key not in seen:
                seen.add(key)
                found.append(p)
    return found


def _free_gb(path):
    p = Path(path).expanduser()
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def _default_download(repo_id, local_dir, revision=None):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo_id, local_dir=str(local_dir), revision=revision)


def _default_fetch_mtp(out_dir, *, log=print):
    from nvspool.qwen4_fast.mtp_fetch import fetch_and_quantize_qwen4_mtp
    return fetch_and_quantize_qwen4_mtp(out_dir, log=log)


_DENSE_PROFILES = {
    "qwen38-27b": {
        "name": "qwen38-27b",
        "repo": "mlx-community/Qwen3.8-27B-4bit",
        "size_gb": 14.3,
        "model_types": ("qwen3_5",),
    },
}


class _DensePullProfile:
    """Minimal profile shim for `find_existing()` on dense 4-bit checkpoints."""

    def __init__(self, spec):
        self.name = spec["name"]
        self.repo = spec["repo"]
        self.size_gb = spec["size_gb"]
        self.model_types = spec["model_types"]


def _is_ready_dense_store(path):
    p = Path(path)
    return (p / "manifest.json").is_file() and (p / "core.safetensors").is_file() and (p / "embed.bin").is_file()


def _default_pack_dense(src, out_dir, *, log=print):
    from nvspool.dense.pack import pack_dense_checkpoint, verify_dense_store

    pack_dense_checkpoint(src, out_dir, fr_spec_shortlist=32768, overwrite=True, log=log)
    res = verify_dense_store(out_dir)
    if not res.get("passed"):
        raise RuntimeError(f"dense store verification failed at {out_dir}: {res}")
    return str(out_dir)


def _pull_dense(
    spec,
    *,
    repo=None,
    revision=None,
    storage_mode="fast",
    store_dir=None,
    download_dir=None,
    keep_download=False,
    download_only=False,
    force_download=False,
    with_mtp=False,
    search_roots=None,
    download_fn=_default_download,
    pack_dense_fn=_default_pack_dense,
    free_gb_fn=_free_gb,
    log=print,
):
    name = spec["name"]
    if with_mtp:
        log(f"{name}: MTP weights are already bundled in {repo or spec['repo']} (--with-mtp not needed)")
    if storage_mode != "fast" and not download_only:
        raise SystemExit(f"{name}: dense runtime requires --storage fast (default)")

    explicit_selector = bool(repo or revision or force_download)
    out_dir = Path(store_dir or (home() / "models" / name)).expanduser()

    if not download_only and _is_ready_dense_store(out_dir):
        if explicit_selector:
            raise SystemExit(
                f"{out_dir} already holds a dense store; pass a fresh --store-dir when using "
                "--repo, --revision, or --force-download"
            )
        log(f"{name}: dense store already ready at {out_dir}")
        return str(out_dir)

    src = None
    owned_dl_dir = False

    if not explicit_selector and not download_only:
        existing = find_existing(_DensePullProfile(spec), search_roots=search_roots)
        if existing:
            src = existing[0]
            log(f"found existing checkpoint at {src}")

    if src is None:
        repo_id = repo or spec["repo"]
        dl_dir = Path(download_dir or (home() / "downloads" / name)).expanduser()
        need_gb = spec["size_gb"] * (1.1 if download_only else 2.1)
        if need_gb > 0:
            free = free_gb_fn(dl_dir)
            if free < need_gb:
                raise SystemExit(
                    f"not enough free space at {dl_dir}: need about {need_gb:.1f} GB, have {free:.1f} GB free"
                )
        owned_dl_dir = not dl_dir.exists()
        dl_dir.mkdir(parents=True, exist_ok=True)
        log(f"downloading {repo_id} -> {dl_dir}")
        download_fn(repo_id, dl_dir, revision)
        src = dl_dir

    if download_only:
        log(f"downloaded standard checkpoint to {src}")
        return str(src)

    log(f"packing dense store -> {out_dir}")
    ready = pack_dense_fn(src, out_dir, log=log)

    if owned_dl_dir and not keep_download:
        shutil.rmtree(src, ignore_errors=True)
        log(f"removed temporary download {src} (use --keep-download to keep both)")

    log(f"ready: {ready} (dense copy)")
    return str(ready)


def pull(
    model,
    *,
    repo=None,
    revision=None,
    storage_mode="fast",
    store_dir=None,
    download_dir=None,
    side=False,
    keep_download=False,
    download_only=False,
    force_download=False,
    with_mtp=False,
    search_roots=None,
    download_fn=_default_download,
    fetch_mtp_fn=None,
    pack_dense_fn=_default_pack_dense,
    free_gb_fn=_free_gb,
    log=print,
):
    """Download (or reuse) a checkpoint for `model` and set up NVSpool's fast, shared, or dense store."""
    if model in _DENSE_PROFILES:
        return _pull_dense(
            _DENSE_PROFILES[model],
            repo=repo,
            revision=revision,
            storage_mode=storage_mode,
            store_dir=store_dir,
            download_dir=download_dir,
            keep_download=keep_download,
            download_only=download_only,
            force_download=force_download,
            with_mtp=with_mtp,
            search_roots=search_roots,
            download_fn=download_fn,
            pack_dense_fn=pack_dense_fn,
            free_gb_fn=free_gb_fn,
            log=log,
        )
    p = resolve(model)
    if storage_mode not in storage.STORAGES:
        raise SystemExit(f"--storage {storage_mode!r}: use fast or shared")
    if with_mtp and p.name != "qwen4-35b":
        raise SystemExit(f"--with-mtp is supported for qwen4-35b only (got {p.name!r})")

    explicit_selector = bool(repo or revision or force_download)
    out_dir = Path(store_dir or storage.default_dir(p, storage_mode)).expanduser()

    if not download_only and out_dir.exists() and storage.kind(out_dir) == storage_mode:
        if explicit_selector:
            raise SystemExit(
                f"{out_dir} already holds a {storage_mode} copy; pass a fresh --store-dir when using "
                "--repo, --revision, or --force-download"
            )
        log(f"{p.name}: {storage_mode} copy already ready at {out_dir}")
        if with_mtp:
            (fetch_mtp_fn or _default_fetch_mtp)(out_dir, log=log)
        return str(out_dir)

    src = None
    owned_dl_dir = False

    if not explicit_selector and not download_only:
        existing = find_existing(p, search_roots=search_roots)
        if existing:
            src = existing[0]
            log(f"found existing checkpoint at {src}")

    if src is None:
        repo_id = repo or p.repo
        if not repo_id:
            raise SystemExit(f"{p.name}: no default Hugging Face repo in profiles.toml; pass --repo <org/name>")
        dl_dir = Path(download_dir or (home() / "downloads" / p.name)).expanduser()
        need_gb = p.size_gb * (2.0 if (storage_mode == "fast" and not download_only) else 1.1)
        if need_gb > 0:
            free = free_gb_fn(dl_dir)
            if free < need_gb:
                raise SystemExit(
                    f"not enough free space at {dl_dir}: need about {need_gb:.1f} GB, have {free:.1f} GB free"
                )
        # Only mark the download directory as owned by this invocation if it did not already exist,
        # so we never delete pre-existing user files or a checkpoint backing a shared store.
        owned_dl_dir = not dl_dir.exists()
        dl_dir.mkdir(parents=True, exist_ok=True)
        log(f"downloading {repo_id} -> {dl_dir}")
        download_fn(repo_id, dl_dir, revision)
        src = dl_dir

    if download_only:
        if with_mtp:
            (fetch_mtp_fn or _default_fetch_mtp)(src, log=log)
        log(f"downloaded standard checkpoint to {src}")
        return str(src)

    ready = storage.ensure(p, storage=storage_mode, src=str(src), out=str(out_dir), side=side, log=log)

    # Preserve an MTP sidecar previously downloaded into src via `--download-only --with-mtp`
    for mtp_name in ("mtp_q4.safetensors", "mtp_manifest.json"):
        src_mtp = Path(src) / mtp_name
        dst_mtp = Path(ready) / mtp_name
        if src_mtp.is_file() and not dst_mtp.is_file():
            shutil.copy2(src_mtp, dst_mtp)

    if owned_dl_dir and storage_mode == "fast" and not keep_download:
        shutil.rmtree(src, ignore_errors=True)
        log(f"removed temporary download {src} (use --keep-download to keep both)")

    if with_mtp:
        (fetch_mtp_fn or _default_fetch_mtp)(ready, log=log)

    log(f"ready: {ready} ({storage.kind(ready)} copy)")
    return ready


def main(argv):
    from nvspool.profile import format_models_help
    ap = argparse.ArgumentParser(
        prog="nvspool pull",
        description="Download (or locate) a 4-bit MLX checkpoint and prepare it for `nvspool run` / `nvspool app` / `nvspool serve`.",
        epilog=format_models_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("model", nargs="?", default="qwen36-35b",
                    help="profile name (qwen36-35b, qwen4-35b, qwen38-27b, gemma4-26b, glm47-flash)")
    ap.add_argument("--repo", help="override Hugging Face repository id")
    ap.add_argument("--revision", help="pin a specific Hugging Face commit or tag")
    ap.add_argument("--storage", choices=storage.STORAGES, default="fast",
                    help="fast (default): pack experts.bin for full speed. shared: keep standard checkpoint, ~1.3 GB index")
    ap.add_argument("--store-dir", metavar="DIR", help="where to write NVSpool's model directory")
    ap.add_argument("--download-dir", metavar="DIR", help="where to download the standard Hugging Face checkpoint")
    ap.add_argument("--side", action="store_true", help="shared: also pack scales and biases (~6%%) for fewer reads")
    ap.add_argument("--keep-download", action="store_true", help="fast: keep the downloaded checkpoint after packing")
    ap.add_argument("--download-only", action="store_true", help="download the standard checkpoint without packing or indexing")
    ap.add_argument("--force-download", action="store_true", help="download from Hugging Face even if a local copy exists")
    ap.add_argument("--with-mtp", action="store_true",
                    help="qwen4-35b: also HTTP-Range fetch and Q4-quantize the ~0.45 GiB MTP sidecar (mtp_q4.safetensors)")
    ap.add_argument("--find", action="store_true", help="only list existing local copies (LM Studio / HF cache) and exit")
    a = ap.parse_args(argv)

    if a.find:
        if a.model in _DENSE_PROFILES:
            p = _DensePullProfile(_DENSE_PROFILES[a.model])
        else:
            p = resolve(a.model)
        hits = find_existing(p)
        if not hits:
            print(f"no existing local copy of {p.name} found in LM Studio or Hugging Face caches")
            return
        for h in hits:
            print(h)
        return

    pull(
        a.model,
        repo=a.repo,
        revision=a.revision,
        storage_mode=a.storage,
        store_dir=a.store_dir,
        download_dir=a.download_dir,
        side=a.side,
        keep_download=a.keep_download,
        download_only=a.download_only,
        force_download=a.force_download,
        with_mtp=a.with_mtp,
    )
