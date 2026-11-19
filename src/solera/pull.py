"""Download or locate an MLX 4-bit checkpoint and prepare it for Solera.

    solera pull qwen36-35b                         # download (or reuse local copy) + fast pack + verify
    solera pull gemma4-26b --storage shared        # download + index (~1.3 GB, keeps standard format)
    solera pull qwen36-35b --find                  # search LM Studio / HF cache for an existing copy
    solera pull qwen36-35b --download-only         # download standard checkpoint only (no pack/index)
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from solera import storage
from solera.profile import home, resolve


def _default_search_roots():
    h = Path.home()
    return [
        home() / "downloads",
        h / ".lmstudio" / "models",
        h / ".cache" / "lm-studio" / "models",
        h / ".cache" / "huggingface" / "hub",
    ]


def _config_model_types(cfg_path):
    try:
        cfg = json.loads(Path(cfg_path).read_text())
    except (OSError, json.JSONDecodeError):
        return set()
    found = set()
    if isinstance(cfg.get("model_type"), str):
        found.add(cfg["model_type"])
    tc = cfg.get("text_config")
    if isinstance(tc, dict) and isinstance(tc.get("model_type"), str):
        found.add(tc["model_type"])
    return found


def _is_complete_checkpoint(d):
    d = Path(d)
    if not (d / "config.json").is_file() or storage.kind(d) is not None:
        return False
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        try:
            shards = set(json.loads(idx.read_text()).get("weight_map", {}).values())
            return bool(shards) and all((d / s).exists() for s in shards)
        except (OSError, json.JSONDecodeError):
            return False
    return any(d.glob("*.safetensors"))


def find_existing(profile, search_roots=None):
    """Search standard local model folders (LM Studio, Hugging Face cache, $SOLERA_HOME/downloads)
    for a complete checkpoint matching `profile.model_types`."""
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
            if not (want & _config_model_types(p / "config.json")):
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
    search_roots=None,
    download_fn=_default_download,
    log=print,
):
    """Download (or reuse) a checkpoint for `model` and set up Solera's fast or shared store."""
    p = resolve(model)
    if storage_mode not in storage.STORAGES:
        raise SystemExit(f"--storage {storage_mode!r}: use fast or shared")

    out_dir = Path(store_dir or storage.default_dir(p, storage_mode)).expanduser()
    if not download_only and out_dir.exists() and storage.kind(out_dir) == storage_mode:
        log(f"{p.name}: {storage_mode} copy already ready at {out_dir}")
        return str(out_dir)

    src = None
    downloaded_by_us = False

    if not force_download and not download_only:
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
            free = _free_gb(dl_dir)
            if free < need_gb:
                raise SystemExit(
                    f"not enough free space at {dl_dir}: need about {need_gb:.1f} GB, have {free:.1f} GB free"
                )
        dl_dir.mkdir(parents=True, exist_ok=True)
        log(f"downloading {repo_id} -> {dl_dir}")
        download_fn(repo_id, dl_dir, revision)
        src = dl_dir
        downloaded_by_us = True

    if download_only:
        log(f"downloaded standard checkpoint to {src}")
        return str(src)

    ready = storage.ensure(p, storage=storage_mode, src=str(src), out=str(out_dir), side=side, log=log)

    # For a fast copy made from our own download, remove the temporary download once verified
    # unless the user asked to keep it. Never delete a shared copy's source or an existing user copy.
    if downloaded_by_us and storage_mode == "fast" and not keep_download:
        shutil.rmtree(src, ignore_errors=True)
        log(f"removed temporary download {src} (use --keep-download to keep both)")

    log(f"ready: {ready} ({storage.kind(ready)} copy)")
    return ready


def main(argv):
    ap = argparse.ArgumentParser(
        prog="solera pull",
        description="Download (or locate) a 4-bit MLX checkpoint and prepare it for `solera run` / `solera serve`.",
    )
    ap.add_argument("model", nargs="?", default="qwen36-35b", help="profile name (qwen36-35b, gemma4-26b, glm47-flash)")
    ap.add_argument("--repo", help="override Hugging Face repository id")
    ap.add_argument("--revision", help="pin a specific Hugging Face commit or tag")
    ap.add_argument("--storage", choices=storage.STORAGES, default="fast",
                    help="fast (default): pack experts.bin for full speed. shared: keep standard checkpoint, ~1.3 GB index")
    ap.add_argument("--store-dir", metavar="DIR", help="where to write Solera's model directory")
    ap.add_argument("--download-dir", metavar="DIR", help="where to download the standard Hugging Face checkpoint")
    ap.add_argument("--side", action="store_true", help="shared: also pack scales and biases (~6%%) for fewer reads")
    ap.add_argument("--keep-download", action="store_true", help="fast: keep the downloaded checkpoint after packing")
    ap.add_argument("--download-only", action="store_true", help="download the standard checkpoint without packing or indexing")
    ap.add_argument("--force-download", action="store_true", help="download from Hugging Face even if a local copy exists")
    ap.add_argument("--find", action="store_true", help="only list existing local copies (LM Studio / HF cache) and exit")
    a = ap.parse_args(argv)

    if a.find:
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
    )
