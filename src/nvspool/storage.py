"""Storage options for `run` and `serve`.

    fast    NVSpool's own copy (packed: experts.bin). Full speed; about the model's size on disk.
    shared  Reads the experts from the standard checkpoint you already have (indexed, layout
            "source"); NVSpool keeps only the core (about 1.3 GB). Other apps keep using the same files.

CLI and server default: fast. `--from <path>` names a checkpoint, or a model directory NVSpool
already made:
- --from a fast copy or a shared directory: used as it is, whatever --storage says.
- --from a checkpoint, --storage fast: packs it into the profile's directory (made once, then reused).
- --from a checkpoint, --storage shared: indexes it into <profile directory>-shared (made once, then
  reused while the checkpoint's files are unchanged).
Nothing existing is overwritten: a directory that holds something else is an error.
"""

import json
from pathlib import Path

STORAGES = ("fast", "shared")


def kind(d):
    """'fast', 'shared' or None (not a model directory NVSpool made)."""
    d = Path(d)
    m = d / "manifest.json"
    if not (m.is_file() and (d / "core.safetensors").is_file()):
        return None
    man = json.loads(m.read_text())
    if man.get("layout", "packed") == "source":
        return "shared"
    if not (d / "experts.bin").is_file():
        return None
    ple = man.get("ple_file") or {}
    if ple.get("file") and not (d / ple["file"]).is_file():
        return None
    return "fast"


def _same_source(d, src):
    man = json.loads((Path(d) / "manifest.json").read_text())
    return Path(man["source"]).resolve() == Path(src).resolve()


def default_dir(profile, storage):
    return profile.packed if storage == "fast" else profile.packed.rstrip("/") + "-shared"


def _store_ready(d):
    """Return 'fast' or 'shared' if d is a usable store (shared also checks its source exists)."""
    k = kind(d)
    if k != "shared":
        return k
    try:
        src = json.loads((Path(d) / "manifest.json").read_text()).get("source")
        return "shared" if src and Path(src).exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def discover_stores(models_dirs=None, storage="fast", profiles=None, overrides=None):
    """Find locally ready fast/shared stores for profiles in profiles.toml.

    Returns an ordered dict {profile_name: entry} with validated store paths.
    overrides: optional {profile_name: store_path} for an explicitly provided --from/--store-dir.
    """
    from nvspool.profile import PROFILES, list_names, resolve
    prof_path = profiles or PROFILES
    alt = "shared" if storage == "fast" else "fast"
    roots = []
    for raw in (models_dirs or ()):
        if raw:
            p = Path(raw).expanduser()
            if p not in roots:
                roots.append(p)
    overrides = overrides or {}
    found = {}
    for name in list_names(prof_path):
        p = resolve(name, profiles=prof_path)
        cands = []
        if name in overrides and overrides[name]:
            cands.append(Path(overrides[name]).expanduser())
        for root in roots:
            cands.append(root / name if storage == "fast" else root / f"{name}-shared")
            cands.append(root / f"{name}-shared" if storage == "fast" else root / name)
        cands.append(Path(default_dir(p, storage)))
        cands.append(Path(default_dir(p, alt)))
        seen = set()
        for c in cands:
            key = str(c)
            if key in seen:
                continue
            seen.add(key)
            k = _store_ready(c)
            if k is not None:
                found[name] = {
                    "name": name,
                    "store": str(c),
                    "storage": k,
                    "default_strategy": p.strategy,
                    "strategies": list(p.strategies),
                    "model_names": p.model_names(),
                    "ram_gb": p.ram_gb,
                    "tiers": sorted(p.tiers),
                    "size_gb": p.size_gb,
                }
                break
    return found


def ensure(profile, storage="fast", src=None, out=None, side=False, log=print):
    """The model directory to open for this profile and choice; makes it when needed."""
    from nvspool.store import check_source, index, pack, verify
    if storage not in STORAGES:
        raise SystemExit(f"--storage {storage!r}: use fast or shared")
    if src is not None and kind(src):
        k = kind(src)
        if k != storage:
            log(f"{src} is a {k} copy; using it as it is")
        return str(src)
    out = out or default_dir(profile, storage)
    have = kind(out) if Path(out).exists() else None
    if src is None:
        if have == storage:
            return out
        if storage == "fast":
            raise SystemExit(f"no fast copy at {out}; pass --from <checkpoint> to make one")
        raise SystemExit(f"no shared copy at {out}; pass --from <checkpoint> (the standard files you already have)")
    if not (Path(src) / "config.json").is_file():
        raise SystemExit(f"--from {src}: not a model checkpoint (no config.json)")
    if have == storage and _same_source(out, src):
        if storage == "shared":
            try:
                check_source(json.loads((Path(out) / "manifest.json").read_text()))
            except RuntimeError as e:
                raise SystemExit(f"{e} The shared copy at {out} no longer matches; move it away and run again.")
        return out
    if Path(out).exists() and any(Path(out).iterdir()):
        raise SystemExit(f"{out} already holds something else; not overwritten. Choose another directory with --store-dir.")
    if storage == "fast":
        log(f"making a fast copy of {src} in {out} (about the model's size; one time)")
        pack(src, out, log=log)
    else:
        log(f"setting up {out} to read {src} in place (about 1.3 GB; one time)")
        index(src, out, log=log, side=side)
    manifest = Path(out) / "manifest.json"
    try:
        passed = bool(verify(out, log=log)["passed"])
    except BaseException:
        manifest.unlink(missing_ok=True)
        raise
    if not passed:
        manifest.unlink(missing_ok=True)
        raise SystemExit(f"{out}: check after setup failed")
    return out


def add_args(ap):
    ap.add_argument("--storage", choices=STORAGES, default="fast",
                    help="fast (default): NVSpool's own copy, full speed. shared: read the standard files in "
                         "--from directly, about 1.3 GB, may be slower")
    ap.add_argument("--from", dest="src", metavar="PATH",
                    help="a checkpoint you already have (LM Studio, Hugging Face cache, a folder), or a copy NVSpool made")
    ap.add_argument("--store-dir", metavar="DIR", help="where to make the copy (default: the profile's directory; "
                                                       "shared adds -shared)")
    ap.add_argument("--side", action="store_true", help="shared: also copy scales and biases (about 6%%) for fewer reads")
