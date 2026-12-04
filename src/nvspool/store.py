"""Packed model directory: `pack`, `verify`, and the expert store reader.

experts.bin holds one record per (MoE layer, expert). Layer l starts at
manifest["layers"][l]["offset"]; expert e of that layer at offset + e * stride.
Inside a record the per-expert slices sit back to back in manifest order.
Strides are a whole number of 16 KB pages, so every read is page aligned.

Two layouts, chosen by manifest["layout"] (absent = "packed"):
- "packed" (`pack`): experts.bin as above. One read per record.
- "source" (`index`, roadmap C1): no experts.bin. Experts are read straight from the
  checkpoint's own safetensors, where each routed tensor is stacked [experts, ...], so one
  expert is one contiguous range per part (9 parts on the three supported families). The
  reader assembles the same record bytes in the same layout, so everything above the store
  is unchanged. Only core.safetensors (about 1.4 GB on Qwen3.6) and the small files are
  written. The checkpoint must stay where it is, unchanged: the manifest records each source
  file's size and mtime, and the store refuses to open if they differ.
  Two options for the source layout (roadmap C1 fixes 1 and 2, if plain C1 is too slow):
  - Part reads in parallel (the default since 2026-11-19; RT_PART_READS=serial turns it off):
    an expert's part reads go to their own thread pool instead of one after another on the
    reader's thread. Code only; no format change.
  - `index(..., side=True)`: also writes side.bin, the scales and biases (6 of 9 parts, about
    6% of the expert bytes) packed per expert, so one expert is 3 source reads + 1 side read.
"""

import fcntl
import hashlib
import json
import os
import random
import shutil
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from nvspool.inspect import PAGE, inspect

PACK_VERSION = 1
F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
COPY_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json",
              "merges.txt", "generation_config.json", "special_tokens_map.json")
NP_DTYPE = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U8": np.uint8,
            "I8": np.int8, "I32": np.int32, "U16": np.uint16}
MX_DTYPE_NAMES = {"U32": "uint32", "F16": "float16", "F32": "float32", "U8": "uint8", "I8": "int8",
                  "I32": "int32", "U16": "uint16"}


class _MxDtypes(dict):
    def __missing__(self, key):
        import mlx.core as mx
        v = self[key] = getattr(mx, MX_DTYPE_NAMES[key])
        return v


MX_DTYPE = _MxDtypes()


def _open_nocache(path, flags=os.O_RDONLY, mode=0o644):
    fd = os.open(path, flags, mode)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


def _aligned(nbytes, align=PAGE):
    raw = np.empty(nbytes + align, dtype=np.uint8)
    start = (-raw.ctypes.data) % align
    return raw[start:start + nbytes]


def _pread_full(fd, buf, offset):
    view = memoryview(buf)
    done = 0
    while done < len(view):
        n = os.preadv(fd, [view[done:]], offset + done)
        if n <= 0:
            raise IOError(f"short read at {offset + done}")
        done += n
    return done


# ----- pack -------------------------------------------------------------------

def _write_core(spec, src, out, log, started):
    """core.safetensors: byte-range copy of every non-routed, non-skipped tensor. Returns the
    manifest's "core" entry. (Moved out of `pack` unchanged, so `index` writes the same file.)"""
    headers = {}
    for f in sorted(src.glob("*.safetensors")):
        from nvspool.inspect import read_header
        headers[f.name] = read_header(f)
    core = set(spec.core_keys)
    entries, offset = {}, 0
    plan = []
    for name, (start, header) in headers.items():
        for key, info in header.items():
            if key not in core:
                continue
            a, b = info["data_offsets"]
            entries[key] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + b - a]}
            plan.append((name, start + a, b - a))
            offset += b - a
    head = json.dumps(entries, separators=(",", ":")).encode()
    head += b" " * ((-len(head)) % 8)
    core_path = out / "core.safetensors"
    h_core = hashlib.sha256()
    with open(core_path, "wb") as dst:
        prefix = struct.pack("<Q", len(head)) + head
        dst.write(prefix)
        h_core.update(prefix)
        fds = {}
        for name, at, n in plan:
            fd = fds.get(name)
            if fd is None:
                fd = fds[name] = _open_nocache(src / name)
            buf = np.empty(n, dtype=np.uint8)
            _pread_full(fd, buf, at)
            dst.write(buf.data)
            h_core.update(buf.data)
        for fd in fds.values():
            os.close(fd)
    log(f"core.safetensors: {len(entries)} tensors, {offset / 2**30:.3f} GiB, {time.time() - started:.0f}s")

    return {"file": "core.safetensors", "tensors": len(entries), "bytes": offset, "sha256": h_core.hexdigest()}


def _write_ple(spec, src, out, log, started, chunk_rows=262144):
    """ple.bin: per PLE layer, per head, per row, all parts back to back (zero padding)."""
    ple_path = out / "ple.bin"
    h_ple = hashlib.sha256()
    layers_meta, file_off = [], 0
    dst = _open_nocache(ple_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    src_fds = {}
    try:
        for L in spec.ple_layers:
            heads_meta = []
            for H in L.heads:
                row_bytes = H.row_bytes
                parts, within = [], 0
                for s in H.slices:
                    per = s.per_expert
                    parts.append({"part": s.part, "key": s.key, "dtype": s.dtype, "shape": s.shape[1:],
                                  "offset": within, "nbytes": per})
                    within += per
                head_off = file_off
                for r0 in range(0, H.rows, chunk_rows):
                    cnt = min(chunk_rows, H.rows - r0)
                    block = np.empty((cnt, row_bytes), dtype=np.uint8)
                    for s, p in zip(H.slices, parts):
                        fd = src_fds.get(s.file)
                        if fd is None:
                            fd = src_fds[s.file] = _open_nocache(src / s.file)
                        per = p["nbytes"]
                        tmp = np.empty(cnt * per, dtype=np.uint8)
                        _pread_full(fd, tmp, s.data_start + r0 * per)
                        block[:, p["offset"]:p["offset"] + per] = tmp.reshape(cnt, per)
                    mv = memoryview(block.reshape(-1))
                    written = 0
                    while written < len(mv):
                        written += os.pwrite(dst, mv[written:], file_off + written)
                    h_ple.update(mv)
                    file_off += len(mv)
                heads_meta.append({"head": H.head, "rows": H.rows, "row_bytes": row_bytes,
                                   "offset": head_off, "bits": H.bits, "group_size": H.group_size,
                                   "mode": H.mode, "parts": parts})
            layers_meta.append({"layer": L.layer, "prefix": L.prefix, "heads": heads_meta})
            log(f"ple.bin layer {L.layer}: {len(L.heads)} heads, {L.total_bytes / 2**30:.3f} GiB, "
                f"{time.time() - started:.0f}s")
    finally:
        os.close(dst)
        for fd in src_fds.values():
            os.close(fd)
    return {"file": "ple.bin", "bytes": file_off, "sha256": h_ple.hexdigest()}, layers_meta


def _index_ple(spec):
    layers_meta = []
    for L in spec.ple_layers:
        heads_meta = []
        for H in L.heads:
            parts, within = [], 0
            for s in H.slices:
                per = s.per_expert
                parts.append({"part": s.part, "key": s.key, "dtype": s.dtype, "shape": s.shape[1:],
                              "offset": within, "nbytes": per, "file": s.file, "src_start": s.data_start})
                within += per
            heads_meta.append({"head": H.head, "rows": H.rows, "row_bytes": H.row_bytes,
                               "offset": None, "bits": H.bits, "group_size": H.group_size,
                               "mode": H.mode, "parts": parts})
        layers_meta.append({"layer": L.layer, "prefix": L.prefix, "heads": heads_meta})
    return layers_meta


def pack(checkpoint, out, log=print):
    spec = inspect(checkpoint)
    src = Path(checkpoint)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError(f"{out} already holds a packed model; not overwritten")
    started = time.time()

    core_meta = _write_core(spec, src, out, log, started)

    # experts.bin
    exp_path = out / "experts.bin"
    h_exp = hashlib.sha256()
    layers_meta, file_off = [], 0
    dst = _open_nocache(exp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    src_fds = {}
    try:
        for L in spec.moe_layers:
            stride = L.record_stride
            block = _aligned(stride * spec.experts)
            block[:] = 0
            within = 0
            parts = []
            for s in L.slices:
                fd = src_fds.get(s.file)
                if fd is None:
                    fd = src_fds[s.file] = _open_nocache(src / s.file)
                stacked = np.empty(s.nbytes, dtype=np.uint8)
                _pread_full(fd, stacked, s.data_start)
                per = s.per_expert
                rows = stacked.reshape(spec.experts, per)
                view = block.reshape(spec.experts, stride)
                view[:, within:within + per] = rows
                parts.append({"part": s.part, "key": s.key, "dtype": s.dtype, "shape": s.shape[1:],
                              "offset": within, "nbytes": per})
                within += per
            written = 0
            mv = memoryview(block)
            while written < len(block):
                written += os.pwrite(dst, mv[written:], file_off + written)
            h_exp.update(mv)
            layers_meta.append({"layer": L.index, "prefix": L.prefix, "attr": L.attr, "offset": file_off,
                                "stride": stride, "record_bytes": L.record_bytes,
                                "bits": L.bits, "group_size": L.group_size, "mode": L.mode, "parts": parts})
            file_off += len(block)
            log(f"layer {L.index:2d}: {len(block) / 2**20:.0f} MiB at {file_off / 2**30:.2f} GiB, "
                f"{time.time() - started:.0f}s")
    finally:
        os.close(dst)
        for fd in src_fds.values():
            os.close(fd)

    ple_file_meta, ple_layers_meta = (
        _write_ple(spec, src, out, log, started) if spec.ple_layers else (None, None)
    )

    for name in COPY_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, out / name)

    src_files = {f.name: {"bytes": f.stat().st_size, "mtime": int(f.stat().st_mtime)}
                 for f in sorted(src.glob("*.safetensors"))}
    manifest = {
        "pack_version": PACK_VERSION,
        "source": str(src),
        "source_files": src_files,
        "source_config_sha256": hashlib.sha256((src / "config.json").read_bytes()).hexdigest(),
        "model_type": spec.model_type, "adapter": spec.adapter,
        "layers": spec.layers, "experts": spec.experts, "picks": spec.picks, "hidden": spec.hidden,
        "bits": spec.bits, "group_size": spec.group_size,
        "core": core_meta,
        "experts_file": {"file": "experts.bin", "bytes": file_off, "sha256": h_exp.hexdigest()},
        "routed_bytes": spec.routed_bytes,
        "skipped_bytes": spec.skipped_bytes,
        "source_total_bytes": spec.total_bytes,
        "moe_layers": layers_meta,
    }
    if ple_layers_meta is not None:
        manifest["ple_file"] = ple_file_meta
        manifest["ple_bytes"] = spec.ple_bytes
        manifest["ple_layers"] = ple_layers_meta
    if spec.loop_config is not None:
        manifest["loop_config"] = spec.loop_config
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log(f"packed in {time.time() - started:.0f}s")
    return manifest


def _source_files(src):
    return {f.name: {"bytes": f.stat().st_size, "mtime": int(f.stat().st_mtime)}
            for f in sorted(src.glob("*.safetensors"))}


def _pread_bytes(path, start, nbytes):
    fd = os.open(path, os.O_RDONLY)
    try:
        buf = np.empty(nbytes, dtype=np.uint8)
        _pread_full(fd, buf, start)
        return buf
    finally:
        os.close(fd)


def _write_side(src, layers_meta, experts, out, log):
    """side.bin: per MoE layer, per expert, the record's non-weight parts back to back."""
    at = 0
    with open(out / "side.bin", "wb") as f:
        for L in layers_meta:
            small = [p for p in L["parts"] if not p["part"].endswith(".weight")]
            within = 0
            for p in small:
                p["side_at"] = within
                within += p["nbytes"]
            L["side_offset"], L["side_stride"] = at, within
            block = np.empty((experts, within), dtype=np.uint8)
            for p in small:
                raw = _pread_bytes(src / p["file"], p["src_start"], p["nbytes"] * experts)
                block[:, p["side_at"]:p["side_at"] + p["nbytes"]] = raw.reshape(experts, p["nbytes"])
            f.write(block.tobytes())
            at += block.nbytes
    log(f"side.bin {at / 1e9:.2f} GB (scales and biases of every expert)")
    return at


def index(checkpoint, out, log=print, side=False):
    """Roadmap C1: a model directory that streams experts from the checkpoint itself.
    Writes core.safetensors (as `pack`), the small files and a manifest with
    layout "source"; no experts.bin. The checkpoint is only read, never written or moved."""
    spec = inspect(checkpoint)
    src = Path(checkpoint).resolve()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError(f"{out} already holds a model directory; not overwritten")
    started = time.time()
    core_meta = _write_core(spec, src, out, log, started)
    layers_meta = []
    for L in spec.moe_layers:
        parts, within = [], 0
        for sl in L.slices:
            per = sl.per_expert
            parts.append({"part": sl.part, "key": sl.key, "dtype": sl.dtype, "shape": sl.shape[1:],
                          "offset": within, "nbytes": per, "file": sl.file, "src_start": sl.data_start})
            within += per
        layers_meta.append({"layer": L.index, "prefix": L.prefix, "attr": L.attr, "offset": None,
                            "stride": L.record_stride, "record_bytes": L.record_bytes,
                            "bits": L.bits, "group_size": L.group_size, "mode": L.mode, "parts": parts})
    side_bytes = _write_side(src, layers_meta, spec.experts, out, log) if side else None
    for name in COPY_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, out / name)
    manifest = {
        "pack_version": PACK_VERSION, "layout": "source",
        "side_file": {"bytes": side_bytes} if side else None,
        "source": str(src), "source_files": _source_files(src),
        "source_config_sha256": hashlib.sha256((src / "config.json").read_bytes()).hexdigest(),
        "model_type": spec.model_type, "adapter": spec.adapter,
        "layers": spec.layers, "experts": spec.experts, "picks": spec.picks, "hidden": spec.hidden,
        "bits": spec.bits, "group_size": spec.group_size,
        "core": core_meta,
        "experts_file": {"layout": "source", "bytes": 0, "routed_bytes_in_source": spec.routed_bytes},
        "routed_bytes": spec.routed_bytes, "skipped_bytes": spec.skipped_bytes,
        "source_total_bytes": spec.total_bytes, "moe_layers": layers_meta,
    }
    if spec.ple_layers:
        manifest["ple_file"] = {"layout": "source", "bytes": 0, "ple_bytes_in_source": spec.ple_bytes}
        manifest["ple_bytes"] = spec.ple_bytes
        manifest["ple_layers"] = _index_ple(spec)
    if spec.loop_config is not None:
        manifest["loop_config"] = spec.loop_config
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log(f"indexed in {time.time() - started:.0f}s (no experts.bin; experts stream from {src})")
    return manifest


def check_source(man):
    """For layout "source": the checkpoint's files must be the ones indexed (size and mtime)."""
    src = Path(man["source"])
    for name, want in man["source_files"].items():
        f = src / name
        if not f.exists():
            raise FileNotFoundError(f"{f} is gone; this model streams from it. Re-index or use a packed copy.")
        st = f.stat()
        if st.st_size != want["bytes"] or int(st.st_mtime) != want["mtime"]:
            raise RuntimeError(f"{f} changed since it was indexed; re-index it.")


def _check_side(root, man):
    if man.get("side_file"):
        f = Path(root) / "side.bin"
        if not f.exists() or f.stat().st_size != man["side_file"]["bytes"]:
            raise RuntimeError(f"{f} is missing or has the wrong size; re-index.")


# ----- verify -----------------------------------------------------------------

def verify(packed, n=40, seed=0, log=print):
    """40 random records against mx.load slices of the source; byte totals."""
    import mlx.core as mx

    packed = Path(packed)
    man = json.loads((packed / "manifest.json").read_text())
    src = Path(man["source"])
    report = {"records_checked": 0, "records_matching": 0, "mismatches": []}

    # totals: core + experts (+ ple) = source - skipped (mtp, vision)
    source_layout = man.get("layout") == "source"
    ple_layers = man.get("ple_layers") or []
    expect = man["source_total_bytes"] - sum(man["skipped_bytes"].values())
    if source_layout:
        check_source(man)
        ple_got = sum(h["rows"] * h["row_bytes"] for L in ple_layers for h in L["heads"])
        got = man["core"]["bytes"] + sum(L["record_bytes"] for L in man["moe_layers"]) * man["experts"] + ple_got
    else:
        padding = sum(l["stride"] - l["record_bytes"] for l in man["moe_layers"]) * man["experts"]
        ple_got = (man.get("ple_file") or {}).get("bytes", 0)
        got = man["core"]["bytes"] + man["experts_file"]["bytes"] - padding + ple_got
    report.update({"layout": man.get("layout", "packed"), "core_bytes": man["core"]["bytes"],
                   "experts_bytes": man["experts_file"]["bytes"],
                   "ple_bytes": ple_got,
                   "skipped_bytes": man["skipped_bytes"], "source_total_bytes": man["source_total_bytes"],
                   "totals_match": got == expect,
                   "experts_file_on_disk": None if source_layout else (packed / "experts.bin").stat().st_size})
    if ple_layers and not source_layout:
        ple_disk = (packed / man["ple_file"]["file"]).stat().st_size
        report["ple_file_on_disk"] = ple_disk
        if ple_disk != man["ple_file"]["bytes"]:
            report["totals_match"] = False

    # core: every tensor equal to the source tensor of the same name
    core = mx.load(str(packed / "core.safetensors"))
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    keys = sorted(core)
    rng = random.Random(seed)
    sample_core = rng.sample(keys, min(40, len(keys)))
    by_file = {}
    for k in sample_core:
        by_file.setdefault(index[k], []).append(k)
    core_ok = 0
    for f, ks in by_file.items():
        ref = mx.load(str(src / f))
        for k in ks:
            core_ok += bool(mx.array_equal(core[k], ref[k]).item())
        del ref
    report["core_tensors_checked"] = len(sample_core)
    report["core_tensors_matching"] = core_ok
    del core

    store = ExpertStore(packed, threads=1) if source_layout else None
    fd = None if source_layout else _open_nocache(packed / "experts.bin")
    picks = [(rng.randrange(len(man["moe_layers"])), rng.randrange(man["experts"])) for _ in range(n)]
    for li, e in picks:
        L = man["moe_layers"][li]
        buf = _aligned(L["stride"])
        if source_layout:                      # through the reader the runtime uses
            store.read_records(L["layer"], e, 1, buf.reshape(1, -1))
        else:
            _pread_full(fd, buf, L["offset"] + e * L["stride"])
        ok = True
        for p in L["parts"]:
            ref = mx.load(str(src / index[p["key"]]))[p["key"]][e]
            if p["dtype"] == "BF16":
                ref = ref.view(mx.uint16)
            mx.eval(ref)
            want = np.asarray(ref).tobytes()
            have = buf[p["offset"]:p["offset"] + p["nbytes"]].tobytes()
            if want != have:
                ok = False
                report["mismatches"].append({"layer": L["layer"], "expert": e, "part": p["part"]})
        report["records_checked"] += 1
        report["records_matching"] += ok
    if fd is not None:
        os.close(fd)
    if store is not None:
        store.close()
    ple_ok = 0
    ple_checked = 0
    if ple_layers:
        from nvspool.inspect import read_header
        from nvspool.ple import PleStore

        ple_store = PleStore(packed, man, threads=1, cache_mb=0)
        hdr_cache = {}
        try:
            for _ in range(n):
                L = rng.choice(ple_layers)
                H = rng.choice(L["heads"])
                row = rng.randrange(H["rows"])
                have = ple_store.read_row_bytes(L["layer"], H["head"], row)
                ok = True
                for p in H["parts"]:
                    fname = p.get("file") or index[p["key"]]
                    if fname not in hdr_cache:
                        hdr_cache[fname] = read_header(src / fname)
                    start, hdr = hdr_cache[fname]
                    a, _ = hdr[p["key"]]["data_offsets"]
                    want = _pread_bytes(src / fname, start + a + row * p["nbytes"], p["nbytes"]).tobytes()
                    if want != have[p["offset"]:p["offset"] + p["nbytes"]]:
                        ok = False
                        report["mismatches"].append({"ple_layer": L["layer"], "head": H["head"],
                                                     "row": row, "part": p["part"]})
                ple_checked += 1
                ple_ok += ok
        finally:
            ple_store.close()
        report["ple_rows_checked"] = ple_checked
        report["ple_rows_matching"] = ple_ok
    report["passed"] = (report["records_matching"] == n and report["totals_match"]
                        and core_ok == len(sample_core) and ple_ok == ple_checked)
    log(json.dumps(report, indent=1))
    return report


# ----- reader -----------------------------------------------------------------

class ExpertStore:
    """pread-based reader of experts.bin with F_NOCACHE. Every call is ledgered."""

    def __init__(self, packed, threads=8):
        self.root = Path(packed)
        self.man = json.loads((self.root / "manifest.json").read_text())
        # keyed by model layer id: MoE layers need not start at 0 (GLM: layer 0 is dense)
        self.layers = {L["layer"]: L for L in self.man["moe_layers"]}
        self.layout = self.man.get("layout", "packed")
        if self.layout == "source":
            check_source(self.man)
            src = Path(self.man["source"])
            self.fd = None
            self.src_fds = {name: _open_nocache(src / name) for name in self.man["source_files"]}
            _check_side(self.root, self.man)
            self.side_fd = _open_nocache(self.root / "side.bin") if self.man.get("side_file") else None
            # parallel by default: it passed the C1 rule on Gemma 4 and was faster on Qwen3.6
            #; RT_PART_READS=serial for the A/B
            self.part_reads = os.environ.get("RT_PART_READS", "parallel")
            if self.part_reads not in ("serial", "parallel"):
                raise ValueError(f"RT_PART_READS={self.part_reads}: serial or parallel")
            # its own pool: read_records runs on self.pool's threads, so it must not wait on them
            self.part_pool = ThreadPoolExecutor(max_workers=threads * 4) if self.part_reads == "parallel" else None
        else:
            self.fd = _open_nocache(self.root / "experts.bin")
        self.pool = ThreadPoolExecutor(max_workers=threads)
        self.ledger = []          # (request, phase, pos, layer, n_experts, bytes, seconds)
        self.context = (0, "decode", 0)
        self._bufs = threading.local()

    def _buf(self, stride):
        b = getattr(self._bufs, "b", None)
        if b is None or len(b) != stride:
            b = self._bufs.b = _aligned(stride)
        return b

    def read_records(self, layer, e, c, rows):
        """Experts e .. e+c-1 of `layer` into rows ([c, stride] uint8, record layout). Returns
        bytes read. Packed: one read. Source: one read per part, then a copy per part into the
        record layout (the parts of c adjacent experts are adjacent in the source tensor)."""
        L = self.layers[layer]
        if self.layout != "source":
            return _pread_full(self.fd, rows.reshape(-1), L["offset"] + e * L["stride"])
        side = self.side_fd is not None
        jobs = [p for p in L["parts"] if not (side and "side_at" in p)]

        def one(p):
            per = p["nbytes"]
            tmp = _aligned(per * c)
            n = _pread_full(self.src_fds[p["file"]], tmp, p["src_start"] + e * per)
            rows[:, p["offset"]:p["offset"] + per] = tmp.reshape(c, per)
            return n

        def side_read():
            ss = L["side_stride"]
            tmp = _aligned(ss * c).reshape(c, ss)
            n = _pread_full(self.side_fd, tmp.reshape(-1), L["side_offset"] + e * ss)
            for p in L["parts"]:
                if "side_at" in p:
                    rows[:, p["offset"]:p["offset"] + p["nbytes"]] = tmp[:, p["side_at"]:p["side_at"] + p["nbytes"]]
            return n
        calls = [lambda p=p: one(p) for p in jobs] + ([side_read] if side else [])
        if self.part_pool is not None:
            return sum(f.result() for f in [self.part_pool.submit(fn) for fn in calls])
        return sum(fn() for fn in calls)

    def _read_one(self, layer, e):
        L = self.layers[layer]
        buf = self._buf(L["stride"])
        if self.layout == "source":
            n = self.read_records(layer, e, 1, buf.reshape(1, -1))
        else:
            n = _pread_full(self.fd, buf, L["offset"] + e * L["stride"])
        return n, buf.copy()  # the per-thread buffer is reused; mx.array copies again below

    def fetch(self, layer, ids):
        """Returns {expert: {part: mx.array}} for each id, read now from disk."""
        import mlx.core as mx

        if not ids:
            return {}
        started = time.perf_counter()
        results = list(self.pool.map(lambda e: self._read_one(layer, e), ids))
        read_s = time.perf_counter() - started
        out, nbytes = {}, 0
        parts = self.layers[layer]["parts"]
        for e, (n, raw) in zip(ids, results):
            nbytes += n
            tensors = {}
            for p in parts:
                a = raw[p["offset"]:p["offset"] + p["nbytes"]].view(NP_DTYPE[p["dtype"]]).reshape(p["shape"])
                t = mx.array(a)
                if p["dtype"] == "BF16":
                    t = t.view(mx.bfloat16)
                tensors[p["part"]] = t
            out[e] = tensors
        mx.eval([t for d in out.values() for t in d.values()])
        total = time.perf_counter() - started
        self.last_split = (read_s, total - read_s)
        req, phase, pos = self.context
        self.ledger.append((req, phase, pos, layer, len(ids), nbytes, total))
        return out

    def _read_fresh(self, layer, e):
        L = self.layers[layer]
        buf = _aligned(L["stride"])            # a fresh buffer per expert: no second host copy
        if self.layout == "source":
            return self.read_records(layer, e, 1, buf.reshape(1, -1)), buf
        return _pread_full(self.fd, buf, L["offset"] + e * L["stride"]), buf

    def fetch_lazy(self, layer, ids):
        """same result as fetch, with one host copy per expert (numpy to MLX,
        the whole record at once) and the nine parts as views on the device. Nothing is
        evaluated here; the caller's next evaluation does it. Ledgered like fetch.
        Sets self.last_split = (read seconds, wrap seconds)."""
        import mlx.core as mx

        if not ids:
            self.last_split = (0.0, 0.0)
            return {}
        started = time.perf_counter()
        results = list(self.pool.map(lambda e: self._read_fresh(layer, e), ids))
        read_s = time.perf_counter() - started
        out, nbytes = {}, 0
        parts = self.layers[layer]["parts"]
        for e, (n, raw) in zip(ids, results):
            nbytes += n
            whole = mx.array(raw)
            tensors = {}
            for p in parts:
                t = whole[p["offset"]:p["offset"] + p["nbytes"]]
                t = t.view(mx.bfloat16 if p["dtype"] == "BF16" else MX_DTYPE[p["dtype"]]).reshape(p["shape"])
                tensors[p["part"]] = t
            out[e] = tensors
        total = time.perf_counter() - started
        self.last_split = (read_s, total - read_s)
        req, phase, pos = self.context
        self.ledger.append((req, phase, pos, layer, len(ids), nbytes, total))
        return out

    # ----- decode prefetch (router-prefetch-sim.md) -----------------------------------
    def submit(self, layer, ids):
        """Start reading `ids` of `layer` in the background; returns a Future of
        (results, read seconds). A separate one-thread executor drives the same reader
        threads, so a running prefetch never holds the slots a demand read needs."""
        if not hasattr(self, "_pf"):
            self._pf = ThreadPoolExecutor(max_workers=1)

        def job():
            started = time.perf_counter()
            res = list(self.pool.map(lambda e: self._read_fresh(layer, e), ids))
            return res, time.perf_counter() - started
        return self._pf.submit(job)

    def wrap_prefetch(self, layer, ids, results, read_s):
        """fetch_lazy's wrapping for a finished prefetch; ledgered with phase "prefetch"."""
        import mlx.core as mx

        started = time.perf_counter()
        out, nbytes = {}, 0
        parts = self.layers[layer]["parts"]
        for e, (n, raw) in zip(ids, results):
            nbytes += n
            whole = mx.array(raw)
            tensors = {}
            for p in parts:
                t = whole[p["offset"]:p["offset"] + p["nbytes"]]
                t = t.view(mx.bfloat16 if p["dtype"] == "BF16" else MX_DTYPE[p["dtype"]]).reshape(p["shape"])
                tensors[p["part"]] = t
            out[e] = tensors
        self.last_wrap = time.perf_counter() - started
        req, _, pos = self.context
        self.ledger.append((req, "prefetch", pos, layer, len(ids), nbytes, read_s))
        return out

    def close(self):
        if hasattr(self, "_pf"):
            self._pf.shutdown()
        self.pool.shutdown()
        if self.fd is not None:
            os.close(self.fd)
        for fd in getattr(self, "src_fds", {}).values():
            os.close(fd)
        if getattr(self, "side_fd", None) is not None:
            os.close(self.side_fd)
        if getattr(self, "part_pool", None) is not None:
            self.part_pool.shutdown()
