"""Roadmap C1: the "source" layout (experts read straight from the checkpoint) against the
packed layout (experts.bin), on tiny Gemma 4 and GLM checkpoints.

    python -m tests.test_source_store        # PF_CPU=1 to keep it off the GPU

1. pack and index the same checkpoint; verify passes on both.
2. Every layer, every expert: the record bytes [:record_bytes] are identical through
   _read_fresh, and fetch / fetch_lazy give identical tensors.
3. The layer-major GroupReader: identical stacked tensors for runs of adjacent ids, gaps,
   singletons and the whole layer.
4. core.Runtime opened on the indexed directory gives the stock tokens under `exact`
   (Session prefill) and the same tokens as the packed directory under layer-major prefill.
5. A changed source file (mtime or size) makes the indexed directory refuse to open; so does a
   truncated side.bin.
Run four ways: side.bin off/on (fix 2) x part reads serial/parallel (fix 1).
Writes nothing outside a temporary directory.
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import mlx.core as mx

if os.environ.get("PF_CPU"):
    mx.set_default_device(mx.cpu)

from mlx.utils import tree_flatten

from nvspool import core
from nvspool import layermajor as LM
from nvspool.store import ExpertStore, index, pack, verify
from tests.test_families import FAMS, NEW, TINY_CFG, peak, rt_greedy, stock_greedy


def _checkpoint(name, d):
    builder = FAMS[name][0]
    m = builder()
    ck = Path(d) / "ck"
    ck.mkdir()
    weights = dict(tree_flatten(m.parameters()))
    # two shards, so experts of different layers live in different files
    keys = sorted(weights)
    half = len(keys) // 2
    shards = {"model-00001-of-00002.safetensors": keys[:half], "model-00002-of-00002.safetensors": keys[half:]}
    wmap = {}
    for fname, ks in shards.items():
        mx.save_safetensors(str(ck / fname), {k: weights[k] for k in ks})
        wmap.update({k: fname for k in ks})
    (ck / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))
    quant = {"group_size": 64, "bits": 4}
    for k in weights:
        if k.endswith("router.proj.scales"):
            quant[k[:-len(".scales")]] = {"group_size": 64, "bits": 8}
    (ck / "config.json").write_text(json.dumps(dict(TINY_CFG[name], quantization=quant)))
    return m, ck


def _open(path, cap):
    orig = core.load_tokenizer
    core.load_tokenizer = lambda *a, **k: None
    try:
        return core.Runtime(path, cap=cap, strategy="exact", path="C", fast=True)
    finally:
        core.load_tokenizer = orig


def _same(a, b):
    return all(np.array_equal(np.array(a[k].view(mx.uint8) if a[k].dtype == mx.bfloat16 else a[k]),
                              np.array(b[k].view(mx.uint8) if b[k].dtype == mx.bfloat16 else b[k]))
               and a[k].dtype == b[k].dtype and a[k].shape == b[k].shape for k in a) and set(a) == set(b)


def test_source(name, side=False, part_reads="serial"):
    cap = FAMS[name][4]
    os.environ["RT_PART_READS"] = part_reads
    with tempfile.TemporaryDirectory() as d:
        m, ck = _checkpoint(name, d)
        pk, ix = Path(d) / "packed", Path(d) / "indexed"
        pack(ck, pk, log=lambda *_: None)
        index(ck, ix, log=lambda *_: None, side=side)
        assert (ix / "side.bin").exists() == side
        vp, vi = verify(pk, log=lambda *_: None), verify(ix, log=lambda *_: None)
        assert vp["passed"] and vi["passed"], (vp, vi)
        assert not (ix / "experts.bin").exists()
        mp, mi = (json.loads((p / "manifest.json").read_text()) for p in (pk, ix))
        assert mi["layout"] == "source" and mp.get("layout", "packed") == "packed"
        assert (pk / "core.safetensors").read_bytes() == (ix / "core.safetensors").read_bytes()
        files = {p["file"] for L in mi["moe_layers"] for p in L["parts"]}

        # 2. records and fetches
        sp, si = ExpertStore(pk, threads=2), ExpertStore(ix, threads=2)
        assert si.part_reads == part_reads and (si.side_fd is not None) == side
        n_rec = 0
        for layer, L in sp.layers.items():
            rb = L["record_bytes"]
            assert si.layers[layer]["record_bytes"] == rb
            for e in range(mp["experts"]):
                _, a = sp._read_fresh(layer, e)
                _, b = si._read_fresh(layer, e)
                assert bytes(a[:rb]) == bytes(b[:rb]), (layer, e)
                n_rec += 1
            ids = list(range(mp["experts"]))
            fa, fb = sp.fetch(layer, ids), si.fetch(layer, ids)
            la, lb = sp.fetch_lazy(layer, ids), si.fetch_lazy(layer, ids)
            for e in ids:
                assert _same(fa[e], fb[e]) and _same(la[e], lb[e]) and _same(fa[e], la[e]), (layer, e)

        # 3. layer-major reader
        E = mp["experts"]
        groups = [list(range(E)), [0], [E - 1], [0, 1, 2, 5, 6, E - 1], list(range(1, E, 2))]
        ra, rb_ = LM.GroupReader(sp, E, piece=3), LM.GroupReader(si, E, piece=3)
        for layer in sp.layers:
            for g in groups:
                (xa, ba), (xb, bb) = ra.read(layer, g, (0, "prompt", 0)), rb_.read(layer, g, (0, "prompt", 0))
                assert ba == bb and set(xa) == set(xb)
                for k in xa:
                    assert np.array_equal(np.array(xa[k]), np.array(xb[k])), (layer, g, k)
        # ledgers: packed reads whole page-rounded strides, source only the record's bytes
        recs = sum(r[4] for r in sp.ledger)
        assert recs == sum(r[4] for r in si.ledger)
        L0 = next(iter(sp.layers.values()))
        assert all(L["stride"] == L0["stride"] and L["record_bytes"] == L0["record_bytes"] for L in sp.layers.values())
        assert sum(r[5] for r in si.ledger) == recs * L0["record_bytes"]   # side or not: the same bytes
        assert sum(r[5] for r in sp.ledger) == recs * L0["stride"]
        sp.close(); si.close()

        # 4. Runtime on the indexed directory
        ids = np.random.default_rng(17).integers(0, 256, 90).tolist()
        ref, _ = stock_greedy(m, ids, NEW, chunk=32)
        rt = _open(ix, cap)
        got, _ = rt_greedy(rt, ids, NEW, chunk=32)
        assert got == ref, (name, got, ref)
        assert peak(rt) <= cap and sum(rt.missing) == 0
        rt.store.close()
        lm_out = {}
        for tag, path in (("packed", pk), ("indexed", ix)):
            rt = _open(path, cap)
            s = LM.LayerMajorSession(rt, chunk=32, eos=[], prefix_entries=0, prefetch_min=0,
                                     deterministic=True)   # bit-exact compare needs the fixed sum order (the profiles default)
            lm_out[tag], steps = rt_greedy(rt, ids, NEW, chunk=32, session=s)
            lm_out[tag + "_logits"] = np.stack(steps)
            rt.store.close()
        assert lm_out["packed"] == lm_out["indexed"] == ref, lm_out
        assert np.array_equal(lm_out["packed_logits"], lm_out["indexed_logits"])

        # 5. a changed source file
        f = ck / sorted(files)[0]
        st = f.stat()
        os.utime(f, (st.st_atime, st.st_mtime + 10))
        try:
            ExpertStore(ix)
            raise AssertionError("opened a source store whose file changed")
        except RuntimeError as e:
            assert "changed" in str(e)
        os.utime(f, (st.st_atime, st.st_mtime))
        if side:                                   # a truncated side file
            with open(ix / "side.bin", "r+b") as fh:
                fh.truncate(mi["side_file"]["bytes"] - 1)
            try:
                ExpertStore(ix)
                raise AssertionError("opened a source store with a truncated side.bin")
            except RuntimeError as e:
                assert "side.bin" in str(e)
    os.environ.pop("RT_PART_READS", None)
    return {"side": side, "part_reads": part_reads,"records_compared": n_rec, "source_files_used": sorted(files),
            "verify_indexed": {k: vi.get(k) for k in ("records_checked", "records_matching", "totals_match", "layout")},
            "same_tokens_session": True, "same_tokens_layer_major": True}


if __name__ == "__main__":
    out = {}
    for name in FAMS:
        for side in (False, True):
            for pr in ("serial", "parallel"):
                out[f"{name} side={side} {pr}"] = test_source(name, side, pr)
                print(name, side, pr, "ok", flush=True)
    print(json.dumps(out, indent=1))
    print("test_source_store: all passed")
