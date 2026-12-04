"""Layer-major prefill (src/nvspool/layermajor.py) at small size.

    python -m tests.test_layermajor

1. plan_groups: every union expert in exactly one group (plus a prefetched group), any
   two consecutive groups within the cap, the warm set last.
2. A tiny random qwen3_next model, every MoE block pooled at cap 12 of 32 experts:
   layer-major prefill against the chunk-major sweep and against stock chunked prefill.
   Same last-token argmax, logits within rounding, same greedy reply as stock chunked,
   cap never exceeded, each layer reads its union about once (chunk-major reads it once
   per chunk), the pool afterwards is the warm set. Paths A and C, overlap on and off,
   blind prefetch on and off.
3. Snapshot and prefix reuse: a second request extending the first reuses the snapshot
   and replies as a fresh run.
4. eval_every (evaluate the expert sums every N chunks instead of all at once): for N = 0 (all
   at once), 1 and 2, paths A and C, logits agree to float32 rounding (where evaluation splits
   changes how MLX fuses the adds) and the greedy reply is the same.
5. deterministic (fixed-order sums): _unique_row_passes splits correctly; on paths A and C,
   two runs give bit-identical logits; against the scatter-add they agree to float32
   rounding and give the same greedy reply.
6. GroupReader on the real packed store (a few experts, about 20 MB of reads): the same
   bytes as ExpertStore.fetch. Skipped if the packed model is absent.
"""

import json
from pathlib import Path

import numpy as np
import mlx.core as mx

from nvspool.profile import model_dir
from nvspool import layermajor as LM
from nvspool.session import Session
from tests.test_sweep import TestRuntime, _greedy, rel, tiny_model

PACKED = Path(model_dir("models/qwen36-35b"))   # the real model under $NVSPOOL_HOME; parts that need it skip without it
CAP, EXPERTS, K, CHUNK = 12, 32, 8, 64


def test_plan():
    rng = np.random.default_rng(1)
    out = []
    for cap, first in ((12, ()), (12, tuple(range(6))), (71, ()), (71, tuple(range(35))), (7, (0, 1, 2))):
        E = 256 if cap == 71 else 32
        w = np.stack([rng.choice(E, K, replace=False) for _ in range(300)])
        size = cap // 2
        groups, warm = LM.plan_groups(w, cap, size, first)
        union = set(np.unique(w).tolist())
        seen = [e for g in groups for e in g]
        rest = groups[1:] if first else groups
        flat = [e for g in rest for e in g]
        assert len(flat) == len(set(flat)), "an expert in two groups (outside the prefetch)"
        assert union <= set(seen), "a union expert never read"
        assert all(len(a) + len(b) <= cap for a, b in zip(groups, groups[1:]))
        assert set(groups[-1]) | set(groups[-2]) == set(warm) or len(warm) <= 1
        assert len(warm) <= cap
        rereads = len(set(first) & set(warm))
        assert len(seen) == len(first) + len(union - set(warm) - set(first)) + len(warm)
        out.append({"cap": cap, "groups": len(groups), "union": len(union), "warm": len(warm)})
    return out


def _runtime(path="A"):
    m = tiny_model()
    rt = TestRuntime([l.mlp for l in m.model.layers], cap=CAP, path=path, model=m)
    return m, rt


def _union_per_layer(rt, ids):
    """Reads per layer by the ledger, for the request just run."""
    per = {}
    for r in rt.store.ledger:
        per[r[3]] = per.get(r[3], 0) + r[4]
    return per


def test_session():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 512, 300).tolist()
    stock = tiny_model()
    ref_logits, ref_out = _greedy(stock, ids, 12, chunk=CHUNK)
    results = {}

    # chunk-major sweep, for reads
    m, rt = _runtime()
    s = Session(rt, chunk=CHUNK, eos=[], prefix_entries=0)
    _, cm_logits, _ = s.prefill(ids)
    cm_reads = _union_per_layer(rt, ids)

    for path in "AC":
        for overlap in (True, False):
            for prefetch_min in (10**9, 64):
                m, rt = _runtime(path)
                s = LM.LayerMajorSession(rt, chunk=CHUNK, eos=[], prefix_entries=0,
                                         overlap=overlap, prefetch_min=prefetch_min)
                _, logits, st = s.prefill(ids)
                lm = st["layer_major"]
                err = rel(logits[0, -1], ref_logits[0, -1])
                err_cm = rel(logits[0, -1], cm_logits[0, -1])
                assert int(mx.argmax(logits[0, -1]).item()) == int(mx.argmax(ref_logits[0, -1]).item())
                assert err < 5e-3 and err_cm < 5e-3, (err, err_cm)
                assert lm["layers"] == 4
                assert max(L.peak for L in rt.policy.layers.values()) <= CAP
                reads = _union_per_layer(rt, ids)
                for layer in range(4):
                    # one read per union expert, plus prefetch waste and warm re-reads, plus the
                    # last prompt token's own exact step (at most K)
                    assert reads[layer] <= cm_reads[layer], (reads, cm_reads)
                total = sum(reads.values())
                bound = lm["union"] + lm["prefetch_wasted"] + lm["prefetch_rereads"] + 4 * K
                assert total <= bound, (total, bound, lm)
                for layer in range(4):
                    L = rt.policy.layer(layer)
                    assert rt.pooled[layer].resident() == set(L.resident)
                # the reply, greedy, against stock chunked
                m2, rt2 = _runtime(path)
                s2 = LM.LayerMajorSession(rt2, chunk=CHUNK, eos=[], prefix_entries=0,
                                          overlap=overlap, prefetch_min=prefetch_min)
                out, _ = s2.generate(ids, 12)
                key = f"{path} overlap={overlap} prefetch={'on' if prefetch_min == 64 else 'off'}"
                results[key] = {"rel_err_vs_stock": round(err, 5), "rel_err_vs_chunk_major": round(err_cm, 5),
                                "reads": total, "chunk_major_reads": sum(cm_reads.values()),
                                "reply_same_as_stock": out == ref_out,
                                "prefetch_wasted": lm["prefetch_wasted"],
                                "prefetch_rereads": lm["prefetch_rereads"], "peak_live": lm["peak_live"]}
                assert out == ref_out, (key, out, ref_out)
    return results


def test_snapshot():
    rng = np.random.default_rng(4)
    ids_a = rng.integers(0, 512, 260).tolist()
    m, rt = _runtime()
    s = LM.LayerMajorSession(rt, chunk=CHUNK, eos=[], prefetch_min=64)
    snap = 200
    out_a, st_a = s.generate(ids_a, 8, snapshot_at=snap, keep=False)
    # a new request sharing the first `snap` tokens, then different ones
    ids_b = ids_a[:snap] + rng.integers(0, 512, 150).tolist()
    out_b, st_b = s.generate(ids_b, 8, keep=False)
    assert st_b["reused_tokens"] == snap, st_b["reused_tokens"]
    m2, rt2 = _runtime()
    fresh, _ = LM.LayerMajorSession(rt2, chunk=CHUNK, eos=[], prefix_entries=0,
                                    prefetch_min=64).generate(ids_b, 8)
    assert out_b == fresh, (out_b, fresh)
    return {"reused": st_b["reused_tokens"], "prefilled": st_b["prefilled_tokens"], "same_as_fresh": True}


def test_reader():
    if not (PACKED / "manifest.json").exists():
        return "skipped: no packed model"
    from nvspool.store import ExpertStore
    st = ExpertStore(PACKED, threads=4)
    try:
        layer, ids = 5, [0, 1, 2, 7, 100, 101, 255]
        r = LM.GroupReader(st, max_group=len(ids))
        stacked, bf16 = r.read(layer, ids, (0, "prefill", 0))
        for name in bf16:
            stacked[name] = stacked[name].view(mx.bfloat16)
        ref = st.fetch(layer, ids)
        for i, e in enumerate(ids):
            for part, t in ref[e].items():
                assert stacked[part][i].dtype == t.dtype and stacked[part][i].shape == t.shape, part
                assert mx.array_equal(stacked[part][i], t).item(), (e, part)
        led = [x for x in st.ledger if x[4] == len(ids)]
        assert len(led) == 2 and led[0][5] == led[1][5], led
        return {"experts": len(ids), "bytes": led[0][5], "same_bytes_as_fetch": True}
    finally:
        st.close()


def test_eval_every():
    rng = np.random.default_rng(4)
    ids = rng.integers(0, 512, 300).tolist()
    res = {}
    for path in "AC":
        outs = {}
        for n in (0, 1, 2):
            m, rt = _runtime(path)
            s = LM.LayerMajorSession(rt, chunk=CHUNK, eos=[], prefix_entries=0, prefetch_min=64, eval_every=n)
            _, logits, _ = s.prefill(ids)
            m2, rt2 = _runtime(path)
            s2 = LM.LayerMajorSession(rt2, chunk=CHUNK, eos=[], prefix_entries=0, prefetch_min=64, eval_every=n)
            reply, _ = s2.generate(ids, 12)
            outs[n] = (np.array(logits[0, -1].astype(mx.float32)), reply)
        diff = max(float(np.abs(outs[n][0] - outs[0][0]).max()) for n in (1, 2))
        scale = float(np.abs(outs[0][0]).max())
        assert diff <= 1e-5 * scale, (path, diff, scale)
        assert all(outs[n][1] == outs[0][1] for n in (1, 2)), path
        res[path] = {"max_abs_diff": diff, "logit_scale": round(scale, 3), "same_reply": True}
    return res


def test_deterministic():
    tok = np.array([3, 1, 3, 2, 3, 1, 0])
    passes = [np.array(p).tolist() for p in LM._unique_row_passes(tok)]
    assert passes == [[0, 1, 3, 6], [2, 5], [4]], passes
    assert sorted(sum(passes, [])) == list(range(len(tok)))
    assert [np.array(p).tolist() for p in LM._unique_row_passes(np.array([5, 4, 9]))] == [[0, 1, 2]]
    rng = np.random.default_rng(6)
    ids = rng.integers(0, 512, 300).tolist()
    res = {}
    for path in "AC":
        outs = {}
        for name, det in (("det", True), ("det_2", True), ("scatter", False)):
            m, rt = _runtime(path)
            s = LM.LayerMajorSession(rt, chunk=CHUNK, eos=[], prefix_entries=0, prefetch_min=64, deterministic=det)
            reply, _ = s.generate(ids, 12)
            m2, rt2 = _runtime(path)
            s2 = LM.LayerMajorSession(rt2, chunk=CHUNK, eos=[], prefix_entries=0, prefetch_min=64, deterministic=det)
            _, logits, _ = s2.prefill(ids)
            outs[name] = (np.array(logits[0, -1].astype(mx.float32)), reply)
        assert np.array_equal(outs["det"][0], outs["det_2"][0]), path
        assert outs["det"][1] == outs["det_2"][1], path
        diff = float(np.abs(outs["det"][0] - outs["scatter"][0]).max())
        scale = float(np.abs(outs["scatter"][0]).max())
        assert diff <= 1e-5 * scale, (path, diff, scale)
        assert outs["det"][1] == outs["scatter"][1], path
        res[path] = {"bit_identical_runs": True, "max_abs_diff_vs_scatter": diff, "same_reply": True}
    return res


def test_macro_chunk_exact_multiple_and_release():
    """Exact-multiple T % macro_chunk == 0 must prefill all T tokens (never drop the last macro-chunk),
    and upfront empty_layer(..., release=True) must drop path-C slot tensors before rebuilding them."""
    rng = np.random.default_rng(11)
    # 129 tokens -> prefill ids[:-1] has T = 128, an exact multiple of macro_chunk = 64
    ids = rng.integers(0, 512, 129).tolist()
    stock = tiny_model()
    ref_logits, ref_out = _greedy(stock, ids, 10, chunk=32)

    m, rt = _runtime("C")
    s = LM.LayerMajorSession(rt, chunk=32, eos=[], prefix_entries=0,
                             prefetch_min=64, deterministic=True, macro_chunk=64)
    cache, logits, st = s.prefill(ids)
    assert st["layer_major"]["macro_chunks"] == 2, st["layer_major"]
    # Verify KV cache saw all 129 tokens (offset == 129 on the full-attention layer)
    assert any(getattr(c, "offset", None) == 129 for c in cache), [getattr(c, "offset", None) for c in cache]
    err = rel(logits[0, -1], ref_logits[0, -1])
    assert int(mx.argmax(logits[0, -1]).item()) == int(mx.argmax(ref_logits[0, -1]).item())
    assert err < 5e-3, err

    # Warm path-C pools exist after request 1; release=True must free _bank.slots
    assert all(p._bank.slots is not None for p in rt.pooled.values())
    LM.empty_layer(rt, 0, release=True)
    assert rt.pooled[0]._bank.slots is None and not rt.pooled[0].resident()

    # A second multi-macro-chunk request on the same runtime cleanly releases & rebuilds pools
    out, st2 = s.generate(ids, 10)
    assert st2["layer_major"]["macro_chunks"] == 2
    assert out == ref_out, (out, ref_out)
    assert all(p._bank.slots is not None and p.resident() == set(rt.policy.layer(l).resident)
               for l, p in rt.pooled.items())
    return {"macro_chunks": 2, "offset": 129, "rel_err": round(err, 6), "slot_release_ok": True}


if __name__ == "__main__":
    out = {"plan": test_plan(), "session": test_session(), "snapshot": test_snapshot(),
           "eval_every": test_eval_every(), "deterministic": test_deterministic(),
           "macro_chunk": test_macro_chunk_exact_multiple_and_release(), "reader": test_reader()}
    print(json.dumps(out, indent=1))
    print("test_layermajor: all passed")
