"""Decode timing and the fast decode path at small size.

    python -m tests.test_decode_fast

1. Same tokens: a tiny random qwen3_next model, every MoE block pooled at cap 12 of 32,
   greedy decode under `exact` and `top4`. Fast path C (lazy slot writes, numpy slot map,
   checks every N tokens) against today's path C: identical tokens and identical logits.
   Against path A: identical tokens under `exact` (same experts, different kernel).
   Same reads in the ledger, pool within the cap, pool and policy agree at the end.
2. Stage 0 timing: one timed entry per reply token, parts sum to no more than the wall time.
3. In-place slot write: writing one expert into a cap-sized slot tensor lazily does not copy
   the tensor (peak grows by about one expert, not by the whole tensor).
4. fetch_lazy on the real packed store: the same bytes as fetch, one ledger entry each.
   Skipped if the packed model is absent.
5. Rule 1 still holds on the fast path: a non-resident expert reaching compute raises.
"""

import json
from pathlib import Path

import numpy as np
import mlx.core as mx

from nvspool.profile import model_dir
from nvspool.session import Session
from tests.test_sweep import TestRuntime, tiny_model

PACKED = Path(model_dir("models/qwen36-35b"))   # the real model under $NVSPOOL_HOME; parts that need it skip without it
CAP, NEW = 12, 24


def _run(path, strategy, fast, ids):
    m = tiny_model()
    rt = TestRuntime([l.mlp for l in m.model.layers], cap=CAP, strategy=strategy, path=path, model=m, fast=fast)
    s = Session(rt, chunk=64, eos=[], prefix_entries=0)
    out, st = s.generate(ids, NEW)
    q = rt.request_stats()
    reads = [(r[3], r[4]) for r in rt.store.ledger if r[1] == "decode"]
    peak = max(L.peak for L in rt.policy.layers.values())
    return out, q, reads, peak, rt


def test_same_tokens():
    rng = np.random.default_rng(3)
    ids = rng.integers(0, 512, 150).tolist()
    res = {}
    for strategy in ("exact", "top4"):
        old_c = _run("C", strategy, False, ids)
        fast_c = _run("C", strategy, True, ids)
        old_a = _run("A", strategy, False, ids)
        assert fast_c[0] == old_c[0], (strategy, fast_c[0], old_c[0])
        assert fast_c[2] == old_c[2], "fast path read different experts"
        assert fast_c[3] <= CAP and old_c[3] <= CAP
        if strategy == "exact":
            assert fast_c[0] == old_a[0], ("exact: fast C against path A", fast_c[0], old_a[0])
        fast_c[4].check_pools()
        res[strategy] = {"tokens": len(fast_c[0]), "same_as_old_C": True,
                         "same_as_A": fast_c[0] == old_a[0], "decode_reads": len(fast_c[2]),
                         "picks_missing": fast_c[1]["picks_missing"]}
    return res


def test_logits_identical():
    """Fast C and old C give bit-identical logits for each reply step."""
    rng = np.random.default_rng(5)
    ids = rng.integers(0, 512, 120).tolist()
    outs = {}
    for fast in (False, True):
        m = tiny_model()
        rt = TestRuntime([l.mlp for l in m.model.layers], cap=CAP, strategy="top4", path="C", model=m, fast=fast)
        s = Session(rt, chunk=64, eos=[], prefix_entries=0)
        cache, logits, _ = s.prefill(ids)
        steps = []
        tok = int(mx.argmax(logits[0, -1]).item())
        for i in range(12):
            rt.begin_token(len(ids) + i)
            logits = m(mx.array([[tok]]), cache=cache)
            rt.end_token()
            mx.eval(logits)
            steps.append(np.array(logits[0, -1].astype(mx.float32)))
            tok = int(mx.argmax(logits[0, -1]).item())
        outs[fast] = np.stack(steps)
    diff = float(np.abs(outs[True] - outs[False]).max())
    assert diff == 0.0, diff
    return {"max_abs_diff": diff}


def test_timing():
    rng = np.random.default_rng(7)
    ids = rng.integers(0, 512, 90).tolist()
    out, q, reads, peak, rt = _run("C", "top4", True, ids)
    t = rt.decode_timing()
    assert t["tokens"] == len(out), (t["tokens"], len(out))
    parts = sum(t[k] for k in rt.TIMED)
    assert parts <= t["total"] * 1.001, (parts, t)
    assert t["sync"] > 0 and t["graph"] > 0
    return {k: round(v, 3) for k, v in t.items()}


def test_inplace_write():
    cap, row = 71, 1_769_472
    slots = mx.zeros((cap, row), dtype=mx.uint8)
    mx.eval(slots)
    new = mx.array(np.full(row, 7, dtype=np.uint8))
    mx.eval(new)
    mx.reset_peak_memory()
    base = mx.get_active_memory()
    slots[5] = new
    y = slots[5].astype(mx.uint32).sum()      # a reader in the same graph, as compute would be
    mx.eval(y, slots)
    grew = mx.get_peak_memory() - base
    assert int(y.item()) == 7 * row
    # the reader below allocates 4 bytes per element (7 MB); a copy of the tensor would be 125 MB
    assert grew < cap * row / 8, f"slot write copied the tensor: peak grew {grew / 1e6:.1f} MB"
    return {"peak_growth_mb": round(grew / 1e6, 2), "tensor_mb": round(cap * row / 1e6, 1)}


def test_fetch_lazy():
    if not (PACKED / "manifest.json").exists():
        return "skipped: no packed model"
    from nvspool.store import ExpertStore
    st = ExpertStore(PACKED, threads=4)
    try:
        layer, ids = 7, [3, 4, 200]
        a = st.fetch(layer, ids)
        b = st.fetch_lazy(layer, ids)
        for e in ids:
            for part, t in a[e].items():
                u = b[e][part]
                assert u.dtype == t.dtype and u.shape == t.shape, (part, u.dtype, t.dtype, u.shape, t.shape)
                assert mx.array_equal(u, t).item(), (e, part)
        assert len(st.ledger) == 2 and st.ledger[0][5] == st.ledger[1][5]
        return {"experts": len(ids), "same_bytes_as_fetch": True, "split_s": [round(x, 4) for x in st.last_split]}
    finally:
        st.close()


def test_rule1():
    m = tiny_model()
    rt = TestRuntime([l.mlp for l in m.model.layers], cap=CAP, strategy="top4", path="C", model=m, fast=True)
    p = rt.pooled[0]
    p.add_lazy(rt.store.fetch(0, [1, 2]))
    try:
        p.compute_fast(mx.zeros((1, 1, 256)), np.array([[1, 3]]))
    except RuntimeError as e:
        return {"raised": str(e)[:60]}
    raise AssertionError("a non-resident expert reached the fast matmul")


if __name__ == "__main__":
    out = {"same_tokens": test_same_tokens(), "logits": test_logits_identical(), "timing": test_timing(),
           "inplace_write": test_inplace_write(), "fetch_lazy": test_fetch_lazy(), "rule1": test_rule1()}
    print(json.dumps(out, indent=1))
    print("test_decode_fast: all passed")
