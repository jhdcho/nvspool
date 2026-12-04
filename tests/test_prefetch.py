"""Decode prefetch at small size.

    python -m tests.test_prefetch            # PF_CPU=1 to keep it off the GPU

1. `exact`: prefetch on (k = 2, 4, 8) gives the same tokens and bit-identical logits as off.
   The real router still picks; prefetch only changes what is resident early.
2. `top4`: prefetch on runs with the pool within the cap and pool/policy agreeing at every
   layer (check_every=1); reports picks missing against off.
3. Late reads: a store whose prefetch finishes after the layer needs it (forced delay) still
   gives the same tokens as a store that is always on time, and counts the late joins.
4. Prefetch needs fast path C and refuses `fill`.
"""

import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import mlx.core as mx

if os.environ.get("PF_CPU"):
    mx.set_default_device(mx.cpu)

from nvspool.policy import Policy
from nvspool.session import Session
from tests.test_sweep import FakeStore, TestRuntime, tiny_model

CAP, NEW = 12, 24


class PrefetchStore(FakeStore):
    """FakeStore with the prefetch contract; delay > 0 makes every prefetch land late."""

    def __init__(self, stacked, delay=0.0):
        super().__init__(stacked)
        self.delay = delay
        self.prefetched = 0
        self._ex = ThreadPoolExecutor(max_workers=1)

    def submit(self, layer, ids):
        def job():
            if self.delay:
                time.sleep(self.delay)
            return [(0, e) for e in ids], self.delay
        return self._ex.submit(job)

    def wrap_prefetch(self, layer, ids, results, read_s):
        st = self.stacked[layer]
        self.prefetched += len(ids)
        req, _, pos = self.context
        self.ledger.append((req, "prefetch", pos, layer, len(ids), 0, read_s))
        return {e: {k: mx.array(v[e]) for k, v in st.items()} for _, e in results}


def _rt(strategy, k, delay=0.0, fast=True, path="C"):
    m = tiny_model()
    blocks = [l.mlp for l in m.model.layers]
    rt = TestRuntime(blocks, cap=CAP, strategy=strategy, path=path, model=m, fast=fast)
    rt.check_every = 1
    rt.store = PrefetchStore(rt.store.stacked, delay)
    rt.blocks = {i: b for i, b in enumerate(blocks)}
    rt._init_prefetch(k)
    return m, rt


def _decode(strategy, k, ids, delay=0.0):
    m, rt = _rt(strategy, k, delay)
    s = Session(rt, chunk=64, eos=[], prefix_entries=0)
    cache, logits, _ = s.prefill(ids)
    tok = int(mx.argmax(logits[0, -1]).item())
    out, steps = [], []
    for i in range(NEW):
        rt.begin_token(len(ids) + i)
        logits = m(mx.array([[tok]]), cache=cache)
        rt.end_token()
        mx.eval(logits)
        steps.append(np.array(logits[0, -1].astype(mx.float32)))
        tok = int(mx.argmax(logits[0, -1]).item())
        out.append(tok)
    rt.end_request()
    return out, steps, rt


def test_exact_identical():
    ids = np.random.default_rng(3).integers(0, 512, 150).tolist()
    ref, ref_logits, rt0 = _decode("exact", 0, ids)
    res = {"off_demand_reads": sum(r[4] for r in rt0.store.ledger if r[1] == "decode")}
    for k in (2, 4, 8):
        out, logits, rt = _decode("exact", k, ids)
        assert out == ref, (k, out, ref)
        assert all(np.array_equal(a, b) for a, b in zip(logits, ref_logits)), f"k={k}: logits differ"
        assert max(L.peak for L in rt.policy.layers.values()) <= CAP
        st = rt.request_stats()
        assert st["prefetch"]["issued"] > 0
        res[f"k{k}"] = {"demand_reads": sum(r[4] for r in rt.store.ledger if r[1] == "decode"),
                        **st["prefetch"]}
    return res


def test_top4_runs():
    ids = np.random.default_rng(5).integers(0, 512, 120).tolist()
    res = {}
    for k in (0, 4):
        out, _, rt = _decode("top4", k, ids)
        assert max(L.peak for L in rt.policy.layers.values()) <= CAP
        rt.check_pools()
        st = rt.request_stats()
        res[f"k{k}"] = {"picks_missing": st["picks_missing"], "waiting_layers_per_token": st["waiting_layers_per_token"],
                        "prefetch": st["prefetch"]}
    return res


def test_late_same_tokens():
    ids = np.random.default_rng(7).integers(0, 512, 100).tolist()
    on_time, _, _ = _decode("top4", 4, ids)
    late, _, rt = _decode("top4", 4, ids, delay=0.004)
    assert late == on_time
    assert rt.prefetch_stats["late"] > 0
    return {"late_joins": rt.prefetch_stats["late"], "joins": rt.prefetch_stats["joins"]}


def _policy_replay(npz, strategy, cap, K):
    d = np.load(npz)
    rank, prompt, P = (d[k].astype(np.int64) for k in ("rank", "prompt", "pred_raw"))
    T, L, E = rank.shape
    pol = Policy(strategy, cap, 8, E)
    waits = demand = pre = 0
    for t in range(-prompt.shape[0], T):
        pol.begin_token(t)
        for l in range(L):
            if t < 0:
                picks = prompt[t + prompt.shape[0], l]
                scores = np.zeros(E)
                scores[picks] = np.arange(8, 0, -1)
            else:
                if K and l > 0:
                    f, _ = pol.prefetch(l, P[t, l - 1, :K].tolist())
                    pre += len(f)
                scores = np.empty(E)
                scores[rank[t, l]] = np.arange(E, 0, -1)
                picks = rank[t, l, :8]
            dcs = pol.route(l, scores, picks)
            if t >= 0 and dcs.fetch:
                waits += 1
                demand += len(dcs.fetch)
    return {"waits": waits, "demand": demand, "prefetched": pre}


def test_refusals():
    for kw, strategy in (({"fast": False}, "top4"), ({}, "fill71")):
        try:
            _rt(strategy, 4, **kw)
        except ValueError:
            continue
        raise AssertionError(f"prefetch should refuse {kw or strategy}")
    return "ok"


if __name__ == "__main__":
    import json
    for name in ("test_refusals", "test_exact_identical", "test_top4_runs", "test_late_same_tokens"):
        t0 = time.perf_counter()
        r = globals()[name]()
        print(name, "ok", f"{time.perf_counter() - t0:.1f}s", json.dumps(r, default=str), flush=True)
    print("ALL OK")
