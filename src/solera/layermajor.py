"""Layer-major prefill.

Chunk-major prefill (session.py + sweep.py) sends each chunk through all layers, so a
long prompt streams the expert store once per chunk. Here the whole prompt goes
through layer 0, then layer 1, and so on, so each expert is read about once per prompt.

Per layer:
  A. attention, chunk by chunk in order, with the layer's own cache. For one layer
     this is the same computation chunk-major order does, at a different time.
  B. router for every token (the model's own top k: the prompt runs exact).
  C. experts streamed in groups of at most ceil(cap/2). Each group is read once into
     stacked tensors and run against every token that picked it with mx.gather_qmm on
     sorted indices, as mlx-lm's SwitchGLU does for a resident model. Results go into a
     float32 sum per chunk, as in the sweep.
  D. block output = shared expert + weighted sum, plus the residual.

Strict cap: when the pass reaches a layer its pool is emptied, and at
most two groups of that layer are alive at once (one computing, one being read), so
the layer never holds more than `cap` experts. Groups run cold first and warm last;
"warm" is the `cap` experts most wanted by the prompt's last RECENT tokens, as in the
sweep. The last two groups are exactly the warm set and become the pool, so decode
starts warm with no extra read.

Overlap (1c): one background thread reads the next group while the GPU computes this
one. The first group of a layer is read during that layer's attention, before its
router has run; for long prompts (>= prefetch_min tokens) nearly every expert is
wanted, so it is read blind in id order. Prefetched experts the prompt did not want
are counted as wasted; prefetched experts that turn out warm are read again at the
end and counted as re-reads. Every read is in the store ledger.

Families (2026-11-18): the decoder layer is walked through a small per-family "steps"
object (embed, attention, the MoE inputs, the block output); everything else (groups, reads,
cap, the float32 sum, the warm pool) is shared. QwenSteps is the code that was here before,
unchanged. GlmSteps: GLM-4.7-Flash (MLA attention with an array mask, dense layer 0, shared
expert through the adapter). Gemma4Steps: Gemma 4 (scaled embedding; sliding and full
attention layers; the router reads the residual stream, the experts a separate norm of it;
the dense MLP beside the experts; post-norms and the layer scalar).

Rounding: the expert sum is float32 across groups, as for Qwen. For Gemma 4 and GLM the
one-chunk sweep reproduces stock bit for bit (sweep.sweep_picks); this pass does not (it would
need every token's [k, D] expert outputs kept until the layer ends) and is checked against
stock by logit distance instead.

Not handled: Level 1 models (no router adapter), Gemma's shared-KV layers and per-layer
inputs (the small Gemma 4 models; not the 26B), batch > 1.
"""

import copy
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

import mlx.core as mx
try:
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask
except ImportError:
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import make_prompt_cache

from solera.session import KEY, Session, _cache_arrays
from solera.store import NP_DTYPE, ExpertStore, _aligned, _pread_full
from solera.sweep import RECENT

PIECE = 4    # experts per pread call: large reads, still spread over the store's threads


def text_model(model):
    return getattr(model, "language_model", model).model


# ----- families -----------------------------------------------------------------

class QwenSteps:
    """Qwen3.6 (qwen3_5_moe): the layer walk as first written."""

    def embed(self, tm, ids):
        return tm.embed_tokens(ids)

    def attention(self, tm, li, lay, x, c):
        attn = lay.linear_attn if lay.is_linear else lay.self_attn
        mask = create_ssm_mask(x, c) if lay.is_linear else create_attention_mask(x, c)
        return x + attn(lay.input_layernorm(x), mask, c)

    def moe(self, lay):
        """(router module, experts module) if the layer is pooled, else None."""
        return (lay.mlp, lay.mlp) if hasattr(lay.mlp, "_pooled_layer") else None

    def dense(self, lay, h):
        return h + lay.mlp(lay.post_attention_layernorm(h))

    def router_input(self, lay, h):
        return lay.post_attention_layernorm(h)

    def expert_input(self, lay, h):
        return lay.post_attention_layernorm(h)

    def output(self, rt, lay, h, y):
        """y: the weighted expert sum [..., D] in h's dtype."""
        ones = mx.ones((*h.shape[:-1], 1), dtype=h.dtype)
        return h + rt.adapter.combine(lay.mlp, lay.post_attention_layernorm(h), y[..., None, :], ones)

    def check(self, tm):
        pass


class GlmSteps(QwenSteps):
    """GLM-4.7-Flash (glm4_moe_lite)."""

    def attention(self, tm, li, lay, x, c):
        mask = create_attention_mask(x, c, return_array=True)     # as Glm4MoeLiteModel
        return x + lay.self_attn(lay.input_layernorm(x), mask, c)


class Gemma4Steps:
    """Gemma 4 (gemma4_text DecoderLayer with enable_moe)."""

    def embed(self, tm, ids):
        return tm.embed_tokens(ids) * tm.embed_scale

    def attention(self, tm, li, lay, x, c):
        if lay.layer_type == "sliding_attention":
            mask = create_attention_mask(x, c, window_size=tm.window_size)
        else:
            mask = create_attention_mask(x, c)
        h, _, _ = lay.self_attn(lay.input_layernorm(x), mask, c, shared_kv=None, offset=None)
        return x + lay.post_attention_layernorm(h)

    def moe(self, lay):
        return (lay.router, lay.experts) if hasattr(getattr(lay, "experts", None), "_pooled_layer") else None

    def dense(self, lay, h):
        out = h + lay.post_feedforward_layernorm(lay.mlp(lay.pre_feedforward_layernorm(h)))
        return out * lay.layer_scalar if lay.layer_scalar is not None else out

    def router_input(self, lay, h):
        return h                                 # the router norms its own input

    def expert_input(self, lay, h):
        return lay.pre_feedforward_layernorm_2(h)

    def output(self, rt, lay, h, y):
        h1 = lay.post_feedforward_layernorm_1(lay.mlp(lay.pre_feedforward_layernorm(h)))
        h2 = lay.post_feedforward_layernorm_2(y)
        out = h + lay.post_feedforward_layernorm(h1 + h2)
        return out * lay.layer_scalar if lay.layer_scalar is not None else out

    def check(self, tm):
        if getattr(tm, "hidden_size_per_layer_input", 0) or tm.previous_kvs != list(range(len(tm.layers))):
            raise NotImplementedError("layer-major prefill: Gemma 4 per-layer inputs / shared KV not written")


STEPS = {"qwen_softmax": QwenSteps, "glm_sigmoid": GlmSteps, "gemma4_router": Gemma4Steps}


# ----- reading ------------------------------------------------------------------

class GroupReader:
    """Reads a group of one layer's experts into stacked [n, ...] tensors.

    With the real ExpertStore: preadv straight into one reused page-aligned staging
    buffer (adjacent ids read together, PIECE experts per call, on the store's
    threads), then one copy per part into MLX. BF16 parts come back as uint16 and are
    viewed on the caller's thread. Any other store (tests) goes through fetch()."""

    def __init__(self, store, max_group, piece=PIECE):
        self.store = store
        self.raw = isinstance(store, ExpertStore)
        self.piece = piece
        if self.raw:
            stride = max(L["stride"] for L in store.layers.values())
            self.stage = _aligned(stride * max_group).reshape(-1)

    def read(self, layer, ids, context):
        """ids: sorted expert ids. Returns ({part: array [n, ...]}, bf16 part names)."""
        started = time.perf_counter()
        st = self.store
        if not self.raw:
            st.context = context
            f = st.fetch(layer, list(ids))
            stacked = {k: mx.stack([f[e][k] for e in ids]) for k in f[ids[0]]}
            mx.eval(list(stacked.values()))
            return stacked, ()
        L = st.layers[layer]
        stride, n = L["stride"], len(ids)
        buf = self.stage[: n * stride].reshape(n, stride)
        jobs, i = [], 0
        while i < n:                                  # (row, first expert, count)
            j = i + 1
            while j < n and j - i < self.piece and ids[j] == ids[j - 1] + 1:
                j += 1
            jobs.append((i, int(ids[i]), j - i))
            i = j

        def rd(job):
            r, e, c = job
            if st.layout == "source":                 # roadmap C1: one read per part
                return st.read_records(layer, e, c, buf[r:r + c])
            return _pread_full(st.fd, buf[r:r + c].reshape(-1), L["offset"] + e * stride)

        nbytes = sum(st.pool.map(rd, jobs))
        out, bf16 = {}, []
        for p in L["parts"]:
            # contiguous in numpy first: mx.array copies a strided array at about 3 GB/s,
            # a contiguous one at about 50 GB/s (measured 2026-11-17), so two copies beat one
            a = np.ascontiguousarray(buf[:, p["offset"]:p["offset"] + p["nbytes"]]).view(NP_DTYPE[p["dtype"]])
            out[p["part"]] = mx.array(a.reshape(n, *p["shape"]))
            if p["dtype"] == "BF16":
                bf16.append(p["part"])
        req, phase, pos = context
        st.ledger.append((req, phase, pos, layer, n, nbytes, time.perf_counter() - started))
        return out, tuple(bf16)


class _Now(Future):
    def __init__(self, value):
        super().__init__()
        self.set_result(value)


# ----- planning -----------------------------------------------------------------

def plan_groups(wanted, cap, size, first=()):
    """wanted: host int array [T, k]. Returns (groups, warm): groups of sorted ids, in
    processing order; warm: the experts that end as the pool, least wanted first.

    Order: the prefetched first group (if any), the other union experts outside the warm
    set in groups of `size`, then the warm set split in two (ceil, floor). Any two
    consecutive groups hold at most `cap` experts when size <= cap // 2."""
    union, total = np.unique(wanted, return_counts=True)
    tail_ids, tail_counts = np.unique(wanted[-RECENT:], return_counts=True)
    tail = dict(zip(tail_ids.tolist(), tail_counts.tolist()))
    tot = dict(zip(union.tolist(), total.tolist()))
    ranked = sorted(tail, key=lambda e: (-tail[e], -tot[e], e))[:cap]
    warm = list(reversed(ranked))                     # most wanted last (most recent in the LRU)
    warm_set, first_set = set(warm), set(first)
    cold = [e for e in union.tolist() if e not in warm_set and e not in first_set]
    groups = [sorted(first)] if first else []
    groups += [cold[i:i + size] for i in range(0, len(cold), size)]
    a = len(warm) - len(warm) // 2
    groups += [sorted(warm[:a]), sorted(warm[a:])]
    return [g for g in groups if g], warm


# ----- pool bookkeeping ---------------------------------------------------------

def empty_layer(rt, layer):
    pooled, L = rt.pooled[layer], rt.policy.layer(layer)
    for e in list(pooled.resident()):
        pooled.drop(e)
    L.resident.clear()
    L.claims = set()


def install_warm(rt, layer, kept, warm):
    """kept: [(ids, stacked)] for the final groups; they become the layer's pool."""
    pooled, L = rt.pooled[layer], rt.policy.layer(layer)
    fetched = {}
    for ids, stacked in kept:
        for i, e in enumerate(ids):
            fetched[e] = {k: v[i] for k, v in stacked.items()}
    mx.eval([t for d in fetched.values() for t in d.values()])
    pooled.add(fetched)
    L.resident = OrderedDict((e, None) for e in warm)
    if pooled.resident() != set(L.resident):
        raise RuntimeError(f"layer {layer}: pool tensors and policy state disagree after prefill")


def _unique_row_passes(tok):
    """Split positions 0..len(tok)-1 into passes in which no token repeats: pass o holds each
    token's o-th occurrence (in the given order). Returns mx index arrays, fixed order."""
    order = np.argsort(tok, kind="stable")
    st = tok[order]
    start = np.r_[0, np.flatnonzero(st[1:] != st[:-1]) + 1]
    occ = np.empty(len(tok), dtype=np.int64)
    occ[order] = np.arange(len(tok)) - np.repeat(start, np.diff(np.r_[start, len(tok)]))
    if occ.max(initial=0) == 0:
        return [mx.arange(len(tok))]
    return [mx.array(np.flatnonzero(occ == o).astype(np.uint32)) for o in range(int(occ.max()) + 1)]


# ----- the pass -----------------------------------------------------------------

def prefill(rt, model, cache, ids, chunk, pos0=0, snap=None, overlap=True, prefetch_min=4096,
            piece=PIECE, eval_every=1, deterministic=False):
    """Run tokens `ids` (all but the prompt's last) through every layer, filling `cache`.
    snap: a token count inside ids where a copy of each layer's cache is taken.
    eval_every: in the expert phase, evaluate each group's sums after this many chunks, so only
    that many chunks' matmul intermediates are alive at once (0: all chunks in one evaluation,
    the first version). Same numbers either way.
    deterministic: sum expert outputs in a fixed order, so the same prompt gives bit-identical
    results run to run. The default scatter-add (`acc.at[n].add(y)`) repeats a token's row when
    it picked several experts of the same read group, and a GPU scatter with repeated indices
    adds in no fixed order (float32 rounding then varies; measured at 20k: last-token logits
    differ by up to 0.27 between identical runs, and replies diverge; src/solera/probe_det.py).
    With it on, each group's (token, pick) pairs are split by a token's occurrence count
    within the group, so every add has unique rows; the adds run in a fixed order. No extra
    memory; a few more small adds per group.
    Returns (snapshot caches or None, stats)."""
    if rt.adapter is None:
        raise ValueError("layer-major prefill needs a Level 2 router adapter")
    tm = text_model(model)
    fam = STEPS[rt.adapter.name]()
    fam.check(tm)
    T = len(ids)
    cuts = sorted({0, T, *range(chunk, T, chunk)} | ({snap} if snap and 0 < snap < T else set()))
    bounds = list(zip(cuts[:-1], cuts[1:]))
    H = []
    for a, b in bounds:
        h = fam.embed(tm, mx.array([ids[a:b]]))
        mx.eval(h)
        H.append(h)
    k = rt.man["picks"]
    size = max(1, rt.cap // 2)
    reader = GroupReader(rt.store, max_group=rt.cap - size, piece=piece)
    exe = ThreadPoolExecutor(max_workers=1) if overlap else None
    context = (rt.request, "prefill", pos0)
    stats = {"layers": 0, "groups": 0, "experts_read": 0, "union": 0, "prefetched": 0,
             "prefetch_wasted": 0, "prefetch_rereads": 0, "peak_live": 0,
             "seconds": {"attention": 0.0, "router": 0.0, "experts": 0.0, "wait_read": 0.0},
             # per layer: [layer, mx peak after attention, after experts, active at layer end] in GB.
             # The peak is never reset, so the first layer where it rises shows the phase that set it.
             "mx_trace": []}
    gb = lambda v: round(v / 1e9, 3)

    def submit(layer, gids):
        if exe is None:
            return _Now(reader.read(layer, gids, context))
        return exe.submit(reader.read, layer, gids, context)

    pooled_layers = [i for i, lay in enumerate(tm.layers) if fam.moe(lay) is not None]

    def prefetch_first(li):
        """Blind read of the first group of the next pooled layer at or after li."""
        nxt = next((j for j in pooled_layers if j >= li), None)
        if nxt is None or T < prefetch_min:
            return None
        layer = fam.moe(tm.layers[nxt])[1]._pooled_layer
        empty_layer(rt, layer)
        gids = list(range(size))
        return nxt, gids, submit(layer, gids)

    snaps = [None] * len(tm.layers) if snap else None
    pending = prefetch_first(0)
    try:
        for li, lay in enumerate(tm.layers):
            c = cache[li]
            # A. attention
            t0 = time.perf_counter()
            for i, (a, b) in enumerate(bounds):
                H[i] = fam.attention(tm, li, lay, H[i], c)
                mx.eval(H[i], *_cache_arrays([c]))
                if snaps is not None and b == snap:
                    snaps[li] = copy.deepcopy(c)
            stats["seconds"]["attention"] += time.perf_counter() - t0
            peak_attn = mx.get_peak_memory()
            parts = fam.moe(lay)
            if parts is None:                                  # dense MLP layer: stock
                for i in range(len(H)):
                    H[i] = fam.dense(lay, H[i])
                    mx.eval(H[i])
                continue
            block, experts_mod = parts                         # router module, experts module
            layer = experts_mod._pooled_layer
            pooled = rt.pooled[layer]

            # B. router
            t0 = time.perf_counter()
            W, WT = [], []
            for h in H:
                _, gates = rt.adapter.scores(block, fam.router_input(lay, h))
                wanted = rt.adapter.wanted(block, gates)
                wts = rt.adapter.weights(block, gates, wanted).reshape(-1, k).astype(mx.float32)
                mx.eval(wanted, wts)
                W.append(np.asarray(wanted).reshape(-1, k).astype(np.int64))
                WT.append(wts)
            allw = np.concatenate(W)
            stats["seconds"]["router"] += time.perf_counter() - t0

            # C. experts
            t0 = time.perf_counter()
            if pending is not None and pending[0] == li:
                first, fut = pending[1], pending[2]
            else:
                empty_layer(rt, layer)
                first, fut = (), None
            groups, warm = plan_groups(allw, rt.cap, size, first)
            union = set(np.unique(allw).tolist())
            if first:
                stats["prefetched"] += len(first)
                stats["prefetch_wasted"] += len(set(first) - union)
                stats["prefetch_rereads"] += len(set(first) & set(warm))
            stats["union"] += len(union)
            if fut is None:
                fut = submit(layer, groups[0])
            orders = []
            for w in W:                                   # (token, pick) pairs sorted by expert
                flat = w.reshape(-1)
                srt = np.argsort(flat, kind="stable")
                orders.append((flat, srt))
            acc = [mx.zeros((b - a, H[0].shape[-1]), dtype=mx.float32) for a, b in bounds]
            mx.eval(acc)
            n_warm = sum(1 for g in groups[-2:] if set(g) <= set(warm))
            warm_set = set(warm)
            done = set()                                  # experts already summed in: each exactly once
            kept, live = [], 0
            pending = None
            for gi, gids in enumerate(groups):
                tw = time.perf_counter()
                stacked, bf16 = fut.result()
                stats["seconds"]["wait_read"] += time.perf_counter() - tw
                for name in bf16:
                    stacked[name] = stacked[name].view(mx.bfloat16)
                live += len(gids)
                stats["peak_live"] = max(stats["peak_live"], live + (len(groups[gi + 1]) if gi + 1 < len(groups) else 0))
                if gi + 1 < len(groups):
                    if live + len(groups[gi + 1]) > rt.cap:
                        raise RuntimeError(f"layer {layer}: {live} + {len(groups[gi + 1])} experts > cap {rt.cap}")
                    fut = submit(layer, groups[gi + 1])
                else:
                    pending = prefetch_first(li + 1)
                # a prefetched expert that is also warm is summed with the warm groups, not here
                todo = [(s, e) for s, e in enumerate(gids)
                        if e in union and e not in done and not (gi == 0 and first and e in warm_set)]
                done.update(e for _, e in todo)
                slot = np.full(rt.man["experts"], -1, dtype=np.int64)
                for s_, e in todo:
                    slot[e] = s_
                for i, (flat, srt) in enumerate(orders):
                    sel = srt[slot[flat[srt]] >= 0]           # still sorted by expert id
                    if sel.size == 0:
                        continue
                    loc = slot[flat[sel]]
                    if not np.all(np.isin(flat[sel], gids)):  # rule 1: only this group's experts
                        raise RuntimeError(f"layer {layer}: a non-resident expert reached the matmul")
                    n = mx.array((sel // k).astype(np.uint32))
                    j = mx.array((sel % k).astype(np.uint32))
                    xs = fam.expert_input(lay, H[i][0][n])[:, None, :]   # rows of a row-wise norm
                    idx = mx.array(loc.astype(np.uint32))

                    def proj(v, name):
                        return mx.gather_qmm(v, stacked[f"{name}.weight"], stacked[f"{name}.scales"],
                                             stacked[f"{name}.biases"], rhs_indices=idx, transpose=True,
                                             group_size=pooled.group_size, bits=pooled.bits,
                                             sorted_indices=True)

                    y = proj(pooled.activation(proj(xs, "up_proj"), proj(xs, "gate_proj")), "down_proj")
                    y = y[:, 0, :].astype(mx.float32) * WT[i][n, j][:, None]
                    if deterministic:
                        for rows in _unique_row_passes(sel // k):
                            acc[i] = acc[i].at[n[rows]].add(y[rows])
                    else:
                        acc[i] = acc[i].at[n].add(y)
                    if eval_every and (i + 1) % eval_every == 0:
                        mx.eval(acc[i + 1 - eval_every:i + 1])
                mx.eval(acc)
                stats["groups"] += 1
                stats["experts_read"] += len(gids)
                if gi >= len(groups) - n_warm:
                    kept.append((gids, stacked))
                else:
                    live -= len(gids)
                del stacked
            if done != union:
                raise RuntimeError(f"layer {layer}: summed {len(done)} experts, union is {len(union)}")
            stats["seconds"]["experts"] += time.perf_counter() - t0

            # D. block output, then the pool
            for i in range(len(H)):
                h = H[i]
                H[i] = fam.output(rt, lay, h, acc[i].astype(h.dtype).reshape(h.shape))
                mx.eval(H[i])
                acc[i] = None
            install_warm(rt, layer, kept, warm)
            L = rt.policy.layer(layer)
            L.peak = max(L.peak, stats["peak_live"], len(L.resident))
            stats["layers"] += 1
            stats["mx_trace"].append([li, gb(peak_attn), gb(mx.get_peak_memory()), gb(mx.get_active_memory())])
    finally:
        if exe is not None:
            exe.shutdown(wait=True)
    return snaps, stats


class LayerMajorSession(Session):
    """Session whose prefill goes layer-major when more than one chunk is to be prefilled.
    One chunk or less, or a prefix hit leaving that little, runs the chunk-major sweep as
    before: one chunk is already one pass, and it keeps the warm pool."""

    def __init__(self, rt, chunk=2048, overlap=True, prefetch_min=4096, eval_every=1, deterministic=False, **kw):
        name = getattr(getattr(rt, "adapter", None), "name", None)
        if name not in STEPS:
            raise NotImplementedError(f"layer-major prefill: no layer steps for adapter {name!r}; "
                                      "use prefill = chunk_major")
        super().__init__(rt, chunk=chunk, **kw)
        self.deterministic = deterministic
        self.overlap = overlap
        self.eval_every = eval_every
        self.prefetch_min = prefetch_min
        self.last_lm_stats = None

    def prefill(self, ids, snapshot_at=None):
        ids = [int(t) for t in ids]
        started = time.perf_counter()
        cache, rest = (None, ids)
        if self.prefix is not None:
            cache, rest = self.prefix.fetch_nearest_cache(KEY, ids)
        if cache is None or not rest:
            cache, rest = make_prompt_cache(self.model), ids   # GLM has no make_cache
        reused = len(ids) - len(rest)
        if len(rest) - 1 <= self.chunk:      # the parent repeats the (copying, non-consuming) lookup
            del cache
            return super().prefill(ids, snapshot_at=snapshot_at)
        rt = self.rt
        rt.begin_request(len(ids))
        rt.policy.begin_token(reused - len(ids))
        rt.store.context = (rt.request, "prefill", reused)
        snap = None
        if snapshot_at is not None and self.prefix is not None and reused < snapshot_at < len(ids):
            snap = snapshot_at - reused
        snaps, lm = prefill(rt, self.model, cache, rest[:-1], self.chunk, pos0=reused, snap=snap,
                            overlap=self.overlap, prefetch_min=self.prefetch_min,
                            eval_every=self.eval_every, deterministic=self.deterministic)
        if snaps is not None and all(s is not None for s in snaps):
            self.prefix.insert_cache(KEY, ids[:snapshot_at], snaps)
        self.last_lm_stats = lm
        pos = len(ids) - 1
        rt.begin_token(pos)
        logits = self.model(mx.array([[rest[-1]]]), cache=cache)
        rt.end_token()
        mx.eval(logits)
        seconds = time.perf_counter() - started
        new = len(rest)
        stats = {"prompt_tokens": len(ids), "reused_tokens": reused, "prefilled_tokens": new,
                 "prefill_seconds": seconds, "prefill_tok_s": new / seconds if seconds > 0 else None,
                 "chunk": self.chunk, "chunk_seconds": [], "layer_major": lm}
        return cache, logits, stats
