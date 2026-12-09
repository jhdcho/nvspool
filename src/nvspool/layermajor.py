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

from nvspool.session import KEY, Session, _cache_arrays
from nvspool.store import NP_DTYPE, ExpertStore, _aligned, _pread_full
from nvspool.sweep import RECENT

PIECE = 4    # experts per pread call: large reads, still spread over the store's threads


def text_model(model):
    inner = getattr(model, "language_model", model).model
    return getattr(inner, "language_model", inner)


def _cap_for(rt, layer):
    return rt.cap_for(layer) if hasattr(rt, "cap_for") else rt.cap


# ----- families -----------------------------------------------------------------

class QwenSteps:
    """Qwen3.6 (qwen3_5_moe): the layer walk as first written."""

    def visits(self, tm):
        return [(i, i, lay, None) for i, lay in enumerate(tm.layers)]

    def begin_macro(self, tm, n_chunks, chunk_ids=None):
        pass

    def begin_visit(self, tm, meta, H):
        pass

    def end_macro(self):
        pass

    def state_arrays(self, i):
        return ()

    def embed(self, tm, ids):
        return tm.embed_tokens(ids)

    def expert_dim(self, tm, h):
        return h.shape[-1]

    def attention(self, tm, li, lay, x, c, chunk_idx=0, meta=None):
        attn = lay.linear_attn if lay.is_linear else lay.self_attn
        mask = create_ssm_mask(x, c) if lay.is_linear else create_attention_mask(x, c)
        return x + attn(lay.input_layernorm(x), mask, c)

    def moe(self, lay):
        """(router module, experts module) if the layer is pooled, else None."""
        return (lay.mlp, lay.mlp) if hasattr(lay.mlp, "_pooled_layer") else None

    def dense(self, lay, h):
        return h + lay.mlp(lay.post_attention_layernorm(h))

    def router_input(self, lay, h, chunk_idx=0):
        return lay.post_attention_layernorm(h)

    def router_eval_arrays(self, chunk_idx):
        return ()

    def expert_input(self, lay, h):
        return lay.post_attention_layernorm(h)

    def expert_rows(self, lay, h, n, chunk_idx=0):
        return self.expert_input(lay, h[0][n])

    def output(self, rt, lay, h, y, chunk_idx=0, c=None):
        """y: the weighted expert sum [..., D] in h's dtype."""
        ones = mx.ones((*h.shape[:-1], 1), dtype=h.dtype)
        return h + rt.adapter.combine(lay.mlp, lay.post_attention_layernorm(h), y[..., None, :], ones)

    def output_eval_arrays(self, c):
        return ()

    def patch_snap(self, snap_c, c):
        pass

    def check(self, tm):
        pass


class GlmSteps(QwenSteps):
    """GLM-4.7-Flash (glm4_moe_lite)."""

    def attention(self, tm, li, lay, x, c, chunk_idx=0, meta=None):
        mask = create_attention_mask(x, c, return_array=True)     # as Glm4MoeLiteModel
        return x + lay.self_attn(lay.input_layernorm(x), mask, c)


class Gemma4Steps(QwenSteps):
    """Gemma 4 (gemma4_text DecoderLayer with enable_moe)."""

    def embed(self, tm, ids):
        return tm.embed_tokens(ids) * tm.embed_scale

    def attention(self, tm, li, lay, x, c, chunk_idx=0, meta=None):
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

    def router_input(self, lay, h, chunk_idx=0):
        return h                                 # the router norms its own input

    def expert_input(self, lay, h):
        return lay.pre_feedforward_layernorm_2(h)

    def output(self, rt, lay, h, y, chunk_idx=0, c=None):
        h1 = lay.post_feedforward_layernorm_1(lay.mlp(lay.pre_feedforward_layernorm(h)))
        h2 = lay.post_feedforward_layernorm_2(y)
        out = h + lay.post_feedforward_layernorm(h1 + h2)
        return out * lay.layer_scalar if lay.layer_scalar is not None else out

    def check(self, tm):
        if getattr(tm, "hidden_size_per_layer_input", 0) or tm.previous_kvs != list(range(len(tm.layers))):
            raise NotImplementedError("layer-major prefill: Gemma 4 per-layer inputs / shared KV not written")


class InklingSteps(QwenSteps):
    """Inkling 2 / Inkling 2 Mini (looped or non-looped, BlockAttentionResidual, short convs).

    Step A computes attention + post_attention_convolution + block_states update + mlp_input +
    mlp_message_gate + post_attention_layernorm, returning mlp_in as H[i] and saving the float32
    residual in self._res[i]. Steps B and C consume H[i] directly; Step D runs
    post_mlp_convolution, updates conv[3], and adds self._res[i]."""

    def __init__(self):
        from mlx_lm.models.inkling2.layers import _conv_state, unweighted_rms_norm
        self._conv_state = _conv_state
        self._rms = unweighted_rms_norm
        self._bs = []
        self._res = []
        self._prelude = None
        self._prelude_n = 0
        self._bank = None
        self._passes = 1

    def visits(self, tm):
        loop = tm.args.loop_config
        if loop is None:
            return [(i, i, lay, None) for i, lay in enumerate(tm.layers)]
        core = tm.args.loop_core
        passes = int(loop["num_passes"])
        self._passes = passes
        out = []
        vi = 0
        for li in range(core.start):
            out.append((vi, li, tm.layers[li], ("pre", 0, 0)))
            vi += 1
        for p in range(passes):
            for ci, li in enumerate(range(core.start, core.stop)):
                out.append((vi, li, tm.layers[li], ("loop", p, ci)))
                vi += 1
        for li in range(core.stop, len(tm.layers)):
            out.append((vi, li, tm.layers[li], ("post", 0, 0)))
            vi += 1
        return out

    def begin_macro(self, tm, n_chunks, chunk_ids=None):
        self._bs = [None] * n_chunks
        self._res = [None] * n_chunks
        self._prelude = None
        self._prelude_n = 0
        self._bank = None

    def begin_visit(self, tm, meta, H):
        if meta is None:
            return
        stage, p, ci = meta
        if stage == "loop" and ci == 0:
            if p == 0:
                self._prelude = (list(H), list(self._bs))
                self._prelude_n = self._bs[0].shape[0]
            else:
                self._bank = [
                    (self._bs[i][self._prelude_n + 1 :], self._rms(H[i].astype(mx.float32)))
                    for i in range(len(H))
                ]
                mx.eval([x for pair in self._bank for x in pair])
                H[:] = self._prelude[0]
                self._bs = list(self._prelude[1])
                if p == self._passes - 1:
                    self._prelude = None
        elif stage == "post":
            self._bank = None
            self._prelude = None

    def end_macro(self):
        self._bs = []
        self._res = []
        self._prelude = None
        self._bank = None

    def state_arrays(self, i):
        return [a for a in (self._res[i], self._bs[i]) if a is not None]

    def embed(self, tm, ids):
        return tm.embed(ids)

    def attention(self, tm, li, lay, x, c, chunk_idx=0, meta=None):
        dtype = x.dtype
        conv = c[1]
        if conv.lengths is not None or conv.left_padding is not None:
            raise NotImplementedError("layer-major prefill: padded batch conv cache not supported")
        conv_mask = conv.make_mask(x.shape[1])
        conv_states = list(conv.cache)
        messages = None
        if self._bank is not None and meta is not None and meta[0] == "loop":
            messages = tm.message_input(self._bank[chunk_idx], meta[2])

        block_residual = x
        normed_residual = self._rms(block_residual.astype(mx.float32))
        bs = self._bs[chunk_idx]
        attn_in = lay.attention_input(bs, normed_residual) if lay.attention_input is not None else None
        h = lay._self_attention(block_residual, attn_in, c, conv_states, conv_mask, messages)
        h, conv_states[2] = lay.post_attention_convolution(h, conv_states[2], conv_mask)

        n = lay.post_mlp_convolution.kernel_size - 1
        for j in range(3):
            conv[j] = self._conv_state(conv_states[j], conv.lengths, n)

        res = h = h.astype(mx.float32)
        if lay.is_block_boundary:
            block = normed_residual[None]
            bs = block if bs is None else mx.concatenate([bs, block])
            self._bs[chunk_idx] = bs
        else:
            res = h = block_residual.astype(mx.float32) + h
        self._res[chunk_idx] = res

        normed_states = self._rms(h)
        mlp_h = lay.mlp_input(bs, normed_states)[..., 0, :]
        if messages is not None:
            mlp_h = lay.mlp_message_gate(mlp_h, messages[..., 3, :])
        return lay.post_attention_layernorm(mlp_h).astype(dtype)

    def router_input(self, lay, h, chunk_idx=0):
        return h

    def expert_input(self, lay, h):
        return h

    def output(self, rt, lay, h, y, chunk_idx=0, c=None):
        dtype = h.dtype
        conv = c[1]
        conv_mask = conv.make_mask(h.shape[1])
        y_conv, window3 = lay.post_mlp_convolution(y, conv[3], conv_mask)
        n = lay.post_mlp_convolution.kernel_size - 1
        conv[3] = self._conv_state(window3, conv.lengths, n)
        conv.advance(h.shape[1])
        out = (self._res[chunk_idx] + y_conv.astype(mx.float32)).astype(dtype)
        self._res[chunk_idx] = None
        return out

    def output_eval_arrays(self, c):
        return (c[1][3],) if c[1][3] is not None else ()

    def patch_snap(self, snap_c, c):
        if snap_c is not None and c[1][3] is not None:
            snap_c[1][3] = copy.deepcopy(c[1][3])


class Qwen4Steps(QwenSteps):
    """Qwen4 MoE (qwen4_moe / qwen4_exp): 4-stream hyper-connection residual (hc * D),
    optional per-layer embedding (PLE) before attention, GatedDeltaNet linear layers and
    QSA full-attention layers (CacheList(KVCache, KVCache))."""

    def __init__(self):
        self._chunk_ids = []
        self._mixed = []
        self._inject = []

    def begin_macro(self, tm, n_chunks, chunk_ids=None):
        self._chunk_ids = list(chunk_ids) if chunk_ids is not None else [None] * n_chunks
        self._mixed = [None] * n_chunks
        self._inject = [None] * n_chunks

    def begin_visit(self, tm, meta, H):
        n = len(H)
        self._mixed = [None] * n
        self._inject = [None] * n

    def end_macro(self):
        self._chunk_ids = []
        self._mixed = []
        self._inject = []

    def embed(self, tm, ids):
        return mx.tile(tm.embed_tokens(ids), (1, 1, tm.hc))

    def expert_dim(self, tm, h):
        return h.shape[-1] // tm.hc

    def _inject_stream(self, hyper, x, inject):
        return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)

    def attention(self, tm, li, lay, x, c, chunk_idx=0, meta=None):
        if lay.ple is not None:
            conv_mask = create_ssm_mask(x, c)
            x = x + lay.ple(x, self._chunk_ids[chunk_idx], c, mask=conv_mask)
        mixed, inject = lay.attn_hyper_connection(x)
        if lay.layer_type == "linear_attention":
            conv_mask = create_ssm_mask(mixed, c)
            out = lay.linear_attn(mixed, conv_mask, c)
        else:
            mask = create_attention_mask(mixed, c[0])
            out = lay.self_attn(mixed, mask, c)
        return self._inject_stream(x, out, inject)

    def dense(self, lay, h):
        mixed, inject = lay.mlp_hyper_connection(h)
        return self._inject_stream(h, lay.mlp(mixed), inject)

    def router_input(self, lay, h, chunk_idx=0):
        mixed, inject = lay.mlp_hyper_connection(h)
        self._mixed[chunk_idx] = mixed
        self._inject[chunk_idx] = inject
        return mixed

    def router_eval_arrays(self, chunk_idx):
        return [a for a in (self._mixed[chunk_idx], self._inject[chunk_idx]) if a is not None]

    def expert_rows(self, lay, h, n, chunk_idx=0):
        return self._mixed[chunk_idx][0][n]

    def output(self, rt, lay, h, y, chunk_idx=0, c=None):
        mixed = self._mixed[chunk_idx]
        inject = self._inject[chunk_idx]
        self._mixed[chunk_idx] = None
        self._inject[chunk_idx] = None
        shared = mx.sigmoid(lay.mlp.shared_expert_gate(mixed)) * lay.mlp.shared_expert(mixed)
        return self._inject_stream(h, y + shared, inject)


STEPS = {"qwen_softmax": QwenSteps, "qwen4_softmax": Qwen4Steps,
         "glm_sigmoid": GlmSteps, "gemma4_router": Gemma4Steps,
         "inkling2_sigmoid": InklingSteps}


# ----- reading ------------------------------------------------------------------

class GroupReader:
    """Reads a group of one layer's experts into stacked [n, ...] tensors.

    With the real ExpertStore: preadv straight into one reused page-aligned staging
    buffer (adjacent ids read together, PIECE experts per call, on the store's
    threads), then one copy per part into MLX. BF16 parts come back as uint16 and are
    viewed on the caller's thread. Any other store (tests) goes through fetch()."""

    def __init__(self, store, max_group, piece=PIECE, max_bytes=None):
        self.store = store
        self.raw = isinstance(store, ExpertStore)
        self.piece = piece
        if self.raw:
            if max_bytes is None:
                stride = max(L["stride"] for L in store.layers.values())
                max_bytes = stride * max_group
            self.stage = _aligned(max_bytes).reshape(-1)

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

def plan_groups(wanted, cap, size, first=(), keep_warm=True):
    """wanted: host int array [T, k]. Returns (groups, warm): groups of sorted ids, in
    processing order; warm: the experts that end as the pool, least wanted first.

    Order: the prefetched first group (if any), the other union experts outside the warm
    set in groups of `size`, then (when keep_warm is True) the warm set split in two
    (ceil, floor). Any two consecutive groups hold at most `cap` experts when size <= cap // 2."""
    union, total = np.unique(wanted, return_counts=True)
    if not keep_warm:
        first_set = set(first)
        cold = [e for e in union.tolist() if e not in first_set]
        groups = [sorted(first)] if first else []
        groups += [cold[i:i + size] for i in range(0, len(cold), size)]
        return [g for g in groups if g], []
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

def empty_layer(rt, layer, release=False):
    pooled, L = rt.pooled[layer], rt.policy.layer(layer)
    if release and hasattr(pooled, "release"):
        pooled.release()
    else:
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
            piece=PIECE, eval_every=1, deterministic=False, macro_chunk=0, stop=None):
    """Run tokens `ids` (all but the prompt's last) through every layer, filling `cache`.
    snap: a token count inside ids where a copy of each layer's cache is taken.
    macro_chunk: when > 0, split ids into outer macro-chunks of this many tokens and run the
    full layer-major pass on each macro-chunk in turn. Bounds cross-layer residual/bank RAM
    for models like Inkling 2 Mini while still amortizing expert reads over macro_chunk tokens.
    eval_every: in the expert phase, evaluate each group's sums after this many chunks, so only
    that many chunks' matmul intermediates are alive at once (0: all chunks in one evaluation,
    the first version). Same numbers either way.
    deterministic: sum expert outputs in a fixed order, so the same prompt gives bit-identical
    results run to run. The default scatter-add (`acc.at[n].add(y)`) repeats a token's row when
    it picked several experts of the same read group, and a GPU scatter with repeated indices
    adds in no fixed order (float32 rounding then varies; measured at 20k: last-token logits
    differ by up to 0.27 between identical runs, and replies diverge; src/nvspool/probe_det.py).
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
    visits = fam.visits(tm)
    is_looped = len(visits) != len(tm.layers)
    if macro_chunk and T > macro_chunk:
        mcuts = list(range(0, T, macro_chunk)) + [T]
        mbounds = list(zip(mcuts[:-1], mcuts[1:]))
    else:
        mbounds = [(0, T)]
    k = rt.man["picks"]
    max_group = max(_cap_for(rt, l) - max(1, _cap_for(rt, l) // 2) for l in rt.pooled)
    if isinstance(rt.store, ExpertStore):
        max_bytes = max(
            L["stride"] * (_cap_for(rt, l) - max(1, _cap_for(rt, l) // 2))
            for l, L in rt.store.layers.items()
        )
    else:
        max_bytes = None
    reader = GroupReader(rt.store, max_group=max_group, piece=piece, max_bytes=max_bytes)
    exe = ThreadPoolExecutor(max_workers=1) if overlap else None
    context = (rt.request, "prefill", pos0)
    stats = {"layers": 0, "groups": 0, "experts_read": 0, "union": 0, "prefetched": 0,
             "prefetch_wasted": 0, "prefetch_rereads": 0, "peak_live": 0,
             "macro_chunks": len(mbounds),
             "seconds": {"attention": 0.0, "router": 0.0, "experts": 0.0, "wait_read": 0.0},
             # per layer: [layer, mx peak after attention, after experts, active at layer end] in GB.
             # The peak is never reset, so the first layer where it rises shows the phase that set it.
             "mx_trace": []}
    gb = lambda v: round(v / 1e9, 3)

    def submit(layer, gids):
        if exe is None:
            return _Now(reader.read(layer, gids, context))
        return exe.submit(reader.read, layer, gids, context)

    pooled_positions = [pos for pos, (_, _, lay, _) in enumerate(visits) if fam.moe(lay) is not None]
    last_pos_for_layer = {}
    for pos, (_, _, lay, _) in enumerate(visits):
        parts = fam.moe(lay)
        if parts is not None:
            last_pos_for_layer[parts[1]._pooled_layer] = pos

    # For looped or multi-macro-chunk prefill, drop stale pools and release path-C slot
    # tensors from any previous request upfront so macro-chunk 0 does not pay previous warm
    # pools + cross-layer residual state simultaneously.
    if is_looped or len(mbounds) > 1:
        for l in rt.pooled:
            empty_layer(rt, l, release=True)
        mx.clear_cache()

    from nvspool.session import PrefillCancelled

    snaps = [None] * len(visits) if snap else None
    try:
        for mi, (ma, mb) in enumerate(mbounds):
            if stop is not None and stop():
                raise PrefillCancelled()
            is_last_macro = (mi == len(mbounds) - 1)
            macro_len = mb - ma
            cuts = sorted({ma, mb, *range(ma + chunk, mb, chunk)}
                          | ({snap} if snap and ma < snap < mb else set()))
            bounds = list(zip(cuts[:-1], cuts[1:]))
            H = []
            chunk_ids = []
            for a, b in bounds:
                cid = mx.array([ids[a:b]])
                h = fam.embed(tm, cid)
                mx.eval(h)
                H.append(h)
                chunk_ids.append(cid)
            fam.begin_macro(tm, len(bounds), chunk_ids=chunk_ids)

            def prefetch_first(start_pos, cur_layer=None):
                """Blind read of the first group of the next pooled visit at or after start_pos."""
                nxt = next((j for j in pooled_positions if j >= start_pos), None)
                if nxt is None or macro_len < prefetch_min:
                    return None
                nxt_layer = fam.moe(visits[nxt][2])[1]._pooled_layer
                if cur_layer is not None and nxt_layer == cur_layer:
                    return None
                cap_n = _cap_for(rt, nxt_layer)
                size_n = max(1, cap_n // 2)
                empty_layer(rt, nxt_layer)
                gids = list(range(size_n))
                return nxt, gids, submit(nxt_layer, gids)

            pending = prefetch_first(0)
            for pos, (vi, li, lay, meta) in enumerate(visits):
                if stop is not None and stop():
                    raise PrefillCancelled()
                fam.begin_visit(tm, meta, H)
                c = cache[vi]
                # A. attention
                t0 = time.perf_counter()
                for i, (a, b) in enumerate(bounds):
                    H[i] = fam.attention(tm, li, lay, H[i], c, chunk_idx=i, meta=meta)
                    mx.eval(H[i], *fam.state_arrays(i), *_cache_arrays([c]))
                    if snaps is not None and b == snap:
                        snaps[vi] = copy.deepcopy(c)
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
                cap_l = _cap_for(rt, layer)
                size_l = max(1, cap_l // 2)
                keep_warm = is_last_macro and (pos == last_pos_for_layer[layer])

                # B. router
                t0 = time.perf_counter()
                W, WT = [], []
                for i, h in enumerate(H):
                    _, gates = rt.adapter.scores(block, fam.router_input(lay, h, chunk_idx=i))
                    wanted = rt.adapter.wanted(block, gates)
                    wts = rt.adapter.weights(block, gates, wanted).reshape(-1, k).astype(mx.float32)
                    mx.eval(wanted, wts, *fam.router_eval_arrays(i))
                    W.append(np.asarray(wanted).reshape(-1, k).astype(np.int64))
                    WT.append(wts)
                allw = np.concatenate(W)
                stats["seconds"]["router"] += time.perf_counter() - t0

                # C. experts
                t0 = time.perf_counter()
                if pending is not None and pending[0] == pos:
                    first, fut = pending[1], pending[2]
                else:
                    empty_layer(rt, layer)
                    first, fut = (), None
                groups, warm = plan_groups(allw, cap_l, size_l, first, keep_warm=keep_warm)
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
                edim = fam.expert_dim(tm, H[0])
                acc = [mx.zeros((b - a, edim), dtype=mx.float32) for a, b in bounds]
                mx.eval(acc)
                warm_set = set(warm)
                n_warm = sum(1 for g in groups[-2:] if set(g) <= warm_set) if keep_warm else 0
                done = set()                                  # experts already summed in: each exactly once
                kept, live, layer_peak = [], 0, 0
                pending = None
                mode = getattr(pooled, "mode", "affine")
                fused = getattr(pooled, "fused", False)
                for gi, gids in enumerate(groups):
                    tw = time.perf_counter()
                    stacked, bf16 = fut.result()
                    stats["seconds"]["wait_read"] += time.perf_counter() - tw
                    for name in bf16:
                        stacked[name] = stacked[name].view(mx.bfloat16)
                    live += len(gids)
                    nxt_len = len(groups[gi + 1]) if gi + 1 < len(groups) else 0
                    layer_peak = max(layer_peak, live + nxt_len)
                    stats["peak_live"] = max(stats["peak_live"], layer_peak)
                    if gi + 1 < len(groups):
                        if live + nxt_len > cap_l:
                            raise RuntimeError(f"layer {layer}: {live} + {nxt_len} experts > cap {cap_l}")
                        fut = submit(layer, groups[gi + 1])
                    else:
                        pending = prefetch_first(pos + 1, cur_layer=layer)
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
                        xs = fam.expert_rows(lay, H[i], n, chunk_idx=i)[:, None, :]   # rows of a row-wise norm
                        idx = mx.array(loc.astype(np.uint32))

                        def proj(v, name):
                            kw = {"rhs_indices": idx, "transpose": True,
                                  "group_size": pooled.group_size, "bits": pooled.bits,
                                  "sorted_indices": True}
                            if mode != "affine":
                                kw["mode"] = mode
                            gs = stacked.get(f"{name}.global_scale")
                            if gs is not None:
                                kw["global_scale"] = gs
                            return mx.gather_qmm(v, stacked[f"{name}.weight"], stacked[f"{name}.scales"],
                                                 stacked.get(f"{name}.biases"), **kw)

                        if fused:
                            gu = proj(xs, "gate_up_proj")
                            y = proj(pooled.activation(gu[..., 0::2], gu[..., 1::2]), "down_proj")
                        else:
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
                for i, (a, b) in enumerate(bounds):
                    h = H[i]
                    H[i] = fam.output(rt, lay, h, acc[i].astype(h.dtype).reshape(*h.shape[:-1], edim), chunk_idx=i, c=c)
                    mx.eval(H[i], *fam.output_eval_arrays(c))
                    if snaps is not None and b == snap:
                        fam.patch_snap(snaps[vi], c)
                    acc[i] = None
                if keep_warm:
                    install_warm(rt, layer, kept, warm)
                L = rt.policy.layer(layer)
                L.peak = max(L.peak, layer_peak, len(L.resident))
                stats["layers"] += 1
                stats["mx_trace"].append([li, gb(peak_attn), gb(mx.get_peak_memory()), gb(mx.get_active_memory())])
            fam.end_macro()
            del H
    finally:
        if exe is not None:
            exe.shutdown(wait=True)
    return snaps, stats


class LayerMajorSession(Session):
    """Session whose prefill goes layer-major when more than one chunk is to be prefilled.
    One chunk or less, or a prefix hit leaving that little, runs the chunk-major sweep as
    before: one chunk is already one pass, and it keeps the warm pool."""

    def __init__(self, rt, chunk=2048, overlap=True, prefetch_min=4096, eval_every=1,
                 deterministic=False, macro_chunk=0, **kw):
        name = getattr(getattr(rt, "adapter", None), "name", None)
        if name not in STEPS:
            raise NotImplementedError(f"layer-major prefill: no layer steps for adapter {name!r}; "
                                      "use prefill = chunk_major")
        super().__init__(rt, chunk=chunk, **kw)
        self.deterministic = deterministic
        self.overlap = overlap
        self.eval_every = eval_every
        self.prefetch_min = prefetch_min
        self.macro_chunk = int(macro_chunk or 0)
        self.last_lm_stats = None

    def prefill(self, ids, snapshot_at=None, stop=None):
        from nvspool.session import PrefillCancelled
        ids = [int(t) for t in ids]
        if stop is not None and stop():
            raise PrefillCancelled()
        started = time.perf_counter()
        cache, rest = (None, ids)
        if self.prefix is not None:
            cache, rest = self.prefix.fetch_nearest_cache(KEY, ids)
        if cache is None or not rest:
            cache, rest = make_prompt_cache(self.model), ids   # GLM has no make_cache
        reused = len(ids) - len(rest)
        if len(rest) - 1 <= self.chunk:      # the parent repeats the (copying, non-consuming) lookup
            del cache
            return super().prefill(ids, snapshot_at=snapshot_at, stop=stop)
        rt = self.rt
        rt.begin_request(len(ids))
        rt.policy.begin_token(reused - len(ids))
        rt.store.context = (rt.request, "prefill", reused)
        snap = None
        if snapshot_at is not None and self.prefix is not None and reused < snapshot_at < len(ids):
            snap = snapshot_at - reused
        snaps, lm = prefill(rt, self.model, cache, rest[:-1], self.chunk, pos0=reused, snap=snap,
                            overlap=self.overlap, prefetch_min=self.prefetch_min,
                            eval_every=self.eval_every, deterministic=self.deterministic,
                            macro_chunk=self.macro_chunk, stop=stop)
        if snaps is not None and all(s is not None for s in snaps):
            self.prefix.insert_cache(KEY, ids[:snapshot_at], snaps)
        self.last_lm_stats = lm
        if stop is not None and stop():
            raise PrefillCancelled()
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
