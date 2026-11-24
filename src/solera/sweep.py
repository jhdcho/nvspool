"""Prefill sweep.

When a pooled MoE block is called with more than one token (a prompt chunk),
it runs exactly, whatever the decode strategy, and the cap holds throughout:

1. Every token's own top-k picks are taken from the router. Their union is
   the set of experts the chunk needs in this layer.
2. The union is split into groups of at most `cap` experts. For each group:
   evict least-recently-used experts outside the group, read the group's
   missing experts, compute each expert on just the tokens that picked it,
   add the weighted result to a running float32 sum, and evaluate, so that
   evicted tensors are really freed before the next group is read.
3. Group order: experts already resident first (no read), then the rest,
   and last the `cap` experts most wanted by the chunk's final RECENT tokens,
   most wanted last. The pool is then warm for the first reply tokens.

A chunk therefore reads each expert of its union at most once (plus at most
`cap` re-reads when a recent expert was resident at the start but evicted by
an earlier group), so its cost is about one pass over the store however many
tokens it holds. Weights are the stock weights (used == wanted).

Two ways to compute a group (Runtime.stock_sweep picks):
  sweep_sum   (Qwen): each expert with its own quantized_matmul, the weighted results added
              to a float32 sum in group order. Rounds slightly differently from the stock block.
  sweep_picks (Gemma 4, GLM; 2026-11-18): each group with one gather_qmm over its (token, pick)
              rows, sorted by slot when stock SwitchGLU sorts (indices.size >= 64), into a
              [T, k, D] tensor in the model's dtype; the adapter then combines it with the stock
              weights as the stock block does. Measured on GLM layer 1: bit-identical to stock
              SwitchGLU, where per-expert quantized_matmul differed in 61% of values by one
              bf16 step.

The pool bookkeeping uses the same `LayerPool` state as the decode policy:
LRU order in `resident`, claims dropped on eviction, `peak` tracked, and the
pool tensors are checked against the policy state after every group.
"""

import numpy as np

import mlx.core as mx

RECENT = 32


def plan_order(wanted, resident, cap, recent=RECENT):
    """wanted: host int array [T, k]. resident: LRU-ordered experts (first = least recent).
    Returns the union of wanted experts in processing order."""
    union, total = np.unique(wanted, return_counts=True)
    tail_ids, tail_counts = np.unique(wanted[-recent:], return_counts=True)
    tail = dict(zip(tail_ids.tolist(), tail_counts.tolist()))
    tot = dict(zip(union.tolist(), total.tolist()))
    # The final group: up to `cap` experts most wanted by the last tokens (ties: overall count, id)
    ranked = sorted(tail, key=lambda e: (-tail[e], -tot[e], e))
    last = ranked[:cap]
    last_set = set(last)
    rest = [e for e in union.tolist() if e not in last_set]
    res_pos = {e: i for i, e in enumerate(resident)}
    early = [e for e in rest if e in res_pos]
    early.sort(key=lambda e: res_pos[e])          # oldest resident first
    late = [e for e in rest if e not in res_pos]
    return early + late + list(reversed(last))    # most wanted by the tail is processed last


def _cap(rt, layer):
    return rt.cap_for(layer) if hasattr(rt, "cap_for") else rt.cap


def _bring_in(rt, layer, group):
    """Make `group` resident under the cap: evict LRU experts outside it, read the missing."""
    L = rt.policy.layer(layer)
    pooled = rt.pooled[layer]
    cap = _cap(rt, layer)
    protect = set(group)
    missing = [e for e in group if e not in L.resident]
    for e in missing:
        if len(L.resident) >= cap:
            victim = next((v for v in L.resident if v not in protect), None)
            if victim is None:
                raise RuntimeError(f"layer {layer}: sweep group larger than the cap")
            del L.resident[victim]
            L.claims.discard(victim)
            pooled.drop(victim)
        L.resident[e] = None
    if missing:
        pooled.add(rt.store.fetch(layer, missing))
    for e in group:
        L.resident.move_to_end(e)
    if len(L.resident) > cap:
        raise RuntimeError(f"layer {layer} holds {len(L.resident)} > cap {cap}")
    L.peak = max(L.peak, len(L.resident))
    if pooled.resident() != set(L.resident):
        raise RuntimeError(f"layer {layer}: pool tensors and policy state disagree after a sweep group")
    return len(missing)


def expert_tensors(pooled, e):
    b = pooled._bank
    if pooled.path == "C":
        s = b.slot_of[e]
        return {k: v[s] for k, v in b.slots.items()}
    return b.experts[e]


def sweep_sum(rt, layer, x, wanted, weights):
    """x [..., T, D] with more than one token; wanted: host int array [..., k] (the model's own
    picks); weights: float32 device [T, k], the stock weights of those picks. Brings the union
    in under the cap group by group and returns the weighted expert sum, float32 [T, D]."""
    pooled = rt.pooled[layer]
    cap = _cap(rt, layer)
    k = wanted.shape[-1]
    w = np.asarray(wanted).reshape(-1, k).astype(np.int64)
    T, D = w.shape[0], x.shape[-1]
    order = plan_order(w, list(rt.policy.layer(layer).resident), cap)
    xf = x.reshape(T, D)
    acc = mx.zeros((T, D), dtype=mx.float32)
    mx.eval(weights, xf, acc)
    # (token, pick) positions of each expert, from one sort instead of a scan per expert
    flat = w.reshape(-1)
    srt = np.argsort(flat, kind="stable")
    vals, first, count = np.unique(flat[srt], return_index=True, return_counts=True)
    where = {int(e): srt[f:f + c] for e, f, c in zip(vals, first, count)}
    reads = 0
    for g in range(0, len(order), cap):
        group = order[g:g + cap]
        reads += _bring_in(rt, layer, group)
        for e in group:
            pos = where[e]
            n_idx, j_idx = pos // k, pos % k
            n = mx.array(n_idx.astype(np.uint32))
            y = pooled._one(xf[n], expert_tensors(pooled, e)).astype(mx.float32)
            acc = acc.at[n].add(y * weights[n, mx.array(j_idx.astype(np.uint32))][:, None])
        mx.eval(acc)      # frees this group's graph before the next group evicts and reads
    rt.sweep_stats["groups"] += -(-len(order) // cap)
    rt.sweep_stats["experts_read"] += reads
    rt.sweep_stats["union"] += len(order)
    return acc


def sweep_picks(rt, layer, x, wanted):
    """x [..., T, D] with more than one token; wanted: host int array [..., k]. Returns the
    expert outputs [T, k, D] in x.dtype, the same values stock SwitchGLU(x, wanted) gives,
    computed group by group under the cap on the pool's slot tensors (path C)."""
    pooled = rt.pooled[layer]
    if pooled.path != "C":
        raise NotImplementedError("sweep_picks needs path C (slot tensors)")
    b = pooled._bank
    cap = _cap(rt, layer)
    k = wanted.shape[-1]
    w = np.asarray(wanted).reshape(-1, k).astype(np.int64)
    T, D = w.shape[0], x.shape[-1]
    order = plan_order(w, list(rt.policy.layer(layer).resident), cap)
    xf = x.reshape(T, D)
    flat = w.reshape(-1)
    do_sort = flat.size >= 64                     # as mlx_lm SwitchGLU.__call__
    # MLX gather_qmm runs one of two kernels: the batched "rhs" kernel when the indices are
    # sorted, there are >= 16 rows and rows / experts-in-the-weight-tensor >= 4; otherwise one
    # matrix-vector product per row. They round differently. Stock passes all E experts; we pass
    # `cap` slots, so the choice is forced to match stock's: pad a small group with zero rows
    # (dropped after) when stock is batched, and pass unsorted indices when it is not.
    stock_rhs = do_sort and flat.size >= 16 and flat.size >= 4 * rt.man["experts"]
    min_rows = max(16, 4 * pooled.cap)            # slot tensors are [cap, ...]
    Y = mx.zeros((T * k, D), dtype=x.dtype)
    mx.eval(xf, Y)
    reads = 0

    def proj(h, name, idx):
        kwargs = {"rhs_indices": idx, "transpose": True,
                  "group_size": pooled.group_size, "bits": pooled.bits,
                  "mode": pooled.mode, "sorted_indices": stock_rhs}
        gs = b.slots.get(f"{name}.global_scale")
        if gs is not None:
            kwargs["global_scale"] = gs
        return mx.gather_qmm(h, b.slots[f"{name}.weight"], b.slots[f"{name}.scales"],
                             b.slots.get(f"{name}.biases"), **kwargs)

    for g in range(0, len(order), cap):
        group = order[g:g + cap]
        reads += _bring_in(rt, layer, group)
        slot_arr = pooled._slot_array()
        pos = np.nonzero(np.isin(flat, group))[0]
        sl = slot_arr[flat[pos]]
        if (sl < 0).any():                        # rule 1: only this group's resident experts
            raise RuntimeError(f"layer {layer}: a non-resident expert reached the matmul")
        n = len(pos)
        if stock_rhs:
            o = np.argsort(sl, kind="stable")
            pos, sl = pos[o], sl[o]
            pad = max(0, min_rows - n)            # zero rows on the last slot: still sorted
            xr = xf[mx.array((pos // k).astype(np.uint32))][:, None, :]          # [n, 1, D]
            if pad:
                xr = mx.concatenate([xr, mx.zeros((pad, 1, D), dtype=xr.dtype)])
                sl = np.concatenate([sl, np.full(pad, sl[-1])])
            idx = mx.array(sl.astype(np.uint32))                                 # [n + pad]
        else:
            xr = xf[mx.array((pos // k).astype(np.uint32))][:, None, None, :]    # [n, 1, 1, D]
            idx = mx.array(sl.astype(np.uint32))[:, None]                        # [n, 1]
        if pooled.fused:
            gu = proj(xr, "gate_up_proj", idx)
            y = proj(pooled.activation(gu[..., 0::2], gu[..., 1::2]), "down_proj", idx)
        else:
            y = proj(pooled.activation(proj(xr, "up_proj", idx), proj(xr, "gate_proj", idx)), "down_proj", idx)
        Y[mx.array(pos.astype(np.uint32))] = y.reshape(-1, D)[:n]
        mx.eval(Y)        # frees this group's graph before the next group evicts and reads
    rt.sweep_stats["groups"] += -(-len(order) // cap)
    rt.sweep_stats["experts_read"] += reads
    rt.sweep_stats["union"] += len(order)
    return Y.reshape(T, k, D)


def sweep_block(rt, block, x, gates, wanted):
    """Router and experts in one block (Qwen, GLM). Returns the block output, shared experts
    included, via the adapter."""
    layer = block._pooled_layer
    k = wanted.shape[-1]
    w = np.asarray(wanted).reshape(-1, k).astype(np.int64)
    T, D = w.shape[0], x.shape[-1]
    used = mx.array(w.reshape(*x.shape[:-1], k).astype(np.uint32))
    if getattr(rt, "stock_sweep", False):
        y = sweep_picks(rt, layer, x, w).reshape(*x.shape[:-1], k, D)
        return rt.adapter.combine(block, x, y, rt.adapter.weights(block, gates, used))
    weights = rt.adapter.weights(block, gates, used).reshape(T, k).astype(mx.float32)
    acc = sweep_sum(rt, layer, x, w, weights)
    y = acc.astype(x.dtype).reshape(*x.shape[:-1], 1, D)
    ones = mx.ones((*x.shape[:-1], 1), dtype=x.dtype)
    return rt.adapter.combine(block, x, y, ones)
