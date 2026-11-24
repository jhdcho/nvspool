"""PooledSwitchGLU and the pooled MoE block.

PooledSwitchGLU replaces mlx-lm's SwitchGLU (Level 1). It holds no
parameters: an expert outside the pool has no tensor in the process. Its
activation and bias flag come from the module it replaces.

Compute paths (benchmarked in milestone 1):
  A  per-expert arrays; one quantized_matmul per projection per expert used
  B  per-expert arrays; mx.stack the experts used, then gather_qmm
  C  one [cap, ...] slot tensor per part; a fetch writes its slot; gather_qmm on slot ids

The pooled block wraps the family's MoE block by giving that one instance a
subclass whose __call__ routes through the adapter and the policy. The class
itself is not patched.
"""

import numpy as np

import mlx.core as mx
import mlx.nn as nn

PARTS = ("gate_proj", "up_proj", "down_proj")


class _Bank:
    """Plain holder so nn.Module does not register the experts as parameters."""

    def __init__(self):
        self.experts = {}   # A/B: expert id -> {part.suffix: array}
        self.slots = None   # C: {part.suffix: [cap, ...] array}
        self.slot_of = {}   # C: expert id -> slot
        self.slot_arr = None  # C: numpy [experts] slot per expert, -1 when absent
        self.free = []


class PooledSwitchGLU(nn.Module):
    def __init__(self, stock, layer_meta, bits, group_size, cap, path="A", mode="affine"):
        super().__init__()
        self.fused = hasattr(stock, "gate_up_proj")
        if self.fused:
            self.activation = stock.act_fn
            self.has_bias = "bias" in stock.gate_up_proj
        else:
            self.activation = stock.activation
            self.has_bias = "bias" in stock.gate_proj
        if self.has_bias:
            raise NotImplementedError("expert bias: packed store carries it, compute path not written yet")
        self.layer = layer_meta["layer"]
        object.__setattr__(self, "meta", layer_meta)  # plain attribute, not a child module/parameter
        self.bits = layer_meta.get("bits", bits)
        self.group_size = layer_meta.get("group_size", group_size)
        self.mode = layer_meta.get("mode", mode)
        self.cap = cap
        self.path = path
        self._bank = _Bank()

    # ----- pool contents ------------------------------------------------------
    def resident(self):
        b = self._bank
        return set(b.slot_of) if self.path == "C" else set(b.experts)

    def drop(self, e):
        b = self._bank
        if self.path == "C":
            b.free.append(b.slot_of.pop(e))
            if b.slot_arr is not None:
                b.slot_arr[e] = -1
        else:
            del b.experts[e]

    def release(self):
        """Drop all resident experts and release Path C slot tensors back to MLX."""
        b = self._bank
        b.experts.clear()
        b.slots = None
        b.slot_of.clear()
        b.slot_arr = None
        b.free.clear()

    def _slot_array(self):
        b = self._bank
        if b.slot_arr is None:
            n = int(self.meta.get("experts", 0)) if isinstance(self.meta, dict) else 0
            b.slot_arr = np.full(max(n, 1024), -1, dtype=np.int64)
            for e, s in b.slot_of.items():
                b.slot_arr[e] = s
        return b.slot_arr

    def add_lazy(self, fetched):
        """Path C, write each fetched expert into a free slot without
        evaluating. The writes join the next evaluated graph; MLX updates the slot tensor in
        place because nothing else holds it (the previous token's graph has been evaluated)."""
        if not fetched:
            return
        if self.path != "C":
            return self.add(fetched)
        b = self._bank
        if b.slots is None:
            first = next(iter(fetched.values()))
            b.slots = {k: mx.zeros((self.cap, *v.shape), dtype=v.dtype) for k, v in first.items()}
            mx.eval(list(b.slots.values()))
            b.free = list(range(self.cap - 1, -1, -1))
        arr = self._slot_array()
        for e, tensors in fetched.items():
            s = b.free.pop()
            for k, v in tensors.items():
                b.slots[k][s] = v
            b.slot_of[e] = s
            arr[e] = s
        if len(b.slot_of) > self.cap:
            raise RuntimeError(f"layer {self.layer}: {len(b.slot_of)} experts > cap {self.cap}")

    def add(self, fetched):
        if not fetched:
            return
        b = self._bank
        if self.path != "C":
            b.experts.update(fetched)
        else:
            if b.slots is None:
                first = next(iter(fetched.values()))
                b.slots = {k: mx.zeros((self.cap, *v.shape), dtype=v.dtype) for k, v in first.items()}
                mx.eval(list(b.slots.values()))
                b.free = list(range(self.cap - 1, -1, -1))
            arr = self._slot_array()
            for e, tensors in fetched.items():
                s = b.free.pop()
                for k, v in tensors.items():
                    b.slots[k][s] = v
                b.slot_of[e] = s
                arr[e] = s
            mx.eval(list(b.slots.values()))
        if len(self.resident()) > self.cap:
            raise RuntimeError(f"layer {self.layer}: {len(self.resident())} experts > cap {self.cap}")

    def load_stacked(self, stacked):
        """Cap 256 start-up (milestone 1): all experts from one read of the layer."""
        b = self._bank
        n = next(iter(stacked.values())).shape[0]
        if self.path == "C":
            b.slots = stacked
            b.slot_of = {e: e for e in range(n)}
            b.slot_arr = None
            b.free = []
        else:
            b.experts = {e: {k: v[e] for k, v in stacked.items()} for e in range(n)}
            mx.eval([t for d in b.experts.values() for t in d.values()])

    # ----- compute ------------------------------------------------------------
    def _qmm(self, x, w, s, bi, gs=None):
        if gs is not None:
            idx = mx.zeros((x.shape[0], 1), dtype=mx.uint32)
            return mx.gather_qmm(
                x[:, None, None, :], w[None], s[None], bi[None] if bi is not None else None,
                rhs_indices=idx, transpose=True, group_size=self.group_size, bits=self.bits,
                mode=self.mode, global_scale=gs[None],
            ).reshape(x.shape[0], -1)
        return mx.quantized_matmul(
            x, w, s, bi, transpose=True, group_size=self.group_size, bits=self.bits, mode=self.mode
        )

    def _one(self, x, t):
        if self.fused:
            gu = self._qmm(x, t["gate_up_proj.weight"], t["gate_up_proj.scales"],
                           t.get("gate_up_proj.biases"), t.get("gate_up_proj.global_scale"))
            h = self.activation(gu[..., 0::2], gu[..., 1::2])
            return self._qmm(h, t["down_proj.weight"], t["down_proj.scales"],
                             t.get("down_proj.biases"), t.get("down_proj.global_scale"))
        up = self._qmm(x, t["up_proj.weight"], t["up_proj.scales"],
                       t.get("up_proj.biases"), t.get("up_proj.global_scale"))
        gate = self._qmm(x, t["gate_proj.weight"], t["gate_proj.scales"],
                         t.get("gate_proj.biases"), t.get("gate_proj.global_scale"))
        return self._qmm(self.activation(up, gate), t["down_proj.weight"], t["down_proj.scales"],
                         t.get("down_proj.biases"), t.get("down_proj.global_scale"))

    def _gather(self, x, stacked, idx):
        """Same as SwitchGLU.__call__ (or fused Experts.__call__) on stacked tensors with device indices idx [..., k]."""
        x = mx.expand_dims(x, (-2, -3))

        def proj(h, name):
            kwargs = {"rhs_indices": idx, "transpose": True,
                      "group_size": self.group_size, "bits": self.bits, "mode": self.mode}
            gs = stacked.get(f"{name}.global_scale")
            if gs is not None:
                kwargs["global_scale"] = gs
            return mx.gather_qmm(h, stacked[f"{name}.weight"], stacked[f"{name}.scales"],
                                 stacked.get(f"{name}.biases"), **kwargs)

        if self.fused:
            gu = proj(x, "gate_up_proj")
            return proj(self.activation(gu[..., 0::2], gu[..., 1::2]), "down_proj").squeeze(-2)
        up = proj(x, "up_proj")
        gate = proj(x, "gate_proj")
        return proj(self.activation(up, gate), "down_proj").squeeze(-2)

    def compute_fast(self, x, ids):
        """Path C, slots looked up in a numpy array; rule 1 (only resident
        experts reach the matmul) checked on the same array, every call."""
        b = self._bank
        slots = self._slot_array()[np.asarray(ids, dtype=np.int64)]
        if (slots < 0).any():
            bad = sorted(set(np.asarray(ids)[slots < 0].tolist()))
            raise RuntimeError(f"layer {self.layer}: non-resident experts {bad} reached the matmul")
        return self._gather(x, b.slots, mx.array(slots.astype(np.uint32)))

    def compute(self, x, ids):
        """x [..., D]; ids host int array [..., k]. Returns [..., k, D]."""
        ids = np.asarray(ids)
        res = self.resident()
        flat = ids.reshape(-1)
        bad = [int(e) for e in set(flat.tolist()) if int(e) not in res]
        if bad:
            raise RuntimeError(f"layer {self.layer}: non-resident experts {bad} reached the matmul")
        b = self._bank
        if self.path == "C":
            slots = np.vectorize(b.slot_of.__getitem__, otypes=[np.uint32])(ids)
            return self._gather(x, b.slots, mx.array(slots))
        if self.path == "B":
            uniq, inv = np.unique(flat, return_inverse=True)
            stacked = {k: mx.stack([b.experts[int(e)][k] for e in uniq]) for k in b.experts[int(uniq[0])]}
            return self._gather(x, stacked, mx.array(inv.reshape(ids.shape).astype(np.uint32)))
        # A
        lead = x.shape[:-1]
        k = ids.shape[-1]
        xf = x.reshape(-1, x.shape[-1])
        idf = ids.reshape(-1, k)
        if xf.shape[0] == 1:
            outs = [self._one(xf, b.experts[int(e)]) for e in idf[0]]
            return mx.stack(outs, axis=-2).reshape(*lead, k, x.shape[-1])
        out = mx.zeros((xf.shape[0], k, x.shape[-1]), dtype=x.dtype)
        for e in np.unique(idf):
            n_idx, j_idx = np.nonzero(idf == e)
            y = self._one(xf[mx.array(n_idx)], b.experts[int(e)])
            out = out.at[mx.array(n_idx), mx.array(j_idx)].add(y)
        return out.reshape(*lead, k, x.shape[-1])

    def __call__(self, x, indices):
        """Level 1 entry, stock signature: the indices the router chose. Exact by construction:
        missing experts are fetched by the runtime before compute."""
        ids = np.asarray(indices)
        rt = self._runtime
        if rt is not None:
            rt.level1_fetch(self, ids)
        return self.compute(x, ids)

    _runtime = None


def make_pooled_block(block, runtime, layer):
    """Give this block instance a subclass whose __call__ goes through the runtime."""
    base = type(block)
    cls = _POOLED_CLASSES.get(base)
    if cls is None:
        def __call__(self, x):
            return self._pooled_rt.block_call(self, x)
        cls = type(f"Pooled{base.__name__}", (base,), {"__call__": __call__})
        _POOLED_CLASSES[base] = cls
    block.__class__ = cls
    object.__setattr__(block, "_pooled_rt", runtime)
    object.__setattr__(block, "_pooled_layer", layer)
    return block


_POOLED_CLASSES = {}


def make_split_hooks(router, experts, runtime, layer):
    """Gemma 4 (adapter.split): the router and the experts module are siblings in the decoder
    layer, called one after the other. The router instance's subclass routes through the
    runtime (scores, sync, policy, fetch, prefetch) and returns the used ids and weights; the
    experts instance's subclass computes on the pool with the decision the router kept."""
    for mod, call in ((router, lambda self, x: self._pooled_rt.router_call(self, x)),
                      (experts, lambda self, x, i, w: self._pooled_rt.experts_call(self, x, i, w))):
        base = type(mod)
        cls = _POOLED_CLASSES.get(base)
        if cls is None:
            cls = type(f"Pooled{base.__name__}", (base,), {"__call__": call})
            _POOLED_CLASSES[base] = cls
        mod.__class__ = cls
        object.__setattr__(mod, "_pooled_rt", runtime)
        object.__setattr__(mod, "_pooled_layer", layer)
    return router, experts

