"""Router adapters. One class per router style.

scores(router, x)            -> (rank_scores, gates): ranking scores (best = highest) and the
                                values weights are taken from
wanted(router, gates)        -> the k experts the unmodified router would pick (device array)
weights(router, gates, used) -> weights for the experts actually used; the stock weights
                                when used equals wanted
combine(block, x, y, w)      -> block output from per-expert outputs y [..., k, D], incl. shared experts
predict(next_router, x)      -> layer l+1's ranking scores on layer l's router input (decode prefetch)

`router` is the module the scores come from. For Qwen and GLM it is the MoE block itself
(router and experts in one module, `split = False`). Gemma 4 keeps the router as a sibling
of the experts module in the decoder layer (`split = True`); the runtime then hooks both
(core.Runtime.router_call / experts_call).
"""

import mlx.core as mx


class QwenSoftmax:
    """Softmax over all experts, top k, optional renormalisation, one sigmoid-gated shared expert.
    Matches mlx_lm.models.qwen3_next.Qwen3NextSparseMoeBlock (used by qwen3_5_moe)."""

    name = "qwen_softmax"
    split = False

    def scores(self, block, x):
        raw = block.gate(x)
        gates = mx.softmax(raw, axis=-1, precise=True)
        return raw, gates

    def wanted(self, block, gates):
        k = block.top_k
        return mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]

    def weights(self, block, gates, used):
        w = mx.take_along_axis(gates, used, axis=-1)
        if block.norm_topk_prob:
            w = w / w.sum(axis=-1, keepdims=True)
        return w

    def combine(self, block, x, y, w):
        y = (y * w[..., None]).sum(axis=-2)
        shared = block.shared_expert(x)
        shared = mx.sigmoid(block.shared_expert_gate(x)) * shared
        return y + shared

    def predict(self, block, x):
        return block.gate(x)


class GlmSigmoid:
    """Sigmoid scores; selection on sigmoid + correction bias (noaux_tc, one group); weights the
    unbiased sigmoid of the experts used, renormalised, times routed_scaling_factor; one
    always-on shared expert added. Matches mlx_lm.models.glm4_moe_lite.Glm4MoeLiteMoE with
    group_expert_select at n_group = 1 (GLM-4.7-Flash).

    Picks and stock weights come from mlx-lm's own group_expert_select, which is mx.compile'd:
    the same ops uncompiled differ in the last float32 bit (2026-11-18 diagnosis), so `gates`
    here is (raw logits, stock picks, stock weights). Weights for a subset of the picks (top4, top2)
    are computed as before from the unbiased sigmoid."""

    name = "glm_sigmoid"
    split = False

    def _check(self, block):
        if block.gate.n_group != 1:
            raise NotImplementedError("glm_sigmoid: grouped selection (n_group > 1) not written")

    def _stock(self, g, raw):
        try:
            from mlx_lm.models.glm4_moe_lite.layers import group_expert_select
        except ImportError:
            from mlx_lm.models.glm4_moe_lite import group_expert_select
        return group_expert_select(raw, g.e_score_correction_bias, g.top_k, g.n_group, g.topk_group,
                                   g.routed_scaling_factor, g.norm_topk_prob)

    def scores(self, block, x):
        self._check(block)
        g = block.gate
        raw = x @ g.weight.T
        inds, w = self._stock(g, raw)
        rank = mx.sigmoid(raw.astype(mx.float32)) + g.e_score_correction_bias
        return rank, (raw, inds, w)

    def wanted(self, block, gates):
        return gates[1]

    def weights(self, block, gates, used):
        g = block.gate
        raw, inds, stock_w = gates
        w = mx.take_along_axis(mx.sigmoid(raw.astype(mx.float32)), used, axis=-1)
        if used.shape[-1] > 1 and g.norm_topk_prob:
            w = w / (w.sum(axis=-1, keepdims=True) + 1e-20)
        w = w * g.routed_scaling_factor
        if used.shape != inds.shape:
            return w
        same = (used.astype(inds.dtype) == inds).all(axis=-1, keepdims=True)   # no host sync
        return mx.where(same, stock_w, w)

    def combine(self, block, x, y, w):
        y = (y * w[..., None]).sum(axis=-2).astype(y.dtype)
        if block.config.n_shared_experts is not None:
            y = y + block.shared_experts(x)
        return y

    def predict(self, block, x):
        g = block.gate
        return mx.sigmoid((x @ g.weight.T).astype(mx.float32)) + g.e_score_correction_bias


class Gemma4Router:
    """Gemma 4: rms_norm(x) * scale * hidden^-0.5, projected; top k on the raw logits; weights a
    softmax over the chosen logits times per_expert_scale. No shared expert in the experts
    module (the decoder layer's dense MLP runs beside it, untouched). Matches
    mlx_lm.models.gemma4_text.Router and Experts."""

    name = "gemma4_router"
    split = True

    def scores(self, router, x):
        xn = mx.fast.rms_norm(x, router.scale * router._root_size, router.eps)
        raw = router.proj(xn)
        return raw, raw

    def wanted(self, router, gates):
        k = router.config.top_k_experts
        return mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]

    def weights(self, router, gates, used):
        w = mx.take_along_axis(gates, used, axis=-1)
        w = mx.softmax(w, axis=-1)
        return w * router.per_expert_scale[used]

    def combine(self, experts, x, y, w):
        return (mx.expand_dims(w, -1) * y).sum(-2)

    def predict(self, router, x):
        return self.scores(router, x)[0]


class Inkling2Sigmoid:
    """Sigmoid scores; top-k selection on sigmoid + e_score_correction_bias; weights the unbiased
    sigmoid of the experts used, renormalised (+ 1e-20), times routed_scaling_factor; no shared
    expert; float32 weighted sum cast back to input dtype. Matches
    mlx_lm.models.inkling2.layers.TopKRouter and SparseMoeBlock."""

    name = "inkling2_sigmoid"
    split = False

    def _stock(self, g, logits):
        if mx.default_device() == mx.gpu and mx.metal.is_available():
            try:
                from mlx_lm.kernels.expert_routing import expert_routing
                return expert_routing(
                    logits,
                    g.e_score_correction_bias,
                    top_k=g.top_k,
                    multiplier=1.0,
                    score_eps=1e-20,
                    route_scale=g.routed_scaling_factor,
                )
            except ImportError:
                pass
        scores = mx.sigmoid(logits)
        biased = scores + g.e_score_correction_bias
        k = g.top_k
        inds = mx.argpartition(-biased, kth=k - 1, axis=-1)[..., :k]
        w = mx.take_along_axis(scores, inds, axis=-1)
        w = w / (w.sum(axis=-1, keepdims=True) + 1e-20)
        return inds, w * g.routed_scaling_factor

    def scores(self, block, x):
        g = block.gate
        logits = x.astype(mx.float32) @ g.weight.T
        inds, stock_w = self._stock(g, logits)
        rank = mx.sigmoid(logits) + g.e_score_correction_bias
        return rank, (logits, inds, stock_w)

    def wanted(self, block, gates):
        return gates[1]

    def weights(self, block, gates, used):
        g = block.gate
        logits, inds, stock_w = gates
        w = mx.take_along_axis(mx.sigmoid(logits), used, axis=-1)
        w = w / (w.sum(axis=-1, keepdims=True) + 1e-20)
        w = w * g.routed_scaling_factor
        if used.shape != inds.shape:
            return w
        same = (used.astype(inds.dtype) == inds).all(axis=-1, keepdims=True)
        return mx.where(same, stock_w, w)

    def combine(self, block, x, y, w):
        return (y.astype(mx.float32) * w[..., None]).sum(axis=-2).astype(x.dtype)

    def predict(self, block, x):
        g = block.gate
        return mx.sigmoid(x.astype(mx.float32) @ g.weight.T) + g.e_score_correction_bias


class Qwen4TopKSoftmax:
    """Top-k on raw float32 gate logits, softmax over the chosen logits, float32-accumulated
    weighted sum cast back to input dtype, plus one sigmoid-gated shared expert.
    Matches mlx_lm.models.qwen4_exp.layers.SparseMoeBlock (used by qwen4_moe)."""

    name = "qwen4_softmax"
    split = False

    def scores(self, block, x):
        logits = block.gate(x.astype(mx.float32))
        return logits, logits

    def wanted(self, block, gates):
        k = block.top_k
        return mx.argpartition(-gates, k - 1, axis=-1)[..., :k]

    def weights(self, block, gates, used):
        return mx.softmax(mx.take_along_axis(gates, used, axis=-1), axis=-1)

    def combine(self, block, x, y, w):
        out = (y * w[..., None]).sum(axis=-2).astype(x.dtype)
        return out + mx.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)

    def predict(self, block, x):
        return block.gate(x.astype(mx.float32))


ADAPTERS = {"qwen_softmax": QwenSoftmax, "qwen4_softmax": Qwen4TopKSoftmax,
            "glm_sigmoid": GlmSigmoid, "gemma4_router": Gemma4Router,
            "inkling2_sigmoid": Inkling2Sigmoid}


def get(name):
    if name not in ADAPTERS:
        raise KeyError(f"no router adapter {name!r}; Level 1 (exact) only")
    return ADAPTERS[name]()
