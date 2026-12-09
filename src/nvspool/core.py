"""Loader and the per-layer decode step.

The loader builds the model from the packed config the way mlx_lm.utils does,
swaps every routed expert module for PooledSwitchGLU before anything is
evaluated, then loads core.safetensors (routed keys absent, strict). It never
opens the original checkpoint.
"""

import json
import time
from pathlib import Path

import numpy as np

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.utils import _get_classes, load_tokenizer

from nvspool import adapters
from nvspool.policy import BatchCapOverflow, Policy
from nvspool.pooled import PooledSwitchGLU, make_pooled_block, make_split_hooks
from nvspool.profile import expand_cap
from nvspool.store import ExpertStore


def _alt_prefix(prefix):
    """Translate between mlx-lm 0.31 (language_model.model.*) and 0.32+ (model.language_model.*)."""
    if prefix.startswith("language_model.model."):
        return "model.language_model." + prefix[len("language_model.model."):]
    if prefix.startswith("model.language_model."):
        return "language_model.model." + prefix[len("model.language_model."):]
    if prefix == "language_model.lm_head":
        return "lm_head"
    if prefix == "lm_head":
        return "language_model.lm_head"
    return None


def _resolve(root, dotted):
    obj = root
    for part in dotted.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def _resolve_compat(root, dotted):
    """Resolve a module path, falling back across the mlx-lm 0.31 <-> 0.32+ layout rename."""
    try:
        return _resolve(root, dotted), dotted
    except AttributeError:
        alt = _alt_prefix(dotted)
        if alt is None:
            raise
        return _resolve(root, alt), alt


def _visit_order(man):
    layers = [L["layer"] for L in man["moe_layers"]]
    loop = man.get("loop_config")
    if not loop:
        return layers
    cs, ce, passes = int(loop["core_start"]), int(loop["core_end"]), int(loop["num_passes"])
    pre = [l for l in layers if l < cs]
    core = [l for l in layers if cs <= l < ce]
    post = [l for l in layers if l >= ce]
    return pre + core * passes + post


class Runtime:
    # decode prefetch off unless _init_prefetch(k > 0) ran (test runtimes skip __init__)
    prefetch_k = 0
    _pending = {}
    prefetch_stats = {}
    prefetch_wait = 0.0
    blocks = {}
    _split = {}
    _caps = None
    _visit_order = None
    _visit_idx = 0
    ple_store = None

    def cap_for(self, layer):
        if isinstance(self._caps, dict):
            return self._caps[layer]
        return self._caps if self._caps is not None else self.cap

    def __init__(self, packed, cap, strategy="exact", path="A", level=2, width=32,
                 memory_gb=None, cache_mb=256, threads=8, preload=False, sweep=True, fast=False,
                 check_every=64, prefetch=0):
        self.root = Path(packed)
        self.man = json.loads((self.root / "manifest.json").read_text())
        resolved_cap = expand_cap(cap, [L["layer"] for L in self.man["moe_layers"]])
        if isinstance(resolved_cap, dict):
            self._caps = resolved_cap
            self.cap = max(self._caps.values())
        else:
            self._caps = int(resolved_cap)
            self.cap = int(resolved_cap)
        self._visit_order = _visit_order(self.man)
        self._visit_idx = 0
        self.path = path
        self.level = level
        self.adapter = adapters.get(self.man["adapter"]) if level == 2 else None
        self.policy = Policy(strategy, self._caps, self.man["picks"], self.man["experts"], width)
        self.store = ExpertStore(self.root, threads=threads)
        self._threads = threads
        self.ple_store = None
        self.request = 0
        self.pos = 0
        self.prompt_len = 0
        self.sync_seconds = 0.0
        self.missing = []          # per reply token: wanted picks not used, summed over layers
        self._token_missing = 0
        self.waiting_layers = []   # per reply token: layers that read from disk
        self._token_waits = 0
        self.sweep = sweep         # chunks of more than one token go to the prefill sweep (milestone 3)
        self.sweep_stats = {"chunks": 0, "groups": 0, "experts_read": 0, "union": 0}
        # the stock block's arithmetic (Gemma 4 and GLM): prompt chunks through sweep.sweep_picks,
        # and reply tokens use their picks in the router's own order (route). Qwen keeps the old
        # arithmetic until its regression gate is re-run against the change.
        self.stock_sweep = level == 2 and self.adapter.name != "qwen_softmax" and path == "C"
        self._init_fast(fast, check_every)
        self._init_prefetch(prefetch)
        if memory_gb:
            mx.set_memory_limit(int(memory_gb * 1e9))
        mx.set_cache_limit(int(cache_mb * 2**20))
        started = time.perf_counter()
        self.model, self.config = self._build()
        self.tokenizer = load_tokenizer(self.root, eos_token_ids=self.config.get("eos_token_id"))
        if preload:
            self._preload_all()
        self.load_seconds = time.perf_counter() - started

    # ----- loader -------------------------------------------------------------
    def _build(self):
        config = json.loads((self.root / "config.json").read_text())
        if config.get("model_type") in ("inkling2", "inkling2_loop") and self.man.get("skipped_bytes", {}).get("vision_tower"):
            config = dict(config, vision_config=None)
        try:
            model_class, args_class = _get_classes(config=config)
        except ValueError as exc:
            mt = config.get("model_type")
            if mt in ("qwen4_moe", "qwen4_exp"):
                raise RuntimeError(
                    f"model_type {mt!r} requires a newer mlx-lm with Qwen4 MoE support "
                    "(ml-explore/mlx-lm PR #2140 or mlx-lm >= 0.33). "
                    "Upgrade mlx-lm before loading this model."
                ) from exc
            raise
        model = model_class(args_class.from_dict(config))
        self.pooled = {}
        self.blocks = {}
        self._split = {}
        if self.man.get("ple_layers"):
            from nvspool.ple import DiskNGramEmbedding, PleStore
            self.ple_store = PleStore(self.root, self.man, threads=getattr(self, "_threads", 8))
            for pmeta in self.man["ple_layers"]:
                parent_path, attr = pmeta["prefix"].rsplit(".", 1)
                parent, _ = _resolve_compat(model, parent_path)
                stock_emb = getattr(parent, attr)
                setattr(parent, attr, DiskNGramEmbedding(stock_emb, self.ple_store, pmeta["layer"]))
        for meta in self.man["moe_layers"]:
            block, prefix = _resolve_compat(model, meta["prefix"])
            stock = getattr(block, meta["attr"])
            pooled = PooledSwitchGLU(
                stock, meta,
                meta.get("bits", self.man["bits"]),
                meta.get("group_size", self.man["group_size"]),
                self.cap_for(meta["layer"]),
                self.path,
                mode=meta.get("mode", "affine"),
            )
            setattr(block, meta["attr"], pooled)   # stock [E, ...] tensors dropped unevaluated
            pooled._runtime = self if self.level == 1 else None
            self.pooled[meta["layer"]] = pooled
            self.blocks[meta["layer"]] = block     # what decode prefetch asks for layer l+1's scores
            if self.level == 2 and self.adapter.split:
                # Gemma 4: the router is the experts module's sibling in the decoder layer
                router = _resolve(model, prefix.rsplit(".", 1)[0] + ".router")
                make_split_hooks(router, block, self, meta["layer"])
                self.blocks[meta["layer"]] = router
            elif self.level == 2:
                make_pooled_block(block, self, meta["layer"])
        weights = mx.load(str(self.root / "core.safetensors"))
        if hasattr(model, "sanitize"):
            weights = model.sanitize(weights)
        quant = config.get("quantization")
        if quant:
            def predicate(p, m):
                if p in quant:
                    return quant[p]
                alt = _alt_prefix(p)
                if alt is not None and alt in quant:
                    return quant[alt]
                if not hasattr(m, "to_quantized"):
                    return False
                return f"{p}.scales" in weights
            nn.quantize(model, group_size=quant["group_size"], bits=quant["bits"],
                        mode=quant.get("mode", "affine"), class_predicate=predicate)
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        model.eval()
        return model, config

    def _preload_all(self):
        """Cap 256 (milestone 1): read every expert into RAM at start, through the store."""
        if any(self.cap_for(layer) != self.man["experts"] for layer in self.pooled):
            raise ValueError("preload is for cap = expert count at every layer")
        ids = list(range(self.man["experts"]))
        for layer, pooled in self.pooled.items():
            fetched = self.store.fetch(layer, ids)
            if self.path == "C":
                stacked = {k: mx.stack([fetched[e][k] for e in ids]) for k in fetched[0]}
                mx.eval(list(stacked.values()))
                del fetched
                pooled.load_stacked(stacked)
            else:
                pooled.add(fetched)
            for e in ids:
                self.policy.layer(layer).resident[e] = None
        self.store.ledger.clear()

    # ----- timing and fast decode ---------------------------------------------------
    TIMED = ("sync", "host", "policy", "read", "wrap", "pool", "check", "graph", "pwait")

    def _init_fast(self, fast=False, check_every=64):
        """fast: path C decode with one host copy per expert, lazy slot writes, a numpy slot
        map, and the pool/policy agreement check every `check_every` reply tokens (always
        during the prompt, and at the end of each request) instead of every layer.
        Rule 1 (no non-resident expert reaches the matmul) is still checked every call."""
        if fast and self.path != "C":
            raise ValueError("fast decode is path C")
        self.fast = fast
        self.check_every = int(check_every)
        self.timing = dict.fromkeys(self.TIMED, 0.0)
        self.timing_tokens = 0
        self.timing_steps = 0
        self.timing_wall = 0.0
        self._tok_start = None
        self._batch_size = 1
        self._last_batch_size = 1

    def _init_prefetch(self, k):
        """Decode prefetch: on a reply token, layer
        l+1's router is run on layer l's input inside layer l's one sync; its top k that are
        not resident are read in the background and land at layer l+1, before its routing.
        The real router still decides; a wrong guess costs bytes, never a different pick
        rule. k = 0: off, and every step is exactly as before."""
        self.prefetch_k = int(k)
        if self.prefetch_k and not self.fast:
            raise ValueError("decode prefetch needs fast decode (path C)")
        if self.prefetch_k and self.policy.kind == "fill":
            raise ValueError("decode prefetch is for exact and top-r, not fill")
        self._pending = {}         # layer -> (future, ids)
        self.prefetch_stats = dict.fromkeys(("issued", "used", "late", "joins"), 0)
        self.prefetch_wait = 0.0

    def set_fast(self, fast):
        self._init_fast(fast, self.check_every)

    def decode_timing(self):
        """Mean ms per reply token, by part. `outside` is the wall time not spent inside the
        MoE blocks' host steps: attention and the rest of the graph building, sampling, and
        the final evaluation of each token."""
        n = max(self.timing_tokens, 1)
        out = {k: 1e3 * v / n for k, v in self.timing.items()}
        out["total"] = 1e3 * self.timing_wall / n
        out["outside"] = out["total"] - sum(1e3 * v / n for v in self.timing.values())
        out["tokens"] = self.timing_tokens
        return out

    def reset_timing(self):
        self.timing = dict.fromkeys(self.TIMED, 0.0)
        self.timing_tokens, self.timing_steps, self.timing_wall, self._tok_start = 0, 0, 0.0, None
        self._batch_size = 1
        self._last_batch_size = 1

    def check_pools(self):
        for layer, pooled in self.pooled.items():
            if pooled.resident() != set(self.policy.layer(layer).resident):
                raise RuntimeError(f"layer {layer}: pool tensors and policy state disagree")

    # ----- request lifecycle ----------------------------------------------------
    def begin_request(self, prompt_len):
        if self._pending:
            raise RuntimeError("a prefetch is still pending at the start of a request")
        self.prefetch_stats = dict.fromkeys(self.prefetch_stats, 0)
        self.prefetch_wait = 0.0
        self.request += 1
        self.prompt_len = int(prompt_len)
        self.policy.begin_request()
        self.missing, self.waiting_layers = [], []
        self.batch_tokens = 0
        self._batch_size = 1
        self._last_batch_size = 1
        self.sweep_stats = {"chunks": 0, "groups": 0, "experts_read": 0, "union": 0}
        if getattr(self, "ple_store", None) is not None:
            self.ple_store.reset_stats()

    def begin_chunk(self, pos, n):
        """A prompt chunk of n tokens starting at position pos (milestone 3). Prompt positions
        only: the sweep is exact and does not count reply tokens."""
        if pos + n > self.prompt_len:
            raise ValueError("a chunk must lie inside the prompt")
        self.pos = int(pos)
        self.policy.begin_token(self.pos - self.prompt_len)
        self.store.context = (self.request, "prefill", self.pos)
        self.sweep_stats["chunks"] += 1

    def begin_token(self, pos, batch_size=1):
        if self._pending:
            raise RuntimeError(f"prefetch for layers {sorted(self._pending)} never landed")
        self._visit_idx = 0
        now = time.perf_counter()
        if self._tok_start is not None:          # wall time of the previous reply step
            self.timing_wall += now - self._tok_start
            self.timing_tokens += getattr(self, "_last_batch_size", 1)
            self.timing_steps = getattr(self, "timing_steps", 0) + 1
        self.pos = int(pos)
        self._batch_size = int(batch_size)
        t = self.pos - self.prompt_len
        self._tok_start = now if t >= 0 else None
        self._last_batch_size = self._batch_size if t >= 0 else 1
        self._timed = t >= 0
        self.policy.begin_token(t)
        self.store.context = (self.request, "decode" if t >= 0 else "prefill", self.pos)
        self._token_missing = 0
        self._token_waits = 0

    def end_token(self):
        if self.pos >= self.prompt_len:
            self.missing.append(self._token_missing)
            self.waiting_layers.append(self._token_waits)
            self.batch_tokens = getattr(self, "batch_tokens", 0) + getattr(self, "_batch_size", 1)

    def end_request(self):
        """Closes the last reply token's timing and runs the pool check once."""
        if self._tok_start is not None:
            self.timing_wall += time.perf_counter() - self._tok_start
            self.timing_tokens += getattr(self, "_last_batch_size", 1)
            self.timing_steps = getattr(self, "timing_steps", 0) + 1
            self._tok_start = None
        self.check_pools()

    # ----- the per-layer step ---------------------------------------------------
    def _apply(self, layer, decision):
        pooled = self.pooled[layer]
        tm = self.timing if getattr(self, "_timed", False) else None
        t0 = time.perf_counter()
        for ev in decision.evict:
            if ev is not None:
                pooled.drop(ev)
        if decision.fetch:
            self._token_waits += 1
            lazy = self.fast and hasattr(self.store, "fetch_lazy")
            fetched = self.store.fetch_lazy(layer, decision.fetch) if lazy else self.store.fetch(layer, decision.fetch)
            t1 = time.perf_counter()
            if tm is not None:
                split = getattr(self.store, "last_split", None)
                read_s, wrap_s = split if split else (t1 - t0, 0.0)
                tm["read"] += read_s
                tm["wrap"] += wrap_s
            (pooled.add_lazy if self.fast else pooled.add)(fetched)
            if tm is not None:
                tm["pool"] += time.perf_counter() - t1
        t2 = time.perf_counter()
        reply = self.pos >= self.prompt_len
        if not (self.fast and reply) or (self.pos - self.prompt_len) % self.check_every == 0:
            if pooled.resident() != set(self.policy.layer(layer).resident):
                raise RuntimeError(f"layer {layer}: pool tensors and policy state disagree")
        if tm is not None:
            tm["check"] += time.perf_counter() - t2

    def route(self, router, layer, x):
        """Router scores, the one sync, the pool policy, fetches and the decode prefetch for one
        MoE layer. `router` is what the adapter takes scores from (the block itself for Qwen and
        GLM, the sibling router module for Gemma 4). Returns
          ("sweep", gates, wanted_host, None, None)  for a prompt chunk (more than one row), or
          ("pool", used_host, weights, tm, t0)       otherwise."""
        rank, gates = self.adapter.scores(router, x)
        wanted = self.adapter.wanted(router, gates)
        # Distinguish multi-token prompt chunk ([1, S>1, D] or 2D [S>1, D]) from batched decode ([B>1, 1, D]).
        is_chunk = (x.shape[0] > 1) if x.ndim == 2 else (x.ndim >= 3 and x.shape[-2] > 1)
        next_layer = None
        # Decode prefetch hides SSD latency at B=1, but at B>1 speculative reads over-read
        # 2.5-3x and thrash the shared LRU pool. Keep decode prefetch active for B=1 only.
        if self.pos >= self.prompt_len and not is_chunk and x.size == x.shape[-1]:
            if self._visit_order:
                v = self._visit_idx
                self._visit_idx = v + 1
                cand = self._visit_order[v + 1] if v + 1 < len(self._visit_order) else None
                if cand is not None and cand > layer:
                    next_layer = cand
            else:
                next_layer = layer + 1
        nxt = self.blocks.get(next_layer) if (self.prefetch_k and next_layer is not None) else None
        pred = None
        if nxt is not None:
            pred = self.adapter.predict(nxt, x).astype(mx.float32)   # next layer's router on this layer's input
        started = time.perf_counter()
        if self.fast:
            # stage 0 found a second, hidden sync here: np.asarray on the lazy float32 cast ran
            # another GPU round trip per layer (about 5 ms per token). Cast inside the one sync.
            rank = rank.astype(mx.float32)
        if pred is None:
            mx.eval(rank, wanted)                 # the one sync per layer
        else:
            mx.eval(rank, wanted, pred)           # still one sync: the prediction rides along
        t_sync = time.perf_counter()
        self.sync_seconds += t_sync - started
        r = np.asarray(rank if rank.dtype == mx.float32 else rank.astype(mx.float32)).reshape(-1, rank.shape[-1])
        w = np.asarray(wanted).reshape(-1, wanted.shape[-1])
        tm = self.timing if getattr(self, "_timed", False) and not is_chunk else None
        if tm is not None:
            tm["sync"] += t_sync - started
            tm["host"] += time.perf_counter() - t_sync
        if is_chunk and self.sweep:               # a prompt chunk: exact sweep under the cap
            return "sweep", gates, np.asarray(wanted), None, None
        landed = self._land_prefetch(layer, tm) if layer in self._pending else None
        is_batched_decode = (not is_chunk) and r.shape[0] > 1
        if is_batched_decode:
            t0 = time.perf_counter()
            try:
                bd = self.policy.route_batch(layer, r, w)
            except BatchCapOverflow:
                if self.sweep:
                    return "sweep", gates, np.asarray(wanted), None, None
                raise
            if tm is not None:
                tm["policy"] += time.perf_counter() - t0
            self._apply(layer, bd)
            self._token_missing += sum(len(m) for m in bd.missing_rows)
            used_rows = bd.used_rows
            if getattr(self, "stock_sweep", False):
                ordered = []
                for i, used in enumerate(used_rows):
                    keep = set(int(e) for e in used)
                    wi_set = set(int(v) for v in w[i])
                    ordered.append([int(e) for e in w[i] if int(e) in keep] + [e for e in used if int(e) not in wi_set])
                used_rows = ordered
            if landed:
                all_wanted = {e for row in bd.wanted_rows for e in row}
                self.prefetch_stats["used"] += len(set(landed) & all_wanted)
        else:
            used_rows = []
            for i in range(r.shape[0]):           # 1 row in decode, >1 only when sweep is off
                t0 = time.perf_counter()
                d = self.policy.route(layer, r[i], w[i])
                if tm is not None:
                    tm["policy"] += time.perf_counter() - t0
                self._apply(layer, d)
                self._token_missing += len(d.missing)
                used = d.used
                if getattr(self, "stock_sweep", False):
                    # the stock pick order (the router's own argpartition order), so the weighted
                    # sum adds in the same order as the stock block; substitutes keep the policy's
                    keep = set(int(e) for e in used)
                    used = [int(e) for e in w[i] if int(e) in keep] + [e for e in used if int(e) not in set(int(v) for v in w[i])]
                used_rows.append(used)
            if landed:
                self.prefetch_stats["used"] += len(set(landed) & set(d.wanted))
        if pred is not None:
            if r.shape[0] == 1:
                p = np.asarray(pred).reshape(-1)
                self._issue_prefetch(next_layer, np.argsort(-p, kind="stable")[:self.prefetch_k].tolist())
            else:
                p2 = np.asarray(pred).reshape(r.shape[0], -1)
                # Aggregate per-row top-k predictions ranked by max score across the batch,
                # bounded so prefetch never crowds out active pool slots.
                max_pf = getattr(self, "prefetch_batch_cap", None)
                if max_pf is None:
                    max_pf = min(r.shape[0] * self.prefetch_k, max(self.prefetch_k, self.policy.cap_for(next_layer) // 3))
                cand = set()
                for i in range(p2.shape[0]):
                    cand.update(int(e) for e in np.argsort(-p2[i], kind="stable")[:self.prefetch_k])
                pmax = p2.max(axis=0)
                guess = sorted(cand, key=lambda e: (-float(pmax[e]), e))[:max_pf]
                if guess:
                    self._issue_prefetch(next_layer, guess)
        t0 = time.perf_counter()
        k = min(len(u) for u in used_rows)
        used = np.asarray([u[:k] for u in used_rows], dtype=np.uint32).reshape(*wanted.shape[:-1], k)
        weights = self.adapter.weights(router, gates, mx.array(used))
        return "pool", used, weights, tm, t0

    def _experts(self, layer, x, used):
        pooled = self.pooled[layer]
        return pooled.compute_fast(x, used) if self.fast else pooled.compute(x, used)

    def block_call(self, block, x):
        """Router and experts in one module (Qwen, GLM)."""
        layer = block._pooled_layer
        kind, a, b, tm, t0 = self.route(block, layer, x)
        if kind == "sweep":
            from nvspool.sweep import sweep_block
            return sweep_block(self, block, x, a, b)
        y = self._experts(layer, x, a)
        out = self.adapter.combine(block, x, y, b)
        if tm is not None:
            tm["graph"] += time.perf_counter() - t0
        return out

    def router_call(self, router, h):
        """Split router (Gemma 4), first half: route on the router's own input and keep the
        decision for this layer's experts call, which comes next in the same decoder layer.
        Returns (indices, weights) as the stock router would, for the experts used."""
        layer = router._pooled_layer
        kind, a, b, tm, t0 = self.route(router, layer, h)
        if kind == "sweep":                                # a = gates, b = wanted (host)
            idx = mx.array(b)
            wts = self.adapter.weights(router, a, idx)     # stock weights: used == wanted
            self._split[layer] = ("sweep", b, wts, None, None)
            return idx, wts
        self._split[layer] = (kind, a, b, tm, t0)
        return mx.array(a), b

    def experts_call(self, experts, x, indices, weights):
        """Split router (Gemma 4), second half: the experts module's call. Uses the decision
        router_call kept; the passed indices and weights are those same values."""
        layer = experts._pooled_layer
        kind, a, b, tm, t0 = self._split.pop(layer)
        if kind == "sweep":
            from nvspool.sweep import sweep_picks, sweep_sum
            if getattr(self, "stock_sweep", False):                           # b = the stock weights router_call gave
                k = a.shape[-1]
                y = sweep_picks(self, layer, x, a).reshape(*x.shape[:-1], k, x.shape[-1])
                return self.adapter.combine(experts, x, y, b)
            k = a.shape[-1]
            T, D = int(np.prod(x.shape[:-1])), x.shape[-1]
            acc = sweep_sum(self, layer, x, a, b.reshape(T, k).astype(mx.float32))
            return acc.astype(x.dtype).reshape(*x.shape[:-1], D)
        y = self._experts(layer, x, a)
        out = self.adapter.combine(experts, x, y, b)
        if tm is not None:
            tm["graph"] += time.perf_counter() - t0
        return out

    def _issue_prefetch(self, layer, guess):
        fetch, evict = self.policy.prefetch(layer, guess)
        pooled = self.pooled[layer]
        for ev in evict:
            if ev is not None:
                pooled.drop(ev)     # frees the slot; layer `layer` has no unevaluated graph now
        if fetch:
            self._pending[layer] = (self.store.submit(layer, fetch), fetch)
            self.prefetch_stats["issued"] += len(fetch)

    def _land_prefetch(self, layer, tm):
        fut, ids = self._pending.pop(layer)
        t0 = time.perf_counter()
        late = not fut.done()
        results, read_s = fut.result()
        waited = time.perf_counter() - t0
        fetched = self.store.wrap_prefetch(layer, ids, results, read_s)
        self.pooled[layer].add_lazy(fetched)
        self.prefetch_stats["joins"] += 1
        self.prefetch_stats["late"] += late
        self.prefetch_wait += waited
        if tm is not None:
            tm["pwait"] += waited
            tm["wrap"] += time.perf_counter() - t0 - waited
        return ids

    def level1_fetch(self, pooled, ids):
        """Level 1: fetch whatever the stock router chose (exact by construction)."""
        layer = pooled.layer
        for row in ids.reshape(-1, ids.shape[-1]):
            scores = np.zeros(self.man["experts"])
            scores[row] = np.arange(len(row), 0, -1)
            d = self.policy.route(layer, scores, row)
            self._apply(layer, d)

    def close(self):
        if getattr(self, "ple_store", None) is not None:
            self.ple_store.close()
            self.ple_store = None
        if getattr(self, "store", None) is not None and hasattr(self.store, "close"):
            self.store.close()

    # ----- reporting ------------------------------------------------------------
    def request_stats(self):
        led = [r for r in self.store.ledger if r[0] == self.request]
        reply = [r for r in led if r[1] == "decode"]
        pre = [r for r in led if r[1] == "prefetch"]
        prompt = [r for r in led if r[1] == "prefill"]
        n_steps = max(len(self.missing), 1)
        n_tok = max(getattr(self, "batch_tokens", 0) or len(self.missing), 1)
        visits = len(self._visit_order) if self._visit_order else len(self.man["moe_layers"])
        k = self.man["picks"] * visits
        out = {
            "reply_tokens": getattr(self, "batch_tokens", 0) or len(self.missing),
            "reply_steps": len(self.missing),
            "bytes_reply": sum(r[5] for r in reply),
            "bytes_prompt": sum(r[5] for r in prompt),
            "mb_per_reply_token": sum(r[5] for r in reply) / n_tok / 1e6,
            "mb_per_reply_step": sum(r[5] for r in reply) / n_steps / 1e6,
            "read_seconds_reply": sum(r[6] for r in reply),
            "reads_reply": len(reply),
            "picks_missing": int(sum(self.missing)),
            "picks_missing_share": sum(self.missing) / (n_tok * k),
            "waiting_layers_per_token": sum(self.waiting_layers) / n_steps,
            "peak_pool": max(L.peak for L in self.policy.layers.values()) if self.policy.layers else 0,
            "sweep": dict(self.sweep_stats),
            # decode prefetch (0 when off). mb_per_reply_token above is demand reads only.
            "prefetch_k": self.prefetch_k,
            "mb_prefetch_per_reply_token": sum(r[5] for r in pre) / n_tok / 1e6,
            "mb_total_per_reply_token": (sum(r[5] for r in reply) + sum(r[5] for r in pre)) / n_tok / 1e6,
            "prefetch": dict(self.prefetch_stats, wait_ms_per_token=1e3 * self.prefetch_wait / n_tok),
        }
        if getattr(self, "ple_store", None) is not None:
            out["ple"] = dict(self.ple_store.stats)
        return out
