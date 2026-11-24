"""Pool policy: pure Python and numpy, no MLX.

Given one layer's pool state, the router scores and the model's own top-k
picks, decide which experts to fetch, which to evict, and which to use.
Strategies: exact, top_r, fill.

Strategy names: `exact`, `topN` (read the router's top N picks: `top6`, `top4`, `top2`; the
fraction forms `top25`/`top50`/`top75` read ceil(f*k) and are kept for old runs),
`fill` (`fill71` = fill at cap 71).
"""

import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

PROMPT, REPLY = "prefill", "decode"


def parse_strategy(name, picks):
    """-> (kind, r). kind in exact | top | fill."""
    if name == "exact":
        return "exact", picks
    m = re.fullmatch(r"top(\d+)", name)
    if m:
        n = int(m.group(1))
        if n in (25, 50, 75):              # fraction-of-k names: top50 = ceil(0.5 k)
            return "top", math.ceil(n / 100 * picks)
        return "top", n                    # top6, top4: absolute pick counts
    if re.fullmatch(r"fill(\d+)?", name):
        return "fill", picks
    raise ValueError(f"unknown strategy {name!r}")


@dataclass
class Decision:
    fetch: list            # expert ids to read now, in order
    evict: list            # expert ids dropped, in order (evict[i] made room for fetch[i] when not None)
    used: list             # experts the token uses, best first
    wanted: list           # the model's own top k, best first
    missing: list = field(default_factory=list)  # ranks (0-based) of wanted experts not used


class LayerPool:
    def __init__(self):
        self.resident = OrderedDict()   # expert -> None; first = least recent
        self.claims = set()
        self.peak = 0


class Policy:
    def __init__(self, strategy, cap, picks, experts, width=32):
        self.kind, self.r = parse_strategy(strategy, picks)
        self.strategy = strategy
        if isinstance(cap, dict):
            self._caps = {int(k): int(v) for k, v in cap.items()}
            self.cap = max(self._caps.values())
        else:
            self._caps = int(cap)
            self.cap = int(cap)
        self.picks = int(picks)
        self.experts = int(experts)
        self.width = int(width)
        self.layers = {}
        self.t = -1

    def cap_for(self, layer):
        return self._caps[layer] if isinstance(self._caps, dict) else self._caps

    def set_strategy(self, strategy):
        """Safe between requests: the pool does not depend on the strategy."""
        self.kind, self.r = parse_strategy(strategy, self.picks)
        self.strategy = strategy

    def layer(self, i):
        if i not in self.layers:
            self.layers[i] = LayerPool()
        return self.layers[i]

    def begin_request(self):
        for L in self.layers.values():
            L.claims = set()

    def begin_token(self, t):
        """t: reply index; negative while the prompt is stepped."""
        self.t = int(t)

    def _evict_for(self, L, protect, fill_reply, cap=None):
        limit = self.cap if cap is None else cap
        if len(L.resident) < limit:
            return None
        victim = None
        if fill_reply:
            for e in L.resident:
                if e not in L.claims and e not in protect:
                    victim = e
                    break
        if victim is None:
            for e in L.resident:
                if e not in protect:
                    victim = e
                    break
        if victim is None:
            raise RuntimeError("no expert can be evicted")
        del L.resident[victim]
        L.claims.discard(victim)
        return victim

    def prefetch(self, layer, ids):
        """Decode prefetch (router-prefetch-sim.md): make `ids` (a prediction of this layer's
        picks, best first) resident ahead of the layer, LRU eviction protecting the
        prediction, then mark all of them most recent. Reply tokens only, not `fill` (its
        claims are per window). Returns (fetch, evict) for the caller to apply, as in route."""
        if self.t < 0 or self.kind == "fill":
            raise RuntimeError("prefetch is for reply tokens under exact or top-r")
        L = self.layer(layer)
        cap = self.cap_for(layer)
        ids = [int(e) for e in ids]
        protect = set(ids)
        fetch, evict = [], []
        for e in ids:
            if e not in L.resident:
                evict.append(self._evict_for(L, protect, False, cap))
                L.resident[e] = None
                fetch.append(e)
        for e in ids:
            L.resident.move_to_end(e)
        if len(L.resident) > cap:
            raise RuntimeError(f"layer {layer} holds {len(L.resident)} > cap {cap}")
        L.peak = max(L.peak, len(L.resident))
        return fetch, evict

    def route(self, layer, scores, picks):
        """scores: float [experts] ranking scores (router logits), higher is better.
        picks: the model's own unrestricted top k. Returns a Decision; the
        caller must apply evictions and fetches exactly as listed."""
        L = self.layer(layer)
        cap = self.cap_for(layer)
        picks = sorted({int(e) for e in picks}, key=lambda e: (-scores[e], e))
        wanted = picks[: self.picks]
        protect = set(wanted)
        reply = self.t >= 0
        kind = self.kind if reply else "exact"
        fill_reply = kind == "fill" and reply
        fetch, evict = [], []

        def do_fetch(e):
            evict.append(self._evict_for(L, protect, fill_reply, cap))
            L.resident[e] = None
            fetch.append(e)

        if kind == "exact":
            for e in wanted:
                if e not in L.resident:
                    do_fetch(e)
        elif kind == "top":
            for e in wanted[: self.r]:
                if e not in L.resident:
                    do_fetch(e)
        elif kind == "fill":
            if self.t % self.width == 0:
                L.claims = set()
            for e in wanted:
                if e in L.resident:
                    L.claims.add(e)
            for e in wanted:
                if e in L.resident:
                    continue
                if len(L.claims) >= cap:
                    break
                do_fetch(e)
                L.claims.add(e)

        if len(L.resident) > cap:
            raise RuntimeError(f"layer {layer} holds {len(L.resident)} > cap {cap}")
        L.peak = max(L.peak, len(L.resident))

        k = min(self.picks, len(L.resident))
        if all(e in L.resident for e in wanted):
            used = list(wanted)
        else:
            res = np.fromiter(L.resident.keys(), dtype=np.int64)
            s = np.asarray(scores, dtype=np.float64)
            # best first; ties by lower expert id (same as a stable argsort over all experts)
            order = np.lexsort((res, -s[res]))
            used = [int(e) for e in res[order[:k]]]
        missing = [i for i, e in enumerate(wanted) if e not in L.resident]
        if not reply and missing:
            raise RuntimeError("prompt runs exact; a wanted expert is missing")
        for e in sorted(used, key=lambda e: (-scores[e], e)):
            L.resident.move_to_end(e)
        return Decision(fetch=fetch, evict=evict, used=used, wanted=wanted, missing=missing)
