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


class BatchCapOverflow(RuntimeError):
    """Raised when a batch's required expert union exceeds a layer's pool cap."""


@dataclass
class Decision:
    fetch: list            # expert ids to read now, in order
    evict: list            # expert ids dropped, in order (evict[i] made room for fetch[i] when not None)
    used: list             # experts the token uses, best first
    wanted: list           # the model's own top k, best first
    missing: list = field(default_factory=list)  # ranks (0-based) of wanted experts not used


@dataclass
class BatchDecision:
    fetch: list            # deduplicated expert ids to read now for the whole batch, in order
    evict: list            # expert ids dropped, in order (evict[i] made room for fetch[i] when not None)
    used_rows: list        # list[list[int]], length B, best first per sequence
    wanted_rows: list      # list[list[int]], length B, best first per sequence
    missing_rows: list     # list[list[int]], length B, 0-based missing ranks per sequence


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

    def _evict_for_batch(self, L, hard_protect, soft_protect, fill_reply, cap):
        if len(L.resident) < cap:
            return None
        victim = None
        if fill_reply:
            for e in L.resident:
                if e not in L.claims and e not in soft_protect:
                    victim = e
                    break
        if victim is None:
            for e in L.resident:
                if e not in soft_protect:
                    victim = e
                    break
        if victim is None:
            for e in L.resident:
                if e not in hard_protect:
                    victim = e
                    break
        if victim is None:
            raise BatchCapOverflow(f"no expert can be evicted under cap {cap}")
        del L.resident[victim]
        L.claims.discard(victim)
        return victim

    def route_batch(self, layer, scores_batch, picks_batch):
        """Route B sequences simultaneously under one shared layer pool.

        Guarantees Rule 1 (no expert selected for sequence i is evicted while
        servicing sequence j in the same step) and Rule 2 (len(resident) <= cap),
        and coalesces all missing experts into one deduplicated fetch list.
        Raises BatchCapOverflow if the required expert union exceeds cap.
        """
        B = len(picks_batch)
        if B == 0:
            return BatchDecision([], [], [], [], [])
        L = self.layer(layer)
        cap = self.cap_for(layer)
        reply = self.t >= 0
        kind = self.kind if reply else "exact"
        fill_reply = kind == "fill" and reply

        wanted_rows = []
        best_score = {}
        for i in range(B):
            sc = scores_batch[i]
            pk = sorted({int(e) for e in picks_batch[i]}, key=lambda e: (-sc[e], e))
            w = pk[: self.picks]
            wanted_rows.append(w)
            for e in w:
                v = float(sc[e])
                if e not in best_score or v > best_score[e]:
                    best_score[e] = v

        # Determine which experts MUST be resident for this batch step.
        req_set = set()
        if kind == "exact":
            for w in wanted_rows:
                req_set.update(w)
        elif kind == "top":
            for w in wanted_rows:
                req_set.update(w[: self.r])
        elif kind == "fill":
            if self.t % self.width == 0:
                L.claims = set()
            for w in wanted_rows:
                for e in w:
                    if e in L.resident:
                        L.claims.add(e)
            cand = sorted(
                {e for w in wanted_rows for e in w if e not in L.resident},
                key=lambda e: (-best_score[e], e),
            )
            for e in cand:
                if len(L.claims) >= cap:
                    break
                req_set.add(e)
                L.claims.add(e)

        if len(req_set) > cap:
            raise BatchCapOverflow(
                f"layer {layer}: batch of {B} requires {len(req_set)} experts > cap {cap}"
            )

        # Deterministic fetch order: highest cross-batch router score first.
        to_fetch = sorted(
            (e for e in req_set if e not in L.resident),
            key=lambda e: (-best_score[e], e),
        )
        hard_protect = set(req_set)
        soft_protect = set(req_set) | {e for w in wanted_rows for e in w if e in L.resident}
        fetch, evict = [], []
        for e in to_fetch:
            evict.append(self._evict_for_batch(L, hard_protect, soft_protect, fill_reply, cap))
            L.resident[e] = None
            fetch.append(e)

        if len(L.resident) > cap:
            raise RuntimeError(f"layer {layer} holds {len(L.resident)} > cap {cap}")
        L.peak = max(L.peak, len(L.resident))

        k = min(self.picks, len(L.resident))
        res_arr = None
        used_rows, missing_rows = [], []
        used_scores = {}
        for i in range(B):
            w = wanted_rows[i]
            sc = scores_batch[i]
            if all(e in L.resident for e in w):
                used = list(w)
            else:
                if res_arr is None:
                    res_arr = np.fromiter(L.resident.keys(), dtype=np.int64)
                s = np.asarray(sc, dtype=np.float64)
                order = np.lexsort((res_arr, -s[res_arr]))
                used = [int(e) for e in res_arr[order[:k]]]
            missing = [idx for idx, e in enumerate(w) if e not in L.resident]
            if not reply and missing:
                raise RuntimeError("prompt runs exact; a wanted expert is missing")
            used_rows.append(used)
            missing_rows.append(missing)
            for e in used:
                v = float(sc[e])
                if e not in used_scores or v > used_scores[e]:
                    used_scores[e] = v

        # Touch used experts so the highest-scoring stay MRU (matching single-row route).
        for e in sorted(used_scores, key=lambda e: (-used_scores[e], e)):
            L.resident.move_to_end(e)
        return BatchDecision(
            fetch=fetch,
            evict=evict,
            used_rows=used_rows,
            wanted_rows=wanted_rows,
            missing_rows=missing_rows,
        )
