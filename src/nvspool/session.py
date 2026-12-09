"""Chunked prefill and prefix reuse.

    s = Session(rt, chunk=4096)
    out, stats = s.generate(ids, max_new=300)

The prompt minus its last token goes through the model in chunks of `chunk`
tokens; each pooled MoE block sweeps the chunk exactly under the cap
(src/nvspool/sweep.py). The last prompt token is stepped alone, as mlx-lm does,
and then generation runs one token at a time under the decode strategy.

Prefix reuse uses mlx-lm's own LRUPromptCache. After a request, the context
cache covering prompt + reply is stored under those tokens. A later request
whose tokens extend a stored sequence starts from a copy of that cache and
prefills only the new tokens. Qwen3.6's linear-attention state cannot be
trimmed, so only exact extensions are reused; anything else prefills fresh.
The expert pool is kept between requests either way.
"""

import copy
import time

import mlx.core as mx
from mlx_lm.models.cache import LRUPromptCache, make_prompt_cache

KEY = "runtime"   # one model per process


class PrefillCancelled(Exception):
    """Raised when a caller's stop() predicate triggers during prompt prefill."""


class PrefillState:
    """Resumable single-sequence prefill state for sliced / interleaved scheduling.

    Allows BatchRunner to prefill a long prompt in bounded slices (e.g. 2,048 tokens)
    between decode bursts for already-active chats, without holding multiple partial
    caches or corrupting LRUPromptCache on cancellation.
    """

    def __init__(self, session, ids, snapshot_at=None):
        self.session = session
        self.ids = [int(t) for t in ids]
        self.snapshot_at = snapshot_at
        self.started = time.perf_counter()
        self.cache, self.rest = (None, self.ids)
        if session.prefix is not None:
            self.cache, self.rest = session.prefix.fetch_nearest_cache(KEY, self.ids)
        if self.cache is None or not self.rest:
            self.cache, self.rest = make_prompt_cache(session.model), self.ids
        self.reused = len(self.ids) - len(self.rest)
        self.done = 0
        self.pos = self.reused
        self.chunk_seconds = []
        self.snap = None
        if snapshot_at is not None and session.prefix is not None and self.reused < snapshot_at < len(self.ids):
            self.snap = snapshot_at - self.reused
        self.started_rt = False

    @property
    def total_tokens(self):
        return len(self.ids)

    @property
    def body_total(self):
        return max(0, len(self.rest) - 1)

    @property
    def remaining_body(self):
        return max(0, self.body_total - self.done)

    @property
    def prefilled_tokens(self):
        return self.reused + self.done

    def advance(self, slice_tokens=None, stop=None):
        """Advance prefill by up to `slice_tokens` body tokens (or finish all if None).

        Returns `(cache, logits, stats)` once the prompt's final token has been evaluated,
        or `None` when more slices remain.
        """
        if stop is not None and stop():
            raise PrefillCancelled()
        sess = self.session
        rt = sess.rt

        # Fast path: when finishing everything from scratch (e.g. no active decode streams),
        # delegate directly to the session's native prefill (LayerMajorSession when available).
        if slice_tokens is None and self.done == 0:
            return sess.prefill(self.ids, snapshot_at=self.snapshot_at, stop=stop)

        if not self.started_rt:
            rt.begin_request(len(self.ids))
            self.started_rt = True
        else:
            # Restore prompt_len after interleaved decode steps set rt.prompt_len = 0
            rt.prompt_len = len(self.ids)

        budget = self.remaining_body if slice_tokens is None else min(int(slice_tokens), self.remaining_body)
        ran = 0
        while ran < budget and self.remaining_body > 0:
            if stop is not None and stop():
                raise PrefillCancelled()
            n = min(sess.chunk, budget - ran, self.remaining_body)
            if self.snap is not None and self.done < self.snap:
                n = min(n, self.snap - self.done)
            t0 = time.perf_counter()
            rt.begin_chunk(self.pos, n)
            sess.model(mx.array([self.rest[self.done : self.done + n]]), cache=self.cache)
            mx.eval(_cache_arrays(self.cache))
            self.chunk_seconds.append(time.perf_counter() - t0)
            self.done += n
            self.pos += n
            ran += n
            if self.snap is not None and self.done == self.snap:
                sess.prefix.insert_cache(KEY, self.ids[: self.snapshot_at], copy.deepcopy(self.cache))

        if self.remaining_body > 0:
            return None

        if stop is not None and stop():
            raise PrefillCancelled()
        rt.prompt_len = len(self.ids)
        rt.begin_token(self.pos)
        logits = sess.model(mx.array([[self.rest[-1]]]), cache=self.cache)
        rt.end_token()
        mx.eval(logits)
        seconds = time.perf_counter() - self.started
        new = len(self.rest)
        stats = {
            "prompt_tokens": len(self.ids),
            "reused_tokens": self.reused,
            "prefilled_tokens": new,
            "prefill_seconds": seconds,
            "prefill_tok_s": new / seconds if seconds > 0 else None,
            "chunk": sess.chunk,
            "chunk_seconds": self.chunk_seconds,
        }
        return self.cache, logits, stats


def _flatten_arrays(obj, out):
    if obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _flatten_arrays(item, out)
    else:
        out.append(obj)


def _cache_arrays(cache):
    out = []
    for c in cache:
        _flatten_arrays(c.state, out)
    return out


def eos_ids(tokenizer):
    """Every end-of-sequence id the tokenizer declares."""
    found = set()
    for attr in ("eos_token_id", "eos_token_ids"):
        value = getattr(tokenizer, attr, None)
        if value is None:
            continue
        if isinstance(value, int):
            found.add(value)
        else:
            found.update(int(item) for item in value)
    if not found:
        raise RuntimeError("tokenizer has no eos id")
    return found


class Session:
    def __init__(self, rt, chunk=4096, prefix_entries=4, prefix_bytes=2 * 2**30, eos=None):
        self.rt, self.model, self.tokenizer = rt, rt.model, rt.tokenizer
        self.chunk = int(chunk)
        self._prefix_entries, self._prefix_bytes = prefix_entries, prefix_bytes
        self.prefix = LRUPromptCache(max_size=prefix_entries, max_bytes=prefix_bytes) if prefix_entries else None
        if eos is None:
            eos = eos_ids(self.tokenizer)
        self.eos = set(eos)

    def clear_prefix(self):
        """Drop stored KV prefix caches while keeping the expert pool warm."""
        if self._prefix_entries:
            self.prefix = LRUPromptCache(max_size=self._prefix_entries, max_bytes=self._prefix_bytes)
        else:
            self.prefix = None

    def start_prefill(self, ids, snapshot_at=None):
        """Create a resumable PrefillState for sliced/interleaved prompt prefill."""
        return PrefillState(self, ids, snapshot_at=snapshot_at)

    # ----- prefill ---------------------------------------------------------------
    def prefill(self, ids, snapshot_at=None, stop=None):
        """Returns (cache, logits of the last prompt token, stats).

        snapshot_at (milestone 4): also store a copy of the cache covering ids[:snapshot_at].
        Chat passes the end of the last message, before the generation prompt, because a
        chat template may render a past reply differently from the tokens generated (Qwen3.6
        drops the empty think block of earlier turns), and then the next turn still reuses
        everything up to that point instead of prefilling the whole conversation again."""
        ids = [int(t) for t in ids]
        if stop is not None and stop():
            raise PrefillCancelled()
        started = time.perf_counter()
        cache, rest = (None, ids)
        if self.prefix is not None:
            cache, rest = self.prefix.fetch_nearest_cache(KEY, ids)
        if cache is None or not rest:      # nothing reusable, or an exact hit with no token left to step
            cache, rest = make_prompt_cache(self.model), ids   # GLM has no make_cache
        reused = len(ids) - len(rest)
        rt = self.rt
        rt.begin_request(len(ids))
        pos, done = reused, 0
        chunk_seconds = []
        snap = None
        if snapshot_at is not None and self.prefix is not None and reused < snapshot_at < len(ids):
            snap = snapshot_at - reused          # a chunk boundary is put exactly there
        while len(rest) - done > 1:
            if stop is not None and stop():
                raise PrefillCancelled()
            n = min(self.chunk, len(rest) - 1 - done)
            if snap is not None and done < snap:
                n = min(n, snap - done)
            t0 = time.perf_counter()
            rt.begin_chunk(pos, n)
            self.model(mx.array([rest[done:done + n]]), cache=cache)
            mx.eval(_cache_arrays(cache))
            chunk_seconds.append(time.perf_counter() - t0)
            done += n
            pos += n
            if snap is not None and done == snap:
                self.prefix.insert_cache(KEY, ids[:snapshot_at], copy.deepcopy(cache))
        if stop is not None and stop():
            raise PrefillCancelled()
        rt.begin_token(pos)
        logits = self.model(mx.array([[rest[-1]]]), cache=cache)
        rt.end_token()
        mx.eval(logits)
        seconds = time.perf_counter() - started
        new = len(rest)
        stats = {"prompt_tokens": len(ids), "reused_tokens": reused, "prefilled_tokens": new,
                 "prefill_seconds": seconds, "prefill_tok_s": new / seconds if seconds > 0 else None,
                 "chunk": self.chunk, "chunk_seconds": chunk_seconds}
        return cache, logits, stats

    # ----- generate --------------------------------------------------------------
    def generate(self, ids, max_new, temp=0.0, seed=0, on_token=None, keep=True,
                 sampler=None, stop=None, snapshot_at=None):
        """sampler (milestone 4): an mlx-lm sampler on log-probabilities, used instead of temp.
        stop: called after each token has been through the model; True ends the reply there,
        so the stored cache still covers every token returned."""
        try:
            cache, logits, stats = self.prefill(ids, snapshot_at=snapshot_at, stop=stop)
        except PrefillCancelled:
            if hasattr(self.rt, "end_request"):
                self.rt.end_request()
            return [], {"prompt_tokens": len(ids), "reused_tokens": 0, "prefilled_tokens": 0,
                        "prefill_seconds": 0.0, "prefill_tok_s": None, "chunk": self.chunk,
                        "chunk_seconds": [], "gen_seconds": 0.0, "decode_tok_s": 0.0,
                        "time_to_first_token": 0.0, "stopped": True}
        key = mx.random.key(seed)
        out, pos = [], len(ids)
        started = time.perf_counter()
        first_token_s = None
        stats["stopped"] = False
        for _ in range(max_new):
            if sampler is not None:
                lp = logits[0, -1] - mx.logsumexp(logits[0, -1])
                token = int(sampler(lp[None]).item())
            elif temp > 0:
                key, sub = mx.random.split(key)
                token = int(mx.random.categorical(logits[0, -1] / temp, key=sub).item())
            else:
                token = int(mx.argmax(logits[0, -1]).item())
            if first_token_s is None:
                first_token_s = stats["prefill_seconds"] + time.perf_counter() - started
            if token in self.eos:
                break
            out.append(token)
            if on_token:
                on_token(out)
            self.rt.begin_token(pos)
            logits = self.model(mx.array([[token]]), cache=cache)
            self.rt.end_token()
            pos += 1
            if stop is not None and stop():
                stats["stopped"] = True
                break
        mx.eval(logits)
        gen_s = time.perf_counter() - started
        if hasattr(self.rt, "end_request"):
            self.rt.end_request()                 # closes the last token's timing; pool check
        if keep and self.prefix is not None:
            # every token in ids + out has been through the model, so the cache covers them all
            self.prefix.insert_cache(KEY, list(map(int, ids)) + out, cache)
        stats.update({"gen_seconds": gen_s, "decode_tok_s": len(out) / gen_s if gen_s > 0 else None,
                      "time_to_first_token": first_token_s})
        return out, stats
