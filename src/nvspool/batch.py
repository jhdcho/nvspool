"""Continuous (concurrent) batching scheduler for nvspool serve / app.

Prefill-one, decode-many architecture:
  - Incoming chat requests matching the active (model, strategy) are prefilled one at a
    time via LayerMajorSession (preserving 500-800 tok/s prefill and LRUPromptCache reuse),
    emit their first token immediately, and merge into the active decode batch.
  - Decode runs one batched forward pass [B, 1] per step with independent per-slot
    sampling, detokenization, stop strings, reasoning/tool parsing, SSE streaming, and
    mid-flight client cancellation (filter_batch_cache).
  - Admission is gated by effective_max_batch (exact auto-capped at 2; small caps bounded
    by pool slots) and live KV + left-padding waste budgets (default max_pad_waste_mb=512).
  - Model switches, strategy changes, /v1/models/unload, and web-search requests cleanly
    drain the active batch before running (preserving strict unload-before-load).
"""

import copy
import math
import time

import mlx.core as mx

from nvspool.batch_cache import (
    batch_cache_bytes,
    batch_padding_waste_bytes,
    eval_cache,
    extend_batch_cache,
    extract_single_cache,
    filter_batch_cache,
    to_batch_cache,
)
from nvspool.chat import (
    drop_tool_headers,
    extract_reasoning_blocks,
    split_tool_blocks,
    strip_markers,
)
from nvspool.policy import parse_strategy
from nvspool.session import KEY as PREFIX_KEY, PrefillCancelled, eos_ids
from nvspool.sysmem import rusage


DEFAULT_MAX_BATCH = 4
DEFAULT_MAX_PAD_WASTE_MB = 512.0
DEFAULT_KV_BUDGET_MB = 2048.0
DEFAULT_DECODE_BURST = 8
DEFAULT_PREFILL_SLICE = 2048
DEFAULT_QUICK_PROMPT_MAX = 512


def cap_for_batch(base_cap, max_batch, experts=None, host_gb=None):
    """Logarithmic pool-cap bump when concurrent batching is enabled without a pinned tier.

    For base_cap=71 on hosts with >= 24 GiB RAM:
      max_batch=1 -> 71
      max_batch=2 -> 95  (+24 slots, ~+1.6 GB)
      max_batch=4 -> 119 (+48 slots, ~+3.3 GB)

    On <= 16 GiB hosts (or when base_cap is a per-layer dict), returns base_cap unchanged.
    """
    if max_batch is None or int(max_batch) <= 1:
        return base_cap
    if not isinstance(base_cap, int):
        return base_cap
    if host_gb is not None and float(host_gb) < 24.0:
        return base_cap
    delta = int(round(base_cap * 0.34 * math.log2(int(max_batch))))
    bumped = base_cap + max(delta, 0)
    if experts is not None:
        bumped = min(bumped, int(experts))
    return bumped


def effective_max_batch(requested, strategy, cap, picks):
    """Compute the safe upper bound on concurrent decode slots for (strategy, cap)."""
    req = max(1, int(requested or 1))
    if req <= 1:
        return 1
    kind, r = parse_strategy(strategy, picks)
    # Phase 2 proved exact B=4 adds only ~3% over B=2 while doubling per-user latency.
    if kind == "exact":
        req = min(req, 2)
    min_cap = min(cap.values()) if isinstance(cap, dict) else int(cap)
    k_fetch = picks if kind in ("exact", "fill") else r
    slot_cap = max(1, min_cap // max(2 * int(k_fetch), 1))
    return max(1, min(req, slot_cap))


def estimate_kv_bytes_per_token(model):
    """Estimate growing bf16 KV cache bytes per token from model.args (fallback 64 KiB)."""
    args = getattr(model, "args", None)
    if args is None:
        return 65536
    tc = getattr(args, "text_config", None) or args
    if isinstance(tc, dict):
        get = tc.get
    else:
        get = lambda k, d=None: getattr(tc, k, d)
    n_layers = int(get("num_hidden_layers") or 0)
    if n_layers <= 0:
        return 65536
    kv_lora = get("kv_lora_rank")
    if kv_lora:
        qk_rope = int(get("qk_rope_head_dim") or 0)
        return n_layers * (int(kv_lora) + qk_rope) * 2
    lt = get("layer_types") or []
    if lt:
        full_attn = sum(1 for x in lt if "full" in str(x) or str(x) == "attention")
        sliding = sum(1 for x in lt if "sliding" in str(x))
    else:
        interval = get("full_attention_interval")
        if interval:
            full_attn = n_layers // int(interval)
            sliding = 0
        else:
            full_attn = n_layers
            sliding = 0
    if sliding > 0:
        n_kv = int(get("num_global_key_value_heads") or get("num_key_value_heads") or 2)
        hdim = int(get("global_head_dim") or get("head_dim") or 128)
    else:
        n_kv = int(get("num_key_value_heads") or 2)
        hdim = int(get("head_dim") or 128)
    return max(full_attn, 1) * 2 * n_kv * hdim * 2


def _clone_detokenizer(tok):
    """Create an independent streaming detokenizer instance for one batch slot."""
    detok_cls = getattr(tok, "_detokenizer_class", None)
    base = getattr(tok, "detokenizer", None)
    if base is not None:
        try:
            d = copy.copy(base)
            d.reset()
            return d
        except Exception:
            pass
    if detok_cls is not None:
        d = detok_cls(tok)
        d.reset()
        return d
    return None


class _BatchSlot:
    """Per-request state for one active slot inside a continuous decode batch."""

    def __init__(self, engine, job, ids, snap, think, open_think, max_new,
                 sampler, temperature, seed, stop_strings, prefill_stats,
                 first_tok, eos):
        self.engine = engine
        self.job = job
        self.ids = ids
        self.snap = snap
        self.think = think
        self.open_think = open_think
        self.max_new = max_new
        self.sampler = sampler
        self.temperature = float(temperature or 0.0)
        self.rng_key = mx.random.key(int(seed or 0))
        self.stop_strings = [s for s in (stop_strings or []) if s]
        self.prefill_stats = prefill_stats
        self.eos = eos

        self.detok = _clone_detokenizer(engine.tok)
        self.out = []
        self.last_tok = first_tok
        self.sent = ""
        self.sent_reasoning = ""
        self.hit_stop = False
        self.stopped_early = False
        self.done = False
        self.started_gen = time.perf_counter()
        self.first_token_s = prefill_stats["prefill_seconds"]
        self.seq_len = len(ids)

        # Process the first token emitted by prefill immediately
        if first_tok in eos:
            self.done = True
        else:
            self.push_token(first_tok)
            if len(self.out) >= self.max_new or self.hit_stop or self.job.cancel.is_set():
                if self.hit_stop or self.job.cancel.is_set():
                    self.stopped_early = True
                self.done = True

    def _raw_text(self):
        if self.detok is not None:
            return self.detok.text
        return self.engine.tok.decode(self.out)

    def _text_now(self, final=False):
        eng = self.engine
        t = self._raw_text()
        if self.stop_strings:
            cut = [t.find(s) for s in self.stop_strings if s in t]
            if cut:
                t, self.hit_stop = t[: min(cut)], True
        fin = final or self.hit_stop
        shown = t
        if self.stop_strings and not fin:
            hold = max(
                (n for s in self.stop_strings for n in range(min(len(s) - 1, len(t)), 0, -1)
                 if s.startswith(t[-n:])),
                default=0,
            )
            shown = t[: len(t) - hold]
        if eng.inkling_tools:
            shown = drop_tool_headers(shown, final=fin)
        start, end = eng.tool_start, eng.tool_end
        vis, calls, open_ = split_tool_blocks(shown, start, end, final=fin) if start else (shown, [], False)
        if self.open_think and not vis.startswith(self.open_think):
            vis = self.open_think + vis
        thoughts = []
        for hs, he in eng.hidden:
            vis, chunks, _ = extract_reasoning_blocks(vis, hs, he, final=fin)
            if chunks:
                thoughts.extend(chunks)
        vis = strip_markers(vis, eng.strip_markers, final=fin)
        reasoning = "".join(thoughts)
        if reasoning:
            vis = vis.lstrip("\r\n")
        return vis, reasoning, calls, open_, t

    def push_token(self, tok_id):
        self.out.append(int(tok_id))
        self.last_tok = int(tok_id)
        self.seq_len += 1
        if self.detok is not None:
            self.detok.add_token(int(tok_id))
        vis, reasoning, _, _, _ = self._text_now(final=False)
        if len(reasoning) > len(self.sent_reasoning) and reasoning.startswith(self.sent_reasoning):
            self.job.emit(("reasoning", reasoning[len(self.sent_reasoning):]))
            self.sent_reasoning = reasoning
        if len(vis) > len(self.sent) and vis.startswith(self.sent):
            self.job.emit(("text", vis[len(self.sent):]))
            self.sent = vis

    def sample_next(self, logits_1d):
        if self.sampler is not None:
            lp = logits_1d - mx.logsumexp(logits_1d)
            return int(self.sampler(lp[None]).item())
        if self.temperature > 0:
            self.rng_key, sub = mx.random.split(self.rng_key)
            return int(mx.random.categorical(logits_1d / self.temperature, key=sub).item())
        return int(mx.argmax(logits_1d).item())

    def finish(self, single_cache=None, batch_peak=1):
        if self.detok is not None:
            self.detok.finalize()
        content, reasoning, raw_calls, _, raw = self._text_now(final=True)
        if len(reasoning) > len(self.sent_reasoning) and reasoning.startswith(self.sent_reasoning):
            self.job.emit(("reasoning", reasoning[len(self.sent_reasoning):]))
            self.sent_reasoning = reasoning
        if len(content) > len(self.sent) and content.startswith(self.sent):
            self.job.emit(("text", content[len(self.sent):]))
            self.sent = content

        eng = self.engine
        gen_s = max(time.perf_counter() - self.started_gen, 1e-6)
        cancelled = self.job.cancel.is_set()
        if raw_calls:
            finish_reason = "tool_calls"
        elif len(self.out) >= self.max_new and not self.stopped_early and not cancelled:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        if (single_cache is not None and not cancelled and not self.hit_stop
                and eng.session.prefix is not None):
            try:
                eng.session.prefix.insert_cache(PREFIX_KEY, list(map(int, self.ids)) + self.out, single_cache)
            except Exception:
                pass

        fp = rusage()
        eng.requests += 1
        st = self.prefill_stats
        last = {
            "model": f"{eng.p.name}:{eng.strategy}",
            "strategy": eng.strategy,
            "cap": eng.p.cap,
            "path": eng.p.path,
            "finished": time.time(),
            "finish_reason": finish_reason,
            "cancelled": cancelled,
            "thinking": self.think,
            "prompt_tokens": len(self.ids),
            "reused_tokens": st["reused_tokens"],
            "prefilled_tokens": st["prefilled_tokens"],
            "completion_tokens": len(self.out),
            "prefill_seconds": st["prefill_seconds"],
            "prefill_tok_s": st["prefill_tok_s"],
            "time_to_first_token": self.first_token_s,
            "decode_tok_s": len(self.out) / gen_s if self.out else 0.0,
            "batch_peak": int(batch_peak),
            "phys_footprint_gb": fp["phys_footprint"] / 1e9,
            "peak_phys_footprint_gb": fp["peak_phys_footprint"] / 1e9,
            "mx_active_gb": mx.get_active_memory() / 1e9,
            "prefix_cache_gb": (eng.session.prefix.nbytes / 1e9) if eng.session.prefix is not None else 0.0,
        }
        eng.last = last
        result = {
            "ids": self.out,
            "raw_text": raw,
            "content": content,
            "reasoning": reasoning,
            "tool_texts": raw_calls,
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": len(self.ids),
                "completion_tokens": len(self.out),
                "total_tokens": len(self.ids) + len(self.out),
            },
            "stats": last,
        }
        self.job.emit(("result", result))


class BatchRunner:
    """Runs continuous batched decode on the worker thread for compatible chat jobs.

    Scheduling policy:
      - Paced decode-first admission: admit at most one new prefill/slice per
        `decode_burst` decode steps so active streams never freeze waiting for a
        queue of prefills to all finish back-to-back.
      - Resumable sliced prefill: prompts longer than `prefill_slice` (2,048 tok)
        arriving while other chats decode advance one slice per pacing cycle with
        live % status updates, keeping worst-case decode stalls bounded (~2.5s).
      - Quick-prompt fast-track: prompts <= `quick_prompt_max` (512 tok) before any
        model/strategy barrier can join ahead of a multi-slice long prompt.
    """

    def __init__(self, max_batch=DEFAULT_MAX_BATCH, kv_budget_mb=DEFAULT_KV_BUDGET_MB,
                 max_pad_waste_mb=DEFAULT_MAX_PAD_WASTE_MB,
                 decode_burst=DEFAULT_DECODE_BURST,
                 prefill_slice=DEFAULT_PREFILL_SLICE,
                 quick_prompt_max=DEFAULT_QUICK_PROMPT_MAX):
        self.max_batch = max(1, int(max_batch or 1))
        self.kv_budget_mb = float(kv_budget_mb)
        self.max_pad_waste_mb = float(max_pad_waste_mb)
        self.decode_burst = max(1, int(decode_burst))
        self.prefill_slice = max(1, int(prefill_slice))
        self.quick_prompt_max = max(0, int(quick_prompt_max))
        self.active_batch = 0
        self.peak_batch = 0
        self.last_agg_tok_s = 0.0
        self.last_kv_mb = 0.0
        self.last_pad_waste_mb = 0.0

    def is_batchable_job(self, job):
        return (
            self.max_batch > 1
            and job is not None
            and job.kind == "chat"
            and not bool(job.args.get("_web", False))
        )

    def _same_batch_target(self, engine, job):
        if not self.is_batchable_job(job):
            return False
        target = job.args.get("_target_model")
        if target and target != engine.p.name:
            return False
        strat = job.args.get("strategy")
        if strat and strat != engine.strategy:
            return False
        return True

    def _can_admit_memory(self, active_slots, new_len, kv_bpt):
        if not active_slots:
            return True
        lens = [s.seq_len for s in active_slots] + [int(new_len)]
        max_len = max(lens)
        proj_total_mb = (len(lens) * max_len * kv_bpt) / (2**20)
        proj_pad_mb = (sum(max_len - L for L in lens) * kv_bpt) / (2**20)
        if proj_total_mb > self.kv_budget_mb:
            return False
        if proj_pad_mb > self.max_pad_waste_mb:
            return False
        return True

    def _prepare_job(self, engine, job):
        args = job.args
        think, eff = engine._resolve_thinking(args.get("thinking"), args.get("reasoning_effort"))
        ids, snap = engine.render(
            args["messages"], args.get("tools"), thinking=think, reasoning_effort=eff
        )
        open_think = engine._prompt_open_think(ids, think)
        room = engine.p.context - len(ids)
        if room <= 0:
            raise ValueError(f"prompt is {len(ids)} tokens; the context limit is {engine.p.context}")
        max_new = min(args.get("max_tokens") or room, room)
        temp = float(args.get("temperature") or 0.0)
        top_p = float(args.get("top_p") or 1.0)
        sampler = None
        if temp > 0:
            from mlx_lm.sample_utils import make_sampler
            sampler = make_sampler(temp=temp, top_p=top_p)
        return ids, snap, think, open_think, max_new, sampler, temp, int(args.get("seed") or 0), args.get("stop_strings")

    def run(self, engine, initial_job, peek_next, pop_next,
            snapshot_prefix=None, remove_job=None, on_tick=None):
        """Execute initial_job and continuously admit compatible queued jobs until drained.

        peek_next() -> next Job or None (non-blocking)
        pop_next()  -> pops that next Job (non-blocking)
        snapshot_prefix(is_compat) -> contiguous compatible jobs before first barrier
        remove_job(job) -> removes specific job from queue if still present
        """
        from nvspool.serve import DONE

        rt = engine.rt
        eos = eos_ids(engine.tok)
        kv_bpt = estimate_kv_bytes_per_token(rt.model)
        eff_max = effective_max_batch(
            self.max_batch, engine.strategy, rt.policy._caps, rt.policy.picks
        )

        active = []
        bcache = None
        prefill_slot = None   # {"job": Job, "prepared": tuple, "state": PrefillState}
        peak_in_run = 0
        step_idx = 0
        steps_since_admit = 0

        def get_prepared(job):
            prep = getattr(job, "_prepared", None)
            if prep is None:
                prep = self._prepare_job(engine, job)
                job._prepared = prep
            return prep

        def promote_prefilled(job, prepared, c_one, logits_one, pstats):
            nonlocal bcache, peak_in_run
            ids, snap, think, open_think, max_new, sampler, temp, seed, stop_strings = prepared
            eval_cache(c_one)
            mx.eval(logits_one)
            if sampler is not None:
                mx.random.seed(seed)
                lp = logits_one[0, -1] - mx.logsumexp(logits_one[0, -1])
                first_tok = int(sampler(lp[None]).item())
            elif temp > 0:
                first_tok = int(mx.random.categorical(logits_one[0, -1] / temp, key=mx.random.key(seed)).item())
            else:
                first_tok = int(mx.argmax(logits_one[0, -1]).item())

            slot = _BatchSlot(
                engine, job, ids, snap, think, open_think, max_new,
                sampler, temp, seed, stop_strings, pstats, first_tok, eos,
            )
            if slot.done:
                slot.finish(single_cache=c_one, batch_peak=max(peak_in_run, 1))
                job.emit(DONE)
                return False

            if bcache is None:
                bcache = to_batch_cache(c_one)
            else:
                extend_batch_cache(bcache, c_one)
            eval_cache(bcache)
            active.append(slot)
            peak_in_run = max(peak_in_run, len(active))
            self.active_batch = len(active)
            self.peak_batch = max(self.peak_batch, len(active))
            return True

        def advance_prefill_entry(entry, slice_tokens):
            """Advance an in-progress PrefillState by one slice (or all if slice_tokens is None).

            Returns ("promoted" | "sliced" | "done" | "cancelled").
            """
            job = entry["job"]
            if job.cancel.is_set():
                job.emit(DONE)
                return "cancelled"
            st = entry["state"]
            try:
                res = st.advance(slice_tokens=slice_tokens, stop=job.cancel.is_set)
            except PrefillCancelled:
                job.emit(DONE)
                return "cancelled"
            except Exception as exc:
                job.emit(("error", exc))
                job.emit(DONE)
                return "done"
            if res is None:
                done_tok = st.prefilled_tokens
                tot_tok = st.total_tokens
                pct = int(round(100.0 * done_tok / max(tot_tok, 1)))
                job.emit(("status", {
                    "stage": "prefill",
                    "detail": f"Prefilling {done_tok:,} / {tot_tok:,} tokens ({pct}%)...",
                }))
                return "sliced"
            c_one, logits_one, pstats = res
            promoted = promote_prefilled(job, entry["prepared"], c_one, logits_one, pstats)
            return "promoted" if promoted else "done"

        def start_and_advance_job(job, prepared=None, slice_tokens=None):
            """Start a job's prefill and advance one slice (or full if slice_tokens is None).

            Returns the entry dict if more slices remain (caller stores in prefill_slot), else None.
            """
            if job.cancel.is_set():
                job.emit(DONE)
                return None
            try:
                if prepared is None:
                    prepared = get_prepared(job)
                ids, snap = prepared[0], prepared[1]
                job.emit(("status", {"stage": "prefill", "detail": f"Prefilling {len(ids):,} tokens..."}))
                st = engine.session.start_prefill(ids, snapshot_at=snap)
            except Exception as exc:
                job.emit(("error", exc))
                job.emit(DONE)
                return None
            entry = {"job": job, "prepared": prepared, "state": st}
            outcome = advance_prefill_entry(entry, slice_tokens=slice_tokens)
            return entry if outcome == "sliced" else None

        def compatible_candidates():
            if snapshot_prefix is not None and remove_job is not None:
                return snapshot_prefix(lambda j: self._same_batch_target(engine, j))
            nxt = peek_next()
            if nxt is not None and self._same_batch_target(engine, nxt):
                return [nxt]
            return []

        def take_job(target):
            if remove_job is not None:
                return remove_job(target)
            if peek_next() is target:
                pop_next()
                return True
            return False

        def step_admission_once():
            """Perform at most ONE unit of prefill work (paced decode-first admission)."""
            nonlocal prefill_slot

            # Drop any already-cancelled head jobs cheaply without consuming our pacing budget
            while True:
                head = peek_next()
                if head is not None and head.cancel.is_set():
                    pop_next()
                    head.emit(DONE)
                else:
                    break

            # If nobody is decoding and a sliced prefill is in progress, finish it at full speed
            if not active and prefill_slot is not None:
                entry = prefill_slot
                prefill_slot = None
                advance_prefill_entry(entry, slice_tokens=None)
                return True

            if len(active) >= eff_max:
                return False

            # Gather compatible queued jobs before the first model/strategy/unload barrier
            cands = compatible_candidates()
            valid = []
            for j in cands:
                if j.cancel.is_set():
                    if take_job(j):
                        j.emit(DONE)
                    continue
                try:
                    prep = get_prepared(j)
                except Exception as exc:
                    if take_job(j):
                        j.emit(("error", exc))
                        j.emit(DONE)
                    continue
                valid.append((j, prep))

            # Rule 3 (Quick-prompt fast-track): let a short prompt (<= quick_prompt_max)
            # jump ahead of a waiting or in-progress multi-slice long prompt, provided it
            # fits the KV/padding gate and leaves room for any active prefill_slot.
            room_for_new = eff_max - len(active) - (1 if prefill_slot is not None else 0)
            if self.quick_prompt_max > 0 and room_for_new > 0 and valid:
                for j, prep in valid:
                    plen = len(prep[0])
                    if plen <= self.quick_prompt_max and self._can_admit_memory(active, plen, kv_bpt):
                        if take_job(j):
                            sl = self.prefill_slice if active else None
                            rem = start_and_advance_job(j, prepared=prep, slice_tokens=sl)
                            if rem is not None and prefill_slot is None:
                                prefill_slot = rem
                            return True

            # Rule 2 (Continue resumable sliced prefill): advance 1 slice (2,048 tok) then yield
            if prefill_slot is not None:
                sl = self.prefill_slice if active else None
                outcome = advance_prefill_entry(prefill_slot, slice_tokens=sl)
                if outcome != "sliced":
                    prefill_slot = None
                return True

            # Rule 1 (FIFO admission): start 1 compatible job that fits the KV/padding gate
            for j, prep in valid:
                plen = len(prep[0])
                if not self._can_admit_memory(active, plen, kv_bpt):
                    continue
                if take_job(j):
                    sl = self.prefill_slice if active else None
                    prefill_slot = start_and_advance_job(j, prepared=prep, slice_tokens=sl)
                    return True
            return False

        # Admit the initial job immediately (nobody is decoding yet -> full-speed prefill).
        # Do NOT greedily drain the queue before the first decode burst!
        start_and_advance_job(initial_job, slice_tokens=None)

        try:
            while active or prefill_slot is not None:
                # Immediately drop a cancelled in-progress prefill without waiting for decode_burst
                if prefill_slot is not None and prefill_slot["job"].cancel.is_set():
                    prefill_slot["job"].emit(DONE)
                    prefill_slot = None

                # If nothing is decoding yet (e.g. initial_job finished in 1 tok or was cancelled),
                # perform 1 admission/prefill step now.
                if not active:
                    if not step_admission_once():
                        break
                    steps_since_admit = 0
                    continue

                # Drop any clients that disconnected before this decode tick
                pre_keep = []
                pre_next = []
                for idx, s in enumerate(active):
                    if s.job.cancel.is_set():
                        single = extract_single_cache(bcache, idx) if bcache is not None else None
                        s.finish(single_cache=single, batch_peak=peak_in_run)
                        s.job.emit(DONE)
                    else:
                        pre_keep.append(idx)
                        pre_next.append(s)
                if not pre_next:
                    active = []
                    bcache = None
                    self.active_batch = 0
                    continue
                if len(pre_keep) < len(active):
                    filter_batch_cache(bcache, pre_keep)
                    eval_cache(bcache)
                    active = pre_next
                    self.active_batch = len(active)

                B = len(active)
                self.active_batch = B
                # Ensure Runtime sees reply mode (pos >= prompt_len)
                rt.prompt_len = 0
                t0 = time.perf_counter()
                rt.begin_token(step_idx, batch_size=B)
                inp = mx.array([[s.last_tok] for s in active])
                logits = rt.model(inp, cache=bcache)
                rt.end_token()
                mx.eval(logits)
                dt = max(time.perf_counter() - t0, 1e-6)
                self.last_agg_tok_s = B / dt
                step_idx += 1
                steps_since_admit += 1

                if step_idx % 8 == 1 and bcache is not None:
                    self.last_kv_mb = batch_cache_bytes(bcache) / (2**20)
                    self.last_pad_waste_mb = batch_padding_waste_bytes(bcache) / (2**20)

                keep_idx = []
                next_active = []
                for idx, s in enumerate(active):
                    if s.job.cancel.is_set():
                        s.stopped_early = True
                        s.done = True
                    else:
                        tok_id = s.sample_next(logits[idx, -1])
                        if tok_id in eos:
                            s.done = True
                        else:
                            s.push_token(tok_id)
                            if len(s.out) >= s.max_new or s.hit_stop or s.job.cancel.is_set():
                                if s.hit_stop or s.job.cancel.is_set():
                                    s.stopped_early = True
                                s.done = True
                    if s.done:
                        single = (
                            extract_single_cache(bcache, idx)
                            if (bcache is not None and not s.job.cancel.is_set() and not s.hit_stop)
                            else None
                        )
                        s.finish(single_cache=single, batch_peak=peak_in_run)
                        s.job.emit(DONE)
                    else:
                        keep_idx.append(idx)
                        next_active.append(s)

                if not next_active:
                    active = []
                    bcache = None
                elif len(keep_idx) < len(active):
                    filter_batch_cache(bcache, keep_idx)
                    eval_cache(bcache)
                    active = next_active
                else:
                    active = next_active

                self.active_batch = len(active)
                if on_tick is not None:
                    on_tick()

                # Paced admission: after `decode_burst` decode steps, run at most ONE
                # prefill / prefill slice so active chats keep streaming smoothly.
                # Only reset the counter when prefill work actually ran so idle-queue
                # staggered arrivals still join on the very next tick.
                if active and steps_since_admit >= self.decode_burst:
                    if step_admission_once():
                        steps_since_admit = 0
        finally:
            if prefill_slot is not None:
                try:
                    prefill_slot["job"].emit(("error", RuntimeError("batch prefill aborted")))
                    prefill_slot["job"].emit(DONE)
                except Exception:
                    pass
            # Fail-safe cleanup if an unexpected exception occurs mid-batch
            for s in active:
                try:
                    s.job.emit(("error", RuntimeError("batch decode aborted")))
                    s.job.emit(DONE)
                except Exception:
                    pass
            self.active_batch = 0
            try:
                rt.end_request()
            except Exception:
                pass
            if getattr(rt, "store", None) is not None and hasattr(rt.store, "ledger"):
                del rt.store.ledger[:]
