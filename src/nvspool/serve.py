"""OpenAI-compatible server with optional wrapper (lazy-load) mode and live model switching.

    python -m nvspool serve [model] [--port 11500] [--host 127.0.0.1] [--context T] [--models-dir DIR] [--lazy]
    python -m nvspool app   [model] [--port 11500] [--context T] [--models-dir DIR] [--lazy]
    python -m nvspool ps    [--port 11500]

Start with a designated model to preload it immediately (while still allowing live switching
to sibling models on disk), or omit the model / pass --lazy to open immediately at 0 GB MLX
RAM and load whichever model the user picks in the browser or via the API.

Endpoints:
  POST /v1/chat/completions   (streaming & non-streaming, tools, reasoning, optional web search)
  GET  /v1/models             (all locally ready model:strategy entries)
  POST /v1/models/load        (explicitly load or switch model / strategy)
  POST /v1/models/unload      (unload active model back to 0 GB MLX RAM)
  POST /v1/files/extract      (100%-offline local file text extraction; never persisted)
  GET  /v1/web/config         (opt-in web search status; never exposes API keys)
  POST /v1/web/config         (configure or disable opt-in BYO web search)
  GET  /stats                 (live RAM, tok/s, active/loading model, available models)
  GET  /                      (100%-offline baseline web chat UI)

One model in RAM, up to `--max-batch` concurrent decode requests (default 4; `exact`
auto-capped at 2; pass `--max-batch 1` for single-request mode): a single worker thread
owns all MLX state, prefilling arrivals one at a time via LayerMajorSession and batching
active decode streams. Switching models or strategies drains the active batch and strictly
unloads the previous model (closing ExpertStore and releasing path-C slot tensors) before
loading the next one.
"""

import argparse
import asyncio
import collections
import gc
import json
import queue
import sys
import threading
import time
import uuid
from pathlib import Path

DONE = object()


class _JobQueue:
    """Thread-safe FIFO queue supporting blocking get() and non-blocking peek()/pop_nowait()."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._dq = collections.deque()

    def put(self, item):
        with self._cond:
            self._dq.append(item)
            self._cond.notify()

    def get(self):
        with self._cond:
            while not self._dq:
                self._cond.wait()
            return self._dq.popleft()

    def peek(self):
        with self._lock:
            return self._dq[0] if self._dq else None

    def pop_nowait(self):
        with self._lock:
            return self._dq.popleft() if self._dq else None

    def snapshot_prefix(self, is_compatible):
        """Return contiguous compatible jobs at the head of the queue (stopping at the first barrier)."""
        with self._lock:
            out = []
            for j in self._dq:
                if not is_compatible(j):
                    break
                out.append(j)
            return out

    def remove_job(self, target):
        """Remove a specific job object if still present; returns True if removed."""
        with self._lock:
            for i, j in enumerate(self._dq):
                if j is target:
                    del self._dq[i]
                    return True
            return False

    def qsize(self):
        with self._lock:
            return len(self._dq)


class Job:
    def __init__(self, kind, args, loop):
        self.kind, self.args, self.loop = kind, args, loop
        self.events = asyncio.Queue()
        self.cancel = threading.Event()
        self.queued = time.time()

    def emit(self, item):
        try:
            self.loop.call_soon_threadsafe(self.events.put_nowait, item)
        except RuntimeError:
            pass


def _idle_status(started, context=None):
    from nvspool.sysmem import rusage
    fp = rusage()
    try:
        import mlx.core as mx
        mx_gb = mx.get_active_memory() / 1e9
    except Exception:
        mx_gb = 0.0
    return {
        "model": None, "name": None, "strategy": None, "ram_gb": None, "cap": None,
        "path": None, "context": context, "requests": 0, "uptime_s": time.time() - started,
        "phys_footprint_gb": fp["phys_footprint"] / 1e9,
        "peak_phys_footprint_gb": fp["peak_phys_footprint"] / 1e9,
        "mx_active_gb": mx_gb, "pool_experts": 0, "last_request": None,
    }


def _apply_context(eng, ctx):
    if ctx is None:
        return
    if hasattr(eng, "set_context"):
        eng.set_context(ctx)
    else:
        eng.p.context = ctx


class Worker(threading.Thread):
    """Owns the engine. All MLX work (loading, unloading, inference) happens only on this thread."""

    def __init__(self, make_engine=None, catalog=None, open_model=None, default_context=None,
                 max_batch=4, kv_budget_mb=2048.0, max_pad_waste_mb=512.0):
        super().__init__(daemon=True, name="runtime-worker")
        from nvspool.batch import BatchRunner
        self.make_engine = make_engine
        self.catalog = dict(catalog) if catalog else {}
        self.open_model = open_model
        self.default_context = default_context
        self.max_batch = max(1, int(max_batch or 1))
        self.batch_runner = BatchRunner(
            max_batch=self.max_batch,
            kv_budget_mb=kv_budget_mb,
            max_pad_waste_mb=max_pad_waste_mb,
        )
        self.jobs = _JobQueue()
        self.ready = threading.Event()
        self.engine = None
        self.error = None
        self.busy = False
        self.loading = None
        self.started = time.time()
        self.status_cache = _idle_status(self.started, default_context)

    def _register_loaded(self, eng):
        p = eng.p
        if p.name not in self.catalog:
            self.catalog[p.name] = {
                "name": p.name, "store": str(p.packed), "storage": "fast",
                "default_strategy": p.strategy, "strategies": list(getattr(p, "strategies", (p.strategy,))),
                "model_names": p.model_names(), "ram_gb": p.ram_gb,
                "tiers": sorted(getattr(p, "tiers", ())) if getattr(p, "tiers", None) else [],
                "size_gb": getattr(p, "size_gb", 0.0),
            }

    def _unload_current(self):
        if self.engine is not None:
            eng = self.engine
            self.engine = None
            if hasattr(eng, "close"):
                eng.close()
            else:
                gc.collect()
                try:
                    import mlx.core as mx
                    mx.clear_cache()
                except Exception:
                    pass
        self.status_cache = _idle_status(self.started, self.default_context)

    def _call_open_model(self, name, strategy=None, ram_gb=None, context=None):
        import inspect
        kw = {"strategy": strategy, "ram_gb": ram_gb}
        if context is not None:
            try:
                sig = inspect.signature(self.open_model)
                if "context" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    kw["context"] = context
            except (TypeError, ValueError):
                pass
        eng = self.open_model(name, **kw)
        if context is not None:
            _apply_context(eng, context)
        return eng

    def _load_model(self, name=None, strategy=None, ram_gb=None, context=None):
        from nvspool.profile import validate_context
        ctx = validate_context(context) if context is not None else None
        if ctx is not None:
            self.default_context = ctx
        if name is None:
            if self.engine is not None:
                _apply_context(self.engine, ctx)
                self.status_cache = self.engine.status()
            else:
                self.status_cache = _idle_status(self.started, self.default_context)
            return self.status()
        if (self.engine is not None and self.engine.p.name == name
                and (ram_gb is None or ram_gb == getattr(self.engine.p, "ram_gb", None))):
            if strategy and strategy != self.engine.strategy:
                self.engine.set_strategy(strategy)
            if ctx is not None:
                _apply_context(self.engine, ctx)
            self.status_cache = self.engine.status()
            return self.status()
        if self.open_model is None:
            raise ValueError(f"server cannot switch to {name!r}; restart with that model")
        self._unload_current()
        self.loading = name
        use_ctx = ctx if ctx is not None else self.default_context
        try:
            eng = self._call_open_model(name, strategy=strategy, ram_gb=ram_gb, context=use_ctx)
            self.engine = eng
            self._register_loaded(eng)
            self.status_cache = eng.status()
        except Exception:
            self.engine = None
            self.status_cache = _idle_status(self.started, self.default_context)
            raise
        finally:
            self.loading = None
        return self.status()

    def run(self):
        try:
            if self.make_engine is not None:
                self.engine = self.make_engine()
                if self.default_context is not None:
                    _apply_context(self.engine, self.default_context)
                self._register_loaded(self.engine)
                self.status_cache = self.engine.status()
            else:
                self.status_cache = _idle_status(self.started, self.default_context)
        except BaseException as e:        # reported by serve()
            self.error = e
            self.ready.set()
            return
        self.ready.set()
        while True:
            job = self.jobs.get()
            if job is None:
                return
            if job.cancel.is_set():       # the client left while this job waited in the queue
                job.emit(DONE)
                continue
            self.busy = True
            batched_handled = False
            try:
                if job.kind == "load":
                    job.emit(("result", self._load_model(**job.args)))
                elif job.kind == "unload":
                    self._unload_current()
                    job.emit(("result", self.status()))
                else:
                    args = dict(job.args)
                    target = args.pop("_target_model", None)
                    use_web = bool(args.pop("_web", False))
                    web_mode = args.pop("_web_mode", "quick")
                    web_config = args.pop("_web_config", None)
                    if target and (self.engine is None or self.engine.p.name != target):
                        self._load_model(target, strategy=args.get("strategy"))
                    if self.engine is None:
                        raise ValueError("no model loaded; select a model first")
                    can_batch = (
                        not use_web
                        and self.batch_runner.is_batchable_job(job)
                        and getattr(self.engine, "rt", None) is not None
                        and getattr(self.engine, "session", None) is not None
                    )
                    if can_batch:
                        strat = args.get("strategy")
                        if strat and strat != self.engine.strategy:
                            self.engine.set_strategy(strat)
                        batched_handled = True
                        def _refresh_status():
                            try:
                                self.status_cache = self.engine.status()
                            except Exception:
                                pass
                        self.batch_runner.run(
                            self.engine,
                            job,
                            peek_next=self.jobs.peek,
                            pop_next=self.jobs.pop_nowait,
                            snapshot_prefix=self.jobs.snapshot_prefix,
                            remove_job=self.jobs.remove_job,
                            on_tick=_refresh_status,
                        )
                    else:
                        args["on_text"] = lambda t: job.emit(("text", t))
                        args["on_reasoning"] = lambda t: job.emit(("reasoning", t))
                        args["stop"] = job.cancel.is_set
                        if use_web:
                            from nvspool.web import WebResearchPipeline, load_config
                            cfg = web_config if web_config is not None else load_config()
                            pipeline = WebResearchPipeline(self.engine.complete)
                            res = pipeline.run(
                                args["messages"], cfg,
                                mode=web_mode,
                                strategy=args.get("strategy"),
                                max_tokens=args.get("max_tokens"),
                                temperature=args.get("temperature", 0.0),
                                top_p=args.get("top_p", 1.0),
                                seed=args.get("seed", 0),
                                thinking=args.get("thinking"),
                                reasoning_effort=args.get("reasoning_effort"),
                                stop_strings=args.get("stop_strings"),
                                on_text=args["on_text"],
                                on_reasoning=args["on_reasoning"],
                                on_status=lambda s: job.emit(("status", s)),
                                on_sources=lambda s: job.emit(("sources", s)),
                                stop=args["stop"],
                            )
                            job.emit(("result", {
                                "content": res.content,
                                "reasoning": res.reasoning,
                                "tool_texts": [],
                                "finish_reason": res.finish_reason,
                                "usage": res.usage,
                                "stats": res.stats or {"model": f"{self.engine.p.name}:{self.engine.strategy}"},
                                "sources": [s.to_dict() for s in res.sources],
                                "queries": res.queries,
                            }))
                        else:
                            job.emit(("result", self.engine.complete(**args)))
            except Exception as e:
                if not batched_handled:
                    job.emit(("error", e))
            finally:
                self.busy = False
                try:
                    self.status_cache = (
                        self.engine.status() if self.engine is not None
                        else _idle_status(self.started, self.default_context)
                    )
                except Exception:
                    pass
                if not batched_handled:
                    job.emit(DONE)

    def submit(self, job):
        self.jobs.put(job)

    def available(self):
        if self.catalog:
            return dict(self.catalog)
        if self.engine is not None:
            p = self.engine.p
            return {p.name: {
                "name": p.name, "store": str(getattr(p, "packed", "")), "storage": "fast",
                "default_strategy": p.strategy, "strategies": list(getattr(p, "strategies", (p.strategy,))),
                "model_names": p.model_names(), "ram_gb": getattr(p, "ram_gb", None),
                "tiers": sorted(getattr(p, "tiers", ())) if getattr(p, "tiers", None) else [],
                "size_gb": getattr(p, "size_gb", 0.0),
            }}
        return {}

    def status(self):
        s = dict(self.status_cache)
        s["busy"] = self.busy
        s["queued"] = self.jobs.qsize()
        s["loading"] = self.loading
        s["available_models"] = list(self.available())
        s["can_switch"] = self.open_model is not None
        s["max_batch"] = self.max_batch
        s["active_batch"] = self.batch_runner.active_batch
        s["peak_batch"] = self.batch_runner.peak_batch
        s["batch_agg_tok_s"] = round(self.batch_runner.last_agg_tok_s, 2)
        s["kv_cache_mb"] = round(self.batch_runner.last_kv_mb, 1)
        s["padding_waste_mb"] = round(self.batch_runner.last_pad_waste_mb, 1)
        return s


def _error(status, message, kind="invalid_request_error"):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, "code": status}})


def _tool_calls(engine, texts, tools, streaming):
    if not texts:
        return []
    from mlx_lm.server import ToolCallFormatter
    parser = getattr(engine, "tool_parser", None) or engine.tok.tool_parser   # Inkling: the engine's own
    if parser is None:
        return []

    def lenient(text, tools):
        # mlx-lm converts each argument by the tool's schema type and raises on values that don't
        # fit (a shell command for a parameter typed ["string", "null"] goes to ast.literal_eval).
        # Raised inside a stream, that drops the connection. Fall back to plain string arguments.
        try:
            return parser(text, tools)
        except Exception:
            return parser(text, None)

    return ToolCallFormatter(lenient, tools, streaming)(list(texts))


def create_app(worker):
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, StreamingResponse

    from nvspool.chat import ImageContent
    from nvspool.profile import split_name

    app = FastAPI(title="nvspool")

    def engine():
        return worker.engine

    def avail():
        if hasattr(worker, "available"):
            return worker.available()
        e = engine()
        if e is None:
            return {}
        return {e.p.name: {
            "name": e.p.name, "default_strategy": e.p.strategy,
            "strategies": list(getattr(e.p, "strategies", (e.p.strategy,))),
            "model_names": e.p.model_names(),
            "ram_gb": getattr(e.p, "ram_gb", None),
            "tiers": sorted(getattr(e.p, "tiers", ())) if getattr(e.p, "tiers", None) else [],
            "storage": "fast",
        }}

    def all_model_ids(av):
        return [mid for info in av.values() for mid in info["model_names"]]

    @app.get("/v1/models")
    def models():
        e = engine()
        av = avail()
        now = int(getattr(e, "started", getattr(worker, "started", time.time())))
        loaded_name = e.p.name if e is not None else None
        active_id = f"{e.p.name}:{e.strategy}" if e is not None else None
        ordered = []
        if loaded_name and loaded_name in av:
            ordered.append(av[loaded_name])
        for name, info in av.items():
            if name != loaded_name:
                ordered.append(info)
        data = []
        for info in ordered:
            is_loaded = info["name"] == loaded_name
            for mid in info["model_names"]:
                _, tag = split_name(mid)
                data.append({
                    "id": mid, "object": "model", "created": now, "owned_by": "local",
                    "model_name": info["name"], "strategy": tag or info["default_strategy"],
                    "loaded": is_loaded, "active": mid == active_id,
                    "storage": info.get("storage", "fast"),
                    "ram_gb": info.get("ram_gb"), "tiers": info.get("tiers", []),
                })
        return {"object": "list", "data": data}

    @app.get("/stats")
    def stats():
        return worker.status()

    @app.post("/v1/models/load")
    async def load_model(request: Request):
        from nvspool.profile import validate_context
        try:
            body = await request.json()
        except Exception:
            return _error(400, "body is not JSON")
        context = body.get("context")
        if context is not None:
            try:
                context = validate_context(context)
            except ValueError as err:
                return _error(400, str(err))
        raw = body.get("model")
        if raw is None and context is not None:
            name, tag, ram_gb = None, None, None
        else:
            if not isinstance(raw, str) or not raw.strip():
                return _error(400, "model must be a non-empty string")
            try:
                name, tag = split_name(raw.strip())
            except ValueError as err:
                return _error(400, str(err))
            av = avail()
            if name not in av:
                have = ", ".join(all_model_ids(av)) or "(none)"
                return _error(404, f"model {raw!r} not found; have {have}", "not_found_error")
            info = av[name]
            if tag is not None and tag not in info["strategies"]:
                return _error(400, f"{name}: strategy {tag!r} not offered; use one of {', '.join(info['strategies'])}")
            ram_gb = body.get("ram_gb")
            if ram_gb is not None:
                if isinstance(ram_gb, bool) or not isinstance(ram_gb, int) or ram_gb <= 0:
                    return _error(400, "ram_gb must be a positive integer")
                if info.get("tiers") and ram_gb not in info["tiers"]:
                    return _error(400, f"{name}: no {ram_gb} GB tier (have {', '.join(f'{t} GB' for t in info['tiers'])})")
        job = Job("load", {"name": name, "strategy": tag, "ram_gb": ram_gb, "context": context}, asyncio.get_running_loop())
        worker.submit(job)
        result, failure = None, None
        while True:
            item = await job.events.get()
            if item is DONE:
                break
            if item[0] == "result":
                result = item[1]
            elif item[0] == "error":
                failure = item[1]
        if failure is not None:
            return _error(400 if isinstance(failure, ValueError) else 500, str(failure),
                          "invalid_request_error" if isinstance(failure, ValueError) else "server_error")
        return result

    @app.post("/v1/models/unload")
    async def unload_model():
        if getattr(worker, "open_model", None) is None:
            return _error(400, "unload requires a switchable server")
        job = Job("unload", {}, asyncio.get_running_loop())
        worker.submit(job)
        result, failure = None, None
        while True:
            item = await job.events.get()
            if item is DONE:
                break
            if item[0] == "result":
                result = item[1]
            elif item[0] == "error":
                failure = item[1]
        if failure is not None:
            return _error(500, str(failure), "server_error")
        return result

    @app.post("/v1/files/extract")
    async def extract_file(request: Request):
        try:
            body = await request.json()
        except Exception:
            return _error(400, "body is not JSON")
        filename = body.get("filename")
        content_b64 = body.get("content_base64")
        if not isinstance(filename, str) or not filename.strip():
            return _error(400, "filename must be a non-empty string")
        if not isinstance(content_b64, str) or not content_b64.strip():
            return _error(400, "content_base64 must be a non-empty string")
        max_chars = body.get("max_chars")
        if max_chars is not None and (isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0):
            return _error(400, "max_chars must be a positive integer")
        from nvspool.files import DEFAULT_MAX_CHARS, extract_base64
        try:
            return await asyncio.to_thread(
                extract_base64, filename, content_b64, max_chars=max_chars or DEFAULT_MAX_CHARS
            )
        except ValueError as err:
            return _error(400, str(err))

    @app.get("/v1/web/config")
    def get_web_config():
        from nvspool.web import public_config
        return public_config()

    @app.post("/v1/web/config")
    async def set_web_config(request: Request):
        try:
            body = await request.json()
        except Exception:
            return _error(400, "body is not JSON")
        if not isinstance(body, dict):
            return _error(400, "body must be a JSON object")
        from nvspool.web import public_config, save_config
        try:
            cfg = save_config(body.get("provider"), body.get("api_key"), body.get("searxng_url"))
        except ValueError as err:
            return _error(400, str(err))
        return public_config(cfg)

    @app.get("/", response_class=HTMLResponse)
    def index():
        from nvspool.webui import BASELINE_HTML
        return BASELINE_HTML

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
        except Exception:
            return _error(400, "body is not JSON")
        e = engine()
        av = avail()
        raw_model = body.get("model")
        if not raw_model:
            if e is None:
                return _error(400, "no model loaded; select a model or specify 'model'")
            name, tag = e.p.name, None
        else:
            if not isinstance(raw_model, str):
                return _error(400, "model must be a string")
            try:
                name, tag = split_name(raw_model)
            except ValueError as err:
                return _error(400, str(err))
        if name not in av:
            have = ", ".join(all_model_ids(av)) or "(none)"
            return _error(404, f"model {raw_model!r} not found; have {have}", "not_found_error")
        info = av[name]
        if (e is None or name != e.p.name) and getattr(worker, "open_model", None) is None:
            have = ", ".join(e.p.model_names()) if e is not None else "(none)"
            return _error(404, f"model {raw_model!r} not found; have {have}", "not_found_error")
        if tag is not None and tag not in info["strategies"]:
            return _error(400, f"{name}: strategy {tag!r} not offered; use one of {', '.join(info['strategies'])}")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _error(400, "messages must be a non-empty list")
        if (body.get("n") or 1) != 1:
            return _error(400, "n must be 1")
        tools = body.get("tools") or None
        if body.get("tool_choice") == "none":
            tools = None
        stop = body.get("stop")
        if isinstance(stop, str):
            stop = [stop]
        try:
            from nvspool.chat import normalize_messages
            normalize_messages(messages)          # reject images and bad parts before queueing
        except ImageContent as err:
            return _error(400, str(err))
        except ValueError as err:
            return _error(400, str(err))

        thinking = body.get("thinking")
        if thinking is not None and not isinstance(thinking, bool):
            return _error(400, "thinking must be a boolean")
        reasoning_effort = body.get("reasoning_effort")
        if reasoning_effort is not None:
            valid_efforts = ("off", "none", "minimal", "low", "medium", "high", "xhigh", "max")
            if not isinstance(reasoning_effort, str) or reasoning_effort.strip().lower() not in valid_efforts:
                return _error(400, f"reasoning_effort must be one of {', '.join(valid_efforts)}")
            reasoning_effort = reasoning_effort.strip().lower()
        use_web = body.get("web", False)
        if not isinstance(use_web, bool):
            return _error(400, "web must be a boolean")
        web_mode = body.get("web_mode", "quick")
        if web_mode not in ("quick", "deep"):
            return _error(400, "web_mode must be 'quick' or 'deep'")
        web_config = None
        if use_web:
            from nvspool.web import load_config
            web_config = load_config()
            if not web_config.configured:
                return _error(400, "web search is not configured; set NVSPOOL_WEB_PROVIDER or configure it in Web Setup")

        def _num(val, cast, default=None):
            if val is None:
                return default
            if isinstance(val, bool):
                raise ValueError("boolean is not a number")
            return cast(val)

        try:
            raw_mt = body["max_completion_tokens"] if body.get("max_completion_tokens") is not None else body.get("max_tokens")
            max_tokens = _num(raw_mt, int, None)
            temperature = _num(body.get("temperature"), float, 0.0)
            top_p = _num(body.get("top_p"), float, 1.0)
            seed = _num(body.get("seed"), int, 0)
        except (TypeError, ValueError):
            return _error(400, "max_tokens, temperature, top_p and seed must be numbers")
        if max_tokens is not None and max_tokens <= 0:
            return _error(400, "max_tokens must be a positive integer")
        if stop is not None and not (isinstance(stop, list) and all(isinstance(x, str) for x in stop)):
            return _error(400, "stop must be a string or a list of strings")
        default_strat = e.p.strategy if (e is not None and e.p.name == name) else info["default_strategy"]
        strat = tag or default_strat              # no tag: the profile default, not the last request's
        args = {"_target_model": name, "_web": use_web, "_web_mode": web_mode, "_web_config": web_config,
                "messages": messages, "tools": tools, "strategy": strat,
                "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p,
                "seed": seed, "stop_strings": stop,
                "thinking": thinking, "reasoning_effort": reasoning_effort}
        job = Job("chat", args, asyncio.get_running_loop())
        was_busy = worker.busy
        ahead = worker.jobs.qsize()
        worker.submit(job)
        if body.get("stream") and not use_web and (was_busy or ahead > 0):
            detail = f"Queued ({ahead + 1} ahead)..." if ahead > 0 else "Queued — waiting for active prefill/step..."
            job.emit(("status", {"stage": "queued", "detail": detail}))
        model = f"{name}:{strat}"
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())

        def _turn_stats(r):
            st = r.get("stats") or {}
            keys = ("model", "prefill_tok_s", "decode_tok_s", "prefilled_tokens",
                    "reused_tokens", "completion_tokens", "prefill_seconds")
            out_st = {k: st[k] for k in keys if k in st and st[k] is not None}
            if "model" not in out_st:
                out_st["model"] = model
            return out_st

        if not body.get("stream"):
            content, result, failure = [], None, None
            while True:
                item = await job.events.get()
                if item is DONE:
                    break
                if item[0] == "text":
                    content.append(item[1])
                elif item[0] == "result":
                    result = item[1]
                elif item[0] == "error":
                    failure = item[1]
            if failure is not None:
                return _error(400 if isinstance(failure, ValueError) else 500, str(failure),
                              "invalid_request_error" if isinstance(failure, ValueError) else "server_error")
            calls = _tool_calls(engine(), result["tool_texts"], tools, False)
            msg = {"role": "assistant", "content": result["content"] or (None if calls else "")}
            if result.get("reasoning"):
                msg["reasoning_content"] = result["reasoning"]
            if calls:
                msg["tool_calls"] = calls
            out = {"id": cid, "object": "chat.completion", "created": created, "model": result["stats"]["model"],
                   "choices": [{"index": 0, "message": msg, "finish_reason": result["finish_reason"]}],
                   "usage": result["usage"], "nvspool_stats": _turn_stats(result)}
            if result.get("sources"):
                out["nvspool_sources"] = result["sources"]
            if result.get("queries"):
                out["nvspool_queries"] = result["queries"]
            return out

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        def chunk(delta, finish=None, usage=None, choices=True, extra=None):
            d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else []}
            if usage is not None:
                d["usage"] = usage
            if extra:
                d.update(extra)
            return f"data: {json.dumps(d, ensure_ascii=False)}\n\n"

        async def events():
            yield chunk({"role": "assistant", "content": ""})
            try:
                while True:
                    if await request.is_disconnected():
                        job.cancel.set()
                    try:
                        item = await asyncio.wait_for(job.events.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    if item is DONE:
                        break
                    if item[0] == "text":
                        yield chunk({"content": item[1]})
                    elif item[0] == "reasoning":
                        yield chunk({"reasoning_content": item[1]})
                    elif item[0] == "status":
                        yield chunk({}, extra={"nvspool_status": item[1]})
                    elif item[0] == "sources":
                        yield chunk({}, extra={"nvspool_sources": item[1]})
                    elif item[0] == "error":
                        err = {"error": {"message": str(item[1]), "type": "server_error"}}
                        yield f"data: {json.dumps(err)}\n\n"
                    elif item[0] == "result":
                        r = item[1]
                        calls = _tool_calls(engine(), r["tool_texts"], tools, True)
                        if calls:
                            yield chunk({"tool_calls": calls})
                        yield chunk({}, r["finish_reason"], extra={"nvspool_stats": _turn_stats(r)})
                        if include_usage:
                            yield chunk(None, usage=r["usage"], choices=False)
                yield "data: [DONE]\n\n"
            finally:
                job.cancel.set()          # client gone: stop after the current token

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def serve(make_engine=None, host="127.0.0.1", port=11500, open_browser=False,
          catalog=None, open_model=None, default_context=None,
          max_batch=4, kv_budget_mb=2048.0, max_pad_waste_mb=512.0,
          cap_bump_note=""):
    import uvicorn
    worker = Worker(
        make_engine, catalog=catalog, open_model=open_model,
        default_context=default_context, max_batch=max_batch,
        kv_budget_mb=kv_budget_mb, max_pad_waste_mb=max_pad_waste_mb,
    )
    worker.start()
    if make_engine is not None:
        print("loading...", flush=True)
    worker.ready.wait()
    if worker.error is not None:
        raise worker.error
    e = worker.engine
    url = f"http://{host}:{port}"
    avail = worker.available()
    batch_note = (f"max-batch {max_batch} (exact capped at 2)" if max_batch > 1 else "max-batch 1")
    if e is not None:
        others = [n for n in avail if n != e.p.name]
        extra = f" (switchable: {', '.join(others)})" if others else ""
        cap_desc = f"cap {e.p.cap}{cap_bump_note}"
        print(f"serving {', '.join(e.p.model_names())} (default {e.p.name}:{e.strategy}, {cap_desc}, "
              f"{batch_note}, context {e.p.context}, path {e.p.path}) on {url}{extra}", flush=True)
    else:
        names = ", ".join(avail) if avail else "none found (run 'nvspool pull <model>' or pass '--models-dir')"
        ctx_note = f", context {default_context}" if default_context else ""
        print(f"wrapper mode on {url} — no model loaded yet ({batch_note}, available: {names}{ctx_note})", flush=True)
    print(f"baseline web app: {url}/", flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(0.6, lambda: webbrowser.open(f"{url}/")).start()
    uvicorn.run(create_app(worker), host=host, port=port, log_level="warning")


def ps(port=11500, host="127.0.0.1"):
    import urllib.request
    from nvspool.chat import format_stats
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/stats", timeout=5) as r:
            s = json.loads(r.read())
    except OSError as err:
        print(f"no nvspool server on {host}:{port} ({err})")
        return 1
    print(format_stats(s))
    print(f"busy {s.get('busy')}, active_batch {s.get('active_batch', 0)}/{s.get('max_batch', 1)}, queued {s.get('queued')}")
    return 0


def main(argv, open_browser=False):
    from nvspool import storage
    from nvspool.batch import DEFAULT_KV_BUDGET_MB, DEFAULT_MAX_BATCH, DEFAULT_MAX_PAD_WASTE_MB, cap_for_batch
    from nvspool.chat import open_engine
    from nvspool.profile import format_models_help, resolve, split_name, validate_context
    from nvspool.sysmem import host_ram_gb

    ap = argparse.ArgumentParser(
        prog="nvspool app" if open_browser else "nvspool serve",
        description=("Start the local NVSpool server and open the browser chat UI."
                     if open_browser else
                     "Start the local OpenAI-compatible server (also serves the web UI at /)."),
        epilog=format_models_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("model", nargs="?", default=None,
                    help="profile[:strategy] to preload at startup (omit to pick in the browser / API)")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=11500, help="bind port (default: 11500)")
    ap.add_argument("--cap", type=int, help="experts per layer kept in RAM, overriding --ram-gb")
    ap.add_argument("--ram-gb", type=int, help="memory tier from the profile's tiers table (e.g. 15, 10, 8, 6)")
    ap.add_argument("--context", type=int, help="context limit in tokens, prompt plus reply (default: 65536)")
    ap.add_argument("--path", help="expert execution path (A, B, or C; default: C)")
    ap.add_argument("--max-batch", type=int, default=DEFAULT_MAX_BATCH,
                    help=(f"max concurrent decode requests (default: {DEFAULT_MAX_BATCH}; exact auto-capped at 2; "
                          "on >=24 GB hosts without pinned --ram-gb/--cap, scales pool cap logarithmically; "
                          "pass 1 to disable batching)"))
    ap.add_argument("--kv-budget-mb", type=float, default=DEFAULT_KV_BUDGET_MB,
                    help=f"KV cache admission cap in MiB for concurrent batching (default: {int(DEFAULT_KV_BUDGET_MB)})")
    ap.add_argument("--max-pad-waste-mb", type=float, default=DEFAULT_MAX_PAD_WASTE_MB,
                    help=f"max BatchKVCache left-padding waste in MiB before deferring admission (default: {int(DEFAULT_MAX_PAD_WASTE_MB)})")
    ap.add_argument("--models-dir", action="append", default=[], metavar="DIR",
                    help="directory containing ready fast/shared model stores to expose for switching (repeatable)")
    ap.add_argument("--lazy", action="store_true",
                    help="start immediately without preloading a model; load on selection in the browser or API")
    storage.add_args(ap)
    a = ap.parse_args(argv)
    if a.max_batch < 1:
        ap.error(f"max-batch must be >= 1, got {a.max_batch}")
    if a.context is not None:
        try:
            validate_context(a.context)
        except ValueError as err:
            ap.error(str(err))

    host_gb = host_ram_gb()
    models_dirs = list(a.models_dir)
    if a.store_dir:
        models_dirs.append(str(Path(a.store_dir).expanduser().parent))
    if a.src and storage.kind(a.src):
        models_dirs.append(str(Path(a.src).expanduser().parent))

    overrides = {}
    initial_model = a.model if (a.model and not a.lazy) else None
    initial_store = None
    initial_base = None
    initial_cap = a.cap
    cap_bump_note = ""
    if initial_model is not None:
        initial_base, _ = split_name(initial_model)
        p0 = resolve(initial_model, cap=a.cap, path=a.path, ram_gb=a.ram_gb, context=a.context)
        if a.cap is None and a.ram_gb is None and a.max_batch > 1:
            bumped = cap_for_batch(p0.cap, a.max_batch, host_gb=host_gb)
            if bumped != p0.cap:
                initial_cap = bumped
                cap_bump_note = f" [base {p0.cap} + log-batch bump; pass --ram-gb/--cap to pin]"
        initial_store = storage.ensure(p0, a.storage, a.src, a.store_dir, a.side)
        overrides[initial_base] = initial_store
        models_dirs.append(str(Path(initial_store).expanduser().parent))
        print(f"serving {initial_store} ({storage.kind(initial_store)} copy)", flush=True)

    catalog = storage.discover_stores(models_dirs=models_dirs, storage=a.storage, overrides=overrides)

    def _open_model(name, strategy=None, ram_gb=None, context=None):
        entry = catalog.get(name)
        if entry is None:
            raise ValueError(f"model {name!r} is not installed locally")
        cap = a.cap if (a.cap is not None and name == initial_base) else None
        use_ram = ram_gb if ram_gb is not None else (a.ram_gb if a.ram_gb in entry["tiers"] else None)
        use_ctx = context if context is not None else a.context
        if cap is None and use_ram is None and a.max_batch > 1:
            p_sw = resolve(name, path=a.path, strategy=strategy, context=use_ctx)
            bumped = cap_for_batch(p_sw.cap, a.max_batch, host_gb=host_gb)
            if bumped != p_sw.cap:
                cap = bumped
        return open_engine(name, cap=cap, path=a.path, strategy=strategy, ram_gb=use_ram,
                           store=entry["store"], context=use_ctx)

    make_eng = (
        (lambda: open_engine(initial_model, initial_cap, a.path, ram_gb=a.ram_gb, store=initial_store, context=a.context))
        if initial_model is not None else None
    )
    serve(make_eng, a.host, a.port, open_browser=open_browser, catalog=catalog,
          open_model=_open_model, default_context=a.context,
          max_batch=a.max_batch, kv_budget_mb=a.kv_budget_mb,
          max_pad_waste_mb=a.max_pad_waste_mb, cap_bump_note=cap_bump_note)


def app_main(argv):
    main(argv, open_browser=True)


def ps_main(argv):
    ap = argparse.ArgumentParser(prog="nvspool ps")
    ap.add_argument("--port", type=int, default=11500)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    sys.exit(ps(a.port, a.host))
