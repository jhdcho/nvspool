"""OpenAI-compatible server.

    python -m solera serve [qwen36-35b] [--port 11500] [--host 127.0.0.1] [--cap N | --ram-gb G] [--path A]
    python -m solera ps [--port 11500]

Endpoints: POST /v1/chat/completions (streaming and not, tools and tool calls, usage),
GET /v1/models (one entry per strategy tag), GET /stats, GET / (a placeholder page).

A small FastAPI app rather than a subclass of mlx_lm/server.py: the runtime has to be
told where each prompt chunk and each decode token starts (begin_chunk / begin_token),
which mlx-lm's generation loop does not do. Tool-call formatting and message content
handling are mlx-lm's (ToolCallFormatter, the tokenizer's tool parser).

One model process, one request at a time (batch size 1): a single worker thread loads
the model and runs requests in arrival order; the rest wait in its queue. A streaming
client that disconnects stops its request after the current token.
"""

import argparse
import asyncio
import json
import queue
import sys
import threading
import time
import uuid

DONE = object()


class Job:
    def __init__(self, kind, args, loop):
        self.kind, self.args, self.loop = kind, args, loop
        self.events = asyncio.Queue()
        self.cancel = threading.Event()
        self.queued = time.time()

    def emit(self, item):
        self.loop.call_soon_threadsafe(self.events.put_nowait, item)


class Worker(threading.Thread):
    """Owns the engine. MLX work happens only on this thread."""

    def __init__(self, make_engine):
        super().__init__(daemon=True, name="runtime-worker")
        self.make_engine = make_engine
        self.jobs = queue.Queue()
        self.ready = threading.Event()
        self.engine = None
        self.error = None
        self.busy = False
        self.status_cache = {}

    def run(self):
        try:
            self.engine = self.make_engine()
            self.status_cache = self.engine.status()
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
            try:
                job.args["on_text"] = lambda t: job.emit(("text", t))
                job.args["stop"] = job.cancel.is_set
                job.emit(("result", self.engine.complete(**job.args)))
            except Exception as e:
                job.emit(("error", e))
            finally:
                self.busy = False
                try:
                    self.status_cache = self.engine.status()
                except Exception:
                    pass
                job.emit(DONE)

    def submit(self, job):
        self.jobs.put(job)

    def status(self):
        s = dict(self.status_cache)
        s["busy"] = self.busy
        s["queued"] = self.jobs.qsize()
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

    from solera.chat import ImageContent
    from solera.profile import STRATEGIES, split_name

    app = FastAPI(title="solera")

    def engine():
        return worker.engine

    @app.get("/v1/models")
    def models():
        e = engine()
        now = int(e.started)
        return {"object": "list", "data": [
            {"id": n, "object": "model", "created": now, "owned_by": "local"} for n in e.p.model_names()]}

    @app.get("/stats")
    def stats():
        return worker.status()

    @app.get("/", response_class=HTMLResponse)
    def index():
        from solera.webui import BASELINE_HTML
        return BASELINE_HTML

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
        except Exception:
            return _error(400, "body is not JSON")
        e = engine()
        try:
            name, tag = split_name(body.get("model") or e.p.name)
        except ValueError as err:
            return _error(400, str(err))
        if name != e.p.name:
            return _error(404, f"model {body.get('model')!r} not found; have {', '.join(e.p.model_names())}",
                          "not_found_error")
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
            from solera.chat import normalize_messages
            normalize_messages(messages)          # reject images and bad parts before queueing
        except ImageContent as err:
            return _error(400, str(err))
        except ValueError as err:
            return _error(400, str(err))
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
        args = {"messages": messages, "tools": tools, "strategy": tag or e.p.strategy,   # no tag: the profile default, not the last request's
                "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p,
                "seed": seed, "stop_strings": stop}
        job = Job("chat", args, asyncio.get_running_loop())
        worker.submit(job)
        model = f"{name}:{tag or e.p.strategy}"
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())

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
            calls = _tool_calls(e, result["tool_texts"], tools, False)
            msg = {"role": "assistant", "content": result["content"] or (None if calls else "")}
            if calls:
                msg["tool_calls"] = calls
            return {"id": cid, "object": "chat.completion", "created": created, "model": result["stats"]["model"],
                    "choices": [{"index": 0, "message": msg, "finish_reason": result["finish_reason"]}],
                    "usage": result["usage"]}

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        def chunk(delta, finish=None, usage=None, choices=True):
            d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else []}
            if usage is not None:
                d["usage"] = usage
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
                    elif item[0] == "error":
                        err = {"error": {"message": str(item[1]), "type": "server_error"}}
                        yield f"data: {json.dumps(err)}\n\n"
                    elif item[0] == "result":
                        r = item[1]
                        calls = _tool_calls(e, r["tool_texts"], tools, True)
                        if calls:
                            yield chunk({"tool_calls": calls})
                        yield chunk({}, r["finish_reason"])
                        if include_usage:
                            yield chunk(None, usage=r["usage"], choices=False)
                yield "data: [DONE]\n\n"
            finally:
                job.cancel.set()          # client gone: stop after the current token

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def serve(make_engine, host="127.0.0.1", port=11500, open_browser=False):
    import uvicorn
    worker = Worker(make_engine)
    worker.start()
    print("loading...", flush=True)
    worker.ready.wait()
    if worker.error is not None:
        raise worker.error
    e = worker.engine
    url = f"http://{host}:{port}"
    print(f"serving {', '.join(e.p.model_names())} (default {e.p.name}:{e.strategy}, cap {e.p.cap}, "
          f"path {e.p.path}) on {url}", flush=True)
    print(f"baseline web app: {url}/", flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(0.6, lambda: webbrowser.open(f"{url}/")).start()
    uvicorn.run(create_app(worker), host=host, port=port, log_level="warning")


def ps(port=11500, host="127.0.0.1"):
    import urllib.request
    from solera.chat import format_stats
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/stats", timeout=5) as r:
            s = json.loads(r.read())
    except OSError as err:
        print(f"no solera server on {host}:{port} ({err})")
        return 1
    print(format_stats(s))
    print(f"busy {s.get('busy')}, queued {s.get('queued')}")
    return 0


def main(argv, open_browser=False):
    ap = argparse.ArgumentParser(prog="solera app" if open_browser else "solera serve")
    ap.add_argument("model", nargs="?", default="qwen36-35b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11500)
    ap.add_argument("--cap", type=int)
    ap.add_argument("--ram-gb", type=int, help="memory tier from the profile's tiers table (e.g. 10, 8, 6)")
    ap.add_argument("--path")
    from solera import storage
    from solera.profile import resolve
    storage.add_args(ap)
    a = ap.parse_args(argv)
    store = storage.ensure(resolve(a.model, cap=a.cap, path=a.path, ram_gb=a.ram_gb), a.storage, a.src, a.store_dir, a.side)
    print(f"serving {store} ({storage.kind(store)} copy)", flush=True)
    from solera.chat import open_engine
    serve(lambda: open_engine(a.model, a.cap, a.path, ram_gb=a.ram_gb, store=store),
          a.host, a.port, open_browser=open_browser)


def app_main(argv):
    main(argv, open_browser=True)


def ps_main(argv):
    ap = argparse.ArgumentParser(prog="solera ps")
    ap.add_argument("--port", type=int, default=11500)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    sys.exit(ps(a.port, a.host))
