"""Unified single-server model switcher for ``nvspool app`` and ``nvspool serve``.

Runs ALL MLX model loading, unloading, and inference strictly on the main thread
(preserving MLX >= 0.32.5 ``Stream(gpu, 0)`` thread affinity across every backend),
while ``uvicorn.Server.run()`` serves the shared FastAPI/Web UI app on a daemon thread.

Supported live-switchable backends within one server process (at most ONE model in RAM):
  - ``standard``   : Standard NVSpool MoE engine (``qwen4-35b:top4/top6/top2/exact/fill71``,
                     ``qwen36-35b``, ``gemma4-26b``, ``glm47-flash``)
  - ``qwen4_fast`` : Accelerated ``Qwen4-35B-A3B`` engine (``qwen4-35b:turbo``, ``:top4fast``,
                     ``:exactfast``, ``:exactfast-mtp``)
  - ``dense``      : Lossless 4-bit dense engine (``qwen38-27b:exact``)

Switching between models or backends strictly unloads the active engine, uninstalls any
attention monkey-patches, clears Metal caches, and collects garbage BEFORE loading the
next model so peak RAM never stacks two checkpoints.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
from typing import Any, Callable, Optional

import mlx.core as mx

from nvspool import serve as nvspool_serve
from nvspool import storage as nvspool_storage
from nvspool import sysmem
from nvspool.profile import (
    ACCELERATED_STRATEGIES,
    PROFILES,
    format_models_help,
    home,
    resolve,
    split_name,
    validate_context,
)

QWEN4_FAST_STRATEGIES = frozenset(ACCELERATED_STRATEGIES)
DENSE_PROFILE_NAME = "qwen38-27b"
_QWEN4_MTP_STRATEGIES = frozenset({"turbo", "exactfast-mtp"})


def backend_for(name: str, strategy: Optional[str] = None) -> str:
    """Return the runtime backend key ('standard' | 'qwen4_fast' | 'moe_turbo' | 'dense') for a model/strategy."""
    if name == DENSE_PROFILE_NAME:
        return "dense"
    if name == "qwen4-35b" and strategy in QWEN4_FAST_STRATEGIES:
        return "qwen4_fast"
    if strategy == "turbo":
        return "moe_turbo"
    return "standard"


def _is_valid_dense_store(path: Path) -> bool:
    """Return True if ``path`` is a valid lossless ``nvspool dense`` store directory."""
    man_path = path / "manifest.json"
    if not (
        man_path.is_file()
        and (path / "core.safetensors").is_file()
        and (path / "embed.bin").is_file()
    ):
        return False
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    qmap = man.get("quantization_map") or {}
    if isinstance(qmap, dict):
        for spec in qmap.values():
            if isinstance(spec, dict) and spec.get("wrapper", "none") not in ("none", "", None):
                return False
    return True


def _has_qwen4_mtp_sidecar(store_dir: Path, mtp_weights_override: Optional[str] = None) -> Optional[Path]:
    """Locate ``mtp_q4.safetensors`` (or explicit override) for a ``qwen4-35b`` store."""
    if mtp_weights_override:
        p = Path(mtp_weights_override).expanduser()
        if p.is_file() or (p.is_dir() and (p / "mtp_q4.safetensors").is_file()):
            return p
    for name in ("mtp_q4.safetensors", "mtp.safetensors"):
        cand = store_dir / name
        if cand.is_file():
            return cand
    return None


def _reset_attention_patches() -> None:
    """Restore stock ``scaled_dot_product_attention`` across all loaded attention patchers."""
    if "nvspool.attention" in sys.modules:
        try:
            sys.modules["nvspool.attention"].install(None)
        except Exception:
            pass
    if "nvspool.dense.blocked_qsdpa" in sys.modules:
        try:
            sys.modules["nvspool.dense.blocked_qsdpa"].uninstall()
        except Exception:
            pass
    if "nvspool.qwen4_fast.blocked_qsdpa" in sys.modules:
        try:
            sys.modules["nvspool.qwen4_fast.blocked_qsdpa"].uninstall()
        except Exception:
            pass


def discover_unified_catalog(
    *,
    models_dirs: Optional[list[str]] = None,
    storage: str = "fast",
    profiles: Path = PROFILES,
    overrides: Optional[dict[str, str]] = None,
    dense_store: Optional[str] = None,
    mtp_weights: Optional[str] = None,
) -> dict[str, dict[str, Any]]:
    """Discover all ready MoE, accelerated Qwen4, and lossless dense stores in one catalog."""
    overrides = dict(overrides or {})
    moe_overrides = {k: v for k, v in overrides.items() if k != DENSE_PROFILE_NAME}
    catalog = nvspool_storage.discover_stores(
        models_dirs=models_dirs,
        storage=storage,
        profiles=profiles,
        overrides=moe_overrides,
    )

    # Keep the primary dropdown concise: each model exposes its default mode plus :turbo
    # where accelerated mode is configured (and for qwen4-35b, when MTP sidecar is ready).
    # Every supported strategy remains in entry["strategies"] for the Custom... popover & API.
    for name, raw_entry in list(catalog.items()):
        entry = dict(raw_entry)
        std_strats = list(entry.get("strategies") or ())
        default_strat = entry.get("default_strategy") or (std_strats[0] if std_strats else "top4")
        try:
            prof = resolve(name, profiles=profiles)
            accel = tuple(getattr(prof, "accelerated_strategies", ()) or ())
        except SystemExit:
            accel = ()
        merged_strats = list(std_strats)
        primary_models = [f"{name}:{default_strat}"]
        if name != "qwen4-35b" and "turbo" in accel:
            if "turbo" not in merged_strats:
                merged_strats.append("turbo")
            if f"{name}:turbo" not in primary_models:
                primary_models.append(f"{name}:turbo")
        entry["strategies"] = merged_strats
        entry["model_names"] = primary_models
        entry["has_mtp"] = False
        catalog[name] = entry

    # Enrich qwen4-35b with accelerated presets; expose Default + :turbo in primary dropdown
    if "qwen4-35b" in catalog:
        entry = dict(catalog["qwen4-35b"])
        store_path = Path(entry["store"])
        mtp_path = _has_qwen4_mtp_sidecar(store_path, mtp_weights)
        std_strats = list(entry.get("strategies") or ())
        accel_strats = ["turbo", "top4fast", "exactfast", "exactfast-mtp"]
        merged_strats = list(std_strats)
        for s in accel_strats:
            if s not in merged_strats:
                merged_strats.append(s)

        default_strat = entry.get("default_strategy") or "top4"
        primary_order: list[str] = [default_strat]
        if mtp_path is not None and "turbo" not in primary_order:
            primary_order.append("turbo")

        entry["strategies"] = merged_strats
        entry["model_names"] = [f"qwen4-35b:{s}" for s in primary_order]
        entry["has_mtp"] = mtp_path is not None
        if mtp_path is not None:
            entry["mtp_weights"] = str(mtp_path)
        catalog["qwen4-35b"] = entry

    # Discover lossless dense store (qwen38-27b)
    dense_candidates: list[Path] = []
    explicit_dense = dense_store or overrides.get(DENSE_PROFILE_NAME)
    if explicit_dense:
        dense_candidates.append(Path(explicit_dense).expanduser())
    for raw in models_dirs or ():
        if raw:
            root = Path(raw).expanduser()
            dense_candidates.append(root / DENSE_PROFILE_NAME)
            if root.name == DENSE_PROFILE_NAME:
                dense_candidates.append(root)
    dense_candidates.append(home() / "models" / DENSE_PROFILE_NAME)

    seen_dense: set[str] = set()
    for cand in dense_candidates:
        key = str(cand)
        if key in seen_dense:
            continue
        seen_dense.add(key)
        if _is_valid_dense_store(cand):
            catalog[DENSE_PROFILE_NAME] = {
                "name": DENSE_PROFILE_NAME,
                "store": str(cand),
                "storage": "dense",
                "default_strategy": "exact",
                "strategies": ["exact"],
                "model_names": [f"{DENSE_PROFILE_NAME}:exact"],
                "ram_gb": 16,
                "tiers": [],
                "size_gb": 15.7,
                "has_mtp": (cand / "mtp.safetensors").is_file(),
            }
            break

    return catalog


class UnifiedMainThreadWorker:
    """``nvspool.serve.Worker``-compatible main-thread dispatcher spanning all 3 NVSpool runtimes."""

    def __init__(
        self,
        *,
        catalog: dict[str, dict[str, Any]],
        open_backend: Callable[..., tuple[Any, str]],
        default_context: Optional[int] = None,
        thinking_temp: float = 0.6,
        thinking_top_p: float = 0.95,
    ) -> None:
        self.catalog = dict(catalog)
        self._open_backend = open_backend
        self.open_model = self._load_model  # enables POST /v1/models/unload in serve.py
        self.default_context = default_context
        self.thinking_temp = float(thinking_temp)
        self.thinking_top_p = float(thinking_top_p)
        self.max_batch = 1
        job_queue_cls = getattr(nvspool_serve, "_JobQueue", queue.Queue)
        self.jobs = job_queue_cls()
        self.engine: Any = None
        self.backend_kind: Optional[str] = None
        self.busy = False
        self.loading: Optional[str] = None
        self.started = time.time()
        self._default_mlx_cache_limit = self._probe_default_cache_limit()
        self.status_cache = self._empty_status()

    @staticmethod
    def _probe_default_cache_limit() -> Optional[int]:
        try:
            prev = int(mx.set_cache_limit(256 * 1024 * 1024))
            mx.set_cache_limit(prev)
            return prev
        except Exception:
            return None

    def _empty_status(self) -> dict[str, Any]:
        try:
            ru = sysmem.rusage()
            fp_gb = round(float(ru["phys_footprint"]) / 1e9, 2)
            peak_gb = round(float(ru["peak_phys_footprint"]) / 1e9, 2)
        except Exception:
            fp_gb = 0.0
            peak_gb = 0.0
        mx_gb = round(mx.get_active_memory() / 1e9, 2)
        return {
            "model": None,
            "strategy": None,
            "cap": None,
            "ram_gb": None,
            "context": self.default_context,
            "path": None,
            "uptime_seconds": round(time.time() - self.started, 1),
            "requests": 0,
            "last_request": None,
            "mx_active_gb": mx_gb,
            "mlx_active_gb": mx_gb,
            "mlx_cache_gb": round(mx.get_cache_memory() / 1e9, 2),
            "phys_footprint_gb": fp_gb,
            "peak_phys_footprint_gb": peak_gb,
        }

    def submit(self, job: Any) -> None:
        self.jobs.put(job)

    def stop(self) -> None:
        """Signal ``serve_forever()`` to exit cleanly."""
        self.jobs.put(None)

    def available(self) -> dict[str, Any]:
        av: dict[str, Any] = {}
        for name, info in self.catalog.items():
            copied = dict(info)
            copied["model_names"] = list(info.get("model_names") or ())
            copied["strategies"] = list(info.get("strategies") or ())
            copied["tiers"] = list(info.get("tiers") or ())
            av[name] = copied
        e = self.engine
        if e is not None:
            active_mid = f"{e.p.name}:{e.strategy}"
            if e.p.name not in av:
                av[e.p.name] = {
                    "name": e.p.name,
                    "store": str(getattr(e.p, "packed", "")),
                    "storage": "dense" if self.backend_kind == "dense" else "fast",
                    "default_strategy": e.p.strategy,
                    "strategies": list(getattr(e.p, "strategies", (e.p.strategy,))),
                    "model_names": [active_mid],
                    "ram_gb": getattr(e.p, "ram_gb", None),
                    "tiers": sorted(getattr(e.p, "tiers", ())) if getattr(e.p, "tiers", None) else [],
                    "size_gb": getattr(e.p, "size_gb", 0.0),
                    "has_mtp": False,
                }
            elif active_mid not in av[e.p.name]["model_names"]:
                # Include any custom strategy currently loaded via Custom... popover or API
                av[e.p.name]["model_names"].append(active_mid)
        return av

    def status(self) -> dict[str, Any]:
        s = dict(self.status_cache)
        s["busy"] = self.busy
        s["queued"] = self.jobs.qsize()
        s["loading"] = self.loading
        s["available_models"] = list(self.available())
        s["can_switch"] = True
        s["max_batch"] = 1
        s["active_batch"] = 1 if self.busy else 0
        s["peak_batch"] = 1
        last = s.get("last_request")
        s["batch_agg_tok_s"] = (
            float(last["decode_tok_s"]) if isinstance(last, dict) and "decode_tok_s" in last else 0.0
        )
        s["kv_cache_mb"] = 0.0
        s["padding_waste_mb"] = 0.0
        return s

    def _refresh_status_cache(self) -> None:
        if self.engine is not None:
            try:
                self.status_cache = self.engine.status()
                return
            except Exception:
                pass
        self.status_cache = self._empty_status()

    def _unload(self) -> None:
        """Strictly unload the current model and restore clean Metal/attention state."""
        if self.engine is not None:
            try:
                self.engine.close()
            except Exception:
                pass
            self.engine = None
        self.backend_kind = None
        _reset_attention_patches()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        if self._default_mlx_cache_limit is not None:
            try:
                mx.set_cache_limit(self._default_mlx_cache_limit)
            except Exception:
                pass
        self._refresh_status_cache()

    def _apply_context(self, context: Optional[int]) -> None:
        if context is None or self.engine is None:
            return
        ctx = validate_context(context)
        if hasattr(self.engine, "set_context"):
            self.engine.set_context(ctx)
        else:
            self.engine.p.context = ctx

    def _load_model(
        self,
        name: Optional[str] = None,
        *,
        strategy: Optional[str] = None,
        ram_gb: Optional[int] = None,
        context: Optional[int] = None,
    ) -> dict[str, Any]:
        if name is None:
            if context is not None:
                if self.engine is None:
                    raise ValueError("no model loaded; select a model first")
                self._apply_context(context)
                self._refresh_status_cache()
            return self.status()

        entry = self.catalog.get(name)
        if entry is None:
            raise ValueError(f"model {name!r} is not installed locally")

        eff_strategy = strategy or entry["default_strategy"]
        if eff_strategy not in entry["strategies"]:
            raise ValueError(
                f"{name}: strategy {eff_strategy!r} not offered; use one of {', '.join(entry['strategies'])}"
            )
        target_backend = backend_for(name, eff_strategy)

        if ram_gb is not None and target_backend in ("dense", "qwen4_fast", "moe_turbo"):
            raise ValueError(
                f"{name}:{eff_strategy} uses a fixed memory configuration and does not support ram_gb={ram_gb}"
            )

        # In-place fast switch when the same model + backend is already resident
        canonical_strat = eff_strategy
        if target_backend == "qwen4_fast" and eff_strategy == "exactfast-mtp":
            canonical_strat = "turbo"
        if (
            self.engine is not None
            and self.engine.p.name == name
            and self.backend_kind == target_backend
            and (ram_gb is None or ram_gb == getattr(self.engine.p, "ram_gb", None))
        ):
            if canonical_strat != self.engine.strategy and hasattr(self.engine, "set_strategy"):
                self.loading = f"{name}:{canonical_strat}"
                try:
                    self.engine.set_strategy(canonical_strat)
                finally:
                    self.loading = None
            self._apply_context(context)
            self._refresh_status_cache()
            return self.status()

        # Cross-model or cross-backend switch: strictly unload before loading next engine
        self.loading = f"{name}:{eff_strategy}"
        try:
            self._unload()
            eng, kind = self._open_backend(
                name,
                strategy=eff_strategy,
                ram_gb=ram_gb,
                context=context if context is not None else self.default_context,
            )
            self.engine = eng
            self.backend_kind = kind
        finally:
            self.loading = None
        self._refresh_status_cache()
        return self.status()

    def load_initial(
        self,
        name: str,
        *,
        strategy: Optional[str] = None,
        ram_gb: Optional[int] = None,
        context: Optional[int] = None,
    ) -> dict[str, Any]:
        """Preload an initial model synchronously on the main thread before opening HTTP."""
        return self._load_model(name, strategy=strategy, ram_gb=ram_gb, context=context)

    def close(self) -> None:
        self._unload()

    def serve_forever(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return
            if job.cancel.is_set():
                job.emit(nvspool_serve.DONE)
                continue
            self.busy = True
            try:
                if job.kind == "load":
                    job.emit(("result", self._load_model(**job.args)))
                elif job.kind == "unload":
                    self._unload()
                    job.emit(("result", self.status()))
                else:
                    args = dict(job.args)
                    target = args.pop("_target_model", None)
                    use_web = bool(args.pop("_web", False))
                    web_mode = args.pop("_web_mode", "quick")
                    web_config = args.pop("_web_config", None)
                    req_strategy = args.get("strategy")

                    if target is not None:
                        entry = self.catalog.get(target)
                        eff_strat = req_strategy or (entry["default_strategy"] if entry else None)
                        need_backend = backend_for(target, eff_strat)
                        canonical_strat = "turbo" if (need_backend == "qwen4_fast" and eff_strat == "exactfast-mtp") else eff_strat
                        if (
                            self.engine is None
                            or self.engine.p.name != target
                            or self.backend_kind != need_backend
                        ):
                            self._load_model(target, strategy=eff_strat)
                        elif canonical_strat and canonical_strat != self.engine.strategy and hasattr(self.engine, "set_strategy"):
                            self.engine.set_strategy(canonical_strat)
                    if self.engine is None:
                        raise ValueError("no model loaded; select a model first")

                    args["on_text"] = lambda t: job.emit(("text", t))
                    args["on_reasoning"] = lambda t: job.emit(("reasoning", t))
                    args["stop"] = job.cancel.is_set

                    if use_web:
                        from nvspool.web import WebResearchPipeline, load_config

                        cfg = web_config if web_config is not None else load_config()
                        pipeline = WebResearchPipeline(self.engine.complete)
                        res = pipeline.run(
                            args["messages"],
                            cfg,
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
                        job.emit(
                            (
                                "result",
                                {
                                    "content": res.content,
                                    "reasoning": res.reasoning,
                                    "tool_texts": [],
                                    "finish_reason": res.finish_reason,
                                    "usage": res.usage,
                                    "stats": res.stats
                                    or {"model": f"{self.engine.p.name}:{self.engine.strategy}"},
                                    "sources": [s.to_dict() for s in res.sources],
                                    "queries": res.queries,
                                },
                            )
                        )
                    else:
                        job.emit(("result", self.engine.complete(**args)))
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                job.emit(("error", exc))
            finally:
                self.loading = None
                self.busy = False
                self._refresh_status_cache()
                job.emit(nvspool_serve.DONE)


_CUSTOM_MODEL_UI_SNIPPET = r"""
<dialog id="customModelDialog">
  <h2>Custom Model &amp; Parameters</h2>
  <p class="note">Choose any installed model, strategy, RAM tier, and context length. Switching models automatically unloads the active checkpoint first.</p>
  <div class="field">
    <label for="customModelName">Model</label>
    <select id="customModelName"></select>
  </div>
  <div class="field">
    <label for="customStrategy">Strategy / Mode</label>
    <select id="customStrategy"></select>
    <p class="note" id="customStrategyHint"></p>
  </div>
  <div class="field" id="customRamField" hidden>
    <label for="customRamTier">RAM Tier</label>
    <select id="customRamTier"></select>
  </div>
  <div class="field">
    <label for="customContextPreset">Context length (prompt + reply tokens)</label>
    <select id="customContextPreset">
      <option value="16384">16,384 (16K)</option>
      <option value="32768">32,768 (32K)</option>
      <option value="65536">65,536 (64K)</option>
      <option value="131072">131,072 (128K)</option>
      <option value="262144">262,144 (256K)</option>
      <option value="custom">Custom…</option>
    </select>
  </div>
  <div class="field" id="customContextManualField" hidden>
    <label for="customContextManual">Custom context tokens</label>
    <input type="number" id="customContextManual" min="512" step="1024" placeholder="e.g. 98304">
  </div>
  <div class="dialog-err" id="customDialogErr" hidden></div>
  <div class="dialog-actions">
    <button type="button" id="customCancel">Cancel</button>
    <button type="button" class="primary" id="customLoad">Load</button>
  </div>
</dialog>
<script>
(() => {
  const sel = document.getElementById("model");
  const dlg = document.getElementById("customModelDialog");
  if (!sel || !dlg) return;

  const CUSTOM_VAL = "__custom__";
  const mNameSel = document.getElementById("customModelName");
  const stratSel = document.getElementById("customStrategy");
  const stratHint = document.getElementById("customStrategyHint");
  const ramField = document.getElementById("customRamField");
  const ramSel = document.getElementById("customRamTier");
  const ctxPresetSel = document.getElementById("customContextPreset");
  const ctxManualField = document.getElementById("customContextManualField");
  const ctxManualInput = document.getElementById("customContextManual");
  const errEl = document.getElementById("customDialogErr");
  const cancelBtn = document.getElementById("customCancel");
  const loadBtn = document.getElementById("customLoad");

  const STRAT_LABELS = {
    top4: "top4 · Default (<10 GB, fast MoE)",
    top2: "top2 · Default (<10 GB, low-RAM MoE)",
    turbo: "turbo · MTP Fast (~20 GB, speculative decode)",
    top4fast: "top4fast · Fast NVMe (<10 GB, no MTP)",
    exactfast: "exactfast · Exact 8/8 experts (~20 GB, no MTP)",
    "exactfast-mtp": "exactfast-mtp · Exact 8/8 + MTP (alias of turbo)",
    top6: "top6 · Higher quality MoE (6/8 experts)",
    exact: "exact · Full lossless / exact routing",
    fill71: "fill71 · Balanced top-k fill",
  };
  const ACCEL_STRATS = new Set(["turbo", "top4fast", "exactfast", "exactfast-mtp"]);
  const MTP_STRATS = new Set(["turbo", "exactfast-mtp"]);

  let catalogModels = [];
  let lastValidValue = sel.value || "";
  let decorating = false;

  function friendlyOptionText(mid) {
    if (!mid || mid === CUSTOM_VAL) return mid;
    const idx = mid.indexOf(":");
    if (idx < 0) return mid;
    const base = mid.slice(0, idx);
    const tag = mid.slice(idx + 1);
    if (base === "qwen4-35b" && tag === "top4") return base + " · Default (<10 GB)";
    if (base === "qwen4-35b" && tag === "turbo") return base + ":turbo · MTP Fast (~20 GB)";
    if (base === "qwen38-27b" && tag === "exact") return base + " · Dense 4-bit (16 GB)";
    if (tag === "top4" || tag === "top2") return base + " · Default (<10 GB)";
    return mid + " · Custom";
  }

  function decorateModelSelect() {
    if (decorating) return;
    decorating = true;
    try {
      const opts = sel.querySelectorAll("option");
      for (const o of opts) {
        if (o.value && o.value !== CUSTOM_VAL) {
          o.textContent = friendlyOptionText(o.value);
        }
      }
      if (sel.value && sel.value !== CUSTOM_VAL) {
        lastValidValue = sel.value;
      }
      if (!sel.querySelector('option[value="' + CUSTOM_VAL + '"]')) {
        const og = document.createElement("optgroup");
        og.label = "More options";
        const opt = document.createElement("option");
        opt.value = CUSTOM_VAL;
        opt.textContent = "Custom… (strategy, RAM & context)";
        og.appendChild(opt);
        sel.appendChild(og);
      }
    } finally {
      decorating = false;
    }
  }

  const mo = new MutationObserver(() => decorateModelSelect());
  mo.observe(sel, { childList: true });
  decorateModelSelect();

  function syncCustomContextFields() {
    ctxManualField.hidden = ctxPresetSel.value !== "custom";
  }

  function syncStrategyAndRam() {
    const info = catalogModels.find(m => m.name === mNameSel.value);
    if (!info) return;
    const prevStrat = stratSel.value;
    stratSel.innerHTML = "";
    const strats = Array.isArray(info.strategies) && info.strategies.length ? info.strategies : [info.default_strategy || "exact"];
    for (const s of strats) {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = STRAT_LABELS[s] || s;
      stratSel.appendChild(opt);
    }
    if (prevStrat && strats.includes(prevStrat)) {
      stratSel.value = prevStrat;
    } else if (info.default_strategy && strats.includes(info.default_strategy)) {
      stratSel.value = info.default_strategy;
    }
    updateRamVisibility();
  }

  function updateRamVisibility() {
    const info = catalogModels.find(m => m.name === mNameSel.value);
    if (!info) {
      ramField.hidden = true;
      stratHint.textContent = "";
      return;
    }
    const chosenStrat = stratSel.value;
    const isFixedMem = info.storage === "dense" || (info.name === "qwen4-35b" && ACCEL_STRATS.has(chosenStrat));
    const tiers = Array.isArray(info.tiers) ? info.tiers : [];

    if (info.name === "qwen4-35b" && MTP_STRATS.has(chosenStrat) && !info.has_mtp) {
      stratHint.textContent = "Requires mtp_q4.safetensors (run: nvspool pull qwen4-35b --with-mtp).";
    } else if (isFixedMem) {
      stratHint.textContent = "Uses a fixed optimized memory configuration.";
    } else {
      stratHint.textContent = "Standard NVSpool MoE engine; supports RAM tiers below.";
    }

    if (isFixedMem || !tiers.length) {
      ramField.hidden = true;
      ramSel.innerHTML = "";
      return;
    }
    ramField.hidden = false;
    ramSel.innerHTML = "";
    const defOpt = document.createElement("option");
    defOpt.value = "";
    defOpt.textContent = "Default (" + (info.ram_gb ? info.ram_gb + " GB" : "auto") + ")";
    ramSel.appendChild(defOpt);
    for (const gb of tiers) {
      const opt = document.createElement("option");
      opt.value = String(gb);
      opt.textContent = gb + " GB tier";
      ramSel.appendChild(opt);
    }
  }

  async function openCustomDialog() {
    errEl.hidden = true;
    loadBtn.disabled = false;
    loadBtn.textContent = "Load";
    try {
      const res = await fetch("/v1/catalog");
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      catalogModels = Array.isArray(data.models) ? data.models : [];
      const active = data.active || {};

      mNameSel.innerHTML = "";
      if (!catalogModels.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No models installed";
        mNameSel.appendChild(opt);
        loadBtn.disabled = true;
      } else {
        for (const m of catalogModels) {
          const opt = document.createElement("option");
          opt.value = m.name;
          const badge = m.storage === "dense" ? "dense" : (m.has_mtp ? "MoE + MTP" : "MoE");
          opt.textContent = m.name + " (" + badge + ")";
          mNameSel.appendChild(opt);
        }
        const curModel = typeof active.model === "string" ? active.model.split(":")[0] : "";
        const curStrat = typeof active.model === "string" && active.model.includes(":") ? active.model.split(":")[1] : "";
        if (curModel && catalogModels.some(m => m.name === curModel)) {
          mNameSel.value = curModel;
        }
        syncStrategyAndRam();
        if (curStrat && [...stratSel.options].some(o => o.value === curStrat)) {
          stratSel.value = curStrat;
          updateRamVisibility();
        }
      }

      const curCtx = Number(active.context) || 65536;
      const presetVals = ["16384", "32768", "65536", "131072", "262144"];
      if (presetVals.includes(String(curCtx))) {
        ctxPresetSel.value = String(curCtx);
        ctxManualInput.value = "";
      } else {
        ctxPresetSel.value = "custom";
        ctxManualInput.value = String(curCtx);
      }
      syncCustomContextFields();
      dlg.showModal();
    } catch (err) {
      errEl.textContent = "Failed to load catalog: " + String(err.message || err);
      errEl.hidden = false;
      dlg.showModal();
    }
  }

  mNameSel.addEventListener("change", syncStrategyAndRam);
  stratSel.addEventListener("change", updateRamVisibility);
  ctxPresetSel.addEventListener("change", syncCustomContextFields);
  cancelBtn.onclick = () => dlg.close();

  loadBtn.onclick = async () => {
    errEl.hidden = true;
    const modelName = mNameSel.value;
    const strat = stratSel.value;
    if (!modelName) {
      errEl.textContent = "Select a model first.";
      errEl.hidden = false;
      return;
    }
    const rawCtx = ctxPresetSel.value === "custom" ? ctxManualInput.value : ctxPresetSel.value;
    const ctx = parseInt(String(rawCtx || "").trim(), 10);
    if (!Number.isInteger(ctx) || ctx < 512) {
      errEl.textContent = "Context length must be an integer >= 512.";
      errEl.hidden = false;
      return;
    }
    const payload = {
      model: strat ? (modelName + ":" + strat) : modelName,
      context: ctx,
    };
    if (!ramField.hidden && ramSel.value) {
      payload.ram_gb = parseInt(ramSel.value, 10);
    }
    loadBtn.disabled = true;
    loadBtn.textContent = "Loading…";
    try {
      const res = await fetch("/v1/models/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await res.json();
      if (!res.ok) {
        throw new Error((body.error && body.error.message) || ("HTTP " + res.status));
      }
      lastValidValue = body.model || payload.model;
      dlg.close();
      // Clear current selection so refreshMeta() adopts the newly loaded s.model
      sel.value = "";
      if (typeof refreshMeta === "function") {
        await refreshMeta();
      }
    } catch (err) {
      errEl.textContent = String(err.message || err);
      errEl.hidden = false;
    } finally {
      loadBtn.disabled = false;
      loadBtn.textContent = "Load";
    }
  };

  // Capture phase on document runs BEFORE target listener on #model in BASELINE_HTML
  document.addEventListener("change", (ev) => {
    if (ev.target !== sel) return;
    if (sel.value === CUSTOM_VAL) {
      ev.stopImmediatePropagation();
      ev.stopPropagation();
      sel.value = lastValidValue;
      openCustomDialog();
      return;
    }
    if (sel.value) {
      lastValidValue = sel.value;
    }
  }, true);
})();
</script>
"""


def _render_unified_html() -> str:
    """Inject the slim dropdown decorator and Custom... popover into ``BASELINE_HTML``."""
    from nvspool.webui import BASELINE_HTML

    if "</body>" in BASELINE_HTML:
        return BASELINE_HTML.replace("</body>", _CUSTOM_MODEL_UI_SNIPPET + "\n</body>", 1)
    return BASELINE_HTML + _CUSTOM_MODEL_UI_SNIPPET


def _resolve_bare_model_in_body(body: dict[str, Any], worker: UnifiedMainThreadWorker) -> Optional[str]:
    """If ``body['model']`` is an explicit bare model name in the catalog, return ``name:default_strategy``.

    This guarantees bare requests like ``{"model": "qwen4-35b"}`` always resolve to the
    low-memory default strategy (e.g. ``qwen4-35b:top4``) even when ``:turbo`` is currently loaded,
    while requests that omit ``model`` continue targeting the active engine.
    """
    raw_model = body.get("model")
    if not isinstance(raw_model, str):
        return None
    stripped = raw_model.strip()
    if not stripped or ":" in stripped:
        return None
    entry = worker.catalog.get(stripped)
    if entry is None:
        return None
    default_strat = entry.get("default_strategy")
    if not default_strat:
        return None
    return f"{stripped}:{default_strat}"


def _should_inject_qwen4_thinking_defaults(body: dict[str, Any], worker: UnifiedMainThreadWorker) -> bool:
    """Return True if the request targets ``qwen4_fast`` with thinking ON and omitted temperature."""
    if "temperature" in body and body["temperature"] is not None:
        return False
    raw_model = body.get("model")
    if isinstance(raw_model, str) and raw_model.strip():
        try:
            name, tag = split_name(raw_model.strip())
        except ValueError:
            return False
        if backend_for(name, tag) != "qwen4_fast":
            return False
    elif worker.backend_kind != "qwen4_fast":
        return False

    from nvspool.qwen4_fast.cli import resolve_thinking_and_effort

    enable_thinking, _ = resolve_thinking_and_effort(body.get("thinking"), body.get("reasoning_effort"))
    return enable_thinking


def create_unified_app(worker: UnifiedMainThreadWorker) -> Any:
    """Create the shared FastAPI/Web UI app with slim dropdown + Custom... popover and scoped middleware."""
    from fastapi.responses import HTMLResponse

    app = nvspool_serve.create_app(worker)

    # Replace GET / with our enhanced HTML (leaves nvspool/webui.py & nvspool/serve.py untouched)
    app.router.routes[:] = [
        r for r in app.router.routes if not (getattr(r, "path", None) == "/" and "GET" in (getattr(r, "methods", None) or ()))
    ]

    @app.get("/", response_class=HTMLResponse)
    def unified_index() -> str:
        return _render_unified_html()

    @app.get("/v1/catalog")
    def unified_catalog() -> dict[str, Any]:
        return {
            "models": list(worker.available().values()),
            "active": worker.status(),
        }

    class _UnifiedThinkingDefaultsMiddleware:
        def __init__(self, app: Any) -> None:
            self.app = app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if (
                scope.get("type") == "http"
                and scope.get("method") == "POST"
                and scope.get("path") == "/v1/chat/completions"
            ):
                chunks: list[bytes] = []
                while True:
                    msg = await receive()
                    chunks.append(msg.get("body", b""))
                    if not msg.get("more_body", False):
                        break
                raw = b"".join(chunks)
                patched = raw
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                    if isinstance(parsed, dict):
                        updated = dict(parsed)
                        changed = False
                        rewritten_model = _resolve_bare_model_in_body(updated, worker)
                        if rewritten_model is not None:
                            updated["model"] = rewritten_model
                            changed = True
                        if _should_inject_qwen4_thinking_defaults(updated, worker):
                            updated["temperature"] = float(worker.thinking_temp)
                            if "top_p" not in updated or updated["top_p"] is None:
                                updated["top_p"] = float(worker.thinking_top_p)
                            changed = True
                        if changed:
                            patched = json.dumps(updated).encode("utf-8")
                except Exception:
                    pass
                delivered = False

                async def _replay_receive() -> dict[str, Any]:
                    nonlocal delivered
                    if not delivered:
                        delivered = True
                        return {"type": "http.request", "body": patched, "more_body": False}
                    return await receive()

                await self.app(scope, _replay_receive, send)
                return
            await self.app(scope, receive, send)

    app.add_middleware(_UnifiedThinkingDefaultsMiddleware)
    return app


def build_parser(*, open_browser: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="nvspool app" if open_browser else "nvspool serve",
        description=(
            "Start the unified local NVSpool server (MoE + :turbo + Dense) and open the browser chat UI."
            if open_browser
            else "Start the unified local OpenAI-compatible server (MoE + :turbo + Dense; web UI at /)."
        ),
        epilog=format_models_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "model",
        nargs="?",
        default=None,
        help="profile[:strategy] to preload at startup (omit to pick in the browser / API)",
    )
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=11500, help="bind port (default: 11500)")
    ap.add_argument("--cap", type=int, help="experts per layer kept in RAM (standard MoE models)")
    ap.add_argument("--ram-gb", type=int, help="memory tier from the profile's tiers table (standard MoE models)")
    ap.add_argument("--context", type=int, help="context limit in tokens, prompt plus reply (default: 65536)")
    ap.add_argument("--path", help="expert execution path (A, B, or C; standard MoE models)")
    ap.add_argument(
        "--models-dir",
        action="append",
        default=[],
        metavar="DIR",
        help="directory containing ready fast/shared/dense model stores to expose for switching (repeatable)",
    )
    ap.add_argument(
        "--lazy",
        action="store_true",
        help="start immediately without preloading a model; load on selection in the browser or API",
    )
    nvspool_storage.add_args(ap)

    # Optional accelerated / dense engine overrides
    ap.add_argument("--mtp-weights", type=str, default=None, help="explicit Qwen4 MTP safetensors path/dir")
    ap.add_argument("--prefix-cache-dir", type=str, default=None, help="NVMe PrefixStateCache dir (dense/qwen4-fast)")
    ap.add_argument("--prefix-max-cache-gb", type=float, default=20.0, help="max GB for NVMe PrefixStateCache")
    ap.add_argument("--no-prefix-cache", action="store_true", help="disable NVMe PrefixStateCache")
    ap.add_argument("--cache-limit-mb", type=float, default=256.0, help="MLX cache limit MiB (qwen4-fast)")
    ap.add_argument("--threads", type=int, default=8, help="NVMe pread worker threads (qwen4-fast)")
    ap.add_argument("--fr-spec", type=str, default=None, help="optional FR-Spec table path (dense)")
    ap.add_argument("--blocked-qsdpa-mb", type=float, default=384.0, help="Blocked Q-SDPA budget MiB (dense)")
    ap.add_argument("--thinking-temp", type=float, default=0.6, help="default thinking temperature for qwen4-fast")
    ap.add_argument("--thinking-top-p", type=float, default=0.95, help="default thinking top_p for qwen4-fast")
    ap.add_argument("--thinking-rep-penalty", type=float, default=1.05, help="default thinking rep penalty (qwen4-fast)")
    ap.add_argument("--skip-self-check", action="store_true", help="skip startup self-check on dense/qwen4-fast")
    ap.add_argument("--dry-run", action="store_true", help="verify catalog & routes without loading weights")
    return ap


def main(argv: Optional[list[str]] = None, *, open_browser: bool = False) -> int:
    ap = build_parser(open_browser=open_browser)
    a = ap.parse_args(argv)
    if a.context is not None:
        try:
            validate_context(a.context)
        except ValueError as err:
            ap.error(str(err))

    initial_model = a.model if (a.model and not a.lazy) else None
    initial_base: Optional[str] = None
    initial_tag: Optional[str] = None
    initial_backend: Optional[str] = None
    if a.model:
        try:
            initial_base, initial_tag = split_name(a.model)
        except ValueError as err:
            raise SystemExit(str(err))
        initial_backend = backend_for(initial_base, initial_tag)
        if initial_base == DENSE_PROFILE_NAME and initial_tag not in (None, "exact"):
            raise SystemExit(f"qwen38-27b: strategy {initial_tag!r} not offered; use 'qwen38-27b' or 'qwen38-27b:exact'")
        if initial_backend in ("qwen4_fast", "moe_turbo", "dense"):
            if a.ram_gb is not None:
                raise SystemExit(
                    f"{a.model}: unsupported option '--ram-gb' "
                    f"(uses a fixed memory configuration; run 'nvspool {'app' if open_browser else 'serve'} --help')"
                )
            if a.cap is not None:
                raise SystemExit(
                    f"{a.model}: unsupported option '--cap' "
                    f"(uses a fixed memory configuration; run 'nvspool {'app' if open_browser else 'serve'} --help')"
                )
            if a.path is not None:
                raise SystemExit(f"{a.model}: unsupported option '--path'")

    models_dirs = list(a.models_dir)
    if a.store_dir:
        models_dirs.append(str(Path(a.store_dir).expanduser().parent))
    if a.src and nvspool_storage.kind(a.src):
        models_dirs.append(str(Path(a.src).expanduser().parent))

    overrides: dict[str, str] = {}
    dense_store_override: Optional[str] = None
    if initial_base == DENSE_PROFILE_NAME:
        explicit = a.store_dir or a.src
        if explicit:
            dense_store_override = str(Path(explicit).expanduser())
            overrides[DENSE_PROFILE_NAME] = dense_store_override
    elif initial_base is not None and not a.dry_run:
        if initial_backend in ("qwen4_fast", "moe_turbo"):
            if a.src is not None:
                p0 = resolve(initial_base, context=a.context)
                ensured = nvspool_storage.ensure(p0, a.storage, a.src, a.store_dir, a.side)
                overrides[initial_base] = ensured
                models_dirs.append(str(Path(ensured).expanduser().parent))
            elif a.store_dir:
                overrides[initial_base] = str(Path(a.store_dir).expanduser())
        else:
            if a.src is not None or a.store_dir is not None:
                p0 = resolve(a.model, cap=a.cap, path=a.path, ram_gb=a.ram_gb, context=a.context)
                ensured = nvspool_storage.ensure(p0, a.storage, a.src, a.store_dir, a.side)
                overrides[initial_base] = ensured
                models_dirs.append(str(Path(ensured).expanduser().parent))
            elif not models_dirs:
                p0 = resolve(a.model, cap=a.cap, path=a.path, ram_gb=a.ram_gb, context=a.context)
                ensured = nvspool_storage.ensure(p0, a.storage, a.src, a.store_dir, a.side)
                overrides[initial_base] = ensured
                models_dirs.append(str(Path(ensured).expanduser().parent))

    catalog = discover_unified_catalog(
        models_dirs=models_dirs,
        storage=a.storage,
        overrides=overrides,
        dense_store=dense_store_override,
        mtp_weights=a.mtp_weights,
    )

    if initial_model is not None and not a.dry_run and initial_base not in catalog:
        if initial_base == DENSE_PROFILE_NAME:
            cand = dense_store_override or str(home() / "models" / DENSE_PROFILE_NAME)
            raise SystemExit(
                f"no dense store found at {cand}; pack one with 'nvspool dense pack <checkpoint> {cand}' "
                f"or pass --store-dir / --models-dir"
            )
        raise SystemExit(
            f"model {initial_model!r} is not installed locally; run 'nvspool pull {initial_base}' "
            f"or pass --store-dir / --models-dir"
        )
    if (
        initial_model is not None
        and not a.dry_run
        and initial_backend == "qwen4_fast"
        and a.storage == "shared"
        and a.src is None
        and a.store_dir is None
        and catalog.get(initial_base, {}).get("storage") != "shared"
    ):
        shared_path = nvspool_storage.default_dir(resolve(initial_base), "shared")
        raise SystemExit(
            f"no shared copy at {shared_path}; pass --from <checkpoint> or run "
            f"'nvspool pull {initial_base} --storage shared --with-mtp'"
        )

    def _open_backend(
        name: str,
        *,
        strategy: Optional[str] = None,
        ram_gb: Optional[int] = None,
        context: Optional[int] = None,
    ) -> tuple[Any, str]:
        entry = catalog.get(name)
        if entry is None:
            raise ValueError(f"model {name!r} is not installed locally")
        eff_strategy = strategy or entry["default_strategy"]
        kind = backend_for(name, eff_strategy)
        use_ctx = context if context is not None else a.context

        if kind == "dense":
            from nvspool.dense.serve_adapter import DenseServeEngine

            store_path = Path(entry["store"])
            prefix_dir = (
                None
                if a.no_prefix_cache
                else (Path(a.prefix_cache_dir).expanduser() if a.prefix_cache_dir else (store_path / "prefix_cache_web"))
            )
            eng = DenseServeEngine(
                store_path,
                fr_spec_path=a.fr_spec,
                blocked_qsdpa_mb=a.blocked_qsdpa_mb,
                context=int(use_ctx) if use_ctx is not None else 32768,
                prefix_cache_dir=prefix_dir,
                prefix_cache_gb=a.prefix_max_cache_gb,
                enable_prefix_cache=not a.no_prefix_cache,
                model_name=DENSE_PROFILE_NAME,
            )
            return eng, "dense"

        if kind == "qwen4_fast":
            from nvspool.qwen4_fast.cli import Qwen4WebEngine

            store_path = Path(entry["store"])
            mtp_path = _has_qwen4_mtp_sidecar(store_path, a.mtp_weights)
            if eff_strategy in _QWEN4_MTP_STRATEGIES and mtp_path is None:
                raise ValueError(
                    f"qwen4-35b:{eff_strategy} requires mtp_q4.safetensors in {store_path}; "
                    f"run 'nvspool pull qwen4-35b --with-mtp' or 'nvspool qwen4-fast fetch-mtp --store-dir {store_path}'"
                )
            prefix_dir = (
                None
                if a.no_prefix_cache
                else (Path(a.prefix_cache_dir).expanduser() if a.prefix_cache_dir else (store_path / "prefix_cache_web"))
            )
            eng = Qwen4WebEngine(
                store_path,
                mtp_path,
                initial_preset=eff_strategy,
                context=int(use_ctx) if use_ctx is not None else 65536,
                cache_limit_mb=a.cache_limit_mb,
                threads=a.threads,
                prefix_cache_dir=prefix_dir,
                prefix_max_cache_gb=a.prefix_max_cache_gb,
                thinking_temp=a.thinking_temp,
                thinking_top_p=a.thinking_top_p,
                thinking_rep_penalty=a.thinking_rep_penalty,
                lazy_load=False,
            )
            return eng, "qwen4_fast"

        if kind == "moe_turbo":
            from nvspool.turbo import MoETurboEngine

            store_path = Path(entry["store"])
            prefix_dir = (
                None
                if a.no_prefix_cache
                else (Path(a.prefix_cache_dir).expanduser() if a.prefix_cache_dir else (store_path / "prefix_cache_web"))
            )
            eng = MoETurboEngine(
                name,
                store_path,
                context=int(use_ctx) if use_ctx is not None else None,
                cache_limit_mb=a.cache_limit_mb,
                threads=a.threads,
                prefix_cache_dir=prefix_dir,
                prefix_max_cache_gb=a.prefix_max_cache_gb,
                enable_prefix_cache=not a.no_prefix_cache,
            )
            return eng, "moe_turbo"

        from nvspool.chat import open_engine

        cap = a.cap if (a.cap is not None and name == initial_base) else None
        use_ram = ram_gb if ram_gb is not None else (a.ram_gb if a.ram_gb in entry.get("tiers", ()) else None)
        eng = open_engine(
            name,
            cap=cap,
            path=a.path,
            strategy=eff_strategy,
            ram_gb=use_ram,
            store=entry["store"],
            context=use_ctx,
        )
        return eng, "standard"

    worker = UnifiedMainThreadWorker(
        catalog=catalog,
        open_backend=_open_backend,
        default_context=a.context,
        thinking_temp=a.thinking_temp,
        thinking_top_p=a.thinking_top_p,
    )
    app = create_unified_app(worker)

    if a.dry_run:
        avail = worker.available()
        all_mids = [mid for info in avail.values() for mid in info["model_names"]]
        routes = sorted({getattr(r, "path", "") for r in app.routes if getattr(r, "path", "")})
        print(
            json.dumps(
                {
                    "dry_run": "PASS",
                    "initial_model": initial_model,
                    "available_models": list(avail.keys()),
                    "model_ids": all_mids,
                    "host": a.host,
                    "port": a.port,
                    "routes": routes,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if initial_model is not None and initial_base is not None:
        worker.load_initial(
            initial_base,
            strategy=initial_tag,
            ram_gb=a.ram_gb if initial_backend == "standard" else None,
            context=a.context,
        )
        if not a.skip_self_check and worker.backend_kind in ("dense", "qwen4_fast"):
            chk = worker.engine.complete(
                [{"role": "user", "content": "Say OK"}],
                max_tokens=4,
                thinking=False,
            )
            print(
                f"[unified] self-check ok ({chk['stats']['decode_tok_s']} tok/s, "
                f"RAM {worker.engine.status()['phys_footprint_gb']:.2f} GB)",
                flush=True,
            )

    import uvicorn

    config = uvicorn.Config(app, host=a.host, port=a.port, log_level="warning")
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    http_err: list[BaseException] = []

    def _run_http() -> None:
        try:
            server.run()
        except BaseException as exc:  # noqa: BLE001
            http_err.append(exc)
        finally:
            worker.stop()

    http_thread = threading.Thread(target=_run_http, daemon=True, name="uvicorn-http")
    http_thread.start()

    url = f"http://{a.host}:{a.port}"
    avail = worker.available()
    e = worker.engine
    if e is not None:
        others = [n for n in avail if n != e.p.name]
        extra = f" (switchable: {', '.join(others)})" if others else ""
        print(
            f"serving {e.p.name}:{e.strategy} (backend={worker.backend_kind}, context={e.p.context}, "
            f"main-thread MLX) on {url}{extra}",
            flush=True,
        )
    else:
        names = ", ".join(avail) if avail else "none found (run 'nvspool pull <model>' or pass '--models-dir')"
        print(f"unified switcher mode on {url} — no model loaded yet (available: {names})", flush=True)
    del e
    print(f"web chat UI: {url}/", flush=True)

    if open_browser:
        import webbrowser

        threading.Timer(0.6, lambda: webbrowser.open(f"{url}/")).start()

    interrupted = False
    try:
        worker.serve_forever()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        started_ok = bool(getattr(server, "started", False))
        server.should_exit = True
        http_thread.join(timeout=5.0)
        worker.close()
    if http_err:
        raise http_err[0]
    if not interrupted and not started_ok:
        raise RuntimeError(f"HTTP server failed to start on {url}")
    return 0
