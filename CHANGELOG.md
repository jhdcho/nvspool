# Changelog

## 0.2.1

- **macOS `> 2 GiB` prefix-cache restore fix:** Read `state.bin` via 64 MiB `F_NOCACHE` `os.preadv` chunks in both `dense/prefix_state_cache.py` and `qwen4_fast/prefix_cache.py`, avoiding Darwin's `INT32_MAX` (2.00 GiB) `EINVAL` error on `> 74k`-token `qwen4-35b:turbo` (and `> 100k` dense) snapshots and cutting long-context multi-turn restore times from ~200s cold prefills to ~2.3–3.4s.
- **One-command dense model setup (`nvspool pull qwen38-27b`):** Added `nvspool pull qwen38-27b` (plus `--find` and `--download-only`) to automatically reuse or download `mlx-community/Qwen3.8-27B-4bit`, pack into `~/.nvspool/models/qwen38-27b` with bundled MTP + FR-Spec, and verify integrity.
- **Docs polish (`README.md` & `docs/DENSE.md`):** Clarified the isolated Qwen4 + Qwen3.8 venv requirement right in Quick Start and aligned `docs/DENSE.md` paths with `~/.nvspool/models/qwen38-27b`.

## 0.2.0

- **Lossless 4-bit Dense runtime (`nvspool dense` / `qwen38-27b`):** Run `Qwen3.8-27B` in `15.7–18.1 GiB` peak OS RAM all the way through `128k` context at `54–75 tok/s` (`512–8k`, `38 tok/s` @ `32k`, `16 tok/s` @ `128k`) via `F_NOCACHE` `DiskEmbedTokens`, 2-in-flight async Blocked Q-SDPA, load-time fused GDN `in_proj`, zero-copy `ReplaySSM`, 1-sync pipelined MTP with SVIP adaptive depth, prompt-dynamic BPE `FRSpecLMHead`, and NVMe `PrefixStateCache` (with owner-only `0700`/`0600` permissions).
- **Accelerated `Qwen4-35B-A3B` (`qwen4-35b:turbo` & `nvspool qwen4-fast`):** Added `:turbo` (`cap=256`, Fixed `D=5` MTP + zero-copy `ReplaySSM` + resident bypass, `21.1–24.4 GiB` through `128k`, `72–121 tok/s`), `:top4fast` (`< 10 GB` accelerated preset, `23–29 tok/s`), `:exactfast`, and `nvspool pull qwen4-35b --with-mtp` (HTTP-Range extracts and Q4-quantizes the ~0.45 GiB MTP sidecar without downloading the 70 GB bf16 checkpoint).
- **Unified single-server model switcher (`nvspool app` / `nvspool serve`):** One local process (`http://127.0.0.1:11500/`) now live-switches across standard MoE (`qwen4-35b:top4`, `qwen36-35b`, `gemma4-26b`, `glm47-flash`), accelerated Qwen4 (`:turbo`, `:top4fast`, `:exactfast`), and dense 4-bit (`qwen38-27b`) with strict main-thread MLX affinity and unload-before-load RAM release.
- **Streamlined Web UI & CLI UX:** Primary dropdown exposes each model's Default mode plus `:turbo` (when MTP is ready), with a **`Custom…`** popover dialog (`/v1/catalog`) for choosing advanced strategies, RAM tiers, and context length; `nvspool models` defaults to concise Bare/`:turbo` modes (`--all` for legacy/advanced tags).

## 0.1.1

- **CLI discovery (`nvspool models`):** Added `nvspool models` subcommand listing all available profiles, RAM tiers, strategies, default checkpoints, and local install status; added dynamic model, tier, and strategy reference tables to `--help` for `run`, `app`, `serve`, `pull`, and `pack`.
- **Documentation & PyPI packaging:** Updated `README.md` with PyPI-first installation (`uv tool install "nvspool[serve]"` / `pip install "nvspool[serve]"`), a 3-path model setup guide (Shared vs. Fast storage), explicit Apple MLX / `mlx-community` attribution, quick-jump navigation, and an isolated preview setup recipe for Qwen4-35B-A3B.

## 0.1.0

- **Models:** Qwen3.6-35B-A3B (`10`, `15` GB tiers), Gemma 4 26B-A4B (`6`, `8`, `10` GB tiers), GLM-4.7-Flash (`10` GB tier), and Qwen4-35B-A3B (`qwen4_moe` preview with bit-exact SSD-streamed PLE n-gram tables) using standard MLX 4-bit checkpoints.
- **Engine:** Fixed-size per-layer expert pool with `F_NOCACHE` SSD streaming, layer-major prefill with background overlap, decode router prefetch, blocked prefill attention (`attn_budget_mb`), prefix cache, and bidirectional `mlx-lm` `0.31` / `0.32+` layout compatibility.
- **Storage & setup:** `nvspool pull` (auto-reuses verified LM Studio / Hugging Face copies or downloads with resume), fast packed copy (`experts.bin`), and shared in-place copy (`--storage shared`, optional `--side`). Lower-level `pack`, `index`, `verify`, and `inspect` commands.
- **OpenAI-compatible server (`nvspool serve`) & CLI (`nvspool run`, `nvspool ps`):**
  - `/v1/chat/completions` (streaming SSE, tool calls, `reasoning_content`), `/v1/models`, `/v1/models/load`, `/v1/models/unload`, `/stats`.
  - Wrapper (`--lazy`) mode starting at ~0 GB MLX RAM and live model switching with strict unload-before-load.
  - Configurable `--context N` (64K default) with live zero-reload updates via API, REPL (`/set context`), and Settings.
- **Offline browser chat app (`nvspool app`):** Zero-CDN UI served from `127.0.0.1:11500` with live model/strategy switching (retaining chat context), per-request Think toggle with sticky-bottom scroll, offline local file attachments (text, code, CSV, JSON, HTML, DOCX/RTF, PDF), opt-in BYO web search (Brave, Tavily, Exa, SearXNG, Open — off by default), on-device chat history sidebar, and per-turn prefill/decode stats.
