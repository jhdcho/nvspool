# Changelog

## 0.1.0 (unreleased)

- **Models:** Qwen3.6-35B-A3B (`10`, `15` GB tiers), Gemma 4 26B-A4B (`6`, `8`, `10` GB tiers), and GLM-4.7-Flash (`10` GB tier) using standard MLX 4-bit checkpoints.
- **Engine:** Fixed-size per-layer expert pool with `F_NOCACHE` SSD streaming, layer-major prefill with background overlap, decode router prefetch, blocked prefill attention (`attn_budget_mb`), prefix cache, and bidirectional `mlx-lm` `0.31` / `0.32+` layout compatibility.
- **Storage & setup:** `nvspool pull` (auto-reuses verified LM Studio / Hugging Face copies or downloads with resume), fast packed copy (`experts.bin`), and shared in-place copy (`--storage shared`, optional `--side`). Lower-level `pack`, `index`, `verify`, and `inspect` commands.
- **OpenAI-compatible server (`nvspool serve`) & CLI (`nvspool run`, `nvspool ps`):**
  - `/v1/chat/completions` (streaming SSE, tool calls, `reasoning_content`), `/v1/models`, `/v1/models/load`, `/v1/models/unload`, `/stats`.
  - Wrapper (`--lazy`) mode starting at ~0 GB MLX RAM and live model switching with strict unload-before-load.
  - Configurable `--context N` (64K default) with live zero-reload updates via API, REPL (`/set context`), and Settings.
- **Offline browser chat app (`nvspool app`):** Zero-CDN UI served from `127.0.0.1:11500` with live model/strategy switching (retaining chat context), per-request Think toggle with sticky-bottom scroll, offline local file attachments (text, code, CSV, JSON, HTML, DOCX/RTF, PDF), opt-in BYO web search (Brave, Tavily, Exa, SearXNG, Open — off by default), on-device chat history sidebar, and per-turn prefill/decode stats.
