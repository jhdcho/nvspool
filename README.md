# solera-llm

A **lightweight local model server** for running mixture-of-experts (MoE) language models on Apple
silicon in about a third of the RAM they normally need. Solera keeps the model's always-used weights
in memory and streams the rest (the experts) from the SSD as each token needs them, with a capped
pool of recently used experts in RAM. Only one model is held in memory at a time, and wrapper mode
starts at ~0 GB MLX RAM until you pick a model.

**Built on MLX (`mlx` / `mlx-lm`):** Solera is built directly on Apple's
[MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm), and
depends on standard MLX 4-bit sparse MoE checkpoints (`mlx-community`) to take full advantage of
Apple silicon unified-memory, quantized `SwitchGLU`, and SSD-streaming optimizations. No retraining
and no custom weight formats — new MoE families become supported as `mlx-lm` adds them.

Three ways to run it (100% local by default — nothing leaves your Mac unless you explicitly configure opt-in web search):
- **OpenAI-compatible server:** `solera serve [model] --port 11500` — serves standard OpenAI
  `/v1/chat/completions` (streaming, tool calls, `reasoning_content`) and `/v1/models` on
  `127.0.0.1`, ready to plug into **OpenCode, Cline, Continue, Open WebUI**, or any OpenAI SDK.
- **Baseline web app:** `solera app [model]` — starts the lightweight server and opens the built-in
  offline browser chat UI at `http://127.0.0.1:11500/` (live model switching, local chat history,
  reasoning toggle, offline file inspection, per-turn prefill/decode stats, and opt-in BYO web search).
- **CLI:** `solera run <model>` — interactive terminal chat.

**Status: 0.1 in development.** Apple silicon only. Tested on an M4 Max with 36 GB; 16 GB is the
intended minimum and is not tested yet.

## What it costs and what it saves

Qwen3.6-35B-A3B, 4-bit. 50-item subsets, thinking off, greedy. Measured on an M4 Max (36 GB),
model on the internal SSD.

| | Whole model in RAM (mlx-lm) | Solera, 10 GB tier |
|---|---:|---:|
| Peak memory | 20.3–20.8 GB | 7.6–8.0 GB |
| Reply speed (decode) | ~110 tok/s | 24–31 tok/s |
| Time to first token, short prompt | 0.1–0.2 s | 2.1–3.4 s |
| HumanEval+ | 45 / 50 | 47 / 50 |
| IFEval (strict) | 40 / 50 | 42 / 50 |
| MATH-500 | 48 / 50 | 48 / 50 |
| MMLU-Pro | 44 / 50 | 39 / 50 |

On 50 items one item is 2 points. MMLU-Pro is the one gap beyond 2 items; two runs of the whole
model already differ by 2 items on it, and a larger run is planned. More results, including
Gemma 4 and GLM-4.7-Flash and the full benchmark sets: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

If the whole model fits in your RAM with room to spare, plain mlx-lm is faster. Solera is for
when it doesn't.

## Models

| Profile | Hugging Face checkpoint | Size | Memory tiers | Default strategy |
|---|---|---:|---|---|
| `qwen36-35b` | `mlx-community/Qwen3.6-35B-A3B-4bit` | 20.4 GB | 10, 15 GB | `top4` |
| `gemma4-26b` | `mlx-community/gemma-4-26b-a4b-it-4bit` | 15.3 GB | 6, 8, 10 GB | `top4` |
| `glm47-flash` | `mlx-community/GLM-4.7-Flash-4bit` | 16.9 GB | 10 GB | `top2` |

The LM Studio copies of these models are byte-identical to the `mlx-community` checkpoints; you can
point Solera directly at them. Each model keeps its own licence (Qwen3.6: Apache-2.0;
GLM-4.7-Flash: MIT; Gemma 4: see its model card).

## Install

Not on PyPI yet. From a clone, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/jhdcho/solera-llm && cd solera-llm
uv sync --extra serve
```

## Get a model: download or use an existing copy

### Option A: Download with `solera pull`

```bash
uv run solera pull qwen36-35b
```

`solera pull` checks free disk space, automatically checks whether you already have a copy in LM
Studio or the Hugging Face cache (pass `--force-download` to ignore local copies), otherwise
downloads the 4-bit checkpoint from Hugging Face (resumable), builds Solera's fast copy under
`~/.solera/models/` (set `SOLERA_HOME` to move it), verifies 40 random records, and removes the
temporary download unless you pass `--keep-download`.

Other `pull` flags:
- `--storage shared`: keep the downloaded standard checkpoint (compatible with LM Studio / mlx-lm)
  and build only a ~1.3 GB index instead of packing `experts.bin`.
- `--download-only`: download the standard Hugging Face checkpoint without packing or indexing.
- `--find`: list existing local copies found in LM Studio or Hugging Face caches without downloading.

### Option B: Use an existing model (packing is optional)

If you already downloaded a checkpoint (LM Studio, Hugging Face cache, or any folder), pass
`--from <path>` once on `run`, `app`, or `serve`:

- **Fast copy (packed, default — full speed):** rewrites experts once into a page-aligned
  `experts.bin` under `~/.solera/models/` (~model size), then verifies it:
  ```bash
  uv run solera run qwen36-35b --from ~/path/to/Qwen3.6-35B-A3B-4bit
  ```
- **Shared copy (no pack, optional — ~1.3 GB extra):** streams experts directly from your existing
  checkpoint without copying `experts.bin`, leaving LM Studio's copy untouched. Add `--side` to pack
  only scales and biases (~6%) for fewer reads per expert:
  ```bash
  uv run solera run qwen36-35b --storage shared --from ~/path/to/Qwen3.6-35B-A3B-4bit
  ```

See [docs/STORAGE.md](docs/STORAGE.md) for the measured speed-vs-space trade-off and lower-level
`solera pack`, `solera index`, `solera verify`, and `solera inspect` commands.

Once set up, later runs need no `--from`.

## Run Solera: CLI, Baseline Web App, or Server

### 1. CLI (terminal chat)

```bash
uv run solera run qwen36-35b
```

In-chat commands: `/set strategy exact`, `/stats`, `/clear`, `/bye`.

### 2. Baseline web app (local browser UI)

```bash
uv run solera app                     # wrapper mode: opens browser immediately, pick any local model to load
uv run solera app qwen36-35b          # preload qwen36-35b, with live switching to other local models
```

Starts the lightweight local server on `127.0.0.1:11500` and opens the built-in, zero-CDN offline
chat UI in your browser:
- **Low-RAM live model switching:** switch models or strategies from the top menu (or click Unload
  to return to ~0 GB MLX RAM) while keeping your conversation context intact. Switching strictly
  unloads the previous model before loading the next so only one model is ever in RAM.
- **Reasoning (`Think` toggle):** per-request thinking mode with live-streaming collapsible thought
  blocks (`delta.reasoning_content`).
- **Offline file inspection:** attach or drag-and-drop local text, code, CSV, JSON, Markdown,
  HTML, DOCX/RTF, or PDF files (extracted locally on `127.0.0.1`, never persisted to disk).
- **Opt-in BYO web search:** strictly off by default; configure Brave, Tavily, Exa, SearXNG, or
  Open (Wikipedia + arXiv) in **Settings** (saved to `~/.solera/web.toml` with `0600` permissions)
  or via `SOLERA_WEB_PROVIDER` / `SOLERA_WEB_API_KEY` / `SOLERA_SEARXNG_URL` for `Quick` or `Deep`
  cited search. Attached local files are stripped before search planning and never leave your Mac.
- **Chat history & per-turn stats:** collapsible on-device chat history sidebar and per-reply
  `Prefill` / `Decode` tok/s metrics.

### 3. OpenAI-compatible server (for OpenCode, Cline, editors, and agents)

```bash
uv run solera serve qwen36-35b --port 11500
uv run solera serve --lazy --models-dir ~/models/packed --port 11500
```

Binds to `127.0.0.1` only and speaks the standard **OpenAI API format** (`/v1/chat/completions`,
`/v1/models`, streaming SSE, tool calls, and `reasoning_content`). Use it directly with coding
agents and apps such as **OpenCode, Cline, Continue, Open WebUI**, or any OpenAI SDK by setting:
- **Base URL:** `http://127.0.0.1:11500/v1`
- **API key:** any placeholder string (local server, no key required)
- **Model:** e.g. `qwen36-35b:top4`, `gemma4-26b:top4`, or `glm47-flash:top2`

```bash
curl http://127.0.0.1:11500/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen36-35b:top4","messages":[{"role":"user","content":"Hello"}]}'
```

Inspect a running server from another terminal:

```bash
uv run solera ps --port 11500
```

### Common flags (`run`, `app`, `serve`)

- `--ram-gb 6|8|10|15`: choose a memory tier from the model table above (e.g. `gemma4-26b --ram-gb 6`).
- `--context N`: override the prompt + reply context limit in tokens (e.g. `--context 65536` or
  `--context 262144`; defaults to `131072`). Can also be adjusted live in **Settings** or via
  `POST /v1/models/load` (`{"context": 65536}`) without reloading weights.
- `<model>:exact` (or `:top4`, `:top2`, `:top6`): pick the expert-read strategy. `exact` matches the
  full resident model's tokens; the default reads the top half of each token's chosen experts.
- `--storage fast|shared`: choose packed (default) or in-place shared storage (`--store-dir` sets a
  custom directory).
- `solera --help`: list every command.

## How it works, briefly

An MoE model like Qwen3.6-35B-A3B has 256 small experts per layer and uses 8 per token, about 3B
of its 35B parameters. Solera keeps attention, embeddings and the shared experts in RAM (about
2.3 GB), packs the experts so each one is a single SSD read, and keeps a fixed pool per layer
(71 experts at the 10 GB tier). For each token it reads the most important of the router's picks
that aren't already in the pool. Long prompts are processed layer by layer, so each expert is
read once per prompt, not once per chunk.

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
