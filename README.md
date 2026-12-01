# solera-llm

Solera runs mixture-of-experts (MoE) language models on Apple silicon Macs that don't have enough
RAM to hold the whole model. The weights every token uses stay in memory. The experts stay on the
SSD, and each layer keeps a fixed-size pool of them in RAM. Qwen3.6-35B-A3B, 20 GB in RAM with
stock mlx-lm, peaks at 7.6–8.0 GB this way.

You can use it three ways: as an OpenAI-compatible server on `127.0.0.1:11500` (for OpenCode, Cline,
Continue, Open WebUI or any OpenAI SDK), as a browser chat app served from the same port, or as a
terminal chat.

Status: 0.1, in development. Apple silicon only. Built on MLX 0.32.2 and mlx-lm 0.31.3 (pinned to
match the benchmark runs). Tested on an M4 Max with 36 GB. 16 GB is the intended minimum but hasn't
been tested yet.

## Background

I built Solera on a 36 GB MacBook Pro. 36 GB is enough to load a 20–35B model by itself, but not
enough to keep it resident alongside the rest of a normal dev environment — containers, an IDE,
browsers, and build tools all fighting for the same unified memory. On 16 GB or 24 GB Macs, models
in the 20–40B range either won't fit at all or are risky to run without pushing the machine into
heavy swap.

Because sparse MoE models only use a small slice of their parameters on each token, keeping the
always-used weights plus a capped expert pool in RAM and streaming the rest from the SSD lets a
26B–35B model stay inside 6–10 GB while leaving the rest of the machine usable.

## What it costs

Qwen3.6-35B-A3B, 4-bit, on 50-item subsets with thinking off and greedy decoding, on an M4 Max
(36 GB) with the model on the internal SSD:

| | Whole model in RAM (mlx-lm) | Solera, 10 GB tier |
|---|---:|---:|
| Peak memory | 20.3–20.8 GB | 7.6–8.0 GB |
| Decode | ~110 tok/s | 24–31 tok/s |
| Time to first token, short prompt | 0.1–0.2 s | 2.1–3.4 s |
| HumanEval+ | 45 / 50 | 47 / 50 |
| IFEval (strict) | 40 / 50 | 42 / 50 |
| MATH-500 | 48 / 50 | 48 / 50 |
| MMLU-Pro | 44 / 50 | 39 / 50 |

With 50 items, one item is 2 points. MMLU-Pro is the only gap larger than 2 items. Two runs of the
whole model already differ by 2 items on it, and a larger run is planned. On the full sets, with
the pool simulated, `top4` is at most 1.7 points below the whole model on any of the four benchmarks
(MMLU-Pro, 84.0% against 85.7%). Those results, plus Gemma 4, GLM-4.7-Flash and fast-vs-shared
storage measurements, are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

If the whole model fits in your RAM with room to spare, plain mlx-lm is about 4× faster. Solera is
for when it doesn't fit.

## Models

| Profile | Checkpoint | Size | Tiers (GB) | Strategies (default first) |
|---|---|---:|---|---|
| `qwen36-35b` | `mlx-community/Qwen3.6-35B-A3B-4bit` | 20.4 GB | 10, 15 | `top4`, `top6`, `exact`, `fill71` |
| `gemma4-26b` | `mlx-community/gemma-4-26b-a4b-it-4bit` | 15.3 GB | 6, 8, 10 | `top4`, `exact` |
| `glm47-flash` | `mlx-community/GLM-4.7-Flash-4bit` | 16.9 GB | 10 | `top2`, `exact` |

The default tier is 10 GB. Profiles live in [src/solera/profiles.toml](src/solera/profiles.toml).
Each model keeps its own licence (Qwen3.6: Apache-2.0; GLM-4.7-Flash: MIT; Gemma 4: see its model
card).

## Install

Solera isn't on PyPI yet. Install from a clone with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/jhdcho/solera-llm && cd solera-llm
uv sync --extra serve
```

`--extra serve` installs FastAPI and uvicorn, which `serve` and `app` need. `run` works without
them.

## Get a model

### Download

```bash
uv run solera pull qwen36-35b
```

`pull` first looks for a copy you already have, in LM Studio's model folders or the Hugging Face
cache. To be reused, that copy must have the same model type and checkpoint name as the profile,
4-bit quantization, and every shard present. Otherwise `pull` downloads from Hugging Face; it checks
free disk space first, and an interrupted download resumes. It then builds the fast copy under
`~/.solera/models/` (set `SOLERA_HOME` to move it), checks 40 random expert records against the
source, and deletes the download.

| Flag | Effect |
|---|---|
| `--storage shared` | Keep the checkpoint and set up a shared copy (about 1.3 GB) instead of a fast copy |
| `--keep-download` | With the fast copy, keep the downloaded checkpoint |
| `--download-only` | Download only; set up no copy |
| `--force-download` | Ignore local copies |
| `--find` | List the local copies it would reuse, then exit |
| `--repo`, `--revision`, `--download-dir`, `--store-dir` | Override where it downloads from or writes to |

### Use a checkpoint you already have

Pass `--from <dir>` once to `run`, `app` or `serve`. Later runs find the copy without it.

```bash
uv run solera run qwen36-35b --from ~/path/to/Qwen3.6-35B-A3B-4bit                   # fast copy
uv run solera run qwen36-35b --storage shared --from ~/path/to/Qwen3.6-35B-A3B-4bit  # shared copy
```

The checkpoint must be in MLX format, as `mlx_lm.convert` writes it: the `mlx-community` repos
above, or LM Studio's MLX downloads of them. Specifically:

- `config.json` plus sharded `*.safetensors` with `model.safetensors.index.json`.
- Routed experts stacked into one `[experts, …]` tensor per projection (mlx-lm's `switch_mlp`
  layout).
- Quantized experts: MLX affine quantization given in `config.json`'s `quantization` field, or
  nvfp4/mxfp4/mxfp8. The tiers are sized for the 4-bit checkpoints listed above.
- A `model_type` that the installed mlx-lm can build.

GGUF files, the original Hugging Face BF16/FP8 releases (one tensor per expert), and GPTQ/AWQ
checkpoints don't work. Convert them with `mlx_lm.convert` first. `--from` doesn't check that the
checkpoint matches the profile you name, so pass the right one.

| | Fast copy (default) | Shared copy (`--storage shared`) |
|---|---|---|
| What it writes | `experts.bin` with each expert as one page-aligned record, plus the core | Only the core and an index; experts are read from your checkpoint |
| Extra disk | About the model's size | About 1.3 GB |
| Speed | Full | Gemma 4 about the same; Qwen3.6 0.85× decode on short prompts, 0.92× at 20k tokens |
| Your checkpoint | Can be deleted afterwards | Must stay where it is, unchanged (checked on each open) |

`--side` (shared only) also copies the scales and biases, about 6% of the expert bytes, so each
expert takes 4 reads instead of 9. `--store-dir` picks where the copy goes. Solera never
overwrites a directory that holds something else. [docs/STORAGE.md](docs/STORAGE.md) covers the
lower-level `pack`, `index`, `verify` and `inspect` commands. `solera inspect <checkpoint>` reads
only the headers and reports whether a model suits this approach.

## Run

### Terminal chat

```bash
uv run solera run qwen36-35b
```

In-chat commands: `/set strategy <name>`, `/set context <N>`, `/stats`, `/clear`, `/bye`.
`--max-tokens` and `--temp` (default 0) are also available.

### Browser app

```bash
uv run solera app               # opens the browser with no model loaded; pick one there
uv run solera app qwen36-35b    # loads qwen36-35b first
```

This starts the server and opens `http://127.0.0.1:11500/`. The page has:

- A model, strategy and context picker. Switching unloads the current model before loading the
  next, so only one is ever in RAM. Unload frees it entirely.
- A thinking toggle, with the reasoning streamed into a collapsible block.
- File attachments: text, code, CSV, JSON, Markdown, HTML, DOCX/RTF and PDF (extracted locally
  using macOS `textutil` / `PDFKit`, or optional `pypdf` / `pdftotext`, and never saved to disk).
- Optional web search, off by default. Bring your own Brave, Tavily or Exa key, or a SearXNG URL,
  or use "Open" (Wikipedia and arXiv). Set it in Settings (saved to `$SOLERA_HOME/web.toml`, default
  `~/.solera/web.toml`, mode 0600) or with `SOLERA_WEB_PROVIDER`, `SOLERA_WEB_API_KEY` and
  `SOLERA_SEARXNG_URL`. Attached files are never sent to the search provider. Nothing else leaves
  the machine.
- Chat history kept in the browser, and prefill and decode tok/s for each reply.

### Server

```bash
uv run solera serve qwen36-35b
uv run solera serve --lazy --models-dir /Volumes/External/solera-models
```

The server listens on `127.0.0.1:11500` by default; set `--host` and `--port` to change it. It
handles one request at a time with one model in RAM. To connect a client, use:

- Base URL: `http://127.0.0.1:11500/v1`
- API key: any string
- Model: `<profile>:<strategy>`, e.g. `qwen36-35b:top4`, `gemma4-26b:top4`, `glm47-flash:top2`

```bash
curl http://127.0.0.1:11500/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen36-35b:top4","messages":[{"role":"user","content":"Hello"}]}'
```

Endpoints:

- `POST /v1/chat/completions`: streaming, tool calls, `reasoning_content`.
- `GET /v1/models`: every `model:strategy` ready on disk.
- `POST /v1/models/load`: takes `{"model": "...", "ram_gb": 8, "context": 65536}`; `ram_gb` and
  `context` are optional, and `{"context": N}` alone changes the context limit without reloading
  weights.
- `POST /v1/models/unload`.
- `GET /stats`.

With no model argument, or with `--lazy`, the server starts with nothing loaded and loads a model
on the first `/v1/models/load` or chat request that names one. `--models-dir DIR` (repeatable)
adds a directory to search for ready copies, named `<profile>` (fast) or `<profile>-shared`. To
see what a running server holds and what its last request did, run `uv run solera ps`.

### Flags for `run`, `app` and `serve`

| Flag | Effect |
|---|---|
| `<profile>:<strategy>` | Choose the strategy (see the model table) |
| `--ram-gb N` | Memory tier; it must be one the model has |
| `--cap N` | Experts per layer in the pool, overriding the tier |
| `--context N` | Prompt plus reply limit in tokens (default from the profile: 65536) |
| `--storage fast\|shared`, `--from`, `--store-dir`, `--side` | See [Get a model](#get-a-model) |

`uv run solera --help` lists every command.

## How it works

Solera loads the model with mlx-lm, then swaps each MoE layer's experts module for a pooled one.
The remaining weights (attention, embeddings, norms, routers, shared experts and dense layers) are
loaded from `core.safetensors` and stay in RAM: about 1.4 GB on Qwen3.6 and Gemma 4, 1.1 GB on
GLM-4.7-Flash. Vision towers and MTP heads are skipped.

**Experts on disk.** The fast copy stores each expert of each layer as one page-aligned record in
`experts.bin`, so loading an expert is one `pread`, made with the page cache bypassed. The shared
copy reads the same bytes from the checkpoint's stacked tensors: 9 ranges per expert, read in
parallel, or 4 with `--side`.

**The pool.** Each MoE layer holds at most `cap` experts in RAM, evicting the least recently
used. The tier sets the cap: Qwen3.6 71 at 10 GB and 136 at 15 GB (of 256 experts); Gemma 4 50,
35 and 20 at 10, 8 and 6 GB; GLM-4.7-Flash 20 at 10 GB.

**Strategies.** These decide what happens, during the reply, when a router pick isn't in the pool:

- `exact` reads every missing pick. The output matches stock mlx-lm.
- `topN` (`top4`, `top6`, `top2`) reads only missing picks among the router's top N. A missing
  pick below N is replaced by the best-scoring expert already in the pool, and the weights are
  computed for the experts actually used. The default reads half of the router's picks (4 of 8,
  or 2 of 4 for GLM).
- `fill71` (Qwen only) reads picks until the pool has been claimed within a 32-token window, then
  uses only what is resident.

The prompt always runs `exact`.

**Prompt processing (layer-major prefill).** The whole prompt goes through layer 0, then layer 1,
and so on, so each expert is read about once per prompt rather than once per chunk. Within a
layer, attention runs chunk by chunk, then the experts are read in groups of at most cap/2. A
background thread reads the next group while the GPU computes the current one. The last groups
read are the experts the prompt's final tokens wanted most, and they become the pool, so the reply
starts warm.

**Reply tokens (decode prefetch).** While layer *l* computes, Solera runs layer *l+1*'s router on
layer *l*'s input and reads its predicted top *k* early: k = 4 on Qwen3.6, 2 on GLM, off on
Gemma.

**Long contexts.** At head dims 256 and 512, MLX's fused attention builds the full score matrix,
which grows with chunk × context. With `attn_budget_mb` (256 MB by default) Solera splits prefill
attention into blocks of query rows to bound it. Each row still sees the same keys, so only
rounding changes.

**Prefix cache.** Up to 1 GB of KV snapshots (6 entries) lets a follow-up request reuse the
prompt it shares with an earlier one.

Adding a model family takes a router adapter, a layer-major `Steps` class and a profile; see
[docs/ADDING-A-MODEL.md](docs/ADDING-A-MODEL.md).

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
