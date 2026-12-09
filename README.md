# nvspool

NVSpool is an NVMe-spooled mixture-of-experts (MoE) runtime for Apple silicon Macs — run 26B–56B
language models in 6–10 GB RAM without holding the whole model in memory. The weights every token
uses stay in RAM; routed experts (and Qwen4's n-gram lookup tables) stay on the SSD behind a
fixed-size per-layer pool. Qwen4-35B-A3B (32.2 GB / 56B params) peaks at 7.7 GB on short prompts
and 9.2 GB at 34.5k context; Qwen3.6-35B-A3B (20.4 GB) peaks at 7.6–8.0 GB and 8.3 GB at 20k.

You can use it three ways: as an OpenAI-compatible server on `127.0.0.1:11500` (for OpenCode, Cline,
Continue, Open WebUI or any OpenAI SDK), as an offline browser chat app served from the same port,
or as a terminal chat.

[Benchmarks](#benchmarks) · [Models & strategies](#models--strategies) · [Install](#install--quick-start) · [Get a model](#get-a-model) · [Qwen4 preview](#try-qwen4-35b-a3b-preview) · [Run & API](#run) · [How it works](#how-it-works)

**Built on Apple MLX:** NVSpool runs directly on Apple's [MLX](https://github.com/ml-explore/mlx)
and [mlx-lm](https://github.com/ml-explore/mlx-lm) (not llama.cpp/GGUF) to take advantage of Apple
Silicon's unified memory and Metal kernels, using 4-bit MLX checkpoints from
[mlx-community](https://huggingface.co/mlx-community), Unsloth, or LM Studio. Model architecture
support tracks `mlx-lm` (currently pinned at MLX `0.32.2` / `mlx-lm 0.31.3` to match the benchmarks
below; Qwen4 uses the preview `mlx-lm` workaround until `mlx-lm 0.33` ships on PyPI).

Status: 0.1, in development. Apple silicon only. Tested on an M4 Max with 36 GB; 16 GB is the
intended minimum and hasn't been tested yet.

## Background

A 32 GB or 36 GB Mac has enough unified memory to load a 20–35B model by itself, but not enough to
keep it resident alongside containers, an IDE, browsers and build tools. On a 16 GB or 24 GB Mac,
models in the 20–40B range either won't fit at all or push the machine into OOM / aggressive
paging.

Sparse MoE models only use a small fraction of their parameters on any given token (for example,
Qwen3.6-35B-A3B activates 8 of 256 experts per layer). Keeping the always-used weights plus a
capped pool of hot experts in RAM — and streaming the rest from SSD with the OS page cache bypassed
— lets a 26B–35B model run in 6–10 GB while leaving the rest of the Mac usable.

## Benchmarks

All numbers measured on an M4 Max (36 GB), 4-bit MLX checkpoints, thinking off, greedy decoding
(Qwen4 on external USB-C NVMe SSD; Qwen3.6, Gemma 4 and GLM-4.7-Flash on internal SSD).

### Qwen4-35B-A3B (preview, 10 GB tier — cap 71)

A 56B-parameter (32.2 GB on disk) checkpoint with 11.5 GB of n-gram lookup tables (PLE) plus
18.1 GB of routed experts — too large to leave usable headroom in 36 GB RAM resident, and impossible
on 16–24 GB Macs. NVSpool streams both experts and PLE (bit-exact) from SSD, keeping only 1.51 GiB
of core weights always in RAM:

| Context / strategy (`cap = 71`) | Prefill | Decode | Peak OS RAM |
|---|---:|---:|---:|
| Short prompt — `exact` (zero skipped picks) | — | 16.4 tok/s | **7.7 GB** |
| Short prompt — `top6` | — | 19.5 tok/s | **7.7 GB** |
| Short prompt — `top4` *(default)* | — | **23.5 tok/s** | **7.7 GB** |
| Short prompt — `top2` | — | **29.4 tok/s** | **7.7 GB** |
| 4.3k tokens (`top4`) | 506 tok/s (8.4 s) | 21.8 tok/s | **8.5 GB** |
| 17.2k tokens (`top4`) | 701 tok/s (24.6 s) | 19.5 tok/s | **8.5 GB** |
| 34.5k tokens (`top4`) | **765 tok/s (45.2 s)** | **19.2 tok/s** | **9.2 GB** |

*Full 50-item quality benchmark scores for Qwen4-35B-A3B (HumanEval+, IFEval, MATH-500, MMLU-Pro)
and 65k/131k scaling are coming soon.*

### Qwen3.6-35B-A3B: short-context accuracy & speed (10 GB tier)

50-item subsets (`top4` with decode prefetch `k=4`):

| | Whole model in RAM (mlx-lm) | NVSpool, 10 GB tier (`top4`) |
|---|---:|---:|
| Peak memory | 20.3–20.8 GB | 7.6–8.0 GB |
| Decode | ~110 tok/s | 24–31 tok/s |
| Time to first token, short prompt | 0.1–0.2 s | 2.1–3.4 s |
| HumanEval+ | 45 / 50 | 47 / 50 |
| IFEval (strict) | 40 / 50 | 42 / 50 |
| MATH-500 | 48 / 50 | 48 / 50 |
| MMLU-Pro | 44 / 50 | 39 / 50 |

With 50 items, one item is 2 points; two runs of the whole model already differ by 2 items on
MMLU-Pro. On the full benchmark sets (pool simulated at cap 71), `top4` is at most 1.7 points below
the whole model on any of the four benchmarks (MMLU-Pro: 84.0% vs 85.7%; HumanEval+: 91.5% vs
91.5%; MATH-500: 97.0% vs 96.0%; IFEval: 84.5% vs 81.5%).

### Context-length scaling (Qwen3.6-35B-A3B, 10 GB tier vs whole model)

| Prompt length | Whole model prefill | NVSpool prefill | Whole model decode | NVSpool decode | Whole model peak RAM | NVSpool peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| Short (~170–500 tok) | 550–994 tok/s (0.1–0.2 s) | 27–70 tok/s (2.1–3.4 s) | ~110 tok/s | 24–31 tok/s | 20.3–20.8 GB | **7.6–8.0 GB** |
| Medium (20k tokens) | 618 tok/s (32.4 s) | **800 tok/s (25.0 s)** | 67.3 tok/s | 21.0 tok/s¹ | 30.2 GB | **8.3 GB** |
| Long (65k tokens) | —² | **500 tok/s (131.3 s)** | —² | 22.4 tok/s¹ | —² | **9.8 GB** |
| Very long (131k tokens) | —² | **300 tok/s (442.1 s)** | —² | 16.9 tok/s¹ | —² | **12.2 GB** |

¹ Measured prior to decode prefetch `k=4`. Medium prompts hit higher prefill tok/s than short
prompts because layer-major prefill spreads one fixed SSD pass over more tokens.
² Stock `mlx-lm` already reached 30.2 GB OS peak at 20k on the 36 GB Mac, leaving no headroom to
run 65k/131k resident without heavy swap.

### All three models at 20k context (NVSpool 10 GB tier vs whole model)

| Model (20k prompt) | Whole model prefill | NVSpool prefill | Whole model decode | NVSpool decode | Whole model peak RAM | NVSpool peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B (`top4`) | 618 tok/s (32.4 s) | **800 tok/s (25.0 s)** | 67.3 tok/s | 21.0 tok/s | 30.2 GB | **8.3 GB** |
| Gemma 4 26B-A4B (`top4`) | 1,070 tok/s (19.0 s) | 717 tok/s (28.4 s) | 77.7 tok/s | 32.3 tok/s | 19.3 GB | **9.4 GB** |
| GLM-4.7-Flash (`top2`) | 457 tok/s (44.0 s) | 340 tok/s (59.2 s) | 43.0 tok/s | 15.0 tok/s | 26.0 GB | **8.9 GB** |

On short prompts, **Gemma 4 26B-A4B (`top4`)** also offers smaller tiers: 36–38 tok/s at 10 GB,
23–26 tok/s at 8 GB, and 17 tok/s at the **6 GB tier** (useful on 16 GB Macs). **GLM-4.7-Flash**
decodes at 14–20 tok/s (`top2`) or 9–13 tok/s (`exact`, identical output to the whole model).

Full tables (including fast-vs-shared storage speedups) are in [docs/BENCHMARKS.md](https://github.com/jhdcho/nvspool/blob/main/docs/BENCHMARKS.md).

If you're dedicating the whole machine to inference and the model fits in RAM with room to spare,
plain mlx-lm is about 4× faster. NVSpool is for when it doesn't fit — or when you need RAM left over
for containers, IDEs and the rest of your dev stack.

## Models & strategies

| Profile | Checkpoint | Size | Tiers (GB) | Strategies (default first) |
|---|---|---:|---|---|
| `qwen36-35b` | `mlx-community/Qwen3.6-35B-A3B-4bit` | 20.4 GB | 10, 15 | `top4`, `top6`, `exact`, `fill71` |
| `qwen4-35b` *(preview)*¹ | `mlx-community/Qwen4-35B-A3B-4bit-text` | 31.3 GB | 10, 15 | `top4`, `top6`, `top2`, `exact`, `fill71` |
| `gemma4-26b` | `mlx-community/gemma-4-26b-a4b-it-4bit` | 15.3 GB | 6, 8, 10 | `top4`, `exact` |
| `glm47-flash` | `mlx-community/GLM-4.7-Flash-4bit` | 16.9 GB | 10 | `top2`, `exact` |

¹ **Qwen4-35B-A3B (`qwen4-35b`)** streams both its routed experts and its 11.5 GB n-gram lookup
tables from SSD (1.51 GiB stays in RAM), running the 31–32 GB (56B-parameter) model in **7.7 GB
peak RAM** (`23.5 tok/s` `top4`, `29.4 tok/s` `top2`, `16.4 tok/s` `exact`; `765 tok/s` prefill and
`9.2 GB` peak RAM at 34.5k context on an external NVMe SSD). Because Qwen4 MoE is not in PyPI
`mlx-lm` yet, see [Try Qwen4-35B-A3B (preview)](#try-qwen4-35b-a3b-preview) below for exact setup
commands.

The default tier is 10 GB and the default context limit is 65,536 (64K). All profiles are
**text-only** (vision towers are skipped; image inputs return HTTP 400). Profiles live in
[src/nvspool/profiles.toml](https://github.com/jhdcho/nvspool/blob/main/src/nvspool/profiles.toml). Each model keeps its own licence (Qwen3.6 /
Qwen4: Apache-2.0; GLM-4.7-Flash: MIT; Gemma 4: see its model card).

### What the strategies (`top4`, `top2`, `top6`, `exact`, `fill71`) mean

You pick a strategy by appending a tag to the model name (e.g. `qwen36-35b:exact`,
`glm47-flash:top2`). Prompt prefill always runs `exact`; strategies only control what happens
during reply token generation when a router-picked expert isn't in the RAM pool:

- **`exact`**: Reads every missing router pick from SSD. Output matches stock mlx-lm token for
  token, at slower decode speed (e.g. ~15–18 tok/s on Qwen3.6 10 GB; 9–13 tok/s on GLM-4.7-Flash).
- **`top4` / `top6` / `top2` (`topN`, default)**: Only reads missing experts among the router's
  highest-scoring *N* picks (default reads half: 4 of 8 for Qwen3.6 / Qwen4 / Gemma 4, 2 of 4 for
  GLM-4.7-Flash). Any lower-ranked miss is substituted with the best-scoring expert already in the
  RAM pool, and routing weights are computed over the experts actually used. Cuts SSD reads roughly
  in half for ~1.5–1.7× faster decode with minimal accuracy delta (see Benchmarks).
- **`fill71`** *(Qwen3.6 / Qwen4)*: Reads missing picks until the pool has been claimed within a
  32-token window, then decodes strictly from resident experts.

## Install & quick start

**Requirements:** Apple silicon Mac (macOS), Python 3.12–3.14, and an NVMe SSD (internal or fast
external USB-C; slow drives bottleneck decode).

```bash
uv tool install "nvspool[serve]"     # or: pip install "nvspool[serve]"
nvspool pull qwen36-35b
nvspool app qwen36-35b
```

`[serve]` installs FastAPI and uvicorn, which `serve` and `app` need. For terminal-only `nvspool run`,
`pip install nvspool` is enough.

*(Developing from source: `git clone https://github.com/jhdcho/nvspool && cd nvspool && uv sync --extra serve`,
then prefix commands with `uv run`.)*

## Get a model

### Quick setup guide — pick your path

Paths 1 and 2 are recommended for most users:

- **Path 1 *(Recommended — you already downloaded an MLX model, e.g. in LM Studio or Hugging Face)* → Shared copy**
  - **What "shared copy" means:** NVSpool shares your existing MLX folder with LM Studio / `mlx-lm` instead of duplicating the 20–30 GB model. It only writes a small **~1.3–1.5 GB** core + index (~1 s setup) and streams the rest straight from your existing files.
  - **Tradeoff:** Identical output and tiny extra disk space, at ~10–15% slower decode on Qwen3.6 / novel Qwen4 tokens (about the same on Gemma 4). Keep your original folder in place.
  ```bash
  nvspool app qwen36-35b --storage shared --from ~/path/to/Qwen3.6-35B-A3B-4bit
  ```

- **Path 2 *(Recommended — you haven't downloaded the model yet)* → Download & pack fast copy**
  - **What it does:** Downloads the 4-bit MLX checkpoint, repacks it into NVSpool's own single-read format (`experts.bin`, plus `ple.bin` on Qwen4), verifies 40 random records, and deletes the original download.
  - **Tradeoffs:** **Full speed** and ~1× final disk size (~15–31 GB). **Caveats:** requires **~2× the model's size in peak free SSD space during setup** (while both the download and packed copy exist), and **other MLX apps (LM Studio, plain `mlx-lm`) cannot open NVSpool's packed format** (add `--keep-download` or `--storage shared` if you want to share with other apps).
  ```bash
  nvspool pull qwen36-35b
  nvspool app qwen36-35b
  ```

- **Path 3 *(You already downloaded an MLX model and want maximum speed)* → Pack your own fast copy**
  - **What it does:** Converts your existing MLX folder into NVSpool's fast format (~30 s).
  - **Tradeoffs:** Uses ~1× extra SSD space (~18–31 GB) while both copies exist; once verified, you can delete the original download if you don't need it for other apps (or pass `--store-dir <dir>` to place the fast copy on another drive).
  ```bash
  nvspool app qwen36-35b --from ~/path/to/Qwen3.6-35B-A3B-4bit
  ```

After the first run on any path, later runs don't need `--from` (`nvspool app qwen36-35b`, or add `--storage shared` for Path 1).

### `nvspool pull` details & flags

`nvspool pull <model>` first looks for a matching 4-bit copy you already have in LM Studio's model
folders or the Hugging Face cache; otherwise it downloads from Hugging Face with resume and free-space
checks, writes into `~/.nvspool/models/` (set `NVSPOOL_HOME` to move it), verifies, and cleans up the
download.

| Flag | Effect |
|---|---|
| `--storage shared` | Keep the standard MLX checkpoint and set up a ~1.3–1.5 GB shared copy instead of packing |
| `--keep-download` | With the fast copy, keep the downloaded checkpoint |
| `--download-only` | Download only; set up no copy |
| `--force-download` | Ignore local copies |
| `--find` | List the local copies it would reuse, then exit |
| `--repo`, `--revision`, `--download-dir`, `--store-dir` | Override where it downloads from or writes to |

### Supported local checkpoint formats (`--from`)

Any `run`, `app` or `serve` command accepts `--from <dir>` (from `mlx-community`, `unsloth`, LM
Studio's MLX downloads, or your own `mlx_lm.convert` run) plus `--store-dir <dir>`. The checkpoint
must be in `mlx-lm` format:

- `config.json` plus sharded `*.safetensors` with `model.safetensors.index.json`.
- Routed experts stacked into one `[experts, …]` tensor per projection (`switch_mlp` layout). For
  Qwen4, per-head PLE tables (`ngram_embedding.{0..15}.*`, as in `mlx-community/*-4bit`,
  `mlx-community/*-4bit-text`, and `unsloth/Qwen4-35B-A3B-MLX-4bit`; `mlx-vlm`'s 128-shard
  `shards.{0..127}` layout is not supported yet).
- Quantized experts: MLX affine quantization in `config.json`'s `quantization` field (including
  mixed-bit per-module overrides such as Unsloth's 8-bit core + 4-bit experts), or
  `nvfp4`/`mxfp4`/`mxfp8`. The tiers are sized for 4-bit checkpoints.
- A `model_type` that the installed `mlx-lm` can build (`qwen4-35b` currently needs an `mlx-lm`
  build with `ml-explore/mlx-lm#2140` / `mlx-lm >= 0.33`).

GGUF files, the original Hugging Face BF16/FP8 releases (one tensor per expert), and GPTQ/AWQ
checkpoints don't work directly — convert them with `mlx_lm.convert --hf-path <repo> -q --q-bits 4`
first. `--from` doesn't check that the checkpoint matches the profile you name, so pass the right
one.

| | Fast copy (default) | Shared copy (`--storage shared`) |
|---|---|---|
| What it writes | `experts.bin` (one page-aligned record per expert; plus `ple.bin` on Qwen4) and `core.safetensors` | Only `core.safetensors` and an index; streams weights straight from your MLX folder |
| Extra disk | ~1× model size (~18–31 GB); ~2× peak during `pull` | ~1.3–1.5 GB (no duplicate weights) |
| Speed | Full speed | Gemma 4 about the same; Qwen3.6 ~15% slower short / ~8% at 20k; Qwen4 ~10–15% slower on first-seen tokens, nearly identical once warmed up |
| Other MLX apps (LM Studio, …) | Cannot open NVSpool's packed format (original download can be deleted) | Unchanged; both share the same checkpoint files (must stay in place) |

`--side` (shared only) also copies the scales and biases, about 6% of the expert bytes, so each
expert takes 4 reads instead of 9. `--store-dir` picks where the copy goes. NVSpool never
overwrites a directory that holds something else. [docs/STORAGE.md](https://github.com/jhdcho/nvspool/blob/main/docs/STORAGE.md) covers the
lower-level `pack`, `index`, `verify` and `inspect` commands. `nvspool inspect <checkpoint>` reads
only the headers and reports whether a model suits this approach.

## Try Qwen4-35B-A3B (preview)

Qwen4-35B-A3B needs a newer `mlx-lm` build than the pinned PyPI release (`ml-explore/mlx-lm#2140` /
`mlx-lm >= 0.33`). Until `mlx-lm` ships on PyPI, install `nvspool` into a small isolated venv with
the Qwen4 `mlx-lm` build (no `git clone` needed; requires [uv](https://docs.astral.sh/uv/)):

```bash
# 1. Isolated venv with Qwen4-capable mlx-lm + nvspool from PyPI
uv venv ~/.nvspool-qwen4 --python 3.13
uv pip install --python ~/.nvspool-qwen4/bin/python \
  "mlx>=0.32.4" \
  "git+https://github.com/jundot/mlx-lm.git@7b35ab57159442082a64f0a8282ea61b4940cd17" \
  fastapi uvicorn
uv pip install --python ~/.nvspool-qwen4/bin/python --no-deps nvspool

# 2. Download a compatible 4-bit MLX checkpoint (~31.3 GB; skip if you already have one)
#    Also works with mlx-community/Qwen4-35B-A3B-4bit or unsloth/Qwen4-35B-A3B-MLX-4bit.
#    (GGUF and mlx-vlm oQ4e-mtp shard builds are not supported.)
~/.nvspool-qwen4/bin/hf download mlx-community/Qwen4-35B-A3B-4bit-text \
  --local-dir ~/models/Qwen4-35B-A3B-4bit

# 3. Run in terminal (`run`) or browser UI (`app`) — pick ONE storage mode:
# Option A: Shared copy (recommended first try — ~1.5 GB extra disk, 1 s setup, keeps your folder)
~/.nvspool-qwen4/bin/nvspool run qwen4-35b --storage shared --from ~/models/Qwen4-35B-A3B-4bit

# Option B: Fast copy (needs ~31 GB extra disk during setup, ~30 s; delete original folder after)
~/.nvspool-qwen4/bin/nvspool run qwen4-35b --from ~/models/Qwen4-35B-A3B-4bit
```

- Swap `run` for `app` to open the browser UI at `http://127.0.0.1:11500/`, or `serve` for
  OpenCode / OpenAI clients.
- To store NVSpool's copy on an external SSD, add `--store-dir /Volumes/YourSSD/nvspool-models/qwen4-35b`
  (or set `NVSPOOL_HOME=/Volumes/YourSSD/nvspool`).
- After the first setup, later runs don't need `--from`:
  `~/.nvspool-qwen4/bin/nvspool run qwen4-35b --storage shared` (or omit `--storage shared` for fast).

## Run

Pass any supported profile name — `qwen36-35b`, `qwen4-35b`, `gemma4-26b`, or `glm47-flash` — with
an optional `:strategy` tag (`:top4`, `:top6`, `:top2`, `:exact`, `:fill71`). Run `nvspool models`
at any time to list every profile, its RAM tiers, valid strategies, and ready copies on disk.

### Terminal chat (`nvspool run`)

```bash
nvspool run qwen36-35b                       # default: top4, 10 GB tier
nvspool run qwen36-35b:exact --ram-gb 15     # zero skipped picks, larger 15 GB pool
nvspool run gemma4-26b --ram-gb 6            # 6 GB tier (good fit for 16 GB Macs)
nvspool run glm47-flash:top2 --storage shared
```

In-chat commands: `/set strategy <name>`, `/set context <N>`, `/stats`, `/clear`, `/bye`.
`--max-tokens` and `--temp` (default 0) are also available.

### Browser app (`nvspool app`)

```bash
nvspool app                                                  # open with nothing loaded; pick in the UI
nvspool app qwen36-35b                                       # preload qwen36-35b:top4
nvspool app gemma4-26b --ram-gb 6                            # preload Gemma 4 at the 6 GB tier
nvspool app --models-dir /Volumes/External/nvspool-models    # expose models stored on another drive
```

This starts the server and opens `http://127.0.0.1:11500/`. The page has:

- Model & strategy switcher in the header, plus live context-length control in Settings. Switching
  unloads the current model before loading the next, so only one is ever in RAM; Unload frees it
  entirely. Chat context is kept when switching models.
- A Think toggle (`Off` by default), streaming reasoning into a collapsible block.
- File attachments: text, code, CSV, JSON, Markdown, HTML, DOCX/RTF and PDF (extracted locally
  using macOS `textutil` / `PDFKit`, or optional `pypdf` / `pdftotext`, and never saved to disk).
- Optional web search, off by default. Bring your own Brave, Tavily or Exa key, or a SearXNG URL,
  or use "Open" (Wikipedia and arXiv). Set it in Settings (saved to `$NVSPOOL_HOME/web.toml`, default
  `~/.nvspool/web.toml`, mode 0600) or with `NVSPOOL_WEB_PROVIDER`, `NVSPOOL_WEB_API_KEY` and
  `NVSPOOL_SEARXNG_URL`. Attached files are never sent to the search provider. Nothing else leaves
  the machine.
- Local chat history sidebar (stored in browser `localStorage`) and per-reply prefill and decode
  tok/s stats.

### Server

```bash
nvspool serve qwen36-35b
nvspool serve --lazy --models-dir /Volumes/External/nvspool-models
```

The server listens on `127.0.0.1:11500` by default; set `--host` and `--port` to change it. It
keeps one model in RAM and supports **continuous concurrent batching** (`--max-batch 4` by default):

- **How batching works:** Incoming requests matching the active model and strategy prefill one at a
  time via layer-major prefill (preserving prefix cache reuse and 500–800 tok/s prefill), then share
  batched `[B, 1]` decode steps with independent per-request sampling, SSE streaming, and instant
  slot eviction on client disconnect. Model or strategy switches cleanly drain the active batch
  first.
- **Safety & RAM rules:** `exact` strategy is automatically capped at `max-batch 2` (diminishing
  returns beyond 2 on SSD), small-cap tiers (`cap = 20`) auto-cap to avoid pool thrashing, and a
  live KV/padding admission gate (`--kv-budget-mb`, `--max-pad-waste-mb 512`) defers batching
  widely mismatched prompt lengths. On `>= 24 GB` Macs where neither `--ram-gb` nor `--cap` is
  pinned, `--max-batch > 1` applies a logarithmic pool-cap bump (e.g. `cap 71 -> 95` at `B=2`,
  `71 -> 119` at `B=4`, ~+1.6/+3.3 GB) to cut shared-pool SSD misses in half (reaching **~51–53
  tok/s aggregate** across 4 concurrent streams on Qwen4-35B-A3B in ~11.6 GB RAM). Pass `--ram-gb`
  or `--cap` to keep the pool strictly pinned, or `--max-batch 1` for single-request mode.

To connect OpenCode, Cline, Continue, Open WebUI or any OpenAI SDK:

- Base URL: `http://127.0.0.1:11500/v1`
- API key: any string
- Model: `<profile>:<strategy>`, e.g. `qwen36-35b:top4`, `qwen4-35b:top4`, `gemma4-26b:top4`,
  `glm47-flash:top2`

```bash
curl http://127.0.0.1:11500/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen36-35b:top4","messages":[{"role":"user","content":"Hello"}]}'
```

Endpoints:

- `POST /v1/chat/completions`: streaming SSE, tool calls, and optional `thinking` (`false` by
  default), `reasoning_effort`, `web` (`false` by default) and `web_mode` (`"quick"` | `"deep"`).
- `GET /v1/models`: every `model:strategy` ready on disk.
- `POST /v1/models/load`: takes `{"model": "...", "ram_gb": 8, "context": 65536}`; `ram_gb` and
  `context` are optional, and `{"context": N}` alone changes the context limit without reloading
  weights.
- `POST /v1/models/unload`.
- `POST /v1/files/extract` (offline local text extraction) and `GET`/`POST /v1/web/config`.
- `GET /stats`.

With no model argument, or with `--lazy`, the server starts with nothing loaded (~0 GB MLX RAM) and
loads a model on the first `/v1/models/load` or chat request that names one. `--models-dir DIR`
(repeatable) adds a directory to search for ready copies, named `<profile>` (fast) or
`<profile>-shared`. To see what a running server holds and what its last request did, run
`nvspool ps`.

### Flags for `run`, `app` and `serve`

| Flag | Commands | Effect |
|---|---|---|
| `<profile>[:<strategy>]` | `run`, `app`, `serve` | Model profile (`qwen36-35b`, `qwen4-35b`, `gemma4-26b`, `glm47-flash`) + optional strategy tag (`:top4`, `:top6`, `:top2`, `:exact`) |
| `--ram-gb N` | `run`, `app`, `serve` | Memory tier from the model's tiers table (`15`, `10`, `8`, `6` — see `nvspool models`) |
| `--cap N` | `run`, `app`, `serve` | Experts per layer kept in RAM, overriding `--ram-gb` |
| `--context N` | `run`, `app`, `serve` | Prompt plus reply limit in tokens (default: `65536`; KV cache grows dynamically with prompt length) |
| `--storage fast\|shared`, `--from`, `--store-dir`, `--side` | `run`, `app`, `serve` | Storage mode & local checkpoint import (see [Get a model](#get-a-model)) |
| `--models-dir DIR` | `app`, `serve` | Directory of ready fast/shared stores to expose in the switcher & `/v1/models` (repeatable) |
| `--lazy` | `app`, `serve` | Start at ~0 GB MLX RAM without preloading; load on first selection or API request |
| `--host`, `--port` | `app`, `serve` | Server bind address and port (default: `127.0.0.1:11500`) |
| `--max-batch N` | `app`, `serve` | Max concurrent decode requests (default: `4`; `exact` auto-capped at `2`; logarithmic `cap` bump on `>= 24 GB` Macs unless `--ram-gb`/`--cap` is pinned; pass `1` to disable) |
| `--kv-budget-mb`, `--max-pad-waste-mb` | `app`, `serve` | Live KV cache (`2048` MiB) and left-padding waste (`512` MiB) admission caps for concurrent batching |
| `--max-tokens N`, `--temp T` | `run` | Reply token cap and sampling temperature (default: `0.0` greedy) |

`nvspool --help` and `nvspool <cmd> --help` print every option and model profile; `nvspool models`
lists all profiles and ready local copies.

## How it works

NVSpool loads the model with mlx-lm, then swaps each MoE layer's experts module for a pooled one
(and on Qwen4, also swaps layer 1's 11.5 GB n-gram lookup tables for a disk-backed, bit-exact row
cache in `ple.bin`). The remaining weights (attention, embeddings, norms, routers, shared experts
and dense layers) are loaded from `core.safetensors` and stay in RAM: about 1.4–1.5 GB on Qwen3.6,
Qwen4 and Gemma 4, 1.1 GB on GLM-4.7-Flash. Vision towers and MTP heads are skipped.

**Experts on disk (why not `mmap`, and SSD wear).** Standard `mmap` lets macOS pull the whole 20 GB
checkpoint into page cache, starving other apps and causing swap thrashing. Instead, NVSpool opens
the expert store with `F_NOCACHE` (page cache bypassed) and manages its own fixed-size pool. The
fast copy stores each expert as one page-aligned record in `experts.bin` (one `pread` per expert);
the shared copy reads the same bytes directly from the checkpoint's stacked tensors (9 ranges per
expert in parallel, or 4 with `--side`). Inference only issues **reads** — zero SSD writes per
token (SSD endurance / TBW is a write-wear limit, and `--storage shared` avoids even the one-time
pack write).

**The pool.** Each MoE layer holds at most `cap` experts in RAM, evicting the least recently used.
The tier sets the cap: Qwen3.6 and Qwen4 71 at 10 GB and 136 at 15 GB (of 256 experts); Gemma 4 50,
35 and 20 at 10, 8 and 6 GB; GLM-4.7-Flash 20 at 10 GB.

**Prompt processing (layer-major prefill).** The whole prompt goes through layer 0, then layer 1,
and so on, so each expert is read about once per prompt rather than once per chunk. Within a layer,
attention runs chunk by chunk, then the experts are read in groups of at most cap/2. A background
thread reads the next group while the GPU computes the current one. The last groups read are the
experts the prompt's final tokens wanted most, and they become the pool, so the reply starts warm.

**Reply tokens (decode prefetch).** While layer *l* computes, NVSpool runs layer *l+1*'s router on
layer *l*'s input and reads its predicted top *k* early: k = 4 on Qwen3.6 and Qwen4, 2 on GLM, off
on Gemma.

**Long contexts.** At head dims 256 and 512, MLX's fused attention builds the full score matrix,
which grows with chunk × context. With `attn_budget_mb` (256 MB by default) NVSpool splits prefill
attention into blocks of query rows to bound it. Each row still sees the same keys, so only
rounding changes.

**Prefix cache.** Up to 1 GB of KV snapshots (6 entries) lets a follow-up request reuse the prompt
it shares with an earlier one.

Adding a model family takes a router adapter, a layer-major `Steps` class and a profile; see
[docs/ADDING-A-MODEL.md](https://github.com/jhdcho/nvspool/blob/main/docs/ADDING-A-MODEL.md).

## Licence

Apache-2.0. See [LICENSE](https://github.com/jhdcho/nvspool/blob/main/LICENSE) and [NOTICE](https://github.com/jhdcho/nvspool/blob/main/NOTICE).
