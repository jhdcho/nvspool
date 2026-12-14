# nvspool

NVSpool is an NVMe-spooled inference runtime for Apple silicon Macs — run 26B–56B MoE models in
**6–10 GB RAM**, or step up to **~16–21 GB RAM** for `100k+` context lossless 4-bit dense models
(`Qwen3.8-27B` at `54–75 tok/s` through `128k`) and full-speed resident-expert `Qwen4-35B-A3B` with
native Q4 MTP speculative decoding (`106–121 tok/s` at `21.1–21.4 GiB`, `~11.5 GiB` smaller than the
32.2 GB checkpoint).

You can use it three ways: as an OpenAI-compatible server on `127.0.0.1:11500` (for OpenCode, Cline,
Continue, Open WebUI or any OpenAI SDK), as an offline browser chat app served from the same port,
or as a terminal chat.

[Install & quick start](#install--quick-start) · [Models & strategies](#models--strategies) · [Get a model](#get-a-model) · [Qwen4 & MTP setup](#try-qwen4-35b-a3b--qwen38-27b-preview) · [Dense 4-bit (`nvspool dense`)](docs/DENSE.md) · [Run & API](#run) · [Benchmarks](#benchmarks) · [Accuracy](#accuracy-tests-run) · [How it works](#background--how-it-works)

**Built on Apple MLX:** NVSpool runs directly on Apple's [MLX](https://github.com/ml-explore/mlx)
and [mlx-lm](https://github.com/ml-explore/mlx-lm) (not llama.cpp/GGUF) to take advantage of Apple
Silicon's unified memory and Metal kernels, using 4-bit MLX checkpoints from
[mlx-community](https://huggingface.co/mlx-community), Unsloth, or LM Studio. Model architecture
support tracks `mlx-lm` (currently pinned at MLX `0.32.2` / `mlx-lm 0.31.3` to match the benchmarks
below; Qwen4 uses the preview `mlx-lm` workaround until `mlx-lm 0.33` ships on PyPI).

Status: 0.2, in development. Apple silicon only. Tested on an M4 Max with 36 GB; 16 GB is the
intended minimum and hasn't been tested yet.

## Install & quick start

**Requirements:** Apple silicon Mac (macOS), Python 3.12–3.14, and an NVMe SSD (internal or fast
external USB-C; slow drives bottleneck decode).

```bash
uv tool install "nvspool[serve]"     # or: pip install "nvspool[serve]"
```

`[serve]` installs FastAPI and uvicorn, which `serve` and `app` need. For terminal-only `nvspool run`,
`pip install nvspool` is enough.

> **Using `Qwen4-35B-A3B` or `Qwen3.8-27B`?** Both require `mlx-lm >= 0.33` (PR `#2140`), so use
> the 3-line isolated venv setup in [Try Qwen4-35B-A3B & Qwen3.8-27B](#try-qwen4-35b-a3b--qwen38-27b-preview)
> below until `mlx-lm 0.33` ships on PyPI. (`Qwen3.6-35B-A3B`, `Gemma 4`, and `GLM-4.7-Flash` work
> straight out of `uv tool install "nvspool[serve]"`.)

*(Developing from source: `git clone https://github.com/jhdcho/nvspool && cd nvspool && uv sync --extra serve`,
then prefix commands with `uv run`.)*

### Quick start: Default (`< 10 GB`) vs `:turbo` (`~14–23 GiB`)

NVSpool offers two primary modes:

- **Default mode (bare model name — `< 10 GB` RAM):** Streams routed experts from SSD so 26B–56B MoE models run comfortably on 16–24 GB Macs alongside browsers and IDEs. Available on **all 5 MoE models** (`qwen4-35b`, `qwen36-35b`, `gemma4-26b`, `glm47-flash`, `inkling2-mini`).
- **`:turbo` mode (`<model>:turbo` — `~14–23 GiB` through `64k–128k`):** Preloads all experts into unified RAM with zero-sync GPU `Resident-Bypass`, sorted `gather_qmm`, `mx.async_eval` pipelining, and NVMe `PrefixStateCache` (plus Fixed `D=5` MTP + bitwise Q4 QSA on `qwen4-35b:turbo`, and `30×` GDN fusion on `qwen36-35b:turbo`) — matching or beating stock `mlx-lm` speed while using **2–10 GB less RAM** at long context. Available on **all 5 MoE models**.
- **`qwen38-27b` (dense 27B — no `< 10 GB` mode):** Because `Qwen3.8-27B` is a **dense** model (every parameter is active every token, with no sparse experts to spool), it is the only supported model without a sub-10 GB default and runs in a single lossless 4-bit mode (**`15.7–18.1 GiB` through `128k`**, `54–75 tok/s` with built-in MTP).

```bash
# 1. Default (< 10 GB RAM on all 5 MoE models — leaves room for IDEs & browsers)
nvspool pull qwen36-35b && nvspool app qwen36-35b   # 7.6–8.3 GB (short–20k)
nvspool pull qwen4-35b  && nvspool app qwen4-35b    # 7.7–9.2 GiB (short–34.5k), 10.6 / 13.9 GiB (64k/128k)
nvspool pull gemma4-26b && nvspool app gemma4-26b   # 6–9.4 GB (use --ram-gb 6 on 16 GB Macs)
nvspool pull glm47-flash && nvspool app glm47-flash # 8.9 GB (20k)
nvspool pull inkling2-mini && nvspool app inkling2-mini # 8.3–10.0 GB (short–20k; preview mlx-lm#2086)

# 2. :turbo (~14–23 GiB all-resident pure-GPU mode — available on all 5 MoE models)
nvspool pull qwen4-35b --with-mtp
nvspool app qwen4-35b:turbo     # ~21–23 GiB through 128k, Fixed D=5 MTP, 83–121 tok/s
nvspool app qwen36-35b:turbo    # ~19.7–21.9 GiB through 128k, 30x GDN fusion + Q8 KV, 98 / 69 tok/s (short / 20k)
nvspool app gemma4-26b:turbo    # ~14.5–16.8 GiB through 128k, split-router bypass + Q8 global KV, 103 / 76 tok/s
nvspool app glm47-flash:turbo   # ~16.9–21.9 GiB through 64k, all-resident MLA, 72 / 36 tok/s (short / 20k)
nvspool app inkling2-mini:turbo # ~17.4–22.2 GiB through 128k (preview mlx-lm#2086), 39 / 35 tok/s, 401 tok/s @ 128k

# 3. Dense (Qwen3.8-27B — the only model without a < 10 GB mode; 15.7–18.1 GiB through 128k)
nvspool pull qwen38-27b
nvspool app qwen38-27b         # routes automatically to `nvspool dense` (see docs/DENSE.md)
```

Run `nvspool models` to see the primary modes and ready local stores, or `nvspool models --all` for
every advanced/legacy strategy tag (`:top4`, `:top6`, `:top2`, `:exact`, `:fill71`, `:top4fast`,
`:exactfast`, `:exactfast-mtp`).

## Models & strategies

| Profile | Architecture | Checkpoint | Size | Default (`< 10 GB`) | `:turbo` (All-Resident) |
|---|---|---|---:|---|---|
| `qwen4-35b` *(preview)*¹ | MoE + PLE | `mlx-community/Qwen4-35B-A3B-4bit-text` (+ `0.45 GiB` MTP) | 31.3 GB | **Yes** — `qwen4-35b` (`< 10 GB`, `cap=71`) | **Yes** — `qwen4-35b:turbo` (`~21–23 GiB` @ `128k`, MTP `D=5`, `83–121 tok/s`) |
| `qwen36-35b` | MoE (GDN+GQA) | `mlx-community/Qwen3.6-35B-A3B-4bit` | 20.4 GB | **Yes** — `qwen36-35b` (`10 GB`, `cap=71`) | **Yes** — `qwen36-35b:turbo` (`~19.7–21.9 GiB` @ `128k`, 30× GDN + Q8 KV, `98 / 69 tok/s`) |
| `gemma4-26b` | MoE (SWA+GQA) | `mlx-community/gemma-4-26b-a4b-it-4bit` | 15.3 GB | **Yes** — `gemma4-26b` (`6 / 8 / 10 GB` tiers) | **Yes** — `gemma4-26b:turbo` (`~14.5–16.8 GiB` @ `128k`, Q8 global KV, `103 / 76 tok/s`) |
| `glm47-flash` | MoE (MLA) | `mlx-community/GLM-4.7-Flash-4bit` | 16.9 GB | **Yes** — `glm47-flash` (`10 GB`, `cap=20`) | **Yes** — `glm47-flash:turbo` (`~16.9–21.9 GiB` @ `64k`, all-resident MLA, `72 / 36 tok/s`) |
| `inkling2-mini` *(preview)* | Looped MoE | `mlx-community/Inkling-2-Mini-4bit` *(requires `mlx-lm#2086`)* | 17.3 GB | **Yes** — `inkling2-mini` (`6 / 8 / 10 GB` asymmetric) | **Yes** — `inkling2-mini:turbo` (`~17.4–22.2 GiB` @ `128k`, `401 tok/s` @ `128k`, `39 / 35 tok/s`) |
| `qwen38-27b` *(dense)*² | Dense 27B | `mlx-community/Qwen3.8-27B-4bit` *(bundles `0.22 GiB` MTP)* | 14.3 GB | **No** *(dense — `15.7–18.1 GiB` through `128k`, `54–75 tok/s`)* | *(single lossless dense mode — [docs/DENSE.md](docs/DENSE.md))* |

¹ **Qwen4-35B-A3B (`qwen4-35b`)** is a 56B-parameter model (35B MoE + 21B PLE n-gram lookup tables,
`31–32 GB` in 4-bit). NVSpool streams both its routed experts and its 11.5 GB n-gram lookup tables
from SSD (1.51 GiB stays in RAM), running in **7.7 GB peak RAM** (`23.5 tok/s` default `top4`;
`765 tok/s` prefill and `9.2 GB` peak RAM at 34.5k context on an external NVMe SSD). Passing
**`qwen4-35b:turbo`** to `nvspool app` or `nvspool serve` automatically routes to the accelerated
`nvspool qwen4-fast` MTP engine (`21.1–23.0 GiB` phys / `19.5–21.1 GiB` Metal through `128k`). See
[Try Qwen4-35B-A3B (preview)](#try-qwen4-35b-a3b--qwen38-27b-preview) below for exact setup commands.  
² **`Qwen3.8-27B` (`qwen38-27b`)** is a dense 27B hybrid model (`48×` GDN + `16×` GQA) with
built-in MTP weights — the only supported model without a `< 10 GB` expert-spooled mode.
`nvspool app qwen38-27b` and `nvspool serve qwen38-27b` route directly to `nvspool dense`
([docs/DENSE.md](docs/DENSE.md)).

The default MoE tier is 10 GB and the default context limit is 65,536 (64K). All profiles are
**text-only** (vision towers are skipped; image inputs return HTTP 400). MoE profiles live in
[src/nvspool/profiles.toml](https://github.com/jhdcho/nvspool/blob/main/src/nvspool/profiles.toml). Each model keeps its own licence (Qwen3.6 /
Qwen3.8 / Qwen4: Apache-2.0; GLM-4.7-Flash: MIT; Gemma 4 / Inkling 2 Mini: see their model cards).

### Advanced strategies (power users)

All legacy and fine-grained strategy tags remain fully supported via `<profile>:<strategy>` (run
`nvspool models --all` to list every tag). Prompt prefill always runs `exact`; strategies control
reply-token routing and optional acceleration:

- **`turbo`** *(all 5 MoE models)*:
  - **`qwen4-35b:turbo`** *(alias `exactfast-mtp`, `cap=256`, `~21.1–23.0 GiB` through `128k`)*:
    Holds all 256 routed experts in RAM with pure-GPU 0-sync `Resident-Bypass`, adds the `0.45 GiB`
    Q4 MTP sidecar + zero-copy `Qwen4ReplaySSM` (Fixed `D=5`), exact `CompactQSAIndexerCache` +
    bitwise Metal Q4 Quantized-QSA KV, multi-turn NVMe `PrefixStateCache`, and streams the 11.5 GB
    PLE tables from NVMe (**`83–121 tok/s`** through `128k`, `863–980 tok/s` prefill; MTP
    automatically disables for `cap < 256` or `B >= 2`).
  - **`qwen36-35b:turbo` / `gemma4-26b:turbo` / `glm47-flash:turbo` / `inkling2-mini:turbo`** *(generalized `nvspool.turbo`, `~14.5–22.2 GiB` through `64k–128k`)*:
    Preloads all experts into Path-C slot tensors with 0-sync pure-GPU `Resident-Bypass`, sorted
    `gather_qmm`, `mx.async_eval` decode pipelining, NVMe `PrefixStateCache` (including
    `RotatingKVCache` & `CacheList`), Q8 global KV on Qwen3.6 / Gemma 4, and `30×` GDN `in_proj`
    fusion on Qwen3.6.
- **`top4fast`** *(`qwen4-35b:top4fast` / `nvspool qwen4-fast --preset default`, `cap=90`, `~8.8–9.9 GiB` at `4k–32k`, `11.6–14.9 GiB` at `64k–128k`)*:
  Stacks load-time `GdnFusion` (`30×` GDN 4→1 `in_proj`), zero-copy `DiskEmbedTokens`, NVMe
  `PrefixStateCache`, and `Blocked Q-SDPA` (native `bf16` QSA active) to reinvest reclaimed RAM into
  `+19` free experts (`25.5–28.7 tok/s`, MTP off).
- **`exactfast`** *(`qwen4-35b:exactfast`, `cap=256`, `~20.4–21.6 GiB` at `4k–64k`)*: All 256
  routed experts resident (`0` SSD expert reads, `50.4–55.1 tok/s` lossless 8-of-8, MTP off) while
  keeping the 11.5 GB PLE tables on NVMe.
- **`top4` / `top6` / `top2` (`topN`, MoE default)**: Only reads missing experts among the router's
  highest-scoring *N* picks (default reads half: 4 of 8 for Qwen3.6 / Qwen4 / Gemma 4, 2 of 4 for
  GLM-4.7-Flash). Lower-ranked misses substitute with the best-scoring resident expert, cutting SSD
  reads in half for `~1.5–1.7×` faster decode with minimal accuracy delta.
- **`exact`**: Reads every missing router pick from SSD. Output matches stock `mlx-lm` token for
  token, at slower decode speed (e.g. `~15–18 tok/s` on Qwen3.6 10 GB; `9–13 tok/s` on GLM-4.7-Flash).
- **`fill71`** *(Qwen3.6 / Qwen4)*: Reads missing picks until the pool has been claimed within a
  32-token window, then decodes strictly from resident experts.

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

#### Getting MTP weights (`Qwen4-35B-A3B` and `Qwen3.8-27B`)
- **`Qwen4-35B-A3B` (`:turbo` / `exactfast-mtp`):** The `mlx-community/Qwen4-35B-A3B-4bit-text` checkpoint does not bundle MTP weights yet.
  - On **Path 2 (`nvspool pull`)** (works with both fast and `--storage shared`, and also updates an already-pulled store in place): `--with-mtp` is all you need:
    ```bash
    nvspool pull qwen4-35b --with-mtp                    # fast store + 0.45 GiB mtp_q4.safetensors
    nvspool pull qwen4-35b --storage shared --with-mtp   # shared store + 0.45 GiB mtp_q4.safetensors
    ```
  - On **Path 1 or Path 3** (if you set up a store via `nvspool app qwen4-35b --from <dir>`): `--from` does not fetch MTP, so run one extra command to add the `0.45 GiB` MTP sidecar into that store:
    ```bash
    nvspool qwen4-fast fetch-mtp --store-dir ~/.nvspool/models/qwen4-35b
    ```
- **`Qwen3.8-27B` (`nvspool dense`):** The standard 4-bit checkpoint (`mlx-community/Qwen3.8-27B-4bit`) already bundles its `0.223 GiB` MTP head natively — no `--with-mtp` flag is needed (see [docs/DENSE.md](docs/DENSE.md)).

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
| `--with-mtp` | `qwen4-35b`: HTTP-Range fetch and Q4-quantize the `~0.45 GiB` `mtp_q4.safetensors` sidecar (never downloads the 70 GB BF16 checkpoint) |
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

## Try Qwen4-35B-A3B & Qwen3.8-27B (preview)

`Qwen4-35B-A3B` and `Qwen3.8-27B` need a newer `mlx-lm` build than the pinned PyPI release
(`ml-explore/mlx-lm#2140` / `mlx-lm >= 0.33`). Until `mlx-lm 0.33` ships on PyPI, install `nvspool`
into a small isolated venv with the preview `mlx-lm` build (requires [uv](https://docs.astral.sh/uv/)):

```bash
# 1. Isolated venv with Qwen4 + Qwen3.8 capable mlx-lm + nvspool
uv venv ~/.nvspool-qwen4 --python 3.13
uv pip install --python ~/.nvspool-qwen4/bin/python \
  "mlx>=0.32.4" \
  "git+https://github.com/jundot/mlx-lm.git@7b35ab57159442082a64f0a8282ea61b4940cd17" \
  fastapi uvicorn
uv pip install --python ~/.nvspool-qwen4/bin/python --no-deps nvspool

# 2a. Pull & run Qwen4-35B-A3B (+ optional 0.45 GiB Q4 MTP sidecar for :turbo)
~/.nvspool-qwen4/bin/nvspool pull qwen4-35b --with-mtp
~/.nvspool-qwen4/bin/nvspool app qwen4-35b:turbo   # ~21–24 GiB RAM up to 128k, 72–121 tok/s MTP
~/.nvspool-qwen4/bin/nvspool app qwen4-35b         # < 10 GB default (top4, cap=71, ~7.7 GiB RAM)

# 2b. Pull & run Qwen3.8-27B (lossless 4-bit dense, built-in MTP, ~15.7–18.1 GiB up to 128k)
~/.nvspool-qwen4/bin/nvspool pull qwen38-27b
~/.nvspool-qwen4/bin/nvspool app qwen38-27b
```

- `nvspool app` and `nvspool serve` run a **unified single-server switcher** (`http://127.0.0.1:11500/`)
  with live unload-before-load switching across all local models in one UI dropdown — including
  `qwen4-35b` (`:top4`, `:turbo`, `:top4fast`), `qwen38-27b` (dense 4-bit), `qwen36-35b`,
  `gemma4-26b`, and `glm47-flash` (legacy aliases `:exactfast` and `:exactfast-mtp` also accepted).
- To store NVSpool's copy on an external SSD, pass `--store-dir /Volumes/YourSSD/nvspool-models/qwen4-35b`
  (or set `NVSPOOL_HOME=/Volumes/YourSSD/nvspool`).
- For **lossless 4-bit dense models** (`Qwen3.8-27B` in `15.7–18.1 GiB` through `128k` context),
  use the same Qwen4/Qwen3.8 venv with `nvspool app qwen38-27b` (`nvspool dense`) — see [docs/DENSE.md](docs/DENSE.md).

## Run

Pass any supported profile name — `qwen36-35b`, `qwen4-35b`, `qwen38-27b`, `gemma4-26b`, or
`glm47-flash` — with an optional `:strategy` tag (`:turbo`, `:top4`, `:top6`, `:top2`, `:exact`,
`:fill71`). Run `nvspool models` at any time to list every profile, its RAM tiers, valid
strategies, and ready copies on disk.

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
nvspool app qwen4-35b:turbo                                  # preload Qwen4 :turbo (Fixed D=5 MTP)
nvspool app qwen38-27b                                       # preload Qwen3.8-27B dense 4-bit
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
nvspool serve qwen4-35b:turbo
nvspool serve --lazy --models-dir /Volumes/External/nvspool-models
```

The server listens on `127.0.0.1:11500` by default; set `--host` and `--port` to change it. It
handles one request at a time with one model in RAM. To connect OpenCode, Cline, Continue, Open
WebUI or any OpenAI SDK:

- Base URL: `http://127.0.0.1:11500/v1`
- API key: any string
- Model: `<profile>` or `<profile>:<strategy>`, e.g. `qwen36-35b:top4`, `qwen4-35b:turbo`,
  `qwen4-35b:top4`, `qwen38-27b`, `gemma4-26b:top4`, `glm47-flash:top2`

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
| `<profile>[:<strategy>]` | `run`, `app`, `serve` | Model profile (`qwen36-35b`, `qwen4-35b`, `qwen38-27b`, `gemma4-26b`, `glm47-flash`) + optional strategy tag (`:turbo`, `:top4`, `:top6`, `:top2`, `:exact`) |
| `--ram-gb N` | `run`, `app`, `serve` | Memory tier from the model's tiers table (`15`, `10`, `8`, `6` — see `nvspool models`) |
| `--cap N` | `run`, `app`, `serve` | Experts per layer kept in RAM, overriding `--ram-gb` |
| `--context N` | `run`, `app`, `serve` | Prompt plus reply limit in tokens (default: `65536`; KV cache grows dynamically with prompt length) |
| `--storage fast\|shared`, `--from`, `--store-dir`, `--side` | `run`, `app`, `serve` | Storage mode & local checkpoint import (see [Get a model](#get-a-model)) |
| `--models-dir DIR` | `app`, `serve` | Directory of ready fast/shared stores to expose in the switcher & `/v1/models` (repeatable) |
| `--lazy` | `app`, `serve` | Start at ~0 GB MLX RAM without preloading; load on first selection or API request |
| `--host`, `--port` | `app`, `serve` | Server bind address and port (default: `127.0.0.1:11500`) |
| `--max-tokens N`, `--temp T` | `run` | Reply token cap and sampling temperature (default: `0.0` greedy) |

`nvspool --help` and `nvspool <cmd> --help` print every option and model profile; `nvspool models`
lists all profiles and ready local copies.

## Benchmarks

All measured numbers below were recorded on an M4 Max (36 GB), 4-bit MLX checkpoints, greedy
decoding (`Qwen4-35B-A3B` and `Qwen3.8-27B` on an external USB-C NVMe SSD; `Qwen3.6`, `Gemma 4`,
and `GLM-4.7-Flash` on internal SSD).

### Variants at a glance

#### 1. `< 10 GB` RAM variants

Keep your Mac responsive alongside IDEs, browsers, and containers while streaming routed experts
(and Qwen4's 11.5 GB PLE n-gram tables) directly from NVMe with `F_NOCACHE`:

| Model | Variant / CLI | Peak OS RAM | Decode speed | Notes |
|---|---|---:|---:|---|
| **Qwen4-35B-A3B** *(56B total, 32.2 GB)* | `qwen4-35b` (`:top4`, `cap=71`) | **7.7–9.2 GiB** (`8k–34.5k`) · **10.6 / 13.9 GiB** (`64k/128k`) | 19.1–25.2 tok/s | Streams experts + 11.5 GB PLE (`1.51 GiB` core in RAM) |
| **Qwen4-35B-A3B** *(accelerated)* | `qwen4-35b:top4fast` (`cap=90`) | **8.8–9.9 GiB** (`4k–32k`) · **11.6 / 14.9 GiB** (`64k/128k`) | **22.9–28.7 tok/s** | GDN fusion + DiskEmbed + Blocked Q-SDPA (`+20%` @ `128k`, `+3.12 pp` Tier-2; MTP off) |
| **Qwen3.6-35B-A3B** *(20.4 GB)* | `qwen36-35b` (`:top4`, `cap=71`) | **7.6–8.3 GB** (`short–20k`) | 21–31 tok/s | 9.8 GB @ 65k, 12.2 GB @ 131k |
| **Gemma 4 26B-A4B** *(15.3 GB)* | `gemma4-26b` (`:top4`, `6/8/10 GB` tiers) | **6–9.4 GB** (`short–20k`) | 17–38 tok/s | 6 GB tier fits 16 GB Macs |
| **GLM-4.7-Flash** *(16.9 GB)* | `glm47-flash` (`:top2`, `cap=20`) | **8.9 GB** (`20k`) | 14–20 tok/s | 4 router picks (`top2` reads top 2) |
| **Inkling 2 Mini** *(preview)* | `feat/inkling2-mini` branch | **< 10 GB** | — | Preview branch pending upstream `mlx-lm#2086` |

#### 2. `< 20 GB` (`~16–24 GB`) variants for `100k+` context & high speed

For 24–36 GB Macs when you want **zero skipped expert picks**, **128k context**, or **100+ tok/s**
speculative decode without OOMing on the full un-offloaded checkpoint:

| Model | Variant / CLI | Peak OS RAM | Context tested | Decode speed | Why it exists |
|---|---|---:|---:|---:|---|
| **Qwen3.8-27B** *(dense 4-bit)* | `nvspool app qwen38-27b` ([docs/DENSE.md](docs/DENSE.md)) | **15.65–18.10 GiB** | **up to 128k** | **53.9–74.8 tok/s** (`512–8k`) · **24.7 / 15.8 tok/s** (`64k/128k`) | Stock `mlx-lm` hits `24.4 / 28.2 GiB` (`bf16` KV) and `21.6 / 25.8 GiB` (`--kv-bits 4`) at `32k/64k`; `nvspool dense` stays `<= 18.1 GiB` through `128k` at `1.5–2.3×` faster decode with `+1.50 pp` holdout parity |
| **Qwen4-35B-A3B** *(all experts resident)* | `nvspool app qwen4-35b:exactfast` (`cap=256`, MTP off) | **20.37–21.63 GiB** (`4k–64k`) · `26.20 GiB` (`128k`) | **up to 128k** | **50.4–55.1 tok/s** (`4k–64k`) · `5.5 tok/s`¹ (`128k`) | All 256 experts in RAM (`0` expert misses) + 11.5 GB PLE & 0.27 GB embeds on SSD (`~11.5 GiB` below 32.2 GB un-offloaded); concurrent-batch ready |
| **Qwen4-35B-A3B `:turbo`** *(hero, Fixed `D=5` MTP)* | `nvspool app qwen4-35b:turbo` *(alias `exactfast-mtp`, `cap=256`)* | **21.10–21.42 GiB** (`4k–32k`) · **23.11 / 24.40 GiB** (`64k/128k`) | **up to 128k** | **106.5–120.9 tok/s** (`512–8k`) · **71.6** (`32k`) · **133.4 / 125.8 tok/s**² (`64k/128k`) | Adds `0.45 GiB` Q4 MTP sidecar + zero-copy `ReplaySSM`; stays **`24.4 GiB`** & **`500 tok/s` prefill** all the way to **`128k`** (`>7×` stock `exact`) |

¹ At `128k`, non-MTP `exactfast`'s `26.20 GiB` peak hit macOS 36 GB wired-memory pressure during decode, whereas `exactfast-mtp` (`mtp_chunked`) peaked `1.80 GiB` lower at `24.40 GiB` with zero throttling (`verify = 34.9 ms`).  
² `64k`/`128k` decode on `exactfast-mtp` achieved `AL = 5.95`/`5.80` on the repeated-block extended fixture (`verify = 33.4 / 34.9 ms`, `mtp_step = 2.15 ms`, `0` PLE rollback reads — corresponding to **`~85–95 tok/s`** at typical `AL = 3.9–4.4` on varied `128k` text).

### Key benchmarks (Prefill, Decode, RAM)

Comparison across **Qwen3.8-27B**, **Qwen4 `< 10 GB`**, and **Qwen4 `~20–24 GB`** vs. Stock
`mlx-lm` (including built-in `--kv-bits 4` on Qwen3.8 and a fair disk-read PLE-only baseline on
Qwen4) and Stock MTP. Rows marked *Reported / Estimated* cannot fit un-offloaded on a 36 GB Mac
(`30.0–36+ GiB` raw weights + KV/workspace):

| Model & Mode | Source | Prefill (`4k / 8k / 32k / 64k / 128k`) | Decode (`512 / 4k / 8k / 32k / 64k / 128k`) | Peak OS RAM (`4k / 8k / 32k / 64k / 128k`) |
|---|---|---:|---:|---:|
| **Qwen3.8-27B** — Stock Q4 (`mlx-lm`, `bf16` KV, no MTP) | Measured | `196.3 / 187.2 / 174.3 / 92.9 / —` tok/s | `20.1 / 19.3 / 17.2 / 18.6 / 16.5 / —` tok/s | `19.48 / 21.96 / 24.40 / 28.24 / —` GiB |
| **Qwen3.8-27B** — Stock Q4 (`mlx-lm --kv-bits 4`, no MTP) | Measured | `— / — / 180.8 / 158.4 / —` tok/s | `— / — / — / 16.3 / 13.7 / —` tok/s | `— / — / 21.64 / 25.80 / —` GiB |
| **Qwen3.8-27B** — Stock MTP baseline *(R1 `D=5`)* | Measured | `192.7 / 189.1 / ~165 / — / —` tok/s | `63.1 / 40.3 / 44.5 / — / — / —` tok/s *(Tier-2 `43.2` mean)* | `16.39 / 16.48 / 17.56 / ~21+ / —` GiB |
| **Qwen3.8-27B** — `nvspool dense` *(Champion A2)* | Measured | **`200.8 / 195.2 / 164.7 / 134.8 / 89.4`** tok/s | **`74.8 / 53.9 / 63.5 / 38.1 / 24.7 / 15.8`** tok/s *(Tier-2 `55.3` med)* | **`15.65 / 15.68 / 16.13 / 16.77 / 18.10`** GiB |
| **Qwen4-35B-A3B** — Stock `top4` (`cap=71`, `< 10 GB`) | Measured | `433 / 634 / 767 / 713 / 662` tok/s | `23.5 (short) / 20.4 / 21.6 / 20.7 / 19.4 / 19.1` tok/s | **`7.53 / 7.73 / 8.95 / 10.62 / 13.88`** GiB |
| **Qwen4-35B-A3B** — `top4fast` (`cap=90`, `< 10 GB`) | Measured | **`437 / 665 / 812 / 772 / 680`** tok/s | **`— / 25.5 / 25.8 / 24.9 / 23.8 / 22.9`** tok/s *(Tier-2 **`28.7`** med)* | **`8.79 / 8.80 / 9.90 / 11.62 / 14.88`** GiB |
| **Qwen4-35B-A3B** — `exactfast` (`cap=256`, `~21 GB`) | Measured | `559 / 562 / 548 / 497 / 443` tok/s (`686` @ `32k` LM) | **`— / 52.8 / 54.5 / 52.2 / 50.4 / 5.5¹`** tok/s | **`20.86 / 20.37 / 20.85 / 21.63 / 26.20¹`** GiB |
| **Qwen4-35B-A3B** — `:turbo` (`exactfast-mtp`, `D=5`) | Measured | `538 / 529 / 523 / 523 / 500` tok/s | **`118.7 / 120.9 / 106.5 / 71.6 / 133.4² / 125.8²`** tok/s *(Tier-2 **`109.9`** med)* | **`21.10 / 21.42 / 21.23 / 23.11 / 24.40`** GiB |
| **Qwen4-35B-A3B** — Stock `mlx-lm` + disk-read PLE only³ | Measured | `— / — / 976.1 / 946.4 / stalled³` tok/s | `59.0 (256) / — / — / 48.4 / 51.3 / stalled³` tok/s | `19.51 (256) / — / 23.02 / 25.40 / swap-stalled³` GiB |
| **Qwen4-35B-A3B** — Un-offloaded Stock Q4 *(32-core est. / 64 GB+)* | Reported / Estimated | `~750–1,400` tok/s *(32-core est.; `~950–1,800` on 40-core)* | `~55–75` tok/s *(32-core est.; `~60–100` on 40-core)* | `32.2+ GB` weights *(OOM on 36 GB Mac)* |
| **Qwen4-35B-A3B** — Un-offloaded Stock Q4 + MTP *(32-core est. / 64 GB+)* | Reported / Estimated | `~700–1,300` tok/s *(32-core est.)* | `~100–185` tok/s *(32-core est.; `~130–250` bursts on 40-core)* | `34–36+ GB` weights + KV *(OOM on 36 GB Mac)* |

³ Fair stock `mlx-lm` baseline on Qwen4 with only the 11.5 GB PLE n-gram tables read from NVMe (`F_NOCACHE`; post-load `18.72 GiB`, zero other NVSpool optimizations — no blocked SDPA, no GDN fusion, no `DiskEmbedTokens`, no MTP, no Metal cache cap; stock `mlx-lm` also silently skips `--kv-bits` on Qwen4's `CacheList`). At `128k` on a 36 GB Mac, stock unblocked prefill SDPA hit wired-memory / swap thrashing (`25G MEM` + `19G` compressed RAM, `0% CPU` after `>8m45s`, aborted), whereas `qwen4-35b:turbo` completed `128k` cleanly in `24.40 GiB` (`500 tok/s` prefill, zero swap thrashing). On `Qwen3.8-27B`, `nvspool dense` saves **`11.47 GiB`** at `64k` vs stock `bf16` KV (`16.77` vs `28.24 GiB`, **`1.45×`** faster prefill & **`1.50×`** faster decode) and still saves **`9.03 GiB`** at `64k` even vs stock `--kv-bits 4` (`16.77` vs `25.80 GiB`, **`1.80×`** faster decode).

- **Multi-turn NVMe `PrefixStateCache` TTFT (`F_NOCACHE`, `0.0%` discrepancy):**
  - `Qwen4-35B-A3B`: **`101.0 ms` @ `8k`** (`163.5×` speedup, `274 MB`) and **`299.1 ms` @ `32k`** (`200.9×` speedup, `903 MB`).
  - `Qwen3.8-27B`: **`172.3 ms` @ `8k`** (`244.5×` speedup) and **`347.5 ms` @ `32k`** (`563.7×` speedup).
- **Qwen4 `top4` short-prompt sweep (`cap=71`):** `exact` `16.4 tok/s`, `top6` `19.5 tok/s`, `top4` *(default)* `23.5 tok/s`, `top2` `29.4 tok/s` — all at `7.7 GB` peak RAM.

### Accuracy tests run

All accuracy gates use greedy decoding (`temp=0`) and track repetition loops (`loop_flag`):

| Model | Evaluation Suite | Baseline | NVSpool Variant(s) | Delta / Result |
|---|---|---:|---:|---|
| **Qwen3.8-27B** | **Unbiased `N=200` holdout** (MATH-500, HumanEval+, MMLU-Pro, IFEval) | Stock Q4: `154 / 200` (**77.00%**) | `nvspool dense` (`A2`): **`157 / 200` (78.50%)** | **`+1.50 pp`** (`p = 0.6072`, `0` new loops) |
| **Qwen4-35B-A3B** | **`N=32` hard thinking dev canary** (MATH-500, HumanEval+, MMLU-Pro, IFEval; thinking ON) | Stock `top4` (`cap=71`): `23 / 32` (**71.88%**, `0` loops) | `top4fast` (`cap=90`): **`24 / 32` (75.00%)** (`1` loop)<br>`exactfast` (`cap=256`): `23 / 32` (71.88%, `0` loops)<br>`:turbo` / `exactfast-mtp` (`cap=256`, `D=5`): **`24 / 32` (75.00%)** (`0` loops) | **`+3.12 pp`** (`top4fast` & `:turbo`), `+0.00 pp` (`exactfast`); `0` loops on `top4`/`exactfast`/`:turbo`, `1` loop on `top4fast` (passes loop gate) |
| **Qwen3.6-35B-A3B** | 50-item subsets + full benchmark suite (`top4`, `cap=71`) | Whole model (`mlx-lm`): `45/50` HE+, `40/50` IFEval, `48/50` MATH, `44/50` MMLU-Pro | `qwen36-35b:top4`: `47/50` HE+, `42/50` IFEval, `48/50` MATH, `39/50` MMLU-Pro | Full-set max delta `<= 1.7 pp` (`<= 1.0 pp` on HE+/MATH/IFEval) |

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

For the `< 10 GB` SSD-streaming tier, if you're dedicating the whole machine to inference and the
model fits comfortably in RAM, plain `mlx-lm` is about 4× faster; NVSpool's `< 10 GB` tier is for
when it doesn't fit or when you need RAM left over for containers, IDEs, and the rest of your dev
stack. For the `~16–24 GB` tier (`nvspool dense` and `qwen4-35b:turbo`), NVSpool matches or beats
un-offloaded stock `mlx-lm` while using `6–12+ GiB` less RAM.

## Background & how it works

A 32 GB or 36 GB Mac has enough unified memory to load a 20–35B model by itself, but not enough to
keep it resident alongside containers, an IDE, browsers and build tools. On a 16 GB or 24 GB Mac,
models in the 20–40B range either won't fit at all or push the machine into OOM / aggressive
paging.

Sparse MoE models only use a small fraction of their parameters on any given token (for example,
Qwen3.6-35B-A3B activates 8 of 256 experts per layer). Keeping the always-used weights plus a
capped pool of hot experts in RAM — and streaming the rest from SSD with the OS page cache bypassed
— lets a 26B–56B model run in 6–10 GB while leaving the rest of the Mac usable.

NVSpool loads the model with mlx-lm, then swaps each MoE layer's experts module for a pooled one
(and on Qwen4, also swaps layer 1's 11.5 GB n-gram lookup tables for a disk-backed, bit-exact row
cache in `ple.bin`). The remaining weights (attention, embeddings, norms, routers, shared experts
and dense layers) are loaded from `core.safetensors` and stay in RAM: about 1.4–1.5 GB on Qwen3.6,
Qwen4 and Gemma 4, 1.1 GB on GLM-4.7-Flash. Vision towers are skipped; MTP heads are skipped by
default in `< 10 GB` MoE modes and loaded opt-in via `nvspool dense` and `qwen4-35b:turbo`.

**Experts on disk (why not `mmap`, and SSD wear).** Standard `mmap` lets macOS pull the whole 20–31 GB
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

**Prefix cache.** Standard `nvspool serve` / `app` keeps up to 1 GB of KV snapshots (6 entries) in
RAM so follow-up requests reuse shared prompts; `nvspool dense` and `nvspool qwen4-fast` offload
hybrid GDN + KV prefix snapshots to NVMe (`F_NOCACHE` `PrefixStateCache`) for `101–348 ms`
multi-turn restore with zero RAM bloat.

Adding a model family takes a router adapter, a layer-major `Steps` class and a profile; see
[docs/ADDING-A-MODEL.md](https://github.com/jhdcho/nvspool/blob/main/docs/ADDING-A-MODEL.md).

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
