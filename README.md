# solera-llm

Run mixture-of-experts (MoE) language models on a Mac in about a third of the RAM they normally
need. Solera keeps the model's always-used weights in memory and streams the rest (the experts)
from the SSD as each token needs them. A capped pool of recently used experts stays in RAM.
No retraining, no new weights: it runs the standard MLX 4-bit checkpoints.

- `solera run`: chat in the terminal.
- `solera serve`: an OpenAI-compatible server on your Mac (127.0.0.1).
- No data leaves your Mac.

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

| Profile | Checkpoint to download | Size | Memory tiers |
|---|---|---:|---|
| `qwen36-35b` | `mlx-community/Qwen3.6-35B-A3B-4bit` | 20.4 GB | 10, 15 GB |
| `gemma4-26b` | `mlx-community/gemma-4-26b-a4b-it-4bit` | 15.3 GB | 6, 8, 10 GB |
| `glm47-flash` | `mlx-community/GLM-4.7-Flash-4bit` | 16.9 GB | 10 GB |

The LM Studio copies of these models are the same files; you can point Solera at them.
Each model keeps its own licence (Qwen3.6: Apache-2.0; GLM-4.7-Flash: MIT; Gemma 4: see its
model card).

## Install

Not on PyPI yet. From a clone, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/jhdcho/solera-llm && cd solera-llm
```

```bash
uv sync --extra serve
```

## Use

Download a checkpoint (or use one you already have), then point Solera at it once:

```bash
uv run solera run qwen36-35b --from ~/path/to/Qwen3.6-35B-A3B-4bit
```

The first run makes Solera's fast copy under `~/.solera/models/` (set `SOLERA_HOME` to put it
elsewhere), checks it, and starts the chat. Later runs need no `--from`:

```bash
uv run solera run qwen36-35b
```

```bash
uv run solera serve qwen36-35b --port 11500
```

Other options:

- `--ram-gb 6|8|10|15`: the memory tier (see the model table above).
- `qwen36-35b:exact` (and other tags): how many of each token's chosen experts are read. The
  default `top4` reads the top half; it is what the table above measured.
- `--storage shared --from <checkpoint>`: don't make a second copy; read the checkpoint you
  already have. See [docs/STORAGE.md](docs/STORAGE.md) for the trade-off.
- `solera ps`: what a running server holds.
- `solera --help`: every command.

## How it works, briefly

An MoE model like Qwen3.6-35B-A3B has 256 small experts per layer and uses 8 per token, about 3B
of its 35B parameters. Solera keeps attention, embeddings and the shared experts in RAM (about
2.3 GB), packs the experts so each one is a single SSD read, and keeps a fixed pool per layer
(71 experts at the 10 GB tier). For each token it reads the most important of the router's picks
that aren't already in the pool. Long prompts are processed layer by layer, so each expert is
read once per prompt, not once per chunk.

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
