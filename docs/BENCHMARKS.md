# Benchmarks

All numbers are measured on one machine: MacBook Pro, M4 Max, 36 GB, macOS, MLX 0.32.2,
mlx-lm 0.31.3. Thinking off, greedy decoding, the 4-bit MLX checkpoints listed in the README.
"Whole model" is stock mlx-lm with every weight in RAM. Scoring: MATH-500 and MMLU-Pro final
answers, HumanEval+ unit tests, IFEval with Google's checker (strict, prompt level).

On a 50-item subset one item is 2 points; differences of 1–2 items are noise.

## Qwen3.6-35B-A3B, NVSpool at the 10 GB tier (cap 71, `top4`)

50-item subsets. k = decode prefetch (reads the next layer's likely experts early); k4 is the
default.

| Benchmark | Whole model | k0 | k2 | k4 |
|---|---:|---:|---:|---:|
| HumanEval+ | 45 | 46 | 46 | 47 |
| IFEval strict | 40 | 41 | 42 | 42 |
| MATH-500 (8k cap) | 48 | 47 | 47 | 48 |
| MMLU-Pro (8k cap) | 44 | 41 | 40 | 39 |

| Benchmark | Whole model decode | k4 decode | Whole model peak | NVSpool peak |
|---|---:|---:|---:|---:|
| HumanEval+ | 109.1 tok/s | 23.8 | 20.6 GB | 7.7 GB |
| IFEval | 110.2 | 31.2 | 20.3 GB | 7.6 GB |
| MATH-500 | 110.1 | 24.5 | 20.6 GB | 8.0 GB |
| MMLU-Pro | 110.2 | 26.0 | 20.8 GB | 8.0 GB |

Short prompts: NVSpool prefill 27–70 tok/s, median time to first token 2.1–3.4 s; whole model
550–994 tok/s, 0.10–0.22 s. No reply looped in any run.

## Qwen3.6-35B-A3B, context-length scaling (10 GB tier, cap 71, `top4`)

Real prompts with layer-major prefill, chunk 2,048, bounded attention (`attn_budget_mb = 256`),
deterministic sums (NVSpool 20k/65k/131k decode measured prior to decode prefetch `k=4`). Whole
model is stock `mlx-lm` on the same 36 GB M4 Max (already reached 30.2 GB OS peak at 20k, so
65k/131k resident was not run):

| Prompt length | Whole model prefill | NVSpool prefill | Whole model decode | NVSpool decode | Whole model peak RAM | NVSpool peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| ~3.5k tokens | 401 tok/s (8.6 s) | 438 tok/s (7.9 s) | 82.3 tok/s | 16.7 tok/s | 23.7 GB | – |
| 20k tokens | 618 tok/s (32.4 s) | 800 tok/s (25.0 s) | 67.3 tok/s | 21.0 tok/s | 30.2 GB | 8.3 GB |
| 65k tokens | – | 500 tok/s (131.3 s) | – | 22.4 tok/s | – | 9.8 GB |
| 131k tokens | – | 300 tok/s (442.1 s) | – | 16.9 tok/s | – | 12.2 GB |

## All three models at 20k context (10 GB tier, bounded attention vs whole model)

20k-token prompt, 128 new tokens, greedy, layer-major prefill with `attn_budget_mb = 256` against
stock `mlx_lm.stream_generate`:

| Model | Whole model prefill | NVSpool prefill | Whole model decode | NVSpool decode | Whole model peak RAM | NVSpool peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B (`top4`) | 618 tok/s (32.4 s) | 800 tok/s (25.0 s) | 67.3 tok/s | 21.0 tok/s | 30.2 GB | 8.3 GB |
| Gemma 4 26B-A4B (`top4`) | 1,070 tok/s (19.0 s) | 717 tok/s (28.4 s) | 77.7 tok/s | 32.3 tok/s | 19.3 GB | 9.4 GB |
| GLM-4.7-Flash (`top2`) | 457 tok/s (44.0 s) | 340 tok/s (59.2 s) | 43.0 tok/s | 15.0 tok/s | 26.0 GB | 8.9 GB |

## Qwen3.6-35B-A3B, full benchmark sets: which experts can be skipped

These runs keep the whole model in RAM and simulate the expert pool (cap 71, about 7.3 GB of
weights), to measure accuracy on the full sets. `top4` and `top6` read only the top 4 or 6 of the
router's 8 picks when they are not already in the pool. Qwen3.5-9B (dense, 4-bit, 5.95 GB) is the
same-memory comparison.

| Benchmark | Items | Whole model | `top4` | `top6` | Dense 9B |
|---|---:|---:|---:|---:|---:|
| MATH-500 (8k cap) | 200 | 96.0% | 97.0% | 96.0% | 93.5% |
| MMLU-Pro (8k cap) | 300 | 85.7% | 84.0% | 86.7% | 75.3% |
| HumanEval+ | 164 | 91.5% | 91.5% | 90.9% | 82.9% |
| IFEval strict | 200 | 81.5% | 84.5% | 85.0% | 85.5% |

## Gemma 4 26B-A4B and GLM-4.7-Flash

50-item subsets. Gemma at `top4`; GLM at `exact` (all picks read) and `top2` (top 2 of 4; called `top50` when measured).

| Model | Run | IFEval strict | MMLU-Pro | Decode tok/s |
|---|---|---:|---:|---:|
| Gemma 4 26B | whole model | 47 | 37 | 97 |
| | NVSpool 10 GB | 47 | 42 | 36–38 |
| | NVSpool 8 GB | 48 | 40 | 23–26 |
| | NVSpool 6 GB | 47 | – | 17 |
| GLM-4.7-Flash | whole model | 38 | 23 | 70–75 |
| | NVSpool `exact` | 38 | 23 | 9–13 |
| | NVSpool `top2` | 41 | 25 | 14–20 |

Under `exact`, GLM's 50 IFEval replies were identical to the whole model's. GLM's whole model cuts
off or loops on about a third of the IFEval prompts; `top2`'s higher score comes mostly from
finishing more replies, not from better answers.

## Storage: fast copy against shared copy

The same benchmark run from NVSpool's fast copy and from a shared copy (experts read from the
original checkpoint), on an external drive, page cache cleared before each run. Shared divided by
fast; 1.00 is the same speed.

| Model | Short decode | Short prefill | 20k decode | 20k prefill |
|---|---:|---:|---:|---:|
| Gemma 4 26B | 1.09 | 0.96 | 1.17 | 0.99 |
| Qwen3.6-35B | 0.85 | 0.89 | 0.92 | 0.97 |

The replies were identical in every run.
