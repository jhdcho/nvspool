# Storage: fast copy or shared copy

NVSpool streams experts from disk, from one of two kinds of model directory. Both give identical
output (every expert record compared byte for byte, and identical replies); they differ in speed
and space.

| | Fast copy (default) | Shared copy |
|---|---|---|
| What it is | NVSpool's own format: experts in one page-aligned `experts.bin` (one read per expert), plus `ple.bin` (one read per n-gram row) on Qwen4 | Reads experts (and Qwen4 PLE tables) straight from the checkpoint you already have; NVSpool keeps only a small core copy |
| Extra space | About the model's text size (Qwen3.6 ~18 GB, Qwen4 ~31 GB, Gemma 4 ~13 GB) | ~1.3–1.5 GB (3.2 GB for Qwen3.6 with `--side`) |
| Speed | Full speed (Qwen4 cold PLE ~2.8 ms/tok) | Gemma 4 about the same; Qwen3.6 ~15% slower decode short / 8% at 20k; Qwen4 cold PLE ~8–11 ms/tok (~0.1 ms/tok warm) |
| Other apps (LM Studio, …) | Can't open it; they keep their own copy | Unchanged; both use the same files |

Speeds are from the cold-cache comparison in [BENCHMARKS.md](BENCHMARKS.md#storage-fast-copy-against-shared-copy).

```bash
nvspool run qwen36-35b --from <checkpoint>                     # makes the fast copy the first time, then reuses it
nvspool run qwen36-35b --storage shared --from <checkpoint>    # makes <model dir>-shared (~1.3 GB) once
nvspool run qwen4-35b  --from <checkpoint>                     # fast copy (experts.bin + ple.bin)
nvspool run qwen4-35b  --storage shared --from <checkpoint>    # shared copy (~1.5 GB, streams experts + PLE in place)
nvspool run qwen36-35b --storage shared                        # later runs: no --from needed
```

- `--from` also takes a directory NVSpool already made (fast or shared); it is used as it is.
- `--store-dir <dir>` chooses where the copy goes (default: under `$NVSPOOL_HOME/models/`).
- `--side` (shared only) also copies scales and biases, about 6% of the expert bytes, so each
  expert needs 4 reads instead of 9.
- Nothing is overwritten: a directory that already holds something else is an error.
- A shared copy checks the checkpoint's file sizes and modification times each time it opens, and
  refuses to run if they changed. Set it up again after moving or updating the checkpoint.

The lower-level commands:

```bash
nvspool pack <checkpoint> <out>
```

```bash
nvspool index <checkpoint> <out> [--side]
```

```bash
nvspool verify <dir>
```

A shared copy reads an expert's parts in parallel; `RT_PART_READS=serial` turns that off.
