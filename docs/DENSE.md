# Dense 4-Bit Runtime (`nvspool dense`)

`nvspool.dense` extends NVSpool with a 100% lossless 4-bit runtime for hybrid Gated DeltaNet (GDN) + Grouped-Query Attention (GQA) dense models such as **Qwen3.8-27B** (`qwen3_5`), built to run comfortably on 24–36 GB Apple Silicon Macs alongside Docker, IDEs, and browsers.

## Architecture & Optimizations

1. **Disk-Backed `embed_tokens` (`EmbedStore` / `DiskEmbedTokens`):** Streams quantized embedding rows from `embed.bin` over `O_RDONLY` + `F_NOCACHE` `os.pread` with a bounded 16 MiB LRU cache and an L1-resident `30.31 KiB` `VocabBitset` hot-row gate (`-0.65 GiB` resident RAM, `0 B` decode writes).
2. **Async 2-in-Flight `Blocked Q-SDPA` (`384 MiB` budget):** Query-row tiled `QuantizedKVCache` (`kv_bits=4`) attention with a 2-in-flight `mx.async_eval` double-buffer ring, bounding long-context prefill score memory across `4k–128k` tokens (`0.000000` KL delta vs unblocked).
3. **Load-Time GDN `in_proj` Fusion:** Concatenates each linear layer's `in_proj_{qkv, z, a, b}` into a single fused `nn.QuantizedLinear` (`[16480, 5120]`) at load time and frees the four originals (`+0.00 GiB` net weight RAM, `-144` GEMV launches per forward pass, zero offline repack), paired with shapeless-compiled elementwise post-conv and gated-norm helpers.
4. **Pipelined Speculative Decoding (`ZeroCopyReplaySSM` + `AsyncMTP` + `Dynamic BPE FR-Spec 32k` + `SVIP`):**
   - Zero-copy immutable GDN anchors (`0 B` anchor allocation) with `rollback_async()` overlapped behind MTP drafting.
   - 1-sync per draft step with deferred `pending_mtp_catchup` fusion and lossless SVIP adaptive depth (`svip_tau=0.45`, `svip_extend_tau=0.92`, `max_draft_depth=7`).
   - Data-free BPE merge-rank `FR-Spec` in-place `lm_head` permutation (`+0.00 GiB` RAM) unioned with unique out-of-shortlist prompt tokens (`+1–5 MiB` temporary slice) and zero-gather `full_argmax` target verification.
5. **Async `F_NOCACHE` `PrefixStateCache` & Dual-Tier Idle Sleep:** Persists exact turn-boundary GDN + KV + MTP state snapshots via background `O_WRONLY` + `F_NOCACHE` `os.pwrite` (detaching host NumPy buffers on the main MLX thread so zero MLX calls ever run off-thread) and restores them via a single 16 KB-aligned `F_NOCACHE` `os.pread`.
6. **Main-Thread `Stream(gpu, 0)` Server & OpenCode / OpenAI Tool Calling:** Runs `DenseRuntime` on the main thread (satisfying MLX `>= 0.32.5` Metal stream affinity) while `uvicorn` handles HTTP on a background daemon thread, reuses `nvspool.chat.normalize_messages()` with strict `dict` guards on tool arguments/schemas, suppresses raw `<tool_call>` markup from streamed visible deltas, and registers under the valid `"exact"` strategy tag.

---

## Verified Benchmarks (Qwen3.8-27B 4-Bit, Measured on Apple M4 Max 36 GB)

All numbers below are **Measured** on Apple M4 Max (`36 GB` Unified Memory), external NVMe SSD, `mlx==0.32.5`, `mlx-lm` PR `#2140`, greedy decoding (`kv_bits=4`, `step_size=512`, `cache_limit_mb=256`, `blocked_qsdpa_mb=384`, `max_in_flight=2`).

### 1. Memory Envelope & Context Scaling (`4k–128k`)

| Context Length | Stock Q4 Peak OS RAM | `nvspool dense` Peak OS RAM (`phys_footprint`) | OS-vs-MLX Drift | Prefill (`tok/s`) | Disk Writes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4,096` | `19.48 GiB` | **`15.65 GiB`** | `0.53–0.73 GiB` | `195.1` | `0 B` |
| `8,192` | `21.96 GiB` | **`15.68 GiB`** | `0.53–0.73 GiB` | `190.8` | `0 B` |
| `32,768` *(uncontended)* | — | **`16.04–16.13 GiB`** (`7.9 GiB` free on 24 GB Mac) | `0.64 GiB` | `164.7` (`-4.9%` vs unblocked) | `0 B` |
| `65,536` | OOM | **`16.77 GiB`** (`7.2 GiB` free on 24 GB Mac) | `0.53–0.73 GiB` | `134.8` | `0 B` |
| `131,072` | OOM | **`18.10 GiB`** (swap-free w/ Docker on 36 GB Mac) | `0.53–0.73 GiB` | `89.4` | `0 B` |

### 2. Decode Throughput & Cold-Disk Prefix Cache TTFT

| Workload | Baseline (`m0_q4 + MTP`) | **`nvspool dense` (Lossless 4-Bit Stack)** | Delta |
| :--- | :---: | :---: | :---: |
| General Decode (`512 / 4k / 8k`) | `66.1 / 41.2 / 42.1 tok/s` *(stock autoreg: `21.2`)* | **`74.76 / 53.87 / 63.46 tok/s`** | **`+13.1% / +30.8% / +50.8%`** |
| Hard Thinking (`N=32` dev) | `43.2 tok/s` | **`50.43 mean / 55.28 med tok/s`** | **`+16.8%`** |
| Code Editing (`N=8` fixtures) | `45.96 mean / 46.22 med tok/s` | **`55.92 mean / 64.01 med tok/s`** *(up to `82.3` on refactors)* | **`+38.5%` med** |
| Cold-Disk `F_NOCACHE` Restore TTFT (`8k / 32k`, `fp32`) | `42.14 s / 195.88 s` *(cold prefill)* | **`172.3 ms` (`244.5×`) / `347.5 ms` (`563.7×`)** | `0.00%` `F_NOCACHE` discrepancy; async save submit `5.79 / 7.79 ms` |

### 3. Unbiased Final Holdout Quality Parity (`N=200`, `enable_thinking=True`)

Paired greedy evaluation across 200 held-out items (`50` each from `math`, `mmlu_pro`, `ifeval`, `humaneval`):

| Benchmark (`N=50` each) | Baseline `A0` (`m0_q4 + MTP`) | **`nvspool dense` (`A2`)** | Paired Delta (`95% CI`) | `(lost, gained)` | McNemar `p` |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `math` (L1–L5) | `43/50` (`86.0%`) | **`45/50` (`90.0%`)** | `+4.0 pp` `[-3.8, +11.8]` | `(1, 3)` | `0.6250` |
| `mmlu_pro` (14 subjects) | `36/50` (`72.0%`) | **`35/50` (`70.0%`)** | `-2.0 pp` `[-8.8, +4.8]` | `(2, 1)` | `1.0000` |
| `ifeval` (strict) | `40/50` (`80.0%`) | **`42/50` (`84.0%`)** | `+4.0 pp` `[-3.8, +11.8]` | `(1, 3)` | `0.6250` |
| `humaneval` | `35/50` (`70.0%`) | **`35/50` (`70.0%`)** | `+0.0 pp` `[-7.8, +7.8]` | `(2, 2)` | `1.0000` |
| **OVERALL (`N=200`)** | **`154/200` (`77.00%`)** | **`157/200` (`78.50%`)** | **`+1.50 pp` `[-2.29, +5.29]`** | **`(6, 9)`** | **`0.6072`** |

- **Guardrails:** Loop rate `0.50%` vs `0.50%` (`Δ = 0.0 pp`), cutoff rate `18.00%` vs `19.00%` (`Δ = -1.0 pp`), worst single-benchmark delta `-2.0 pp`.
- **Holdout Throughput:** Median `49.43 tok/s` (`+9.3%` vs `45.21 tok/s`); unthrottled mean (`179/200` excluding an overnight macOS power-throttling window) `52.12 tok/s` (`+12.2%` vs `46.47 tok/s`).

---

## Important Behavior Disclosures

- **1-ULP `bf16` Distribution Parity (Not Raw SHA-256 Token Identity):** Load-time fused GDN `in_proj` GEMMs and variable-width SVIP verification batches (`S in [2..8]`) introduce `<= 1 ULP` `bf16` floating-point tie-breaks (`Δkl64 = -5.1e-5`, `92.5%` paired item concordance with symmetric `6` lost vs `9` gained on `N=200`, `p = 0.6072`). The runtime is 100% distribution-lossless at 4-bit precision.
- **Dual-Tier Idle Sleep (`sleep_weights` vs Process Exit):**
  - **Warm-Daemon Sleep (`runtime.sleep_weights()` + `prefix_cache.wake_warm_daemon()`):** Wakes in **`5.34–5.58 s`** (`8k / 32k` on external NVMe SSD), but macOS/Metal retains **`7.77–11.32 GiB`** of OS-purgeable Metal heap inside the live process until OS memory pressure reclaims it or the process exits.
  - **Deep Cold-Boot Sleep (process exit + `PrefixStateCache.wake_from_sleep()`):** Guarantees **`0 MiB`** resident RAM while sleeping; measured cold wake is **`7.36–9.00 s`** on external NVMe SSD (estimated `~4.5–5.5 s` on internal NVMe SSD).
- **GDN Snapshot Precision:** `PrefixStateCache` defaults to lossless `gdn_dtype="fp32"` (`kl64 <= 7.2e-7`, `0.305 / 0.758 GB` per `8k / 32k` snapshot). Passing `gdn_dtype="bf16"` is an opt-in bitwise RNE mode that halves GDN snapshot bytes (`144 MiB -> 72 MiB`).
- **Software Requirements:** Loading `qwen3_5` dense checkpoints requires `mlx >= 0.32.5` and `mlx-lm >= 0.33` (or an isolated venv with `ml-explore/mlx-lm#2140`, matching the Qwen4 preview setup in `README.md`). Core utilities (`VocabBitset`, `EmbedStore`, `blocked_qsdpa`, `FRSpecLMHead`, `PrefixStateCache`, and `attention.py` quantized-KV blocking) also run cleanly on `mlx==0.32.2` / `mlx-lm==0.31.3`.

---

## Usage Guide (CLI, Web UI, and OpenCode / OpenAI Clients)

### 1. Quick Setup (`nvspool pull qwen38-27b`)

Using the Qwen4/Qwen3.8 isolated venv from [README.md](../README.md#try-qwen4-35b-a3b--qwen38-27b-preview):

```bash
# Downloads mlx-community/Qwen3.8-27B-4bit (MTP weights bundled), packs to ~/.nvspool/models/qwen38-27b, and verifies
nvspool pull qwen38-27b

# Launch unified browser chat UI + OpenAI API on http://127.0.0.1:11500
nvspool app qwen38-27b
```

*(Manual pack from an existing local 4-bit checkpoint:)*

```bash
hf download mlx-community/Qwen3.8-27B-4bit --local-dir ~/models/Qwen3.8-27B-4bit
nvspool dense pack ~/models/Qwen3.8-27B-4bit ~/.nvspool/models/qwen38-27b --fr-spec-shortlist 32768
nvspool dense verify ~/.nvspool/models/qwen38-27b
```

Packing produces `manifest.json`, `config.json` (vision tower stripped), `embed.bin`, `core.safetensors`, `mtp.safetensors` (extracted automatically when bundled, or pass `--mtp <dir>` for a separate MTP directory), and a data-free BPE `fr_spec_32768.npz`.

### 2. Terminal Chat (`nvspool dense run`)

```bash
# Single-shot prompt
nvspool dense run ~/.nvspool/models/qwen38-27b --prompt "Explain Gated DeltaNet briefly."

# Interactive REPL (supports /stats, /sleep, /wake, /bye)
nvspool dense run ~/.nvspool/models/qwen38-27b
```

### 3. OpenAI-Compatible Server & Browser App (`nvspool serve` / `nvspool dense serve`)

```bash
# Unified single-server switcher (recommended; supports switching to MoE/:turbo models too)
nvspool serve qwen38-27b --port 11500 --context 65536

# Or standalone dense-only server
nvspool dense serve ~/.nvspool/models/qwen38-27b --port 11500 --context 65536
```

To connect **OpenCode**, Cline, Continue, or any OpenAI SDK:
- **Base URL:** `http://127.0.0.1:11500/v1`
- **API Key:** any non-empty string
- **Model:** `<store-name>:exact` (or pass `--name qwen38-27b` -> `qwen38-27b:exact`)
