# Adding a new MoE model

This guide is for contributors (people or coding agents) adding support for a new
mixture-of-experts (MoE) model to the runtime. It lists:
- what has to be true of the model;
- which files to edit, and in what order;
- how to show the new model works before anyone relies on it.

The runtime keeps a model's always-used weights (embeddings, attention, norms, routers, dense
MLPs, shared experts) in memory, and streams routed experts from SSD into a fixed-size
per-layer pool. A model is supported once the runtime can:
1. find and pack its routed experts;
2. reproduce its router's decision exactly;
3. hook its MoE layers.

## 1. Two levels of support

| Level | What works | What you write |
|---|---|---|
| **1: exact** | The model's own router decides; missing experts are read from SSD before the layer runs. The output is the same as the stock model. | Usually nothing beyond the `inspect` checks (section 3). |
| **2: pooled strategies** | `top4`, `top2` and the like: the runtime may serve some picks from experts already in memory. Also decode prefetch. | A router adapter (section 4) and a profile (section 5). |

Get Level 1 working and verified before starting Level 2.

## 2. Is the model a fit?

Check these against the mlx-lm model file (`mlx_lm/models/<model_type>.py`) before writing
any code:

- **The experts are an mlx-lm `SwitchGLU`** (separate `gate_proj`, `up_proj`, `down_proj`) **or a
  fused interleaved `gate_up_proj` + `down_proj` container** (as in Inkling 2 `Experts`, where
  `gate = out[..., 0::2]` and `up = out[..., 1::2]`). `PooledSwitchGLU` (`src/nvspool/pooled.py`)
  handles both.
  - A different expert container needs a new pooled class. That is a bigger job: start a
    discussion first.
- **The routed tensors have the expert axis first:** shape `[experts, ...]`, under a key like
  `...layers.N.<block>.<attr>.<proj>.<weight|scales|biases|global_scale>`.
- **Quantization is uniform within each layer:** the same bits, group size, and mode (`affine`,
  `nvfp4`, `mxfp4`, `mxfp8`) for every expert in a layer. Different layers may use different
  quantization modes (e.g. Inkling 2 Mini uses `nvfp4` with per-expert `global_scale` on layers
  0–19 and `mxfp8` on layers 20–23); `inspect` records per-layer metadata in `manifest.json`.
- **Looped layers (`loop_config`):** supported in `inspect`, `core.py` (visit-schedule decode
  prefetch that skips loop wraparound boundaries), `session.py` (recursive `CacheList`
  flattening), and `layermajor.py` (macro-chunked `layer_major` via `prefill_macro_chunk` to
  bound cross-layer residual/bank RAM).
- **The router can be called on its own:** a function from the hidden state to (expert ids,
  weights). If routing is spread across code that is hard to separate, note it in the PR.

Write down from `config.json`:
- the number of experts and picks per token;
- the number of layers;
- which layers are dense rather than MoE;
- any multimodal towers;
- any multi-token-prediction (MTP) layers.

## 3. Level 1: `src/nvspool/inspect.py` and packing

`inspect` reads safetensors headers only (no weights) and splits every tensor into *core*
(loaded into memory) or *routed* (packed into `experts.bin`). Run it first:

```bash
python -m nvspool inspect <checkpoint-dir>
```

Things you may need to change in `src/nvspool/inspect.py`:

| Symptom | Where | Change |
|---|---|---|
| `KeyError` / `None` for experts or picks | `inspect()`, the `experts =` / `picks =` lines | Add the model's config key (seen so far: `num_experts`, `num_local_experts`, `n_routed_experts`; `num_experts_per_tok`, `top_k_experts`). |
| Config values sit under a nested key | `_text_config()` | Return the text sub-config (multimodal checkpoints use `text_config`). |
| Routed tensors not found | `EXPERT_ATTRS`, `SUFFIX_ORDER`, `routed_re` | Add the expert container's attribute name (e.g. `switch_mlp`, `experts`, `switch_glu`). |
| "config says N layers ... found routed tensors in M" | the layer-count check | Dense-first layers: read the model's key (e.g. `first_k_dense_replace`). Interleaved dense layers: `decoder_sparse_step` / `mlp_only_layers`. |
| Core size includes a vision or audio tower the text runtime never loads | `SKIP_PREFIXES` | Add the tower's key prefix. Skipped bytes are reported, not hidden. |
| Extra routed layers past `num_hidden_layers` | the MTP branch in `inspect()` | Already skipped and reported as `mtp_layers`. Check that the model's `sanitize` drops them too. |
| `adapter: none (Level 1: exact only)` | `ADAPTERS` (the dict in `inspect.py`) | Map `model_type` to an adapter name once one exists (section 4). |

Then pack and verify:

```bash
python -m nvspool pack <checkpoint-dir> <packed-dir>     # verifies at the end
python -m nvspool verify <packed-dir>                    # re-check later
```

`verify` compares randomly chosen expert records byte for byte against the source
checkpoint. A pack that fails `verify` must not be used.

The fit report that `inspect` prints (`fit_report` in `src/nvspool/inspect.py`) estimates memory with a default KV size per token.
If the model's attention differs (sliding window, MLA, fewer KV heads), treat its pool caps as
rough. Measure instead (section 7).

## 4. Level 2: a router adapter (`src/nvspool/adapters.py`)

An adapter restates the model's router so the runtime can:
- see the scores before experts are chosen;
- swap some picks for pooled experts;
- recompute the weights for whatever set was actually used.

One class per router *style*; models with the same router share one.

```python
class MyRouter:
    name = "my_router"      # the name used in inspect.ADAPTERS and in packed manifests
    split = False           # True if the router is a sibling module of the experts (below)

    def scores(self, router, x):          # -> (rank_scores, gates)
    def wanted(self, router, gates):      # -> the k ids the stock router would pick
    def weights(self, router, gates, used):  # -> weights for `used`; stock weights if used == wanted
    def combine(self, block, x, y, w):    # y: [..., k, D] per-expert outputs -> block output
    def predict(self, next_router, x):    # layer l+1's rank scores from layer l's input (prefetch)
```

Then add it to `ADAPTERS` at the bottom of `adapters.py`, and map the `model_type` to it in
`inspect.ADAPTERS`.

**Rules that matter:**
- **Copy the stock code's arithmetic exactly:** dtype casts (e.g. f32 for sigmoid scores),
  epsilons, renormalisation, scaling factors, bias terms. The `exact` strategy must give
  *token-identical* output to the stock model, and small differences show up there.
- **`rank_scores` and `gates` may differ.** Ranking can include a bias that the weights do not
  (GLM / DeepSeek `e_score_correction_bias`), or weights can be a softmax over only the chosen
  logits (Gemma 4).
- **`weights(..., used)` must be correct for any `used`,** not only the stock picks. That is
  what the pooled strategies call it with.
- **Shared experts and dense side-MLPs.**
  - If the MoE block adds a shared expert, `combine` adds it.
  - If the decoder layer runs a dense MLP *beside* the MoE block (Gemma 4), leave it to the
    stock layer code.
- **Fail loudly on unsupported config branches** (e.g. grouped expert selection) rather than
  silently routing differently. See `GlmSigmoid._check`.

**Router and experts in one module (`split = False`,** as in Qwen and GLM): the runtime replaces
the MoE block's `__call__` with `Runtime.block_call`, which calls:
- `route()` to decide;
- `_experts()` to run the pooled `SwitchGLU`;
- `combine()`.

**Router as a sibling module (`split = True`,** as in Gemma 4: `layers.N.router` next to
`layers.N.experts`): `make_split_hooks` in `src/nvspool/pooled.py` hooks both modules.
- `Runtime.router_call` decides and stores the decision in `Runtime._split[layer]`.
- `Runtime.experts_call` then uses it.
- The router path is derived in `Runtime._build` (`src/nvspool/core.py`) as
  `<experts prefix minus last part>.router`. If your model names it differently, change that
  line.

**Strategy names.** `topN` reads the router's top N picks: `top4` is 4 picks, `top2` is 2. Offer
only tags that differ from `exact` and from each other: on a model with 4 picks per token, `top4`
equals `exact`, so offer `top2`. The list is `STRATEGIES` in `src/nvspool/profile.py`.

## 5. A profile (`src/nvspool/profiles.toml`)

Add a section named after the model. Copy an existing family's section and change these keys:

| Key | Meaning |
|---|---|
| `packed` | the packed directory (section 3) |
| `strategies`, `strategy` | which strategies the model offers, and the default |
| `ram_gb`, `tiers`, `host_ram_tiers` | RAM tier (GB) → pool cap (uniform `int` or asymmetric per-layer table `{ default = N, "6-17" = M, "20-23" = K }`). Optional `host_ram_tiers` (e.g. `{ "16" = 8, "24" = 10 }`) auto-picks the default tier by host RAM. Size caps from measured peak memory, not from the estimate. |
| `prefill`, `prefill_macro_chunk` | `chunk_major` for new families (`layer_major` has per-family `Steps` for Qwen, Gemma 4, GLM, and Inkling 2). Optional `prefill_macro_chunk` (e.g. `8192`) bounds cross-layer residual RAM on long prompts. |
| `decode_prefetch` | experts per layer to prefetch during decode (0 = off). Pick it by measured speed. |
| `path`, `fast_decode` | the pooled kernel path; `C` with `fast_decode = true` is the tested default |

The runtime builds caches with mlx-lm's `make_prompt_cache(model)`, so models without a
`make_cache` method work. If the model needs a special cache, check `src/nvspool/session.py` and
`src/nvspool/drive.py`.

## 6. Tests on tiny models (`tests/`)

Before touching a real checkpoint, add the family to `tests/test_families.py`, using
the existing Gemma 4 and GLM cases as templates:

1. Build a tiny random model from mlx-lm's own class: a few layers, 16–32 experts, small
   hidden size, quantized experts so the packed records match real ones.
2. Save it, pack it, and open it through the runtime (`FamRuntime`).
3. Required tests:
   - **adapter:** `wanted` and `weights` match the stock router's picks and weights on random
     input;
   - **exact:** the same generated tokens as the stock model, on every kernel path (A, C,
     fast C);
   - **prefetch under exact:** bit-identical output with prefetch on;
   - **a lossy strategy** (`top4`, or `top2` on a 4-pick model): runs and produces finite output;
   - **the real path** (`test_packed`): save the tiny model as a checkpoint, then `pack` and
     `verify` it, and open it with `core.Runtime`. `exact` must give the stock tokens. The
     other tests use an in-memory store, which cannot catch packing or layer-numbering
     mistakes.
4. Give the tiny model the same layer layout as the real one: dense-first layers, interleaved
   attention types, a sibling router. Code that assumes MoE layers are numbered 0..n-1
   breaks on models whose first layer is dense, and only a test with that layout shows it.

```bash
python -m pytest runtime/tests -q
```

Also run the existing families' tests. A change to `core.py` or `pooled.py` must not change
any other family's output.

## 7. Qualifying on the real model

Tiny-model tests catch wiring bugs; they do not prove quality or speed. Before a model is
listed as supported, measure on the real checkpoint:

1. **Pack and verify** (section 3).
2. **Exact equals resident.** On a fixed set of prompts, greedy decoding, the `exact` strategy
   must give the same text as the stock model fully in memory:

   Run the prompts through NVSpool (`nvspool run <profile>:exact`, or `nvspool.chat.Engine` from
   a script) and through stock mlx-lm (`mlx_lm.generate` on the checkpoint), both greedy, with
   the same chat template and token limit, and compare the replies.

   Any difference under `exact` is a bug. Find it before going on.
3. **Speed and peak memory** at each RAM tier: decode tok/s, measured peak memory, and the
   share of the model's full in-memory decode speed. Compare the prefetch settings you are
   considering.
4. **Accuracy** of each lossy strategy against resident, on a fixed benchmark subset, with
   the item count and the difference reported. Small subsets are noisy; say so.
5. **Regression gate for existing families:** if you changed shared code, re-run a fixed set
   of an existing family's items and show the outputs are unchanged.

**Report numbers honestly:**
- Label every number *measured* (from a run you can point to), *simulated* or *estimated*.
- Never present an estimate as a measurement.
- Keep the raw output files.
- Write new result files rather than overwriting old ones.
- If a check fails or is skipped, say so.

## 8. Where to edit: quick map

| File | What lives there |
|---|---|
| `src/nvspool/inspect.py` | config keys, routed-tensor regex, skip lists, `model_type` → adapter map |
| `src/nvspool/store.py` | pack / verify (normally no change) |
| `src/nvspool/adapters.py` | router adapters, `ADAPTERS` registry |
| `src/nvspool/core.py` | `Runtime`: `route`, `block_call`, `router_call` / `experts_call`, `_build` (hook installation, sibling-router path) |
| `src/nvspool/pooled.py` | pooled `SwitchGLU`, `make_pooled_block`, `make_split_hooks` |
| `src/nvspool/sweep.py` | prompt (prefill) chunks: runs every wanted expert, shared by all families |
| `src/nvspool/profile.py` | `STRATEGIES`, profile fields, tier resolution |
| `src/nvspool/profiles.toml` | one section per model |
| `src/nvspool/layermajor.py` | layer-major prefill, Qwen only for now |
| `src/nvspool/session.py`, `src/nvspool/drive.py` | cache creation, generation loop |
| `tests/test_families.py` | tiny-model tests per family |

## 9. Checklist for a pull request

- [ ] `inspect` output for the real checkpoint (core, routed and skipped sizes) in the PR
  description
- [ ] `pack` + `verify` passed
- [ ] adapter added, with a docstring naming the mlx-lm class it matches
- [ ] tiny-model tests added and passing, with every other family's tests still passing
- [ ] `exact` = resident on the real model (prompt set and result file named)
- [ ] speed, peak memory and accuracy per tier, each labelled measured, simulated or estimated
- [ ] profile section added; any known limits (e.g. no layer-major prefill) stated
