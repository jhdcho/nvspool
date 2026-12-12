"""`inspect`: read config.json and safetensors headers only. Loads no weights.

Finds the routed tensors generically: a tensor is routed when it
sits under an MoE block, its first dimension equals the expert count, and its
name ends in `<attr>.<proj>.<weight|scales|biases|bias>`. Nothing here is
specific to Qwen beyond what the config and headers say.
"""

import json
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path

DTYPE_BYTES = {"U32": 4, "U8": 1, "I8": 1, "BF16": 2, "F16": 2, "F32": 4, "I32": 4, "U16": 2, "I64": 8}
PAGE = 16384
SKIP_FILES = ("mtp.safetensors", "mtp_q4.safetensors")  # multi-token-prediction head: off in this runtime
SKIP_MTP_PREFIXES = ("mtp.", "model.mtp.")
SKIP_PREFIXES = ("vision_tower.", "model.visual.", "model.vision_tower.", "embed_vision.",
                 "multi_modal_projector.", "audio_tower.", "embed_audio.")  # text only; mlx-lm's sanitize drops these too
EXPERT_ATTRS = ("switch_mlp", "experts", "switch_glu")
SUFFIX_ORDER = ("weight", "global_scale", "scales", "biases", "bias")

# family -> router adapter that knows it (Level 2). Families absent here get Level 1 (exact only).
ADAPTERS = {"qwen3_5_moe": "qwen_softmax", "qwen3_moe": "qwen_softmax", "qwen3_next": "qwen_softmax",
            "qwen4_moe": "qwen4_softmax", "qwen4_exp": "qwen4_softmax",
            "glm4_moe_lite": "glm_sigmoid", "gemma4": "gemma4_router", "gemma4_text": "gemma4_router",
            "inkling2": "inkling2_sigmoid", "inkling2_loop": "inkling2_sigmoid"}


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return 8 + n, header


@dataclass
class Slice:
    """One routed tensor of one layer: where expert e's bytes are in the source."""
    key: str           # full tensor name in the source
    part: str          # e.g. "gate_proj.weight"
    file: str
    data_start: int    # absolute offset of the stacked tensor in `file`
    nbytes: int        # whole stacked tensor
    shape: list        # stacked shape, [experts, ...]
    dtype: str

    @property
    def per_expert(self):
        return self.nbytes // self.shape[0]

    def expert_offset(self, e):
        return self.data_start + e * self.per_expert


@dataclass
class LayerSpec:
    index: int
    prefix: str                     # e.g. language_model.model.layers.3.mlp
    attr: str                       # e.g. switch_mlp
    slices: list = field(default_factory=list)  # Slice, fixed record order
    bits: int = 0
    group_size: int = 0
    mode: str = "affine"

    @property
    def record_bytes(self):
        return sum(s.per_expert for s in self.slices)

    @property
    def record_stride(self):
        return -(-self.record_bytes // PAGE) * PAGE


@dataclass
class PleHeadSpec:
    head: int
    rows: int
    slices: list = field(default_factory=list)   # Slice (shape = [rows, ...]), fixed order
    bits: int = 0
    group_size: int = 0
    mode: str = "affine"

    @property
    def row_bytes(self):
        return sum(s.per_expert for s in self.slices)

    @property
    def total_bytes(self):
        return sum(s.nbytes for s in self.slices)


@dataclass
class PleLayerSpec:
    layer: int
    prefix: str                     # e.g. model.layers.1.ple.ple_embedding
    heads: list = field(default_factory=list)    # list[PleHeadSpec], head 0..H-1

    @property
    def total_bytes(self):
        return sum(h.total_bytes for h in self.heads)


@dataclass
class Spec:
    checkpoint: str
    model_type: str
    adapter: str
    layers: int
    experts: int
    picks: int
    hidden: int
    bits: int
    group_size: int
    moe_layers: list
    core_bytes: int
    routed_bytes: int
    skipped_bytes: dict
    total_bytes: int
    core_keys: list
    loop_config: dict = None
    ple_layers: list = field(default_factory=list)
    ple_bytes: int = 0

    def to_json(self):
        d = asdict(self)
        return d


def _text_config(config):
    return config.get("text_config", config)


def _ple_head_quant(prefix, head, slices, quant, default_bits, default_group):
    by_part = {s.part: s for s in slices}
    w = by_part.get("weight")
    sc = by_part.get("scales")
    if w is None or sc is None:
        return 16, 0, "none"
    if sc.dtype == "U8":
        if w.shape[-1] == 2 * sc.shape[-1]:
            return 4, 16, "nvfp4"
        if w.shape[-1] == 4 * sc.shape[-1]:
            return 4, 32, "mxfp4"
        if w.shape[-1] == 8 * sc.shape[-1]:
            return 8, 32, "mxfp8"
        raise ValueError(f"{prefix}.ngram_embedding.{head}: unsupported U8-scale quantization {w.shape} / {sc.shape}")
    key = f"{prefix}.ngram_embedding.{head}"
    q = quant.get(key) if isinstance(quant.get(key), dict) else quant
    return int(q.get("bits", default_bits)), int(q.get("group_size", default_group)), str(q.get("mode", "affine"))


def _layer_quant(spec, quant, default_bits, default_group):
    by_part = {s.part: s for s in spec.slices}
    for proj in ("gate_up_proj", "gate_proj", "up_proj", "down_proj"):
        w = by_part.get(f"{proj}.weight")
        sc = by_part.get(f"{proj}.scales")
        if w is None or sc is None:
            continue
        if sc.dtype == "U8":
            if w.shape[-1] == 2 * sc.shape[-1]:
                return 4, 16, "nvfp4"
            if w.shape[-1] == 4 * sc.shape[-1]:
                return 4, 32, "mxfp4"
            if w.shape[-1] == 8 * sc.shape[-1]:
                return 8, 32, "mxfp8"
            raise ValueError(f"layer {spec.index}: unsupported U8-scale quantization {w.shape} / {sc.shape}")
        key = f"{spec.prefix}.{spec.attr}.{proj}"
        q = quant.get(key) if isinstance(quant.get(key), dict) else quant
        return int(q.get("bits", default_bits)), int(q.get("group_size", default_group)), str(q.get("mode", "affine"))
    return 16, 0, "none"


def inspect(checkpoint):
    root = Path(checkpoint)
    config = json.loads((root / "config.json").read_text())
    tc = _text_config(config)
    experts = int(tc.get("num_experts") or tc.get("num_local_experts") or tc.get("n_routed_experts"))
    picks = int(tc.get("num_experts_per_tok") or tc.get("top_k_experts"))   # Gemma 4: top_k_experts
    layers = int(tc.get("num_hidden_layers"))
    hidden = int(tc.get("hidden_size"))
    quant = config.get("quantization") or {}

    files = sorted(p for p in root.glob("*.safetensors"))
    routed_re = re.compile(r"^(?P<prefix>.*\.layers\.(?P<layer>\d+)\.[^.]+)\.(?P<attr>%s)\.(?P<part>[^.]+\.(%s))$"
                           % ("|".join(EXPERT_ATTRS), "|".join(SUFFIX_ORDER)))
    ple_re = re.compile(r"^(?P<prefix>.*\.layers\.(?P<layer>\d+)\.ple\.ple_embedding)\.ngram_embedding\.(?P<head>\d+)\.(?P<part>%s)$"
                        % "|".join(SUFFIX_ORDER))
    by_layer = {}
    ple_by_layer = {}
    core_keys, core_bytes, routed_bytes, ple_bytes, total = [], 0, 0, 0, 0
    skipped = {}
    for path in files:
        start, header = read_header(path)
        for key, info in header.items():
            a, b = info["data_offsets"]
            nbytes = b - a
            total += nbytes
            if path.name in SKIP_FILES:
                skipped[path.name] = skipped.get(path.name, 0) + nbytes
                continue
            if key.startswith(SKIP_MTP_PREFIXES):
                skipped["mtp_layers"] = skipped.get("mtp_layers", 0) + nbytes
                continue
            if key.startswith(SKIP_PREFIXES):
                skipped["vision_tower"] = skipped.get("vision_tower", 0) + nbytes
                continue
            m = routed_re.match(key)
            if m and info["shape"] and info["shape"][0] == experts and int(m["layer"]) >= layers:
                skipped["mtp_layers"] = skipped.get("mtp_layers", 0) + nbytes   # extra MTP layers: sanitize drops them
                continue
            if m and info["shape"] and info["shape"][0] == experts:
                layer = int(m["layer"])
                spec = by_layer.setdefault(layer, LayerSpec(layer, m["prefix"], m["attr"]))
                if spec.attr != m["attr"] or spec.prefix != m["prefix"]:
                    raise ValueError(f"layer {layer}: mixed expert containers")
                spec.slices.append(Slice(key, m["part"], path.name, start + a, nbytes, info["shape"], info["dtype"]))
                routed_bytes += nbytes
                if nbytes % experts:
                    raise ValueError(f"{key}: {nbytes} bytes not divisible by {experts} experts")
                continue
            pm = ple_re.match(key)
            if pm and info["shape"] and len(info["shape"]) >= 2:
                layer = int(pm["layer"])
                if layer >= layers:
                    skipped["mtp_layers"] = skipped.get("mtp_layers", 0) + nbytes
                    continue
                head = int(pm["head"])
                rows = int(info["shape"][0])
                if nbytes % rows:
                    raise ValueError(f"{key}: {nbytes} bytes not divisible by {rows} rows")
                pl = ple_by_layer.setdefault(layer, (pm["prefix"], {}))
                if pl[0] != pm["prefix"]:
                    raise ValueError(f"layer {layer}: mixed PLE prefixes {pl[0]} vs {pm['prefix']}")
                hs = pl[1].setdefault(head, PleHeadSpec(head, rows))
                if hs.rows != rows:
                    raise ValueError(f"{key}: row count {rows} != {hs.rows}")
                hs.slices.append(Slice(key, pm["part"], path.name, start + a, nbytes, info["shape"], info["dtype"]))
                ple_bytes += nbytes
            else:
                core_keys.append(key)
                core_bytes += nbytes

    moe = [by_layer[i] for i in sorted(by_layer)]
    default_bits = int(quant.get("bits", 16))
    default_group = int(quant.get("group_size", 0))
    for spec in moe:
        # Fixed order inside a record: weights, global_scale (4B aligned), scales, biases, bias; projections by name.
        spec.slices.sort(key=lambda s: (SUFFIX_ORDER.index(s.part.split(".")[1]), s.part))
        spec.bits, spec.group_size, spec.mode = _layer_quant(spec, quant, default_bits, default_group)
    ple_layers = []
    for layer in sorted(ple_by_layer):
        prefix, heads_map = ple_by_layer[layer]
        heads = []
        for h_idx in sorted(heads_map):
            hs = heads_map[h_idx]
            hs.slices.sort(key=lambda s: SUFFIX_ORDER.index(s.part))
            hs.bits, hs.group_size, hs.mode = _ple_head_quant(prefix, h_idx, hs.slices, quant, default_bits, default_group)
            heads.append(hs)
        if [h.head for h in heads] != list(range(len(heads))):
            raise ValueError(f"layer {layer}: non-contiguous PLE head indices {[h.head for h in heads]}")
        ple_layers.append(PleLayerSpec(layer, prefix, heads))
    dense_first = int(tc.get("first_k_dense_replace") or 0)    # GLM / DeepSeek: the first k layers are dense
    if (len(moe) != layers - dense_first and tc.get("decoder_sparse_step", 1) == 1
            and not tc.get("mlp_only_layers")):
        raise ValueError(f"config says {layers} layers ({dense_first} dense first), found routed tensors in {len(moe)}")
    return Spec(
        checkpoint=str(root), model_type=config.get("model_type"),
        adapter=ADAPTERS.get(config.get("model_type"), "none (Level 1: exact only)"),
        layers=layers, experts=experts, picks=picks, hidden=hidden,
        bits=default_bits, group_size=default_group,
        moe_layers=moe, core_bytes=core_bytes, routed_bytes=routed_bytes,
        skipped_bytes=skipped, total_bytes=total, core_keys=core_keys,
        loop_config=tc.get("loop_config"),
        ple_layers=ple_layers, ple_bytes=ple_bytes,
    )


def fit_report(spec, context_tokens=32768, kv_bytes_per_token=20480, overhead=1.0e9):
    per_expert = [l.record_bytes for l in spec.moe_layers]
    mean_expert = sum(per_expert) / len(per_expert)
    n = len(spec.moe_layers)
    lines = []
    offloaded = spec.routed_bytes + spec.ple_bytes
    share = offloaded / (offloaded + spec.core_bytes)
    lines.append(("Offloaded share of weights" if spec.ple_bytes else "Routed share of weights", f"{100 * share:.1f}%"))
    lines.append(("Bytes per expert", f"{mean_expert:,.0f}" + ("" if len(set(per_expert)) == 1 else " (varies by layer)")))
    lines.append(("Routed store", f"{spec.routed_bytes / 2**30:.3f} GiB"))
    if spec.ple_bytes:
        lines.append(("PLE store (offloaded)", f"{spec.ple_bytes / 2**30:.3f} GiB"))
    lines.append(("Core (always-on, text)", f"{spec.core_bytes / 2**30:.3f} GiB"))
    lines.append(("Bytes used per token (exact floor)", f"{spec.picks * n * mean_expert / 1e6:.1f} MB"))
    ctx = context_tokens * kv_bytes_per_token
    min_ram = spec.core_bytes + ctx + overhead + 2 * spec.picks * n * mean_expert
    lines.append(("Minimum RAM (pool of 2 x picks)", f"{min_ram / 1e9:.1f} GB"))
    for gb in (8, 10, 15, 16, 24, 32):
        cap = int((gb * 1e9 - spec.core_bytes - ctx - overhead) // (n * mean_expert))
        cap = max(0, min(cap, spec.experts))
        lines.append((f"Cap at {gb} GB", f"{cap} per layer" + (" (all experts)" if cap == spec.experts else "")))
    full = spec.core_bytes + offloaded
    picked = spec.picks / spec.experts
    if share < 0.7:
        verdict = "unsuitable: most weights are always-on"
    elif picked > 0.1:
        verdict = f"unsuitable: one token uses {100 * picked:.1f}% of experts"
    else:
        verdict = f"suitable (fits in RAM already only if you have more than {full / 1e9:.0f} GB)"
    lines.append(("Verdict", verdict))
    return lines


def print_report(spec):
    print(f"checkpoint  {spec.checkpoint}")
    print(f"family      {spec.model_type}  adapter: {spec.adapter}")
    modes = sorted({f"{L.mode}({L.bits}b-g{L.group_size})" for L in spec.moe_layers})
    qdesc = modes[0] if len(modes) == 1 else "mixed " + "/".join(modes)
    loop = f", loop {spec.loop_config['core_start']}-{spec.loop_config['core_end']}x{spec.loop_config['num_passes']}" if spec.loop_config else ""
    print(f"shape       {spec.layers} layers, {len(spec.moe_layers)} MoE{loop}, {spec.experts} experts, "
          f"{spec.picks} picks, hidden {spec.hidden}, {qdesc}")
    l0 = spec.moe_layers[0]
    print(f"module      {l0.prefix}.{l0.attr}")
    print(f"record      {l0.record_bytes:,} bytes ({l0.record_bytes / PAGE:.2f} pages), stride {l0.record_stride:,}")
    for s in l0.slices:
        print(f"  {s.part:22s} {s.dtype:5s} {str(s.shape):18s} {s.per_expert:>9,} per expert")
    print(f"skipped     " + ", ".join(f"{k} {v / 2**30:.3f} GiB" for k, v in spec.skipped_bytes.items()))
    for name, value in fit_report(spec):
        print(f"  {name:36s} {value}")
