"""Profiles and model names.

    p = resolve("qwen36-35b:top4", cap=None, path=None)
    p = resolve("gemma4-26b", ram_gb=6)

Memory tiers are per model: a profile's `tiers` table maps a RAM budget in GB to the
expert cap per layer, and `ram_gb` picks the default. `--cap` overrides any tier.
Profiles without `tiers` use TIER_CAP (Qwen3.6's).
"""

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

PROFILES = Path(__file__).with_name("profiles.toml")


def home():
    """Where NVSpool keeps models: $NVSPOOL_HOME, else ~/.nvspool."""
    return Path(os.environ.get("NVSPOOL_HOME") or "~/.nvspool").expanduser()


def model_dir(value):
    """A profile's `packed` value: absolute (or ~) paths as given, relative ones under home()."""
    p = Path(value).expanduser()
    return str(p if p.is_absolute() else home() / p)
# every strategy tag any profile may offer on the standard MoE engine; a profile lists its own in `strategies`.
# topN reads the router's top N picks (Qwen and Gemma pick 8; GLM picks 4, so it offers top2).
STRATEGIES = ("exact", "top6", "top4", "top2", "fill71")
ACCELERATED_STRATEGIES = ("turbo", "top4fast", "exactfast", "exactfast-mtp")
TIER_CAP = {10: 71, 15: 136}      # Qwen3.6-35B-A3B; the default for profiles without `tiers`


def _parse_tier_cap(value):
    """Either a uniform integer cap, or a per-layer table like {default = 44, '6-17' = 72, '20-23' = 28}."""
    if isinstance(value, dict):
        return {str(k): int(v) for k, v in value.items()}
    return int(value)


def expand_cap(cap, moe_layers):
    """Expand a scalar cap or per-layer range table into either an int or {layer_idx: cap}."""
    if not isinstance(cap, dict):
        return int(cap)
    if all(isinstance(k, int) or (isinstance(k, str) and k.isdigit()) for k in cap):
        return {int(k): int(v) for k, v in cap.items()}
    if "default" not in cap:
        raise ValueError(f"per-layer cap table requires 'default': {cap}")
    default = int(cap["default"])
    out = {int(l): default for l in moe_layers}
    for k, v in cap.items():
        if k == "default":
            continue
        if "-" in str(k):
            lo, hi = (int(x) for x in str(k).split("-", 1))
            for l in moe_layers:
                if lo <= int(l) <= hi:
                    out[int(l)] = int(v)
        else:
            li = int(k)
            if li in out:
                out[li] = int(v)
    return out


@dataclass
class Profile:
    name: str
    packed: str
    strategy: str = "top4"
    cap: int | dict = 71
    path: str = "C"                # slot tensors + gather_qmm; with fast_decode the fastest decode (2026-11-17)
    prefix_cache_gb: float = 1.0
    prefix_entries: int = 6
    window: int = 32
    context: int = 32768
    chunk: int = 2048
    attn_budget_mb: int = 256
    fast_decode: bool = True       # path C only: one copy per expert, lazy slot writes, one sync per layer
    prefill: str = "layer_major"   # layer_major | chunk_major
    prefill_macro_chunk: int = 0   # layer-major outer macro-chunk in tokens (0 = whole prompt)
    prefill_overlap: bool = True   # layer-major: read the next expert group while computing this one
    prefetch_min: int = 4096       # layer-major: blind read of each next layer's first group from this length
    prefill_deterministic: bool = True   # layer-major: fixed-order expert sums, bit-identical run to run (src/nvspool/probe_det.py)
    decode_prefetch: int = 0       # reply tokens: read layer l+1's predicted top k during layer l (0 = off; router-prefetch-sim.md)
    thinking: bool = False
    ram_gb: int = 10               # the tier this profile resolved to (None when cap was given directly)
    tiers: dict = field(default_factory=lambda: dict(TIER_CAP))
    strategies: tuple = ("exact", "top6", "top4", "fill71")
    accelerated_strategies: tuple = ()
    repo: str = ""                 # default Hugging Face repo for `nvspool pull`
    size_gb: float = 0.0           # approximate 4-bit download size for disk preflight
    model_types: tuple = ()        # config.json model_type values for local discovery
    extra: dict = field(default_factory=dict)

    def model_names(self):
        return [f"{self.name}:{s}" for s in self.strategies]


def list_names(profiles=PROFILES):
    """Every profile name defined in profiles.toml, in file order."""
    return list(tomllib.loads(Path(profiles).read_text()))


def format_models_help(profiles=PROFILES, *, show_all=False):
    """Formatted summary of available profiles, RAM tiers, and strategies for CLI --help."""
    lines = ["available models (bare name = everyday <10 GB default; :turbo = ~20 GB high-speed):"]
    for name in list_names(profiles):
        p = resolve(name, profiles=profiles)
        tiers = ", ".join(f"{gb} GB" for gb in sorted(p.tiers))
        if show_all:
            strats = ", ".join(f"{s} (default)" if s == p.strategy else s for s in p.strategies)
            if p.accelerated_strategies:
                accel = ", ".join(p.accelerated_strategies)
                lines.append(f"  {name:14s}  tiers: {tiers:16s}  strategies: {strats}  |  accelerated: {accel}")
            else:
                lines.append(f"  {name:14s}  tiers: {tiers:16s}  strategies: {strats}")
        else:
            modes = [f"{name} (<10 GB default)"]
            if "turbo" in p.accelerated_strategies:
                if name == "qwen4-35b":
                    modes.append(f"{name}:turbo (~20 GB, MTP)")
                else:
                    est = f"~{round(p.size_gb)} GB, " if p.size_gb else ""
                    modes.append(f"{name}:turbo ({est}all-resident)")
            lines.append(f"  {name:14s}  tiers: {tiers:16s}  modes: {', '.join(modes)}")
    lines.append(f"  {'qwen38-27b':14s}  tiers: {'16–18 GB (128k)':16s}  modes: qwen38-27b (lossless dense default)")
    lines.append("examples:")
    lines.append("  nvspool app qwen4-35b                           # <10 GB default")
    lines.append("  nvspool app qwen4-35b:turbo                     # ~20–24 GB, 106–121 tok/s up to 128k (MTP)")
    lines.append("  nvspool app qwen38-27b                          # 16–18 GB lossless dense through 128k")
    lines.append("  nvspool app gemma4-26b --ram-gb 6")
    lines.append("  nvspool models --all                            # show all advanced/legacy strategy tags")
    return "\n".join(lines)


def split_name(model):
    """'qwen36-35b:top4' -> ('qwen36-35b', 'top4'); no tag -> (name, None)."""
    name, _, tag = (model or "").partition(":")
    valid = STRATEGIES + ACCELERATED_STRATEGIES
    if tag and tag not in valid:
        raise ValueError(f"unknown strategy tag {tag!r}; use one of {', '.join(valid)}")
    return name, (tag or None)


def _default_ram_for_host(host_ram_tiers, fallback_ram, host_gb=None):
    """Pick the default RAM tier from a {min_host_gb: tier_gb} table (e.g. {16: 8, 24: 10})."""
    if not host_ram_tiers:
        return int(fallback_ram)
    if host_gb is None:
        from nvspool.sysmem import host_ram_gb
        host_gb = host_ram_gb()
    if host_gb is None:
        return int(fallback_ram)
    ordered = sorted((int(k), int(v)) for k, v in host_ram_tiers.items())
    chosen = ordered[0][1]
    for min_host, tier_gb in ordered:
        if host_gb >= min_host - 0.5:
            chosen = tier_gb
    return chosen


def validate_context(value):
    """Validate a context limit in tokens (positive integer; rejects booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"context must be a positive integer number of tokens, got {value!r}")
    return int(value)


def resolve(model, cap=None, path=None, strategy=None, profiles=PROFILES, ram_gb=None, host_gb=None, context=None):
    """cap (CLI --cap) beats ram_gb (CLI --ram-gb), which beats the profile's cap, then its
    host-RAM tier (if configured) or ram_gb; the tier table is the profile's `tiers` or TIER_CAP.
    context (CLI --context) replaces the profile's context limit in tokens."""
    name, tag = split_name(model)
    table = tomllib.loads(Path(profiles).read_text())
    if name not in table:
        raise SystemExit(f"no profile {name!r} in {profiles}; have {', '.join(table)}")
    t = dict(table[name])
    tiers = {int(k): _parse_tier_cap(v) for k, v in t.pop("tiers", TIER_CAP).items()}
    host_ram_tiers = {int(k): int(v) for k, v in t.pop("host_ram_tiers", {}).items()}
    strategies = tuple(t.pop("strategies", ("exact", "top6", "top4", "fill71")))
    bad = [x for x in strategies if x not in STRATEGIES]
    if bad:
        raise SystemExit(f"profile {name!r}: unknown strategies {bad}")
    accelerated_strategies = tuple(t.pop("accelerated_strategies", ()))
    bad_accel = [x for x in accelerated_strategies if x not in ACCELERATED_STRATEGIES]
    if bad_accel:
        raise SystemExit(f"profile {name!r}: unknown accelerated_strategies {bad_accel}")
    prof_cap, prof_ram = t.pop("cap", None), t.pop("ram_gb", 10)
    ram = None
    if cap is None:
        if ram_gb is None and prof_cap is not None:
            cap = _parse_tier_cap(prof_cap)
        else:
            ram = int(ram_gb if ram_gb is not None else _default_ram_for_host(host_ram_tiers, prof_ram, host_gb))
            if ram not in tiers:
                raise SystemExit(f"{name}: no {ram} GB tier (have {', '.join(f'{k} GB' for k in sorted(tiers))}); "
                                 "set --cap directly")
            cap = tiers[ram]
    else:
        cap = _parse_tier_cap(cap)
    s = strategy or tag or t.pop("strategy", "top4")
    t.pop("strategy", None)
    if s not in strategies:
        raise SystemExit(f"{name}: strategy {s!r} not offered; use one of {', '.join(strategies)}")
    p = path or t.pop("path", None) or "A"
    t.pop("path", None)
    known = {k: t.pop(k) for k in list(t) if k in Profile.__dataclass_fields__}
    if "packed" in known:
        known["packed"] = model_dir(known["packed"])
    if "model_types" in known:
        known["model_types"] = tuple(known["model_types"])
    if context is not None:
        known["context"] = validate_context(context)
    return Profile(name=name, strategy=s, cap=cap, path=p, extra=t, ram_gb=ram, tiers=tiers,
                   strategies=strategies, accelerated_strategies=accelerated_strategies, **known)
