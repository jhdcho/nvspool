"""Frequency-Ranked In-Place ``lm_head`` Permutation (``FR-Spec``) with Prompt-Dynamic tail.

Reorders ``lm_head.{weight, scales, biases}`` IN-PLACE once at load (+0.00 GiB extra weight
RAM) so the top-``V_short`` (default ``32,768``) BPE merge-ranked tokens occupy contiguous
rows ``[0 : V_short)``:
- During MTP speculative drafting: ``draft_argmax(h)`` slices ``[:V_short]`` unioned with
  unique out-of-shortlist prompt tokens filtered via ``VocabBitset`` (+1-5 MiB temporary
  slice) and maps back via ``perm_to_orig``.
- During target verification: ``full_argmax(h)`` runs the full vocabulary and maps argmax
  back without materializing an unpermuted ``[S, V]`` gather -> 100% lossless Q4 identity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nvspool.dense.bitwise_vocab import VocabBitset

_PINNED_SPECIAL_STRINGS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|tool_call|>",
    "</|tool_call|>",
    "<tool_call>",
    "</tool_call>",
)


def _collect_pinned_token_ids(tokenizer: Any, vocab_size: int) -> list[int]:
    """Collect special/thinking/EOS token IDs that must sit inside ``[0, shortlist_size)``."""
    pinned: list[int] = []
    seen: set[int] = set()

    def _add(tid: Any) -> None:
        if isinstance(tid, (int, np.integer)):
            t = int(tid)
            if 0 <= t < vocab_size and t not in seen:
                seen.add(t)
                pinned.append(t)

    if tokenizer is None:
        return pinned

    _add(getattr(tokenizer, "eos_token_id", None))
    _add(getattr(tokenizer, "bos_token_id", None))
    _add(getattr(tokenizer, "pad_token_id", None))
    _add(getattr(tokenizer, "unk_token_id", None))

    eos_ids = getattr(tokenizer, "eos_token_ids", None)
    if eos_ids:
        for tid in eos_ids:
            _add(tid)

    all_special = getattr(tokenizer, "all_special_ids", None)
    if all_special:
        for tid in all_special:
            _add(tid)

    added_dec = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added_dec, dict):
        for tid in sorted(added_dec.keys()):
            _add(tid)

    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        for s in _PINNED_SPECIAL_STRINGS:
            try:
                ids = encode_fn(s, add_special_tokens=False)
            except TypeError:
                ids = encode_fn(s)
            except Exception:
                continue
            if isinstance(ids, (list, tuple)) and len(ids) == 1:
                _add(ids[0])

    return pinned


def _extract_bpe_merge_ranks(
    tokenizer_json_path: str | Path | None,
    vocab_size: int,
) -> np.ndarray:
    """Extract true BPE merge-order ranks (``0..vocab_size-1``, lower = more frequent BPE token).

    Reads ``tokenizer.json`` ``model.merges`` + ``model.vocab`` when available:
      - Base/byte tokens not produced by merges receive rank ``orig_id``.
      - Merged tokens receive ``256 + merge_idx`` (exact BPE merge priority).
      - Unused/padding tail IDs outside ``vocab`` receive ``2 * vocab_size + orig_id``.
    Falls back cleanly to ascending token ID order when no BPE merges are present.
    """
    v = int(vocab_size)
    ranks = np.arange(v, dtype=np.int64)
    if tokenizer_json_path is None:
        return ranks
    tok_p = Path(tokenizer_json_path)
    if tok_p.is_dir():
        tok_p = tok_p / "tokenizer.json"
    if not tok_p.is_file():
        return ranks

    try:
        doc = json.loads(tok_p.read_text(encoding="utf-8"))
        model_obj = doc.get("model") or {}
        merges = model_obj.get("merges")
        vocab = model_obj.get("vocab")
        if not merges or not isinstance(vocab, dict):
            return ranks

        ranks = np.arange(v, dtype=np.int64) + np.int64(2 * v)
        for _tok_str, tid in vocab.items():
            t = int(tid)
            if 0 <= t < v:
                ranks[t] = t

        merged_seen: set[int] = set()
        base_offset = 256
        for m_idx, entry in enumerate(merges):
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                joined = f"{entry[0]}{entry[1]}"
            elif isinstance(entry, str):
                joined = entry.replace(" ", "")
            else:
                continue
            tid = vocab.get(joined)
            if tid is not None:
                t = int(tid)
                if 0 <= t < v and t not in merged_seen:
                    merged_seen.add(t)
                    ranks[t] = base_offset + m_idx
        return ranks
    except Exception:
        return np.arange(v, dtype=np.int64)


def build_fr_spec_permutation(
    tokenizer: Any,
    cal_token_ids: Sequence[int] | np.ndarray = (),
    vocab_size: int = 0,
    shortlist_size: int = 32768,
    *,
    tokenizer_json_path: str | Path | None = None,
    cal_boost_min_count: int = 10,
) -> dict[str, Any]:
    """Build deterministic ``FR-Spec`` vocabulary permutation using data-free BPE merge-order rank.

    Ranking priority:
      1. Pinned special / thinking / EOS / tool-call tokens (placed first inside ``[0, shortlist_size)``).
      2. Optional high-frequency token boosts (only when ``cal_token_ids`` is non-empty and
         ``count >= cal_boost_min_count``).
      3. All remaining tokens strictly in true BPE merge-order rank (from ``tokenizer.json``
         ``merges`` or ascending canonical token IDs).
    """
    v = int(vocab_size)
    if v <= 0 and tokenizer is not None:
        v = int(getattr(tokenizer, "vocab_size", 0))
    if v <= 0:
        raise ValueError(f"vocab_size must be positive; got {v}")
    s_size = min(max(1, int(shortlist_size)), v)

    counts = np.zeros(v, dtype=np.int64)
    cal_arr = np.asarray(cal_token_ids, dtype=np.int64).reshape(-1)
    if cal_arr.size > 0:
        valid = cal_arr[(cal_arr >= 0) & (cal_arr < v)]
        if valid.size > 0:
            np.add.at(counts, valid, 1)

    bpe_ranks = _extract_bpe_merge_ranks(tokenizer_json_path, v)

    pinned = _collect_pinned_token_ids(tokenizer, v)
    is_pinned = np.zeros(v, dtype=np.bool_)
    if pinned:
        is_pinned[np.asarray(pinned, dtype=np.int64)] = True

    min_boost = max(1, int(cal_boost_min_count))
    boost_mask = (~is_pinned) & (counts >= min_boost)
    bpe_mask = (~is_pinned) & (~boost_mask)

    boost_ids = np.nonzero(boost_mask)[0].astype(np.int32)
    if boost_ids.size > 0:
        boost_order = np.lexsort((boost_ids, bpe_ranks[boost_ids], -counts[boost_ids]))
        boost_ids = boost_ids[boost_order]

    rest_ids = np.nonzero(bpe_mask)[0].astype(np.int32)
    if rest_ids.size > 0:
        rest_order = np.lexsort((rest_ids, bpe_ranks[rest_ids]))
        rest_ids = rest_ids[rest_order]

    perm_to_orig = np.concatenate(
        [np.asarray(pinned, dtype=np.int32), boost_ids, rest_ids], axis=0
    ).astype(np.int32)
    if perm_to_orig.shape != (v,):
        raise RuntimeError(f"Permutation shape mismatch: {perm_to_orig.shape} vs ({v},)")

    orig_to_perm = np.empty(v, dtype=np.int32)
    orig_to_perm[perm_to_orig] = np.arange(v, dtype=np.int32)

    if not np.array_equal(orig_to_perm[perm_to_orig], np.arange(v, dtype=np.int32)):
        raise RuntimeError("FR-Spec permutation failed bijection self-check")

    bitset = VocabBitset(vocab_size=v)
    bitset.set_many(perm_to_orig[:s_size])

    cal_total = int(counts.sum())
    cal_covered = int(counts[perm_to_orig[:s_size]].sum()) if cal_total > 0 else 0
    cal_coverage = float(cal_covered / cal_total) if cal_total > 0 else 0.0

    return {
        "perm_to_orig": perm_to_orig,
        "orig_to_perm": orig_to_perm,
        "shortlist_bitset": bitset.to_array(),
        "shortlist_size": int(s_size),
        "vocab_size": int(v),
        "pinned_count": int(len(pinned)),
        "boosted_count": int(boost_ids.size),
        "cal_tokens": int(cal_total),
        "cal_shortlist_coverage": cal_coverage,
    }


def save_fr_spec(perm_dict: dict[str, Any], out_path: str | Path) -> Path:
    """Save ``FR-Spec`` permutation artifact as compact ``.npz`` (~2 MiB for 248k vocab)."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(target),
        perm_to_orig=np.asarray(perm_dict["perm_to_orig"], dtype=np.int32),
        orig_to_perm=np.asarray(perm_dict["orig_to_perm"], dtype=np.int32),
        shortlist_bitset=np.asarray(perm_dict["shortlist_bitset"], dtype=np.uint64),
        shortlist_size=np.array(int(perm_dict["shortlist_size"]), dtype=np.int32),
        vocab_size=np.array(int(perm_dict["vocab_size"]), dtype=np.int32),
        pinned_count=np.array(int(perm_dict.get("pinned_count", 0)), dtype=np.int32),
        cal_tokens=np.array(int(perm_dict.get("cal_tokens", 0)), dtype=np.int64),
        cal_shortlist_coverage=np.array(
            float(perm_dict.get("cal_shortlist_coverage", 0.0)), dtype=np.float32
        ),
    )
    return target


def load_fr_spec(path: str | Path) -> dict[str, Any]:
    """Load ``FR-Spec`` ``.npz`` permutation artifact and validate bijection."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"FR-Spec permutation file not found: {target}")
    with np.load(str(target), allow_pickle=False) as npz:
        perm_to_orig = np.asarray(npz["perm_to_orig"], dtype=np.int32)
        orig_to_perm = np.asarray(npz["orig_to_perm"], dtype=np.int32)
        shortlist_bitset = np.asarray(npz["shortlist_bitset"], dtype=np.uint64)
        shortlist_size = int(npz["shortlist_size"])
        vocab_size = int(npz["vocab_size"])

    if perm_to_orig.shape != (vocab_size,) or orig_to_perm.shape != (vocab_size,):
        raise ValueError(
            f"Invalid FR-Spec shapes {perm_to_orig.shape}/{orig_to_perm.shape} for vocab_size={vocab_size}"
        )
    if shortlist_size <= 0 or shortlist_size > vocab_size:
        raise ValueError(f"Invalid shortlist_size={shortlist_size} for vocab_size={vocab_size}")
    expected_range = np.arange(vocab_size, dtype=np.int32)
    if (
        int(perm_to_orig.min()) < 0
        or int(perm_to_orig.max()) >= vocab_size
        or int(orig_to_perm.min()) < 0
        or int(orig_to_perm.max()) >= vocab_size
        or not np.array_equal(orig_to_perm[perm_to_orig], expected_range)
        or not np.array_equal(perm_to_orig[orig_to_perm], expected_range)
    ):
        raise ValueError(f"FR-Spec permutation in {target} is not a valid bijection")
    return {
        "perm_to_orig": perm_to_orig,
        "orig_to_perm": orig_to_perm,
        "shortlist_bitset": shortlist_bitset,
        "shortlist_size": shortlist_size,
        "vocab_size": vocab_size,
    }


class _NonParamTables:
    """Plain non-Module container so lookup indices and tiny dynamic tails do not inflate ``parameters()``."""

    __slots__ = (
        "perm_to_orig_np",
        "orig_to_perm_np",
        "perm_to_orig_mx",
        "orig_to_perm_mx",
        "short_id_map_mx",
        "extra_orig_np",
        "extra_w",
        "extra_s",
        "extra_b",
        "extra_bias",
        "eff_id_map_mx",
    )

    def __init__(
        self,
        perm_to_orig_np: np.ndarray,
        orig_to_perm_np: np.ndarray,
        shortlist_size: int,
    ) -> None:
        self.perm_to_orig_np = perm_to_orig_np
        self.orig_to_perm_np = orig_to_perm_np
        self.perm_to_orig_mx = mx.array(perm_to_orig_np, dtype=mx.int32)
        self.orig_to_perm_mx = mx.array(orig_to_perm_np, dtype=mx.int32)
        self.short_id_map_mx = self.perm_to_orig_mx[: int(shortlist_size)]
        self.extra_orig_np: np.ndarray | None = None
        self.extra_w: mx.array | None = None
        self.extra_s: mx.array | None = None
        self.extra_b: mx.array | None = None
        self.extra_bias: mx.array | None = None
        self.eff_id_map_mx: mx.array | None = None
        mx.eval(self.perm_to_orig_mx, self.orig_to_perm_mx)


class FRSpecLMHead(nn.Module):
    """In-place permuted ``lm_head`` wrapper with contiguous top-``V_short`` + Prompt-Dynamic tail."""

    def __init__(
        self,
        lm_head: nn.Module,
        perm_path: str | Path | dict[str, Any],
    ) -> None:
        super().__init__()
        spec = dict(perm_path) if isinstance(perm_path, dict) else load_fr_spec(perm_path)

        vocab_size = int(spec["vocab_size"])
        w_rows = int(lm_head.weight.shape[0])
        if w_rows != vocab_size:
            raise ValueError(
                f"FRSpecLMHead vocab_size mismatch: lm_head has {w_rows} rows, "
                f"permutation has {vocab_size}"
            )

        self.shortlist_size = int(spec["shortlist_size"])
        self.vocab_size = vocab_size
        self.shortlist_bitset = VocabBitset.from_array(spec["shortlist_bitset"], vocab_size)

        tables = _NonParamTables(
            np.asarray(spec["perm_to_orig"], dtype=np.int32),
            np.asarray(spec["orig_to_perm"], dtype=np.int32),
            self.shortlist_size,
        )
        self._tables = tables

        # Permute lm_head weights IN-PLACE once (contiguous top-V_short rows at [0:V_short)).
        perm_mx = tables.perm_to_orig_mx
        lm_head.weight = mx.contiguous(lm_head.weight[perm_mx])
        self._is_quantized = hasattr(lm_head, "scales") and hasattr(lm_head, "bits")
        if self._is_quantized:
            lm_head.scales = mx.contiguous(lm_head.scales[perm_mx])
            if getattr(lm_head, "biases", None) is not None:
                lm_head.biases = mx.contiguous(lm_head.biases[perm_mx])
        if "bias" in lm_head and lm_head["bias"] is not None:
            lm_head.bias = mx.contiguous(lm_head["bias"][perm_mx])
        mx.eval(lm_head.parameters())

        self.lm_head = lm_head

    @property
    def perm_to_orig(self) -> mx.array:
        return self._tables.perm_to_orig_mx

    @property
    def orig_to_perm(self) -> mx.array:
        return self._tables.orig_to_perm_mx

    @property
    def extra_tokens_count(self) -> int:
        return 0 if self._tables.extra_orig_np is None else int(self._tables.extra_orig_np.size)

    def clear_prompt_tokens(self) -> None:
        """Release any prompt-dynamic extra row slice."""
        t = self._tables
        t.extra_orig_np = None
        t.extra_w = None
        t.extra_s = None
        t.extra_b = None
        t.extra_bias = None
        t.eff_id_map_mx = None

    def set_prompt_tokens(
        self,
        prompt_ids: Sequence[int] | np.ndarray,
        *,
        max_extra: int = 4096,
    ) -> dict[str, int]:
        """Union unique out-of-shortlist prompt tokens into a small contiguous draft tail."""
        self.clear_prompt_tokens()
        arr = np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
        if arr.size == 0 or max_extra <= 0:
            return {"extra_tokens": 0, "effective_shortlist": self.shortlist_size}

        valid = arr[(arr >= 0) & (arr < self.vocab_size)]
        if valid.size == 0:
            return {"extra_tokens": 0, "effective_shortlist": self.shortlist_size}

        in_short = self.shortlist_bitset.contains_batch(valid)
        oov = valid[~in_short]
        if oov.size == 0:
            return {"extra_tokens": 0, "effective_shortlist": self.shortlist_size}

        uniq_ids, uniq_counts = np.unique(oov, return_counts=True)
        if uniq_ids.size > int(max_extra):
            top_idx = np.argsort(-uniq_counts, kind="mergesort")[: int(max_extra)]
            extra_orig_np = uniq_ids[top_idx].astype(np.int32)
        else:
            extra_orig_np = uniq_ids.astype(np.int32)

        t = self._tables
        extra_perm_np = t.orig_to_perm_np[extra_orig_np]
        extra_perm_mx = mx.array(extra_perm_np, dtype=mx.int32)
        head = self.lm_head

        t.extra_orig_np = extra_orig_np
        t.extra_w = mx.contiguous(head.weight[extra_perm_mx])
        to_eval: list[mx.array] = [t.extra_w]
        if self._is_quantized:
            t.extra_s = mx.contiguous(head.scales[extra_perm_mx])
            to_eval.append(t.extra_s)
            if getattr(head, "biases", None) is not None:
                t.extra_b = mx.contiguous(head.biases[extra_perm_mx])
                to_eval.append(t.extra_b)
        if "bias" in head and head["bias"] is not None:
            t.extra_bias = mx.contiguous(head["bias"][extra_perm_mx])
            to_eval.append(t.extra_bias)

        extra_orig_mx = mx.array(extra_orig_np, dtype=mx.int32)
        t.eff_id_map_mx = mx.concatenate([t.short_id_map_mx, extra_orig_mx], axis=0)
        to_eval.append(t.eff_id_map_mx)
        mx.eval(*to_eval)

        return {
            "extra_tokens": int(extra_orig_np.size),
            "effective_shortlist": int(self.shortlist_size + extra_orig_np.size),
        }

    def raw_logits(self, h: mx.array) -> mx.array:
        """Full vocabulary logits in permuted row order (zero gather overhead)."""
        return self.lm_head(h)

    def draft_logits_short(self, h: mx.array) -> mx.array:
        """Run GEMV/GEMM strictly over the contiguous top-``shortlist_size`` rows ``[0:V_short)``."""
        vs = self.shortlist_size
        head = self.lm_head
        if self._is_quantized:
            out = mx.quantized_matmul(
                h,
                head.weight[:vs],
                scales=head.scales[:vs],
                biases=head.biases[:vs] if getattr(head, "biases", None) is not None else None,
                transpose=True,
                group_size=head.group_size,
                bits=head.bits,
                mode=head.mode,
            )
        else:
            out = h @ head.weight[:vs].T
        if "bias" in head and head["bias"] is not None:
            out = out + head["bias"][:vs]
        return out

    def draft_logits_effective(self, h: mx.array) -> mx.array:
        """Run GEMV/GEMM over ``static_shortlist`` unioned with any prompt-dynamic extra tail."""
        logits_s = self.draft_logits_short(h)
        t = self._tables
        if t.extra_w is None:
            return logits_s
        head = self.lm_head
        if self._is_quantized:
            logits_e = mx.quantized_matmul(
                h,
                t.extra_w,
                scales=t.extra_s,
                biases=t.extra_b,
                transpose=True,
                group_size=head.group_size,
                bits=head.bits,
                mode=head.mode,
            )
        else:
            logits_e = h @ t.extra_w.T
        if t.extra_bias is not None:
            logits_e = logits_e + t.extra_bias
        return mx.concatenate([logits_s, logits_e], axis=-1)

    def draft_argmax_mx(
        self,
        h: mx.array,
        *,
        return_prob: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Lazy MLX argmax over ``shortlist U prompt_extra`` mapped to original vocab ID."""
        h_last = h[:, -1:, :] if h.ndim == 3 and h.shape[1] > 1 else h
        logits_eff = self.draft_logits_effective(h_last).reshape(-1)
        idx_mx = mx.argmax(logits_eff, axis=-1)
        t = self._tables
        id_map = t.eff_id_map_mx if t.eff_id_map_mx is not None else t.short_id_map_mx
        orig_tok_mx = id_map[idx_mx]
        if not return_prob:
            return orig_tok_mx
        z_f32 = logits_eff.astype(mx.float32)
        z_max = mx.max(z_f32, axis=-1)
        p_max = mx.exp(z_max - mx.logsumexp(z_f32, axis=-1))
        return orig_tok_mx, p_max

    def draft_argmax(
        self,
        h: mx.array,
        *,
        return_prob: bool = False,
    ) -> int | tuple[int, float]:
        """Fast top-``shortlist_size`` (+ prompt tail) argmax mapped to original token ID."""
        if not return_prob:
            tok_mx = self.draft_argmax_mx(h, return_prob=False)
            mx.eval(tok_mx)
            return int(tok_mx.item())
        tok_mx, prob_mx = self.draft_argmax_mx(h, return_prob=True)
        mx.eval(tok_mx, prob_mx)
        return int(tok_mx.item()), float(prob_mx.item())

    def full_argmax(self, h: mx.array) -> mx.array:
        """Exact full-vocabulary argmax mapped to original token IDs (zero ``[S, V]`` gather).

        Breaks exact BF16 logit ties by choosing the smallest original token ID,
        matching ``mx.argmax(orig_logits, axis=-1)`` bit-for-bit.
        """
        raw = self.raw_logits(h)
        max_val = mx.max(raw, axis=-1, keepdims=True)
        is_max = raw == max_val
        vocab = int(self._tables.perm_to_orig_mx.shape[0])
        sentinel = mx.array(vocab, dtype=self._tables.perm_to_orig_mx.dtype)
        orig_ids = mx.where(is_max, self._tables.perm_to_orig_mx, sentinel)
        return mx.min(orig_ids, axis=-1)

    def full_logits_orig(self, h: mx.array) -> mx.array:
        """Full vocabulary logits restored to original vocabulary order (0.0 diff vs stock)."""
        raw = self.raw_logits(h)
        return raw[..., self._tables.orig_to_perm_mx]

    def __call__(self, h: mx.array) -> mx.array:
        """Drop-in ``lm_head`` interface returning unpermuted full logits."""
        return self.full_logits_orig(h)
