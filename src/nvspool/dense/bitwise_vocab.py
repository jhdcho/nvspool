"""L1-resident ``uint64`` vocabulary bitset for hot-row gating and FR-Spec filtering.

For a 248,320-token vocabulary, ``VocabBitset`` occupies ``3,880 x uint64 = 31,040 B``
(``30.31 KiB``), fitting comfortably inside Apple Silicon P-core L1d cache.
Membership lookup is ``(words[t >> 6] >> (t & 63)) & 1`` with zero MLX GPU dependency.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class VocabBitset:
    """Compact ``uint64`` bitset over ``[0, vocab_size)``."""

    def __init__(self, vocab_size: int = 248320) -> None:
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive; got {vocab_size}")
        self.vocab_size = int(vocab_size)
        n_words = (self.vocab_size + 63) // 64
        self.words: np.ndarray = np.zeros(n_words, dtype=np.uint64)

    @property
    def nbytes(self) -> int:
        return int(self.words.nbytes)

    def _check_id(self, token_id: int) -> int:
        t = int(token_id)
        if t < 0 or t >= self.vocab_size:
            raise IndexError(f"token_id {t} out of bounds for vocab_size={self.vocab_size}")
        return t

    def set(self, token_id: int) -> None:
        t = self._check_id(token_id)
        self.words[t >> 6] |= np.uint64(1) << np.uint64(t & 63)

    def clear(self, token_id: int) -> None:
        t = self._check_id(token_id)
        self.words[t >> 6] &= ~(np.uint64(1) << np.uint64(t & 63))

    def set_many(self, token_ids: Sequence[int] | np.ndarray) -> None:
        arr = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        if arr.size == 0:
            return
        if int(arr.min()) < 0 or int(arr.max()) >= self.vocab_size:
            raise IndexError(
                f"token_ids range [{int(arr.min())}, {int(arr.max())}] "
                f"out of bounds for vocab_size={self.vocab_size}"
            )
        u = arr.astype(np.uint64)
        word_idx = u >> np.uint64(6)
        bit_mask = np.uint64(1) << (u & np.uint64(63))
        np.bitwise_or.at(self.words, word_idx, bit_mask)

    def clear_all(self) -> None:
        self.words.fill(np.uint64(0))

    def contains(self, token_id: int) -> bool:
        t = int(token_id)
        if t < 0 or t >= self.vocab_size:
            return False
        return bool((int(self.words[t >> 6]) >> (t & 63)) & 1)

    def contains_batch(self, token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        arr = np.asarray(token_ids, dtype=np.int64)
        orig_shape = arr.shape
        flat = arr.reshape(-1)
        if flat.size == 0:
            return np.zeros(orig_shape, dtype=bool)
        in_range = (flat >= 0) & (flat < self.vocab_size)
        out = np.zeros(flat.shape, dtype=bool)
        if np.any(in_range):
            valid = flat[in_range].astype(np.uint64)
            word_vals = self.words[valid >> np.uint64(6)]
            out[in_range] = ((word_vals >> (valid & np.uint64(63))) & np.uint64(1)) != 0
        return out.reshape(orig_shape)

    def popcount(self) -> int:
        return int(_POPCOUNT_LUT[self.words.view(np.uint8)].sum())

    def to_array(self) -> np.ndarray:
        return self.words.copy()

    @classmethod
    def from_array(cls, words: np.ndarray, vocab_size: int) -> VocabBitset:
        bs = cls(vocab_size=vocab_size)
        arr = np.asarray(words, dtype=np.uint64).reshape(-1)
        if arr.shape != bs.words.shape:
            raise ValueError(
                f"Expected words shape {bs.words.shape} for vocab_size={vocab_size}; got {arr.shape}"
            )
        bs.words[:] = arr
        return bs

    def __contains__(self, token_id: object) -> bool:
        if not isinstance(token_id, (int, np.integer)):
            return False
        return self.contains(int(token_id))
