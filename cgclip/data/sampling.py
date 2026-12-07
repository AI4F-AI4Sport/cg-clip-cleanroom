"""Frame index selection for a tracklet of `num` frames (TF-CLIP `video_loader_xh.py` semantics).

Stdlib only: the caption venv imports this module."""

from __future__ import annotations

import math
import random


def _check(num: int, seq_len: int) -> None:
    if num < 1:
        raise ValueError(f"tracklet must have >= 1 frame, got num={num}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")


def strips(num: int, seq_len: int) -> list[list[int]]:
    """Split frame indices 0..num-1 into `seq_len` temporal strips.
    num < seq_len: one-element strips, padded with the last frame; else strips of length ceil(num / seq_len) over
    range(num) padded with num-1."""

    _check(num, seq_len)
    if num < seq_len:
        return [[i] for i in list(range(num)) + [num - 1] * (seq_len - num)]
    inter = math.ceil(num / seq_len)
    padded = list(range(num)) + [num - 1] * (inter * seq_len - num)
    return [padded[k * inter : (k + 1) * inter] for k in range(seq_len)]


def rrs_train_indices(num: int, seq_len: int, rng: random.Random) -> list[int]:
    """Restricted random sampling: one `rng.choice` per strip -> seq_len indices in temporal order."""

    return [rng.choice(strip) for strip in strips(num, seq_len)]


def rrs_test_indices(num: int, seq_len: int) -> list[int]:
    """First element of every strip -> seq_len indices."""

    return [strip[0] for strip in strips(num, seq_len)]


def dense_clips(num: int, seq_len: int) -> list[list[int]]:
    """Consecutive non-overlapping seq_len-frame clips while more than seq_len frames remain; the last clip is the
    remainder cycled over its own elements to length seq_len. Covers every frame exactly once (plus padding)."""

    _check(num, seq_len)
    clips = []
    cur = 0
    while num - cur > seq_len:
        clips.append(list(range(cur, cur + seq_len)))
        cur += seq_len
    rest = list(range(cur, num))
    clips.append([rest[i % len(rest)] for i in range(seq_len)])
    return clips


def linspace_indices(num: int, seq_len: int) -> list[int]:
    """round(linspace(0, num-1, seq_len)) (tracklet-mode inference); round = Python/NumPy half-to-even."""

    _check(num, seq_len)
    if seq_len == 1:
        return [0]
    step = (num - 1) / (seq_len - 1)
    return [round(i * step) for i in range(seq_len)]
