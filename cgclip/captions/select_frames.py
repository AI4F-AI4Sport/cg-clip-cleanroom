"""Which frames to caption. Caption venv: imports only cgclip.types and cgclip.data.sampling."""

from __future__ import annotations

import os
from typing import Optional

from cgclip.data.sampling import rrs_test_indices
from cgclip.types import DatasetIndex


def relative_frame(index: DatasetIndex, frame: str) -> str:
    """Path of `frame` (absolute after DatasetIndex.load) relative to `index.root`; ValueError if outside the root.
    This relative path is the caption key (captions JSONL `image`)."""

    rel = os.path.relpath(frame, index.root)
    if rel == ".." or rel.startswith(".." + os.sep):
        raise ValueError(f"frame {frame!r} is not under index root {index.root!r}")
    return rel


def select_caption_jobs(index: DatasetIndex, per_tracklet: Optional[int]) -> list[dict]:
    """Caption jobs over `index.train`, in tracklet order then temporal order. Per tracklet: the frames at
    rrs_test_indices(num_frames, per_tracklet), deduplicated (short tracklets repeat their last frame); None = every
    frame. Job = {"image": path relative to index.root, "pid", "label", "tid"}. Deterministic.
    Raises ValueError if per_tracklet < 1 or if one image belongs to two train tracklets (captions are keyed by
    image)."""

    if per_tracklet is not None and per_tracklet < 1:
        raise ValueError(f"per_tracklet must be >= 1 or None (all frames), got {per_tracklet}")
    jobs: list[dict] = []
    owner: dict[str, int] = {}
    for t in index.train:
        num = len(t.frames)
        positions = range(num) if per_tracklet is None else sorted(set(rrs_test_indices(num, per_tracklet)))
        for pos in positions:
            image = relative_frame(index, t.frames[pos])
            if image in owner:
                raise ValueError(f"image {image!r} occurs in train tracklets {owner[image]} and {t.tid}")
            owner[image] = t.tid
            jobs.append({"image": image, "pid": t.pid, "label": t.label, "tid": t.tid})
    return jobs
