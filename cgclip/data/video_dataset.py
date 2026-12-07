"""Tracklet datasets and collate functions."""

from __future__ import annotations

import random
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from cgclip.data.sampling import dense_clips, rrs_test_indices, rrs_train_indices
from cgclip.types import Tracklet

ClipTransformFn = Callable[[list[Image.Image]], torch.Tensor]
CLIP_MODES = ("rrs_test", "dense")


def _load_rgb(path: str) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def load_clip(frames: Sequence[str], indices: Sequence[int]) -> list[Image.Image]:
    """PIL RGB images for frames[i] for i in indices; a frame repeated in `indices` is decoded once."""

    cache: dict[int, Image.Image] = {}
    for i in indices:
        if i not in cache:
            cache[i] = _load_rgb(frames[i])
    return [cache[i] for i in indices]


class VideoTrainDataset(Dataset):
    """Item i: restricted-random-sampled clip of tracklets[i]:
    {"images": (T, 3, H, W) float32, "label": int, "camid": int, "tid": int}."""

    def __init__(self, tracklets: Sequence[Tracklet], seq_len: int, transform: ClipTransformFn) -> None:
        self.tracklets = list(tracklets)
        self.seq_len = seq_len
        self.transform = transform

    def __len__(self) -> int:
        return len(self.tracklets)

    def __getitem__(self, i: int) -> dict:
        t = self.tracklets[i]
        indices = rrs_train_indices(len(t.frames), self.seq_len, random)
        return {
            "images": self.transform(load_clip(t.frames, indices)),
            "label": t.label,
            "camid": t.camid,
            "tid": t.tid,
        }


class VideoClipDataset(Dataset):
    """Flattens tracklets into clips: one per tracklet (`rrs_test`) or all dense clips (`dense`).
    Item: {"images": (T, 3, H, W) float32, "owner": position of the tracklet in `tracklets`, "camid": int}."""

    def __init__(self, tracklets: Sequence[Tracklet], seq_len: int, mode: str, transform: ClipTransformFn) -> None:
        if mode not in CLIP_MODES:
            raise ValueError(f"unknown clip mode {mode!r}; expected one of {CLIP_MODES}")
        self.tracklets = list(tracklets)
        self.seq_len = seq_len
        self.mode = mode
        self.transform = transform
        self.clips: list[tuple[int, list[int]]] = []
        for owner, t in enumerate(self.tracklets):
            if mode == "rrs_test":
                self.clips.append((owner, rrs_test_indices(len(t.frames), seq_len)))
            else:
                self.clips.extend((owner, idx) for idx in dense_clips(len(t.frames), seq_len))

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int) -> dict:
        owner, indices = self.clips[i]
        t = self.tracklets[owner]
        return {"images": self.transform(load_clip(t.frames, indices)), "owner": owner, "camid": t.camid}


def collate_train(items: Sequence[dict]) -> dict:
    """-> {"images": (B, T, 3, H, W) float32, "labels": (B,) int64, "camids": (B,) int64, "tids": (B,) int64}."""

    return {
        "images": torch.stack([it["images"] for it in items]),
        "labels": torch.tensor([it["label"] for it in items], dtype=torch.int64),
        "camids": torch.tensor([it["camid"] for it in items], dtype=torch.int64),
        "tids": torch.tensor([it["tid"] for it in items], dtype=torch.int64),
    }


def collate_clips(items: Sequence[dict]) -> dict:
    """-> {"images": (C, T, 3, H, W) float32, "owner": (C,) int64, "camids": (C,) int64}."""

    return {
        "images": torch.stack([it["images"] for it in items]),
        "owner": torch.tensor([it["owner"] for it in items], dtype=torch.int64),
        "camids": torch.tensor([it["camid"] for it in items], dtype=torch.int64),
    }


def worker_init_fn(worker_id: int) -> None:
    """Seeds python `random` and numpy from the worker's torch seed; one intra-op thread per worker."""

    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
