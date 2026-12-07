"""Tiny learnable synthetic video ReID dataset for CPU tests and smoke runs."""

from __future__ import annotations

import colorsys
import os

import numpy as np
from PIL import Image

from cgclip.registry import DATASET_BUILDERS
from cgclip.types import DatasetIndex, Tracklet


def _identity_colours(i: int, num_ids: int) -> tuple[np.ndarray, np.ndarray]:
    """Two RGB colours (upper body, lower body) per identity, hue-spaced so identities are separable."""

    hue = i / num_ids
    upper = np.array(colorsys.hsv_to_rgb(hue, 0.9, 0.95)) * 255.0
    lower = np.array(colorsys.hsv_to_rgb((hue + 0.5) % 1.0, 0.6, 0.5)) * 255.0
    return upper, lower


def make_synthetic_dataset(
    root: str,
    num_ids: int = 6,
    tracklets_per_id: int = 3,
    frames: tuple[int, int] = (3, 12),
    height: int = 32,
    width: int = 16,
    num_cams: int = 2,
    seed: int = 0,
) -> DatasetIndex:
    """Writes PNG frames under root/frames/<pid>/t<k>/ and returns the index (root = abspath(root), not saved).
    Identity i (pid f"s{i:03d}") has an identity-specific upper/lower colour plus Gaussian noise. The first
    num_ids - max(1, num_ids // 3) identities are train (tracklet k on camid k % num_cams); the others are eval:
    tracklet 0 -> query (camid 0), the rest -> gallery (camid 1). Frames per tracklet ~ U{frames[0]..frames[1]}."""

    num_eval = max(1, num_ids // 3)
    num_train = num_ids - num_eval
    if num_train < 2:
        raise ValueError(f"num_ids={num_ids} gives {num_train} train identities; need >= 2")
    if tracklets_per_id < 2:
        raise ValueError(f"tracklets_per_id must be >= 2 (query + gallery), got {tracklets_per_id}")
    if num_cams < 2:
        raise ValueError(f"num_cams must be >= 2 (query camid 0, gallery camid 1), got {num_cams}")
    if not 1 <= frames[0] <= frames[1]:
        raise ValueError(f"frames range must satisfy 1 <= lo <= hi, got {frames}")
    root = os.path.abspath(root)
    rng = np.random.default_rng(seed)
    pids = [f"s{i:03d}" for i in range(num_ids)]
    train_pids = pids[:num_train]
    train: list[Tracklet] = []
    query: list[Tracklet] = []
    gallery: list[Tracklet] = []
    rows = np.arange(height)[:, None, None]
    for i, pid in enumerate(pids):
        upper, lower = _identity_colours(i, num_ids)
        base = np.where(rows < height // 2, upper, lower) * np.ones((height, width, 3))
        for k in range(tracklets_per_id):
            num_frames = int(rng.integers(frames[0], frames[1] + 1))
            rel_dir = os.path.join("frames", pid, f"t{k}")
            os.makedirs(os.path.join(root, rel_dir), exist_ok=True)
            rel_frames = []
            for f in range(num_frames):
                pixels = np.clip(base + rng.normal(0.0, 20.0, size=base.shape), 0, 255).astype(np.uint8)
                rel = os.path.join(rel_dir, f"f{f:03d}.png")
                Image.fromarray(pixels).save(os.path.join(root, rel))
                rel_frames.append(rel)
            if i < num_train:
                train.append(Tracklet(frames=tuple(rel_frames), pid=pid, label=i, camid=k % num_cams, tid=len(train)))
            elif k == 0:
                query.append(Tracklet(frames=tuple(rel_frames), pid=pid, label=-1, camid=0, tid=len(query)))
            else:
                gallery.append(Tracklet(frames=tuple(rel_frames), pid=pid, label=-1, camid=1, tid=len(gallery)))
    meta = {
        "builder": "synthetic",
        "args": {
            "num_ids": num_ids,
            "tracklets_per_id": tracklets_per_id,
            "frames": list(frames),
            "height": height,
            "width": width,
            "num_cams": num_cams,
            "seed": seed,
        },
        "counts": {"train_ids": num_train, "train_tracklets": len(train), "query": len(query), "gallery": len(gallery)},
    }
    return DatasetIndex(
        dataset="synthetic",
        root=root,
        split_id=0,
        train_pids=train_pids,
        num_cams=num_cams,
        train=train,
        query=query,
        gallery=gallery,
        meta=meta,
    )


@DATASET_BUILDERS.register("synthetic")
def build_synthetic_index(root: str, split_id: int = 0) -> DatasetIndex:
    """Registry entry point: the synthetic dataset has a single split (0) and default geometry."""

    if split_id != 0:
        raise ValueError(f"synthetic dataset has only split 0, got split_id={split_id}")
    return make_synthetic_dataset(root)
