"""Image-memory initialisation M_I and its on-disk cache."""

from __future__ import annotations

import hashlib
import logging
import os

import torch
import torch.nn.functional as F

from cgclip.config import Config, expand_path
from cgclip.data.build import build_clip_loader
from cgclip.model.cgclip import CGCLIP
from cgclip.types import DatasetIndex

IMGMEM_FORMAT = "cgclip-imgmem/1"

log = logging.getLogger(__name__)


def extract_image_memory(model: CGCLIP, index: DatasetIndex, cfg: Config, device: torch.device) -> torch.Tensor:
    """Raw identity means (Y, E) fp32 on CPU, before the final row normalisation. Clips of every train tracklet
    (`memory.init_sampling`, test transform) -> `model.memory_features` (no SIE) -> mean over clips per tracklet ->
    L2-normalised per tracklet iff `memory.logits == "cosine"` -> mean per label. Runs in eval mode under no_grad
    (bf16 autocast on cuda) and restores the previous train/eval mode."""

    loader = build_clip_loader(cfg, index.train, mode=cfg.memory.init_sampling)
    num_tracklets = len(index.train)
    was_training = model.training
    model.eval()
    sums = None
    counts = torch.zeros(num_tracklets, dtype=torch.float64)
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for batch in loader:
            feats = model.memory_features(batch["images"].to(device, non_blocking=True)).float().cpu().double()
            owner = batch["owner"]
            if sums is None:
                sums = torch.zeros(num_tracklets, feats.shape[1], dtype=torch.float64)
            sums.index_add_(0, owner, feats)
            counts.index_add_(0, owner, torch.ones(owner.shape[0], dtype=torch.float64))
    model.train(was_training)
    if sums is None or bool((counts == 0).any()):
        empty = [] if sums is None else (counts == 0).nonzero().flatten().tolist()
        raise RuntimeError(f"image-memory init: train tracklets without any clip: {empty if empty else 'all'}")
    per_tracklet = (sums / counts.unsqueeze(1)).float()
    if cfg.memory.logits == "cosine":
        per_tracklet = F.normalize(per_tracklet, dim=1)
    labels = torch.tensor([t.label for t in index.train], dtype=torch.long)
    num_classes = index.num_classes
    label_counts = torch.bincount(labels, minlength=num_classes)
    if bool((label_counts == 0).any()):
        raise RuntimeError(
            f"image-memory init: labels without train tracklets: {(label_counts == 0).nonzero().flatten().tolist()}"
        )
    memory_raw = torch.zeros(num_classes, per_tracklet.shape[1]).index_add_(0, labels, per_tracklet)
    return memory_raw / label_counts.unsqueeze(1).float()


def image_memory_cache_key(index: DatasetIndex, cfg: Config) -> str:
    """sha256(index.content_sha256() + clip.weights_sha256 + init_sampling + seq_len + "HxW" + aug.norm + logits)."""

    sha = cfg.model.clip.weights_sha256
    if sha is None:
        raise ValueError(
            "memory.cache_dir is set but model.clip.weights_sha256 is null: the image-memory cache key "
            "needs the CLIP weights hash (set memory.cache_dir=null for random-init models)"
        )
    d = cfg.data
    blob = (
        index.content_sha256()
        + sha
        + cfg.memory.init_sampling
        + str(d.seq_len)
        + f"{d.height}x{d.width}"
        + d.aug.norm
        + cfg.memory.logits
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def compute_or_load_image_memory(model: CGCLIP, index: DatasetIndex, cfg: Config, device: torch.device) -> torch.Tensor:
    """Raw image memory (Y, E). `memory.cache_dir` null -> always computed. Otherwise read
    `<cache_dir>/image_memory_<key[:16]>.pt` if it exists (ValueError if its key or pids differ; never silently
    recomputed) or compute and write it atomically."""

    if cfg.memory.cache_dir is None:
        return extract_image_memory(model, index, cfg, device)
    if cfg.train.init_from is not None:
        raise ValueError(
            f"memory.cache_dir={cfg.memory.cache_dir!r} cannot be combined with train.init_from="
            f"{cfg.train.init_from!r}: the cache key covers the pretrained CLIP weights only"
        )
    key = image_memory_cache_key(index, cfg)
    cache_dir = expand_path(cfg.memory.cache_dir, cfg.data.split_id)
    path = os.path.join(cache_dir, f"image_memory_{key[:16]}.pt")
    if os.path.exists(path):
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if cached["format"] != IMGMEM_FORMAT or cached["key"] != key or cached["pids"] != list(index.train_pids):
            raise ValueError(
                f"{path}: image-memory cache does not match this run (format {cached['format']!r}, "
                f"key {cached['key']} vs {key}, pids equal: {cached['pids'] == list(index.train_pids)}); "
                f"delete it explicitly to recompute"
            )
        log.info("image memory loaded from cache %s", path)
        return cached["memory_raw"]
    memory_raw = extract_image_memory(model, index, cfg, device)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save({"format": IMGMEM_FORMAT, "key": key, "memory_raw": memory_raw, "pids": list(index.train_pids)}, tmp)
    os.replace(tmp, path)
    log.info("image memory computed and cached at %s", path)
    return memory_raw
