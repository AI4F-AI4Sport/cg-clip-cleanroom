"""Tracklet feature extraction for evaluation."""

from __future__ import annotations

from typing import Sequence, Union

import torch

from cgclip.config import Config
from cgclip.data.build import build_clip_loader
from cgclip.model.cgclip import CGCLIP
from cgclip.types import Tracklet

FEATURE_VARIANTS = ("cat", "b", "b_hat", "cat2048")


def valid_feature_variants(cfg: Config) -> list[str]:
    """Feature variants the configured model can produce: all four with TFE, else `cat` (== b) and `b` (V11)."""

    if cfg.model.tfe.enabled:
        return list(FEATURE_VARIANTS)
    return ["cat", "b"]


def extract_features(
    model: CGCLIP,
    tracklets: Sequence[Tracklet],
    cfg: Config,
    mode: str,
    feats: list[str],
    device: Union[str, torch.device],
) -> dict[str, torch.Tensor]:
    """Per-tracklet features for every requested variant in ONE pass over the clips.

    Clips come from `build_clip_loader(cfg, tracklets, mode)` (batch dict `images (C, T, 3, H, W)`, `owner (C,)`,
    `camids (C,)`). Per clip batch `model.encode` runs once and `CGCLIP.assemble_feature` builds each variant; clip
    features are averaged per owner tracklet. Camids are passed iff `cfg.model.sie`. `model.eval()`, no_grad,
    autocast bf16 on cuda; the model's previous train/eval mode is restored afterwards.
    Returns {feat: fp32 CPU tensor (len(tracklets), D_feat)} (unnormalised)."""

    if mode not in ("rrs_test", "dense"):
        raise ValueError(f"mode must be 'rrs_test' or 'dense', got {mode!r}")
    if len(feats) == 0:
        raise ValueError("feats must name at least one feature variant")
    allowed = valid_feature_variants(cfg)
    bad = [f for f in feats if f not in allowed]
    if bad:
        raise ValueError(f"feature variants {bad} not available for this model; valid: {allowed}")
    if len(set(feats)) != len(feats):
        raise ValueError(f"duplicate feature variants in {feats}")
    if len(tracklets) == 0:
        raise ValueError("extract_features got an empty tracklet list")
    device = torch.device(device)
    loader = build_clip_loader(cfg, list(tracklets), mode)
    num = len(tracklets)
    sums: dict[str, torch.Tensor] = {}
    counts = torch.zeros(num, dtype=torch.float64)
    was_training = model.training
    model.eval()
    try:
        with (
            torch.no_grad(),
            torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            for batch in loader:
                images = batch["images"].to(device, non_blocking=True)
                owner = batch["owner"]
                camids = batch["camids"].to(device) if cfg.model.sie else None
                b, cls768, b_hat = model.encode(images, camids)
                for name in feats:
                    f = CGCLIP.assemble_feature(b, cls768, b_hat, name).float().cpu()
                    if name not in sums:
                        sums[name] = torch.zeros(num, f.shape[1], dtype=torch.float32)
                    sums[name].index_add_(0, owner, f)
                counts.index_add_(0, owner, torch.ones(len(owner), dtype=torch.float64))
    finally:
        model.train(was_training)
    empty = (counts == 0).nonzero().flatten().tolist()
    if empty:
        raise RuntimeError(f"{len(empty)} tracklets received no clip from the loader (first positions: {empty[:10]})")
    return {name: (s / counts.unsqueeze(1).float()) for name, s in sums.items()}
