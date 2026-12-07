# Adapted from OpenAI CLIP (MIT License), https://github.com/openai/CLIP
"""Loading the OpenAI ViT-B/16 TorchScript archive into the CLIP towers of `cgclip.clip.model`."""

from __future__ import annotations

import hashlib
import math
import os
from typing import Optional

import torch
import torch.nn.functional as F

from cgclip.clip.model import TextTransformer, VisionTransformer
from cgclip.config import ClipConfig

OPENAI_VITB16_URL = "https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt"
BPE_SHA256 = "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
METADATA_KEYS = ("input_resolution", "context_length", "vocab_size")
VISUAL_PREFIX = "visual."


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_openai_state_dict(path: str, expected_sha256: Optional[str]) -> dict[str, torch.Tensor]:
    """Full OpenAI CLIP state dict (visual.* + text keys + logit_scale) from the TorchScript archive at `path`,
    floating tensors cast to float32, metadata keys input_resolution/context_length/vocab_size dropped.
    Never downloads: FileNotFoundError if missing; ValueError if `expected_sha256` is given and differs."""

    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"OpenAI CLIP weights not found at {path}. Download them (never done automatically) with:\n"
            f"  mkdir -p {os.path.dirname(path)} && curl -L -o {path} {OPENAI_VITB16_URL}"
        )
    if expected_sha256 is not None:
        digest = _sha256_file(path)
        if digest != expected_sha256:
            raise ValueError(f"{path} has sha256 {digest}, expected {expected_sha256}")
    sd = torch.jit.load(path, map_location="cpu").state_dict()
    missing = [k for k in METADATA_KEYS if k not in sd]
    if missing:
        raise ValueError(f"{path} is not an OpenAI CLIP TorchScript archive: metadata keys {missing} are missing")
    return {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items() if k not in METADATA_KEYS}


def resize_pos_embed(posemb: torch.Tensor, h_grid: int, w_grid: int) -> torch.Tensor:
    """posemb (1 + G*G, W) -> (1 + h_grid*w_grid, W): CLS row kept, square grid bilinearly resized
    (align_corners=False). ValueError if rows - 1 is not a perfect square."""

    if posemb.dim() != 2:
        raise ValueError(f"positional embedding must be 2-D (rows, width), got shape {tuple(posemb.shape)}")
    rows, width = posemb.shape
    g = math.isqrt(rows - 1)
    if g * g != rows - 1:
        raise ValueError(f"positional embedding has {rows} rows; rows - 1 = {rows - 1} is not a perfect square")
    grid = posemb[1:].reshape(1, g, g, width).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(h_grid, w_grid), mode="bilinear", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(h_grid * w_grid, width)
    return torch.cat([posemb[:1], grid], dim=0)


def grid_size(height: int, width: int, patch: int, stride: int) -> tuple[int, int]:
    """Patch grid of a conv with kernel `patch` and stride `stride`: ((H - p) // s + 1, (W - p) // s + 1)."""

    if height < patch or width < patch:
        raise ValueError(f"input {height}x{width} is smaller than the patch size {patch}")
    return (height - patch) // stride + 1, (width - patch) // stride + 1


def _check_init_source(cfg: ClipConfig) -> None:
    if cfg.random_init != (cfg.weights_path is None):
        raise ValueError(
            f"clip.random_init={cfg.random_init} requires weights_path to be "
            f"{'null' if cfg.random_init else 'set'}, got {cfg.weights_path!r}"
        )


def build_visual(cfg: ClipConfig, height: int, width: int) -> VisionTransformer:
    """fp32 VisionTransformer for (height, width) inputs: random init, or the OpenAI 'visual.*' weights with the
    positional embedding resized to the patch grid when its row count differs (strict load)."""

    _check_init_source(cfg)
    h_grid, w_grid = grid_size(height, width, cfg.patch_size, cfg.stride_size)
    visual = VisionTransformer(
        h_grid,
        w_grid,
        cfg.patch_size,
        cfg.stride_size,
        cfg.vision_width,
        cfg.vision_layers,
        cfg.vision_heads,
        cfg.embed_dim,
        cfg.grad_checkpointing,
    )
    if cfg.random_init:
        return visual
    sd = load_openai_state_dict(cfg.weights_path, cfg.weights_sha256)
    vsd = {k[len(VISUAL_PREFIX) :]: v for k, v in sd.items() if k.startswith(VISUAL_PREFIX)}
    if vsd["positional_embedding"].shape[0] != visual.num_tokens:
        vsd["positional_embedding"] = resize_pos_embed(vsd["positional_embedding"], h_grid, w_grid)
    visual.load_state_dict(vsd, strict=True)
    return visual


def build_text(cfg: ClipConfig) -> TextTransformer:
    """fp32 TextTransformer: random init, or the OpenAI text weights (logit_scale and visual.* dropped; strict)."""

    _check_init_source(cfg)
    text = TextTransformer(
        cfg.context_length, cfg.vocab_size, cfg.text_width, cfg.text_layers, cfg.text_heads, cfg.embed_dim
    )
    if cfg.random_init:
        return text
    sd = load_openai_state_dict(cfg.weights_path, cfg.weights_sha256)
    del sd["logit_scale"]
    tsd = {k: v for k, v in sd.items() if not k.startswith(VISUAL_PREFIX)}
    text.load_state_dict(tsd, strict=True)
    return text
