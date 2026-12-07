"""Test doubles for the model unit tests."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from cgclip.config import ClipConfig
from cgclip.types import BackboneOutput


class FakeBackbone(nn.Module):
    """Stand-in for `cgclip.model.backbone.VisualBackbone` with the same constructor, attributes (`width`,
    `embed_dim`, `num_tokens`, `sie_embed`) and SIE contract, honouring `BackboneOutput`: a patch conv + class
    token + positional embedding -> LayerNorm on all tokens -> `@ proj`. No transformer, so it is fast and fully
    differentiable."""

    def __init__(self, clip_cfg: ClipConfig, height: int, width: int, sie: bool, num_cams: int, sie_coe: float) -> None:
        super().__init__()
        wv, p, s = clip_cfg.vision_width, clip_cfg.patch_size, clip_cfg.stride_size
        self.grid = ((height - p) // s + 1, (width - p) // s + 1)
        self.width = wv
        self.embed_dim = clip_cfg.embed_dim
        self.num_tokens = 1 + self.grid[0] * self.grid[1]
        self.sie_coe = sie_coe
        self.conv = nn.Conv2d(3, wv, kernel_size=p, stride=s, bias=False)
        self.class_embedding = nn.Parameter(wv**-0.5 * torch.randn(wv))
        self.positional_embedding = nn.Parameter(wv**-0.5 * torch.randn(self.num_tokens, wv))
        self.ln_post = nn.LayerNorm(wv)
        self.proj = nn.Parameter(wv**-0.5 * torch.randn(wv, clip_cfg.embed_dim))
        if sie:
            self.sie_embed = nn.Parameter(nn.init.trunc_normal_(torch.empty(num_cams, wv), std=0.02))
        else:
            self.register_parameter("sie_embed", None)

    def _encode(self, x: Tensor, cls_offset: Optional[Tensor]) -> BackboneOutput:
        """x (N_img, 3, H, W) -> tokens (N_img, N, Wv), tokens_proj (N_img, N, E)."""

        patches = self.conv(x)
        if tuple(patches.shape[-2:]) != self.grid:
            raise ValueError(f"FakeBackbone: conv grid {tuple(patches.shape[-2:])} != expected {self.grid}")
        patches = patches.flatten(2).transpose(1, 2)
        cls = self.class_embedding.expand(x.shape[0], 1, -1)
        if cls_offset is not None:
            cls = cls + cls_offset.unsqueeze(1)
        tokens = self.ln_post(torch.cat([cls, patches], dim=1) + self.positional_embedding)
        return BackboneOutput(tokens=tokens, tokens_proj=tokens @ self.proj)

    def forward(self, x: Tensor, camids: Optional[Tensor]) -> BackboneOutput:
        """x (N_img, 3, H, W); camids (N_img,) int64 iff SIE enabled (same ValueErrors as VisualBackbone)."""

        if self.sie_embed is None:
            if camids is not None:
                raise ValueError("FakeBackbone: camids given but SIE is disabled")
            return self._encode(x, None)
        if camids is None:
            raise ValueError("FakeBackbone: SIE enabled but camids is None (use forward_no_sie)")
        if camids.shape != (x.shape[0],):
            raise ValueError(f"FakeBackbone: camids shape {tuple(camids.shape)} != ({x.shape[0]},)")
        return self._encode(x, self.sie_coe * self.sie_embed[camids])

    def forward_no_sie(self, x: Tensor) -> BackboneOutput:
        """x (N_img, 3, H, W) -> BackboneOutput without the camera embedding."""

        return self._encode(x, None)
