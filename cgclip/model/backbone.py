"""CLIP ViT image backbone with optional SIE camera embedding on the class token."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from cgclip.clip.load import build_visual
from cgclip.config import ClipConfig
from cgclip.types import BackboneOutput


class VisualBackbone(nn.Module):
    """visual: VisionTransformer (OpenAI key names under 'visual.'); sie_embed: Parameter (num_cams, Wv) or None.

    width = Wv, embed_dim = E, num_tokens = N = 1 + h_grid * w_grid (129 at 256x128 with patch/stride 16)."""

    def __init__(self, clip_cfg: ClipConfig, height: int, width: int, sie: bool, num_cams: int, sie_coe: float) -> None:
        super().__init__()
        self.visual = build_visual(clip_cfg, height, width)
        self.width = clip_cfg.vision_width
        self.embed_dim = clip_cfg.embed_dim
        self.num_tokens = self.visual.num_tokens
        self.sie_coe = sie_coe
        if sie:
            if num_cams < 1:
                raise ValueError(f"SIE needs num_cams >= 1, got {num_cams}")
            self.sie_embed = nn.Parameter(torch.empty(num_cams, self.width))
            nn.init.trunc_normal_(self.sie_embed, std=0.02)
        else:
            self.register_parameter("sie_embed", None)

    def forward(self, x: torch.Tensor, camids: Optional[torch.Tensor]) -> BackboneOutput:
        """x (N_img, 3, H, W); camids (N_img,) int64 or None. With SIE the class token gets
        sie_coe * sie_embed[camids]; SIE on without camids -> ValueError (use forward_no_sie); SIE off with camids
        -> ValueError (they would be silently ignored)."""

        if self.sie_embed is None:
            if camids is not None:
                raise ValueError("camids given but this backbone has no SIE embedding; pass camids=None")
            return self.visual(x)
        if camids is None:
            raise ValueError(
                "this backbone has SIE enabled and needs camids; call forward_no_sie for the SIE-free path"
            )
        if camids.shape != (x.shape[0],) or camids.dtype != torch.long:
            raise ValueError(f"camids must be int64 of shape ({x.shape[0]},), got {camids.dtype} {tuple(camids.shape)}")
        num_cams = self.sie_embed.shape[0]
        if bool(((camids < 0) | (camids >= num_cams)).any()):
            raise ValueError(f"camids must lie in [0, {num_cams}), got values {sorted(set(camids.tolist()))}")
        return self.visual(x, cls_offset=self.sie_coe * self.sie_embed[camids])

    def forward_no_sie(self, x: torch.Tensor) -> BackboneOutput:
        """Explicit SIE-free path (memory init; TF-CLIP get_image / temporal=False parity).
        x (N_img, 3, H, W) -> tokens (N_img, N, Wv), tokens_proj (N_img, N, E)."""

        return self.visual(x)
