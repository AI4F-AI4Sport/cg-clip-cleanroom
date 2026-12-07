"""BNNeck ID-classification heads."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn


def _bnneck(dim: int) -> nn.BatchNorm1d:
    bn = nn.BatchNorm1d(dim)
    nn.init.ones_(bn.weight)
    nn.init.zeros_(bn.bias)
    bn.bias.requires_grad_(False)
    return bn


class BNNeckHeads(nn.Module):
    """Per branch n: `bn_<n>` BatchNorm1d (frozen bias) -> `cls_<n>` bias-free Linear(d, Y), weight N(0, 0.001).
    Optional `bn_frame` for per-frame CE; frame logits reuse `cls_b_hat` (TF-CLIP parity)."""

    def __init__(self, branch_dims: dict[str, int], num_classes: int, frame_dim: Optional[int]):
        super().__init__()
        if not branch_dims:
            raise ValueError("BNNeckHeads: branch_dims is empty")
        if frame_dim is not None and branch_dims.get("b_hat") != frame_dim:
            raise ValueError(
                f"BNNeckHeads: frame_dim={frame_dim} requires a 'b_hat' branch of the same width; "
                f"branch_dims={branch_dims}"
            )
        self.branches = list(branch_dims)
        for name, dim in branch_dims.items():
            self.add_module(f"bn_{name}", _bnneck(dim))
            cls = nn.Linear(dim, num_classes, bias=False)
            nn.init.normal_(cls.weight, std=0.001)
            self.add_module(f"cls_{name}", cls)
        self.bn_frame = _bnneck(frame_dim) if frame_dim is not None else None

    def forward(self, feats: dict[str, Tensor], frame_feats: Optional[Tensor]) -> dict[str, Tensor]:
        """feats: branch -> (B, d) pre-BN; frame_feats (B, T, d) iff built with frame_dim.
        Returns branch -> (B, Y) fp32 logits, plus "frame" -> (B*T, Y). Runs in fp32 with autocast disabled."""

        if list(feats) != self.branches:
            raise ValueError(f"BNNeckHeads: got branches {list(feats)}, expected {self.branches}")
        if (frame_feats is None) != (self.bn_frame is None):
            raise ValueError(
                f"BNNeckHeads: frame_feats given={frame_feats is not None} but heads built with "
                f"frame branch={self.bn_frame is not None}"
            )
        device_type = next(iter(feats.values())).device.type
        with torch.autocast(device_type=device_type, enabled=False):
            logits = {
                name: getattr(self, f"cls_{name}")(getattr(self, f"bn_{name}")(f.float())) for name, f in feats.items()
            }
            if frame_feats is not None:
                logits["frame"] = self.cls_b_hat(self.bn_frame(frame_feats.flatten(0, 1).float()))
        return logits
