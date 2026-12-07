"""Batch-hard triplet loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

DISTANCES = ("cosine", "euclidean")


def pairwise_distance(x: torch.Tensor, metric: str) -> torch.Tensor:
    """x (B, D) -> (B, B) distances. cosine: `1 - n(x) n(x)^T`;
    euclidean: `sqrt(clamp(|xi|^2 + |xj|^2 - 2 xi.xj, min=1e-12))`."""

    if metric == "cosine":
        xn = F.normalize(x, dim=1)
        return 1.0 - xn @ xn.t()
    if metric == "euclidean":
        sq = x.pow(2).sum(dim=1, keepdim=True)
        d2 = sq + sq.t() - 2.0 * (x @ x.t())
        return d2.clamp(min=1e-12).sqrt()
    raise ValueError(f"unknown triplet distance {metric!r}; expected one of {DISTANCES}")


class TripletLoss(nn.Module):
    """Batch-hard triplet: hardest positive = max distance over the same label (self included), hardest negative =
    min distance over other labels; `relu(d_ap - d_an + margin).mean()` (= MarginRankingLoss with y = 1)."""

    def __init__(self, margin: float, distance: str) -> None:
        super().__init__()
        if distance not in DISTANCES:
            raise ValueError(f"unknown triplet distance {distance!r}; expected one of {DISTANCES}")
        self.margin = margin
        self.distance = distance

    def forward(self, feats: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """feats (B, D) pre-BN (cast to fp32); labels (B,). Every anchor needs at least one negative in the batch."""

        if feats.dim() != 2 or labels.shape != feats.shape[:1]:
            raise ValueError(
                f"expected feats (B, D) and labels (B,), got {tuple(feats.shape)} and {tuple(labels.shape)}"
            )
        dist = pairwise_distance(feats.float(), self.distance)
        same = labels.unsqueeze(0) == labels.unsqueeze(1)
        if bool(same.all(dim=1).any()):
            raise ValueError(f"triplet loss: some anchors have no negative in the batch (labels {labels.tolist()})")
        d_ap = dist.masked_fill(~same, float("-inf")).max(dim=1).values
        d_an = dist.masked_fill(same, float("inf")).min(dim=1).values
        return F.relu(d_ap - d_an + self.margin).mean()
