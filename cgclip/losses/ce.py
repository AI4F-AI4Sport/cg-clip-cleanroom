"""Label-smoothed cross-entropy (TF-CLIP `CrossEntropyLabelSmooth` semantics)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CrossEntropyLabelSmooth(nn.Module):
    """`(-((1 - eps) * onehot + eps / K) * log_softmax(logits)).sum(1).mean()`; eps == 0 is plain CE."""

    def __init__(self, epsilon: float) -> None:
        super().__init__()
        if not 0.0 <= epsilon < 1.0:
            raise ValueError(f"label-smoothing epsilon must be in [0, 1), got {epsilon}")
        self.epsilon = epsilon

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """logits (B, K) (cast to fp32); targets (B,) int64 in [0, K). Returns a scalar."""

        if logits.dim() != 2 or targets.shape != logits.shape[:1]:
            raise ValueError(
                f"expected logits (B, K) and targets (B,), got {tuple(logits.shape)} and {tuple(targets.shape)}"
            )
        num_classes = logits.shape[1]
        log_probs = F.log_softmax(logits.float(), dim=1)
        onehot = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1.0)
        soft = (1.0 - self.epsilon) * onehot + self.epsilon / num_classes
        return (-soft * log_probs).sum(dim=1).mean()
