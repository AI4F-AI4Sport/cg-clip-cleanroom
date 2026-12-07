"""Video-to-memory losses L_v2rm / L_v2im (paper Eq. 2 / 10)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cgclip.losses.ce import CrossEntropyLabelSmooth


def v2m_loss(memory_logits: torch.Tensor, labels: torch.Tensor, label_smooth: float) -> torch.Tensor:
    """CE over the Y memories per sample (`memory.denominator == "memory"`). memory_logits (B, Y) (already divided by
    the temperature in cosine mode); labels (B,). Label smoothing iff label_smooth > 0."""

    if label_smooth > 0.0:
        return CrossEntropyLabelSmooth(label_smooth)(memory_logits, labels)
    return F.cross_entropy(memory_logits.float(), labels)


def v2m_batch_loss(b: torch.Tensor, bank: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    """Literal Eq. 2/10 (`memory.denominator == "batch"`): `s[j, y] = cos(b_j, M_y) / temperature`; for each y in
    unique(labels): `-mean_{p: label_p == y} log_softmax_j(s[:, y])[p]` (softmax over the BATCH); mean over y.
    b (B, E); bank (1, Y, E) shared bank; labels (B,). Returns a scalar."""

    if bank.dim() != 3 or bank.shape[0] != 1:
        raise ValueError(f"v2m_batch_loss needs a shared bank (1, Y, E), got {tuple(bank.shape)}")
    s = F.normalize(b.float(), dim=1) @ F.normalize(bank[0].float(), dim=1).t() / temperature  # (B, Y)
    log_p = F.log_softmax(s, dim=0)  # over the batch
    classes = labels.unique()
    mask = (labels.unsqueeze(1) == classes.unsqueeze(0)).float()  # (B, C)
    per_class = -(log_p[:, classes] * mask).sum(dim=0) / mask.sum(dim=0)
    return per_class.mean()
