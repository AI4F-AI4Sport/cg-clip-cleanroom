"""Optimiser and per-epoch warmup multi-step schedule (TF-CLIP `make_optimizer_2stage` semantics)."""

from __future__ import annotations

from bisect import bisect_right
from typing import Sequence

import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler

from cgclip.config import Config


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Adam:
    """Adam with one param group per `requires_grad` tensor (frozen BN biases and buffers are excluded). Base
    `lr = optim.lr`, `weight_decay = optim.weight_decay`; `"bias" in name` -> lr x bias_lr_factor and
    weight_decay = weight_decay_bias; a `large_lr_keys` entry that is a substring of the name -> lr x large_lr_factor.
    Each group carries its parameter name under "name"."""

    oc = cfg.optim
    groups = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr, weight_decay = oc.lr, oc.weight_decay
        if "bias" in name:
            lr *= oc.bias_lr_factor
            weight_decay = oc.weight_decay_bias
        if any(key in name for key in oc.large_lr_keys):
            lr *= oc.large_lr_factor
        groups.append({"params": [param], "lr": lr, "weight_decay": weight_decay, "name": name})
    if not groups:
        raise ValueError("build_optimizer: the model has no trainable parameters")
    if len(oc.betas) != 2:
        raise ValueError(f"optim.betas must have 2 values, got {oc.betas}")
    return torch.optim.Adam(groups, lr=oc.lr, betas=(oc.betas[0], oc.betas[1]), eps=oc.eps)


class WarmupMultiStepLR(LRScheduler):
    """Stepped once per EPOCH, after the epoch. At 0-based epoch e the lr of every group is base_lr x lr_factor(e),
    `lr_factor(e) = w * gamma ** bisect_right(milestones, e)` with
    `w = warmup_factor * (1 - e / warmup_epochs) + e / warmup_epochs` for e < warmup_epochs, else 1."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        milestones: Sequence[int],
        gamma: float,
        warmup_factor: float,
        warmup_epochs: int,
        last_epoch: int = -1,
    ) -> None:
        milestones = list(milestones)
        if any(a >= b for a, b in zip(milestones, milestones[1:])):
            raise ValueError(f"milestones must be strictly increasing, got {milestones}")
        if warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}")
        self.milestones = milestones
        self.gamma = gamma
        self.warmup_factor = warmup_factor
        self.warmup_epochs = warmup_epochs
        super().__init__(optimizer, last_epoch)

    def lr_factor(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            alpha = epoch / self.warmup_epochs
            warm = self.warmup_factor * (1.0 - alpha) + alpha
        else:
            warm = 1.0
        return warm * self.gamma ** bisect_right(self.milestones, epoch)

    def get_lr(self) -> list[float]:
        factor = self.lr_factor(self.last_epoch)
        return [base_lr * factor for base_lr in self.base_lrs]
