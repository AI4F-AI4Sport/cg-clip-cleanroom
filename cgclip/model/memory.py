"""Image memory M_I with PCL-style hard-sample momentum update."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

UPDATES = ("hard", "mean", "none")


class ImageMemory(nn.Module):
    """Buffer `memory` (Y, E) fp32 and buffer `ready` (bool scalar). No parameters, no gradient."""

    def __init__(self, num_classes: int, dim: int, update: str, momentum: float, normalize: bool):
        super().__init__()
        if update not in UPDATES:
            raise ValueError(f"ImageMemory: update={update!r} not in {UPDATES}")
        if not 0.0 <= momentum <= 1.0:
            raise ValueError(f"ImageMemory: momentum={momentum} must lie in [0, 1]")
        self.update_mode = update
        self.momentum = momentum
        self.normalize = normalize
        self.register_buffer("memory", torch.zeros(num_classes, dim, dtype=torch.float32))
        self.register_buffer("ready", torch.tensor(False))

    def set(self, memory_raw: Tensor) -> None:
        """memory_raw (Y, E) identity means; stores F.normalize(rows) if normalize else raw; sets ready=True."""

        if memory_raw.shape != self.memory.shape:
            raise ValueError(
                f"ImageMemory.set: expected shape {tuple(self.memory.shape)}, got {tuple(memory_raw.shape)}"
            )
        memory = memory_raw.detach().to(self.memory.dtype)
        if self.normalize:
            memory = F.normalize(memory, dim=1)
        self.memory.copy_(memory)
        self.ready.fill_(True)

    @torch.no_grad()
    def update(self, feats: Tensor, labels: Tensor) -> None:
        """feats (B, E) fp32 detached; labels (B,) int64 in [0, Y). Per identity y in the batch:
        hard: new = m * M[y] + (1 - m) * x[j], j = the sample of y least similar to M[y];
        mean: new = m * M[y] + (1 - m) * mean_i x[i]; then M[y] = new / |new|. x = normalize(feats)."""

        if self.update_mode == "none":
            return
        if not bool(self.ready):
            raise RuntimeError("ImageMemory.update called before ImageMemory.set (memory not initialised)")
        if feats.requires_grad:
            raise ValueError("ImageMemory.update: feats must be detached")
        if feats.dtype != self.memory.dtype:
            raise ValueError(f"ImageMemory.update: feats dtype {feats.dtype} != memory dtype {self.memory.dtype}")
        if feats.dim() != 2 or feats.shape[1] != self.memory.shape[1] or labels.shape != feats.shape[:1]:
            raise ValueError(
                f"ImageMemory.update: expected feats (B, {self.memory.shape[1]}) and labels (B,), got "
                f"{tuple(feats.shape)} and {tuple(labels.shape)}"
            )
        x = F.normalize(feats, dim=1)
        for y in labels.unique().tolist():
            idx = (labels == y).nonzero().flatten()
            old = self.memory[y]
            if self.update_mode == "hard":
                sample = x[idx[torch.argmin(x[idx] @ old)]]
            else:
                sample = x[idx].mean(dim=0)
            new = self.momentum * old + (1.0 - self.momentum) * sample
            self.memory[y] = new / new.norm()
