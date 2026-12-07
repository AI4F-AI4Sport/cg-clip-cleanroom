"""Total CG-CLIP objective `L = w_v2m L_v2rm + w_tri sum_branches L_tri + w_ce sum_branches L_ce (+ L_ce_frame / T)`
(paper Tab S.7)."""

from __future__ import annotations

import torch
from torch import nn

from cgclip.config import Config
from cgclip.losses.ce import CrossEntropyLabelSmooth
from cgclip.losses.triplet import TripletLoss
from cgclip.losses.v2m import v2m_batch_loss, v2m_loss
from cgclip.types import ModelOutput


class CGCLIPLoss(nn.Module):
    """forward(out, labels, T) -> dict with keys `total, v2m, tri, ce, [ce_frame], tri/<branch>, ce/<branch>, acc_mem,
    acc_ce_b`. Branches: "b", "b_hat" (iff TFE), "cls768" (iff heads.cls768_branch). All values fp32 scalars;
    the accuracies are detached."""

    def __init__(self, cfg: Config, num_classes: int) -> None:
        super().__init__()
        lc, mc = cfg.loss, cfg.memory
        self.num_classes = num_classes
        self.w_v2m, self.w_tri, self.w_ce = lc.w_v2m, lc.w_tri, lc.w_ce
        self.v2m_label_smooth = lc.v2m_label_smooth
        self.denominator = mc.denominator
        self.temperature = mc.temperature
        self.ce = CrossEntropyLabelSmooth(lc.label_smooth)
        self.triplet = TripletLoss(lc.triplet_margin, lc.triplet_distance)
        self.branches = ["b"]
        if cfg.model.tfe.enabled:
            self.branches.append("b_hat")
        if cfg.model.heads.cls768_branch:
            self.branches.append("cls768")
        self.frame_ce = cfg.model.heads.frame_ce

    def forward(self, out: ModelOutput, labels: torch.Tensor, T: int) -> dict[str, torch.Tensor]:
        """out: model output for a train batch of B tracklets x T frames; labels (B,) int64."""

        B = labels.shape[0]
        if tuple(out.memory_logits.shape) != (B, self.num_classes):
            raise ValueError(
                f"memory_logits shape {tuple(out.memory_logits.shape)} != (B, Y) = {(B, self.num_classes)}"
            )
        expected_logits = set(self.branches) | ({"frame"} if self.frame_ce else set())
        if set(out.triplet_feats) != set(self.branches) or set(out.cls_logits) != expected_logits:
            raise ValueError(
                f"model output branches do not match the config: triplet_feats "
                f"{sorted(out.triplet_feats)}, cls_logits {sorted(out.cls_logits)}; "
                f"expected {sorted(self.branches)} / {sorted(expected_logits)}"
            )

        if self.denominator == "batch":
            v2m = v2m_batch_loss(out.b, out.memory_bank, labels, self.temperature)
        else:
            v2m = v2m_loss(out.memory_logits, labels, self.v2m_label_smooth)
        losses: dict[str, torch.Tensor] = {"v2m": v2m}
        tri = torch.zeros((), dtype=torch.float32, device=labels.device)
        ce = torch.zeros((), dtype=torch.float32, device=labels.device)
        for name in self.branches:
            losses[f"tri/{name}"] = self.triplet(out.triplet_feats[name], labels)
            losses[f"ce/{name}"] = self.ce(out.cls_logits[name], labels)
            tri = tri + losses[f"tri/{name}"]
            ce = ce + losses[f"ce/{name}"]
        losses["tri"] = tri
        losses["ce"] = ce
        total = self.w_v2m * v2m + self.w_tri * tri + self.w_ce * ce
        if self.frame_ce:
            frame_logits = out.cls_logits["frame"]
            if frame_logits.shape[0] != B * T:
                raise ValueError(f"frame logits have {frame_logits.shape[0]} rows, expected B*T = {B * T}")
            losses["ce_frame"] = self.ce(frame_logits, labels.repeat_interleave(T))
            total = total + losses["ce_frame"] / T
        losses["total"] = total
        with torch.no_grad():
            losses["acc_mem"] = (out.memory_logits.argmax(dim=1) == labels).float().mean()
            losses["acc_ce_b"] = (out.cls_logits["b"].argmax(dim=1) == labels).float().mean()
        return losses
