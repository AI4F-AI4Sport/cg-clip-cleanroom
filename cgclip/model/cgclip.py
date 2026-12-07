"""CG-CLIP model: backbone + TFE + memories + CMR + BNNeck heads."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from cgclip.config import Config
from cgclip.model.backbone import VisualBackbone
from cgclip.model.cmr import FusionEncoder
from cgclip.model.heads import BNNeckHeads
from cgclip.model.memory import ImageMemory
from cgclip.model.tfe import TokenFeatureExtractor
from cgclip.types import BackboneOutput, ModelOutput

FEATS = ("cat", "b", "b_hat", "cat2048")
IMAGE_MEMORY_TYPES = ("image", "naive", "refined")


class CGCLIP(nn.Module):
    """State-dict prefixes: backbone., tfe., cmr., heads., image_memory., text_memory, text_memory_ready,
    id_embedding. `inference_only` builds backbone (+ TFE) only."""

    def __init__(self, cfg: Config, num_classes: Optional[int], num_cams: int, inference_only: bool = False):
        super().__init__()
        mcfg = cfg.model
        self.inference_only = inference_only
        self.sie = mcfg.sie
        self.backbone = VisualBackbone(mcfg.clip, cfg.data.height, cfg.data.width, mcfg.sie, num_cams, mcfg.sie_coe)
        self.tfe = TokenFeatureExtractor(self.backbone.width, mcfg.tfe) if mcfg.tfe.enabled else None
        self.num_classes = num_classes
        self.heads: Optional[BNNeckHeads] = None
        self.image_memory: Optional[ImageMemory] = None
        self.cmr: Optional[FusionEncoder] = None
        self.register_buffer("text_memory", None)
        self.register_buffer("text_memory_ready", None)
        self.register_parameter("id_embedding", None)
        if inference_only:
            return
        if num_classes is None or num_classes < 1:
            raise ValueError(f"CGCLIP: num_classes={num_classes} must be >= 1 unless inference_only")
        mem = cfg.memory
        width, embed_dim = self.backbone.width, self.backbone.embed_dim
        self.memory_type = mem.type
        self.logits_mode = mem.logits
        self.temperature = mem.temperature
        self.cmr_query = mcfg.cmr.query
        self.kv_mode = mcfg.cmr.kv_mode
        self.frame_ce = mcfg.heads.frame_ce

        branch_dims = {"b": embed_dim}
        if self.tfe is not None:
            branch_dims["b_hat"] = width
        if mcfg.heads.cls768_branch:
            branch_dims["cls768"] = width
        self.heads = BNNeckHeads(branch_dims, num_classes, width if self.frame_ce else None)

        if mem.type in IMAGE_MEMORY_TYPES:
            self.image_memory = ImageMemory(
                num_classes, embed_dim, mem.update, mem.momentum, normalize=(mem.logits == "cosine")
            )
        if mem.text_memory is not None:
            self.text_memory = torch.zeros(num_classes, embed_dim)
            self.text_memory_ready = torch.tensor(False)
        if mem.id_embedding:
            self.id_embedding = nn.Parameter(nn.init.trunc_normal_(torch.empty(num_classes, embed_dim), std=0.02))
        if mem.type == "refined":
            self.cmr = FusionEncoder(embed_dim, mcfg.cmr)

    # ----------------------------------------------------------------------------------------------- memories
    def set_image_memory(self, memory_raw: Tensor) -> None:
        """memory_raw (Y, E) identity means (normalised inside iff cosine logits)."""

        if self.image_memory is None:
            raise RuntimeError(
                f"CGCLIP.set_image_memory: this model has no image memory (inference_only={self.inference_only})"
            )
        self.image_memory.set(memory_raw)

    def set_text_memory(self, memory: Tensor) -> None:
        """memory (Y, E) with unit-norm rows (|norm - 1| < 1e-3)."""

        if self.text_memory is None:
            raise RuntimeError(
                "CGCLIP.set_text_memory: this model has no text memory (memory.text_memory is null "
                f"or inference_only={self.inference_only})"
            )
        if memory.shape != self.text_memory.shape:
            raise ValueError(
                f"CGCLIP.set_text_memory: expected shape {tuple(self.text_memory.shape)}, got {tuple(memory.shape)}"
            )
        max_dev = (memory.float().norm(dim=1) - 1.0).abs().max().item()
        if max_dev >= 1e-3:
            raise ValueError(f"CGCLIP.set_text_memory: rows must be unit-norm, max |norm - 1| = {max_dev:.3g}")
        self.text_memory.copy_(memory.detach())
        self.text_memory_ready.fill_(True)

    def update_image_memory(self, b: Tensor, labels: Tensor) -> None:
        """b (B, E) fp32 detached, labels (B,); no-op iff the model has no image memory."""

        if self.image_memory is None:
            return
        self.image_memory.update(b, labels)

    def _image_bank(self) -> Tensor:
        """M_I (Y, E) fp32 buffer."""

        if not bool(self.image_memory.ready):
            raise RuntimeError("CGCLIP: image memory is not initialised (call set_image_memory first)")
        return self.image_memory.memory

    def _text_bank(self) -> Tensor:
        """M_T' (Y, E) = text memory (+ id embedding), or the id embedding alone."""

        if self.text_memory is not None:
            if not bool(self.text_memory_ready):
                raise RuntimeError("CGCLIP: text memory is not initialised (call set_text_memory first)")
            if self.id_embedding is not None:
                return self.text_memory + self.id_embedding
            return self.text_memory
        if self.id_embedding is None:
            raise RuntimeError(f"CGCLIP: memory.type={self.memory_type!r} needs a text memory or an id embedding")
        return self.id_embedding

    # ----------------------------------------------------------------------------------------------- features
    def _backbone(self, images: Tensor, camids: Optional[Tensor], allow_no_sie: bool) -> BackboneOutput:
        """images (B, T, 3, H, W), camids (B,) or None -> BackboneOutput over B*T frames."""

        if images.dim() != 5:
            raise ValueError(f"CGCLIP: expected images (B, T, 3, H, W), got {tuple(images.shape)}")
        B, T = images.shape[:2]
        x = images.flatten(0, 1)
        if not self.sie:
            return self.backbone.forward_no_sie(x)
        if camids is None:
            if not allow_no_sie:
                raise ValueError(
                    "CGCLIP: model.sie is true but camids is None (pass allow_no_sie=True to "
                    "encode without the camera embedding)"
                )
            return self.backbone.forward_no_sie(x)
        if camids.shape != (B,):
            raise ValueError(f"CGCLIP: expected camids ({B},), got {tuple(camids.shape)}")
        return self.backbone(x, camids.repeat_interleave(T))

    def _sequence_features(
        self, bo: BackboneOutput, B: int, T: int
    ) -> tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        """-> b (B, E), cls768 (B, Wv), b_hat (B, Wv) | None, frame (B, T, Wv) | None."""

        num_tokens, width = bo.tokens.shape[1:]
        b = bo.tokens_proj[:, 0].reshape(B, T, -1).mean(dim=1)
        cls768 = bo.tokens[:, 0].reshape(B, T, width).mean(dim=1)
        if self.tfe is None:
            return b, cls768, None, None
        b_hat, frame = self.tfe(bo.tokens.reshape(B, T, num_tokens, width))
        return b, cls768, b_hat, frame

    def encode(
        self, images: Tensor, camids: Optional[Tensor], allow_no_sie: bool = False
    ) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        """images (B, T, 3, H, W), camids (B,) or None -> (b (B, E), cls768 (B, Wv), b_hat (B, Wv) | None)."""

        B, T = images.shape[:2]
        b, cls768, b_hat, _ = self._sequence_features(self._backbone(images, camids, allow_no_sie), B, T)
        return b, cls768, b_hat

    def forward_features(
        self, images: Tensor, camids: Optional[Tensor], feat: str, allow_no_sie: bool = False
    ) -> Tensor:
        """images (B, T, 3, H, W) -> fp32 (B, D) eval feature per `feat` (never L2-normalised)."""

        b, cls768, b_hat = self.encode(images, camids, allow_no_sie)
        return self.assemble_feature(b, cls768, b_hat, feat)

    @staticmethod
    def assemble_feature(b: Tensor, cls768: Tensor, b_hat: Optional[Tensor], feat: str) -> Tensor:
        """b (B, E), cls768 (B, Wv), b_hat (B, Wv) | None -> fp32 (B, D): "cat" = [b, b_hat] (b alone without
        TFE), "b", "b_hat", "cat2048" = [cls768, b, b_hat]."""

        if feat not in FEATS:
            raise ValueError(f"CGCLIP.assemble_feature: feat={feat!r} not in {FEATS}")
        if b_hat is None and feat in ("b_hat", "cat2048"):
            raise ValueError(f"CGCLIP.assemble_feature: feat={feat!r} needs the TFE feature b_hat (TFE disabled)")
        if feat == "b":
            out = b
        elif feat == "b_hat":
            out = b_hat
        elif feat == "cat":
            out = b if b_hat is None else torch.cat([b, b_hat], dim=1)
        else:
            out = torch.cat([cls768, b, b_hat], dim=1)
        return out.float()

    def memory_features(self, images: Tensor) -> Tensor:
        """images (B, T, 3, H, W) -> b (B, E) via backbone.forward_no_sie (image-memory initialisation)."""

        if images.dim() != 5:
            raise ValueError(f"CGCLIP.memory_features: expected images (B, T, 3, H, W), got {tuple(images.shape)}")
        B, T = images.shape[:2]
        bo = self.backbone.forward_no_sie(images.flatten(0, 1))
        return bo.tokens_proj[:, 0].reshape(B, T, -1).mean(dim=1)

    # ----------------------------------------------------------------------------------------------- training
    def _memory_bank(self, bo: BackboneOutput, B: int, T: int) -> Tensor:
        """-> fp32 bank (B, Y, E) (refined, tracklet KV) or (1, Y, E)."""

        if self.memory_type == "image":
            return self._image_bank()[None]
        if self.memory_type == "text":
            return self._text_bank()[None]
        if self.memory_type == "naive":
            return (self._image_bank() + self._text_bank())[None]
        image_bank = self._image_bank()
        queries = self._text_bank() if self.cmr_query == "text" else image_bank
        num_tokens, embed_dim = bo.tokens_proj.shape[1:]
        f_hat = bo.tokens_proj.reshape(B, T, num_tokens, embed_dim).mean(dim=1)  # (B, N, E)
        visual = f_hat if self.kv_mode == "tracklet" else f_hat.reshape(1, B * num_tokens, embed_dim)
        return self.cmr(queries, visual).float() + image_bank[None]

    def forward(self, images: Tensor, labels: Tensor, camids: Optional[Tensor]) -> ModelOutput:
        """Training path. images (B, T, 3, H, W), labels (B,) in [0, Y), camids (B,) (None iff SIE disabled)."""

        if self.inference_only:
            raise RuntimeError("CGCLIP.forward: model was built with inference_only=True (use forward_features)")
        B, T = images.shape[:2]
        if labels.shape != (B,):
            raise ValueError(f"CGCLIP.forward: expected labels ({B},), got {tuple(labels.shape)}")
        if labels.min().item() < 0 or labels.max().item() >= self.num_classes:
            raise ValueError(
                f"CGCLIP.forward: labels must lie in [0, {self.num_classes}), got "
                f"[{labels.min().item()}, {labels.max().item()}]"
            )
        bo = self._backbone(images, camids, allow_no_sie=False)
        b, cls768, b_hat, frame = self._sequence_features(bo, B, T)
        bank = self._memory_bank(bo, B, T)

        with torch.autocast(device_type=b.device.type, enabled=False):
            query = b.float()
            if self.logits_mode == "cosine":
                query = F.normalize(query, dim=1)
                keys = F.normalize(bank, dim=-1)
            else:
                keys = bank
            if keys.shape[0] == 1:
                memory_logits = query @ keys[0].t()
            else:
                memory_logits = torch.einsum("be,bye->by", query, keys)
            if self.logits_mode == "cosine":
                memory_logits = memory_logits / self.temperature

        feats = {"b": b}
        if b_hat is not None:
            feats["b_hat"] = b_hat
        if "cls768" in self.heads.branches:
            feats["cls768"] = cls768
        cls_logits = self.heads(feats, frame if self.frame_ce else None)
        return ModelOutput(
            b=b,
            cls768=cls768,
            b_hat=b_hat,
            frame_feats=frame,
            cls_logits=cls_logits,
            triplet_feats=dict(feats),
            memory_logits=memory_logits,
            memory_bank=bank,
        )
