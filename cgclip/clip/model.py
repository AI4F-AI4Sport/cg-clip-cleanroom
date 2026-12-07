# Adapted from OpenAI CLIP (MIT License), https://github.com/openai/CLIP
"""CLIP ViT image tower and text tower with OpenAI state-dict key names.

Differences from upstream `clip/model.py`: the image and text towers are separate modules; the image tower takes a
non-square patch grid with a configurable conv stride, accepts an additive offset on the class token (SIE) and returns
`ln_post` applied to ALL tokens plus their projection; the text tower returns the EOS feature both before and after
`text_projection`; the transformer supports gradient checkpointing. Internal layout is LND (sequence first).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import torch
import torch.utils.checkpoint
from torch import nn

from cgclip.types import BackboneOutput


class LayerNorm(nn.LayerNorm):
    """nn.LayerNorm (eps 1e-5) computed in fp32 and cast back to the input dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    """x * sigmoid(1.702 x)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    """Pre-LN block: x + attn(ln_1(x)); x + mlp(ln_2(x)). Input/output (L, N, d_model)."""

    def __init__(self, d_model: int, n_head: int, attn_mask: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", nn.Linear(d_model, d_model * 4)),
                    ("gelu", QuickGELU()),
                    ("c_proj", nn.Linear(d_model * 4, d_model)),
                ]
            )
        )
        self.ln_2 = LayerNorm(d_model)
        self.register_buffer("attn_mask", attn_mask, persistent=False)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        """x (L, N, d_model) -> (L, N, d_model)."""

        mask = self.attn_mask.to(dtype=x.dtype) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=mask)[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    """Stack of `layers` ResidualAttentionBlocks in `resblocks`. Input/output (L, N, width)."""

    def __init__(
        self,
        width: int,
        layers: int,
        heads: int,
        attn_mask: Optional[torch.Tensor] = None,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.width = width
        self.layers = layers
        self.grad_checkpointing = grad_checkpointing
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.grad_checkpointing and self.training:
            for block in self.resblocks:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            return x
        return self.resblocks(x)


class VisionTransformer(nn.Module):
    """CLIP ViT image tower on an (h_grid, w_grid) patch grid; N = 1 + h_grid * w_grid tokens, CLS at index 0."""

    def __init__(
        self,
        h_grid: int,
        w_grid: int,
        patch_size: int,
        stride_size: int,
        width: int,
        layers: int,
        heads: int,
        output_dim: int,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.h_grid = h_grid
        self.w_grid = w_grid
        self.num_tokens = 1 + h_grid * w_grid
        self.width = width
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(
            in_channels=3, out_channels=width, kernel_size=patch_size, stride=stride_size, bias=False
        )
        scale = width**-0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(self.num_tokens, width))
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(width, layers, heads, grad_checkpointing=grad_checkpointing)
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor, cls_offset: Optional[torch.Tensor] = None) -> BackboneOutput:
        """x (N_img, 3, H, W); cls_offset (N_img, width) added to the class token before the positional embedding.
        Returns tokens (N_img, N, width) = ln_post(all tokens) and tokens_proj (N_img, N, output_dim)."""

        x = self.conv1(x)
        grid = tuple(x.shape[-2:])
        if grid != (self.h_grid, self.w_grid):
            raise ValueError(
                f"input of spatial size {tuple(x.shape[-2:])} after conv1 gives patch grid {grid}, "
                f"but this VisionTransformer was built for grid {(self.h_grid, self.w_grid)}"
            )
        x = x.flatten(2).permute(0, 2, 1)
        cls = self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        if cls_offset is not None:
            if cls_offset.shape != (x.shape[0], self.width):
                raise ValueError(f"cls_offset has shape {tuple(cls_offset.shape)}, expected {(x.shape[0], self.width)}")
            cls = cls + cls_offset.to(x.dtype)[:, None, :]
        x = torch.cat([cls, x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        tokens = self.ln_post(x)
        return BackboneOutput(tokens=tokens, tokens_proj=tokens @ self.proj)


class TextTransformer(nn.Module):
    """CLIP text tower with OpenAI top-level key names (token_embedding, positional_embedding, transformer,
    ln_final, text_projection); causal attention mask."""

    def __init__(
        self, context_length: int, vocab_size: int, width: int, layers: int, heads: int, embed_dim: int
    ) -> None:
        super().__init__()
        self.context_length = context_length
        self.vocab_size = vocab_size
        self.width = width
        self.embed_dim = embed_dim
        self.transformer = Transformer(width, layers, heads, attn_mask=self.build_attention_mask(context_length))
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length, width))
        self.ln_final = LayerNorm(width)
        self.text_projection = nn.Parameter(torch.empty(width, embed_dim))
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        nn.init.normal_(self.text_projection, std=width**-0.5)

    @staticmethod
    def build_attention_mask(context_length: int) -> torch.Tensor:
        """(L, L) float mask: -inf strictly above the diagonal, 0 elsewhere."""

        return torch.full((context_length, context_length), float("-inf")).triu_(1)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """tokens int64 (N, context_length) -> (eos (N, width), eos_proj (N, embed_dim)); EOS = argmax token id."""

        if tokens.dim() != 2 or tokens.shape[1] != self.context_length:
            raise ValueError(f"tokens must have shape (N, {self.context_length}), got {tuple(tokens.shape)}")
        if tokens.dtype != torch.long:
            raise ValueError(f"tokens must be int64, got {tokens.dtype}")
        x = self.token_embedding(tokens)
        x = x + self.positional_embedding.to(x.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x)
        eos = x[torch.arange(x.shape[0], device=x.device), tokens.argmax(dim=-1)]
        return eos, eos @ self.text_projection
