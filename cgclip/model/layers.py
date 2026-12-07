"""Shared building blocks for TFE and CMR."""

from __future__ import annotations

from typing import Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from cgclip.clip.model import QuickGELU

__all__ = ["QuickGELU", "MultiHeadAttention", "FeedForward", "init_weights_"]


class MultiHeadAttention(nn.Module):
    """Multi-head attention with separate q/k/v projections on `F.scaled_dot_product_attention`."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"MultiHeadAttention: dim={dim} is not divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_drop = attn_drop
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)

    def _split(self, x: Tensor) -> Tensor:
        """(B, N, C) -> (B, h, N, C // h)."""

        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, return_attn: bool = False
    ) -> Union[Tensor, tuple[Tensor, Tensor]]:
        """q (B, Nq, C), k (B, Nk, C), v (B, Nk, C) -> out (B, Nq, C); with return_attn also attn (B, h, Nq, Nk)."""

        qh = self._split(self.q_proj(q))
        kh = self._split(self.k_proj(k))
        vh = self._split(self.v_proj(v))
        drop_p = self.attn_drop if self.training else 0.0
        if return_attn:
            attn = torch.softmax((qh * self.head_dim**-0.5) @ kh.transpose(-2, -1), dim=-1)
            out = F.dropout(attn, p=drop_p) @ vh
        else:
            out = F.scaled_dot_product_attention(qh, kh, vh, dropout_p=drop_p)
        out = self.proj_drop(self.proj(out.transpose(1, 2).flatten(2)))
        if return_attn:
            return out, attn
        return out


class FeedForward(nn.Module):
    """Linear(dim, r*dim) -> QuickGELU -> Dropout -> Linear(r*dim, dim); (..., dim) -> (..., dim)."""

    def __init__(self, dim: int, mlp_ratio: float, dropout: float):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = QuickGELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x))))


def init_weights_(module: nn.Module) -> None:
    """In place: every Linear -> weight trunc_normal(std 0.02), bias 0; every LayerNorm -> weight 1, bias 0."""

    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
