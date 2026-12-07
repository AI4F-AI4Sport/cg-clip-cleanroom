"""Token-based Feature Extraction (TFE, paper Eq. 6-9)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from cgclip.config import TFEConfig
from cgclip.model.layers import FeedForward, MultiHeadAttention, init_weights_


class SpatialBlock(nn.Module):
    """Per-frame block: cross-attn (queries -> that frame's tokens) -> self-attn over NQ -> FFN, all pre-LN."""

    def __init__(self, dim: int, cfg: TFEConfig):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = MultiHeadAttention(dim, cfg.num_heads, qkv_bias=True, proj_drop=cfg.dropout)
        self.norm_sa = nn.LayerNorm(dim)
        self.self_attn = MultiHeadAttention(dim, cfg.num_heads, qkv_bias=True, proj_drop=cfg.dropout)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, cfg.mlp_ratio, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor, f: Tensor) -> Tensor:
        """x (B*T, NQ, D) per-frame queries; f (B*T, N, D) frame tokens -> (B*T, NQ, D)."""

        kvf = self.norm_kv(f)
        x = x + self.cross_attn(self.norm_q(x), kvf, kvf)
        h = self.norm_sa(x)
        x = x + self.self_attn(h, h, h)
        return x + self.drop(self.ffn(self.norm_ffn(x)))


class TokenFeatureExtractor(nn.Module):
    """TFE: temporal query aggregation over frame descriptors, then per-frame spatial refinement (D = Wv = 768)."""

    def __init__(self, dim: int, cfg: TFEConfig):
        super().__init__()
        if cfg.num_queries < 1:
            raise ValueError(f"TokenFeatureExtractor: num_queries={cfg.num_queries} must be >= 1")
        if cfg.num_spatial_blocks < 1:
            raise ValueError(f"TokenFeatureExtractor: num_spatial_blocks={cfg.num_spatial_blocks} must be >= 1")
        self.dim = dim
        self.detach_input = cfg.detach_input
        self.z_proj = nn.Linear(dim, dim)
        self.queries = nn.Parameter(torch.empty(cfg.num_queries, dim))
        self.t_norm_q = nn.LayerNorm(dim)
        self.t_norm_kv = nn.LayerNorm(dim) if cfg.ln_on_kv else nn.Identity()
        self.t_attn = MultiHeadAttention(dim, cfg.num_heads, qkv_bias=True, proj_drop=cfg.dropout)
        self.blocks = nn.ModuleList(SpatialBlock(dim, cfg) for _ in range(cfg.num_spatial_blocks))
        init_weights_(self)
        nn.init.trunc_normal_(self.queries, std=0.02)

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """tokens (B, T, N, D) = backbone `tokens` (ln_post, Wv-d) reshaped.
        Returns (b_hat (B, D), frame (B, T, D)); b_hat is the temporal average of the per-frame features."""

        if tokens.dim() != 4 or tokens.shape[-1] != self.dim:
            raise ValueError(f"TokenFeatureExtractor: expected tokens (B, T, N, {self.dim}), got {tuple(tokens.shape)}")
        if self.detach_input:
            tokens = tokens.detach()
        B, T, N, D = tokens.shape
        z = self.z_proj(tokens.mean(dim=2))  # (B, T, D)    Eq. 6
        qa = self.queries.unsqueeze(0).expand(B, -1, -1)  # (B, NQ, D)
        kv = self.t_norm_kv(z)
        qb = qa + self.t_attn(self.t_norm_q(qa), kv, kv)  # (B, NQ, D)   Eq. 7
        nq = qb.shape[1]
        x = qb.unsqueeze(1).expand(B, T, nq, D).reshape(B * T, nq, D)  # (B*T, NQ, D)
        f = tokens.reshape(B * T, N, D)
        for blk in self.blocks:
            x = blk(x, f)
        frame = x.mean(dim=1).view(B, T, D)  # (B, T, D)    Eq. 8-9
        return frame.mean(dim=1), frame
