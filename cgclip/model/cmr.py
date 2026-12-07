"""Caption-guided Memory Refinement: fusion encoder and its blocks.

Importing this module registers the blocks "a", "b", "c" in `cgclip.registry.FUSION_BLOCKS`."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from cgclip.config import CMRConfig
from cgclip.model.layers import FeedForward, MultiHeadAttention, init_weights_
from cgclip.registry import FUSION_BLOCKS

OUT_INITS = ("zero", "trunc_normal")


def _attention(dim: int, heads: int, dropout: float) -> MultiHeadAttention:
    return MultiHeadAttention(dim, heads, qkv_bias=False, attn_drop=0.0, proj_drop=dropout)


@FUSION_BLOCKS.register("c")
class CrossSelfBlock(nn.Module):
    """CG-CLIP block (c): cross-attn(Q = memory, KV = visual) -> self-attn -> FFN, pre-LN."""

    takes_visual = True

    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm_ca = nn.LayerNorm(dim)
        self.cross_attn = _attention(dim, heads, dropout)
        self.norm_sa = nn.LayerNorm(dim)
        self.self_attn = _attention(dim, heads, dropout)
        self.norm_ffn = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, mlp_ratio, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, v: Tensor) -> Tensor:
        """x (Bv, Y, E) memory tokens; v (Bv, Nv, E) projected visual tokens -> (Bv, Y, E)."""

        x = x + self.cross_attn(self.norm_ca(x), v, v)
        h = self.norm_sa(x)
        x = x + self.self_attn(h, h, h)
        return x + self.drop(self.mlp(self.norm_ffn(x)))


@FUSION_BLOCKS.register("b")
class SelfCrossBlock(CrossSelfBlock):
    """Block (b): self-attn -> cross-attn -> FFN (TF-CLIP SSP order); same parameters as (c)."""

    def forward(self, x: Tensor, v: Tensor) -> Tensor:
        """x (Bv, Y, E) memory tokens; v (Bv, Nv, E) projected visual tokens -> (Bv, Y, E)."""

        h = self.norm_sa(x)
        x = x + self.self_attn(h, h, h)
        x = x + self.cross_attn(self.norm_ca(x), v, v)
        return x + self.drop(self.mlp(self.norm_ffn(x)))


@FUSION_BLOCKS.register("a")
class ConcatSelfBlock(nn.Module):
    """Block (a): self-attn -> FFN over the concatenation [memory tokens; visual tokens]."""

    takes_visual = False

    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm_sa = nn.LayerNorm(dim)
        self.self_attn = _attention(dim, heads, dropout)
        self.norm_ffn = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, mlp_ratio, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: Tensor) -> Tensor:
        """h (Bv, Y + Nv, E) -> (Bv, Y + Nv, E)."""

        n = self.norm_sa(h)
        h = h + self.self_attn(n, n, n)
        return h + self.drop(self.mlp(self.norm_ffn(h)))


class FusionEncoder(nn.Module):
    """M̂_T = P_out(Blocks(P_q(text), P_kv(visual))) with P_q = LN+Linear, P_kv = LN+Linear+LN, P_out = LN+Linear."""

    def __init__(self, dim: int, cfg: CMRConfig):
        super().__init__()
        if cfg.num_blocks < 1:
            raise ValueError(f"FusionEncoder: num_blocks={cfg.num_blocks} must be >= 1")
        if cfg.out_init not in OUT_INITS:
            raise ValueError(f"FusionEncoder: out_init={cfg.out_init!r} not in {OUT_INITS}")
        block_cls = FUSION_BLOCKS.get(cfg.variant)
        self.takes_visual = block_cls.takes_visual
        self.text_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.memory_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.out_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(
            block_cls(dim, cfg.num_heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.num_blocks)
        )
        init_weights_(self)
        if cfg.out_init == "zero":
            nn.init.zeros_(self.out_proj[1].weight)
            nn.init.zeros_(self.out_proj[1].bias)

    def forward(self, text: Tensor, visual: Tensor) -> Tensor:
        """text (Y, E) memory queries; visual (Bv, Nv, E) projected tokens (Bv = B and Nv = N in tracklet mode;
        Bv = 1 and Nv = B*N in batch mode). Returns M̂_T (Bv, Y, E)."""

        if text.dim() != 2 or visual.dim() != 3 or text.shape[1] != visual.shape[2]:
            raise ValueError(
                f"FusionEncoder: expected text (Y, E) and visual (Bv, Nv, E), got "
                f"{tuple(text.shape)} and {tuple(visual.shape)}"
            )
        num_rows = text.shape[0]
        q = self.text_proj(text)  # (Y, E)
        v = self.memory_proj(visual)  # (Bv, Nv, E)
        x = q.unsqueeze(0).expand(v.shape[0], -1, -1)  # (Bv, Y, E)
        if self.takes_visual:
            for blk in self.blocks:
                x = blk(x, v)
        else:
            h = torch.cat([x, v], dim=1)  # (Bv, Y + Nv, E)
            for blk in self.blocks:
                h = blk(h)
            x = h[:, :num_rows]
        return self.out_proj(x)
