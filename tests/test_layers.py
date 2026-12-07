"""Attention and feed-forward layers."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from cgclip.clip.model import QuickGELU as ClipQuickGELU
from cgclip.model.layers import FeedForward, MultiHeadAttention, QuickGELU, init_weights_


def _num_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize("qkv_bias", [True, False])
def test_mha_sdpa_matches_explicit_path(qkv_bias):
    torch.manual_seed(0)
    mha = MultiHeadAttention(32, 4, qkv_bias=qkv_bias, attn_drop=0.3, proj_drop=0.3).eval()
    q, k, v = torch.randn(3, 5, 32), torch.randn(3, 7, 32), torch.randn(3, 7, 32)
    fast = mha(q, k, v)
    slow, attn = mha(q, k, v, return_attn=True)
    assert fast.shape == (3, 5, 32)
    assert attn.shape == (3, 4, 5, 7)
    torch.testing.assert_close(attn.sum(-1), torch.ones(3, 4, 5))
    torch.testing.assert_close(fast, slow, atol=1e-5, rtol=0)


def test_mha_param_count_equals_torch_mha():
    mha = MultiHeadAttention(768, 12, qkv_bias=True)
    assert _num_params(mha) == 2_362_368
    assert _num_params(mha) == _num_params(nn.MultiheadAttention(768, 12))
    assert _num_params(MultiHeadAttention(512, 8, qkv_bias=False)) == 3 * 512 * 512 + 512 * 512 + 512


def test_mha_rejects_indivisible_heads():
    with pytest.raises(ValueError, match="dim=30.*num_heads=4"):
        MultiHeadAttention(30, 4, qkv_bias=True)


def test_mha_dropout_active_only_in_training():
    torch.manual_seed(0)
    mha = MultiHeadAttention(16, 2, qkv_bias=True, attn_drop=0.5, proj_drop=0.5)
    q = torch.randn(2, 4, 16)
    mha.train()
    assert not torch.allclose(mha(q, q, q), mha(q, q, q))
    mha.eval()
    torch.testing.assert_close(mha(q, q, q), mha(q, q, q))


def test_feedforward_shape_and_structure():
    ff = FeedForward(16, 4.0, 0.1)
    assert ff.fc1.out_features == 64 and ff.fc2.in_features == 64
    assert isinstance(ff.act, ClipQuickGELU)
    assert ff(torch.randn(2, 3, 16)).shape == (2, 3, 16)
    assert QuickGELU is ClipQuickGELU


def test_init_weights():
    torch.manual_seed(0)
    module = nn.Sequential(nn.Linear(256, 512), nn.LayerNorm(512), nn.Linear(512, 256, bias=False))
    with torch.no_grad():
        module[1].weight.fill_(3.0)
        module[1].bias.fill_(2.0)
    init_weights_(module)
    assert torch.all(module[0].bias == 0)
    assert torch.all(module[1].weight == 1) and torch.all(module[1].bias == 0)
    for linear in (module[0], module[2]):
        std = linear.weight.std().item()
        assert abs(std - 0.02) < 0.002, std
