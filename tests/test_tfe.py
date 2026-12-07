"""Token-based Feature Extraction (TFE)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from cgclip.config import TFEConfig
from cgclip.model.tfe import TokenFeatureExtractor


def _num_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _tiny(**kw) -> TokenFeatureExtractor:
    torch.manual_seed(0)
    return TokenFeatureExtractor(32, TFEConfig(num_queries=3, num_heads=2, **kw))


@pytest.mark.parametrize("num_queries,expected", [(5, 12_413_184), (15, 12_420_864), (50, 12_447_744)])
def test_full_size_param_count(num_queries, expected):
    assert _num_params(TokenFeatureExtractor(768, TFEConfig(num_queries=num_queries))) == expected


def test_state_dict_names():
    keys = set(_tiny().state_dict())
    for name in (
        "z_proj.weight",
        "z_proj.bias",
        "queries",
        "t_norm_q.weight",
        "t_norm_kv.weight",
        "t_attn.q_proj.weight",
        "t_attn.proj.bias",
        "blocks.0.norm_q.weight",
        "blocks.0.norm_kv.weight",
        "blocks.0.cross_attn.k_proj.weight",
        "blocks.0.norm_sa.weight",
        "blocks.0.self_attn.v_proj.bias",
        "blocks.0.norm_ffn.weight",
        "blocks.0.ffn.fc1.weight",
        "blocks.0.ffn.fc2.bias",
    ):
        assert name in keys, name


@pytest.mark.parametrize("T", [1, 4])
def test_shapes(T):
    tfe = _tiny()
    b_hat, frame = tfe(torch.randn(2, T, 9, 32))
    assert b_hat.shape == (2, 32)
    assert frame.shape == (2, T, 32)
    torch.testing.assert_close(b_hat, frame.mean(dim=1))


def test_rejects_wrong_shape():
    with pytest.raises(ValueError, match=r"\(B, T, N, 32\)"):
        _tiny()(torch.randn(2, 9, 32))


def test_ln_on_kv_false_uses_identity():
    tfe = _tiny(ln_on_kv=False)
    assert isinstance(tfe.t_norm_kv, nn.Identity)
    assert _num_params(_tiny()) - _num_params(tfe) == 2 * 32


def test_num_spatial_blocks():
    assert len(_tiny(num_spatial_blocks=3).blocks) == 3
    b_hat, _ = _tiny(num_spatial_blocks=3)(torch.randn(2, 2, 9, 32))
    assert torch.isfinite(b_hat).all()


@pytest.mark.parametrize("detach,reaches", [(True, False), (False, True)])
def test_detach_input(detach, reaches):
    tfe = _tiny(detach_input=detach)
    tokens = torch.randn(2, 2, 9, 32, requires_grad=True)
    b_hat, frame = tfe(tokens)
    (b_hat.sum() + frame.square().sum()).backward()
    assert tfe.queries.grad is not None and tfe.queries.grad.abs().sum() > 0
    if reaches:
        assert tokens.grad is not None and tokens.grad.abs().sum() > 0
    else:
        assert tokens.grad is None


def test_duplicated_frame_matches_single_frame():
    """Q_b attends over frame descriptors and each spatial block sees only its own frame, so a clip made of one
    frame repeated twice gives that single frame's feature for both frames."""

    tfe = _tiny().eval()
    one = torch.randn(1, 1, 9, 32)
    _, frame_one = tfe(one)
    _, frame_two = tfe(one.expand(1, 2, 9, 32))
    torch.testing.assert_close(frame_two[:, 0], frame_one[:, 0], atol=1e-5, rtol=0)
    torch.testing.assert_close(frame_two[:, 1], frame_one[:, 0], atol=1e-5, rtol=0)
