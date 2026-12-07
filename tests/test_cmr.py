"""CMR fusion encoder."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from torch import nn

from cgclip.config import CMRConfig
from cgclip.model.cmr import ConcatSelfBlock, CrossSelfBlock, FusionEncoder, SelfCrossBlock
from cgclip.registry import FUSION_BLOCKS

E, Y, B, N = 16, 5, 3, 9


def _num_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _tiny(**kw) -> FusionEncoder:
    torch.manual_seed(0)
    cfg = dataclasses.replace(CMRConfig(num_heads=2, out_init="trunc_normal"), **kw)
    return FusionEncoder(E, cfg)


def test_registry():
    assert FUSION_BLOCKS.keys() == ["a", "b", "c"]
    assert FUSION_BLOCKS.get("c") is CrossSelfBlock and CrossSelfBlock.takes_visual
    assert FUSION_BLOCKS.get("b") is SelfCrossBlock and SelfCrossBlock.takes_visual
    assert FUSION_BLOCKS.get("a") is ConcatSelfBlock and not ConcatSelfBlock.takes_visual


@pytest.mark.parametrize(
    "variant,blocks,expected",
    [
        ("c", 1, 4_993_024),
        ("c", 2, 9_193_984),
        ("c", 3, 13_394_944),
        ("c", 4, 17_595_904),
        ("b", 2, 9_193_984),
        ("a", 2, 7_093_760),
    ],
)
def test_full_size_param_count(variant, blocks, expected):
    assert _num_params(FusionEncoder(512, CMRConfig(variant=variant, num_blocks=blocks))) == expected


def test_block_submodule_names():
    for cls in (CrossSelfBlock, SelfCrossBlock):
        names = [n for n, _ in cls(E, 2, 4.0, 0.1).named_children()]
        assert names == ["norm_ca", "cross_attn", "norm_sa", "self_attn", "norm_ffn", "mlp", "drop"]
    assert [n for n, _ in ConcatSelfBlock(E, 2, 4.0, 0.1).named_children()] == [
        "norm_sa",
        "self_attn",
        "norm_ffn",
        "mlp",
        "drop",
    ]
    enc = _tiny()
    assert len(enc.text_proj) == 2 and len(enc.memory_proj) == 3 and len(enc.out_proj) == 2
    assert isinstance(enc.memory_proj[2], nn.LayerNorm)
    assert not any(m.k_proj.bias is not None for m in enc.modules() if hasattr(m, "k_proj"))


@pytest.mark.parametrize("variant", ["a", "b", "c"])
def test_tracklet_and_batch_shapes(variant):
    enc = _tiny(variant=variant)
    text = torch.randn(Y, E)
    assert enc(text, torch.randn(B, N, E)).shape == (B, Y, E)
    assert enc(text, torch.randn(1, B * N, E)).shape == (1, Y, E)


def test_variants_differ():
    text, visual = torch.randn(Y, E), torch.randn(B, N, E)
    outs = {v: _tiny(variant=v).eval()(text, visual) for v in ("b", "c")}
    assert not torch.allclose(outs["b"], outs["c"])


def test_tracklet_mode_is_per_sample():
    enc = _tiny().eval()
    text, visual = torch.randn(Y, E), torch.randn(B, N, E)
    full = enc(text, visual)
    torch.testing.assert_close(full[1:2], enc(text, visual[1:2]), atol=1e-5, rtol=0)


@pytest.mark.parametrize("variant", ["a", "b", "c"])
def test_zero_out_init_gives_exact_zero(variant):
    enc = _tiny(variant=variant, out_init="zero")
    assert torch.all(enc.out_proj[1].weight == 0) and torch.all(enc.out_proj[1].bias == 0)
    out = enc(torch.randn(Y, E), torch.randn(B, N, E))
    assert torch.equal(out, torch.zeros(B, Y, E))


@pytest.mark.parametrize("variant", ["a", "b", "c"])
def test_gradient_reaches_visual_with_trunc_normal(variant):
    enc = _tiny(variant=variant)
    text = torch.randn(Y, E, requires_grad=True)
    visual = torch.randn(B, N, E, requires_grad=True)
    enc(text, visual).square().sum().backward()
    assert visual.grad is not None and visual.grad.abs().sum() > 0
    assert text.grad is not None and text.grad.abs().sum() > 0


def test_rejects_bad_config_and_shapes():
    with pytest.raises(KeyError, match="'d'"):
        _tiny(variant="d")
    with pytest.raises(ValueError, match="out_init='bogus'"):
        _tiny(out_init="bogus")
    with pytest.raises(ValueError, match="num_blocks=0"):
        _tiny(num_blocks=0)
    with pytest.raises(ValueError, match=r"text \(Y, E\)"):
        _tiny()(torch.randn(Y, E), torch.randn(N, E))
