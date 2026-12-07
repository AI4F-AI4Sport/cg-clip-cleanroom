"""VisualBackbone with SIE."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from cgclip.config import ClipConfig
from cgclip.model.backbone import VisualBackbone

TINY = ClipConfig(
    random_init=True,
    weights_path=None,
    weights_sha256=None,
    vision_width=32,
    vision_layers=2,
    vision_heads=2,
    patch_size=8,
    stride_size=8,
    embed_dim=16,
    text_width=16,
    text_layers=1,
    text_heads=2,
)


def _backbone(sie: bool = True, num_cams: int = 3, sie_coe: float = 1.0) -> VisualBackbone:
    torch.manual_seed(0)
    return VisualBackbone(TINY, 32, 16, sie=sie, num_cams=num_cams, sie_coe=sie_coe).eval()


def _ln_pre_input(backbone: VisualBackbone, run) -> torch.Tensor:
    captured = {}
    handle = backbone.visual.ln_pre.register_forward_hook(lambda m, inp, out: captured.update(x=inp[0].detach()))
    run()
    handle.remove()
    return captured["x"]


def test_attributes_and_state_dict_keys():
    bb = _backbone(num_cams=6)
    assert (bb.width, bb.embed_dim, bb.num_tokens) == (32, 16, 9)
    assert bb.sie_embed.shape == (6, 32)
    keys = set(bb.state_dict())
    assert "sie_embed" in keys
    assert all(k == "sie_embed" or k.startswith("visual.") for k in keys)
    assert "visual.positional_embedding" in keys and "visual.proj" in keys


def test_sie_init_is_trunc_normal_002():
    torch.manual_seed(0)
    bb = VisualBackbone(TINY, 32, 16, sie=True, num_cams=200, sie_coe=1.0)
    std = float(bb.sie_embed.detach().std())
    assert 0.018 < std < 0.022
    assert float(bb.sie_embed.detach().abs().max()) <= 2.0


def test_num_tokens_full_geometry():
    cfg = dataclasses.replace(TINY, patch_size=16, stride_size=16, vision_layers=1)
    bb = VisualBackbone(cfg, 256, 128, sie=False, num_cams=1, sie_coe=1.0)
    assert bb.num_tokens == 129
    out = bb.forward_no_sie(torch.randn(2, 3, 256, 128))
    assert out.tokens.shape == (2, 129, 32)
    assert out.tokens_proj.shape == (2, 129, 16)


def test_sie_changes_only_cls_row_at_ln_pre_input():
    bb = _backbone(sie_coe=1.5)
    x = torch.randn(4, 3, 32, 16)
    camids = torch.tensor([0, 2, 1, 2])
    with torch.no_grad():
        with_sie = _ln_pre_input(bb, lambda: bb(x, camids))
        no_sie = _ln_pre_input(bb, lambda: bb.forward_no_sie(x))
    assert with_sie.shape == (4, 9, 32)
    torch.testing.assert_close(with_sie[:, 1:], no_sie[:, 1:], rtol=0, atol=0)
    diff = with_sie[:, 0] - no_sie[:, 0]
    assert bool((diff.abs().amax(dim=1) > 0).all())
    torch.testing.assert_close(diff, 1.5 * bb.sie_embed.detach()[camids])


def test_sie_output_differs_and_grad_reaches_sie_embed():
    bb = _backbone()
    bb.train()
    x = torch.randn(2, 3, 32, 16)
    out = bb(x, torch.tensor([1, 1]))
    out.tokens_proj[:, 0].sum().backward()
    assert bb.sie_embed.grad is not None
    assert float(bb.sie_embed.grad[1].abs().sum()) > 0
    assert float(bb.sie_embed.grad[0].abs().sum()) == 0
    with torch.no_grad():
        assert not torch.allclose(bb(x, torch.tensor([1, 1])).tokens, bb.forward_no_sie(x).tokens)


def test_forward_requires_camids_when_sie_on():
    bb = _backbone()
    with pytest.raises(ValueError, match="forward_no_sie"):
        bb(torch.randn(2, 3, 32, 16), None)


def test_forward_rejects_camids_when_sie_off():
    bb = _backbone(sie=False)
    assert bb.sie_embed is None
    assert "sie_embed" not in bb.state_dict()
    with pytest.raises(ValueError, match="no SIE"):
        bb(torch.randn(2, 3, 32, 16), torch.tensor([0, 0]))


def test_sie_off_forward_equals_forward_no_sie():
    bb = _backbone(sie=False)
    x = torch.randn(2, 3, 32, 16)
    with torch.no_grad():
        torch.testing.assert_close(bb(x, None).tokens, bb.forward_no_sie(x).tokens, rtol=0, atol=0)


def test_forward_no_sie_with_sie_model():
    bb = _backbone()
    out = bb.forward_no_sie(torch.randn(3, 3, 32, 16))
    assert out.tokens.shape == (3, 9, 32) and out.tokens_proj.shape == (3, 9, 16)


@pytest.mark.parametrize(
    "camids, match",
    [
        (torch.tensor([0, 3]), r"\[0, 3\)"),
        (torch.tensor([-1, 0]), r"\[0, 3\)"),
        (torch.tensor([0, 1, 2]), "shape"),
        (torch.tensor([0, 1], dtype=torch.int32), "int64"),
    ],
)
def test_forward_validates_camids(camids, match):
    bb = _backbone()
    with pytest.raises(ValueError, match=match):
        bb(torch.randn(2, 3, 32, 16), camids)


def test_sie_needs_cameras():
    with pytest.raises(ValueError, match="num_cams"):
        VisualBackbone(TINY, 32, 16, sie=True, num_cams=0, sie_coe=1.0)
