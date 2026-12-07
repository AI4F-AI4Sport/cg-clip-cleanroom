"""The CGCLIP model. Unit tests run on tests/fakes.py::FakeBackbone (patched into
cgclip.model.cgclip); the ablation sweep and `test_real_backbone_*` also run the VisualBackbone with tiny random
weights.

Configs are built from configs/synthetic.yaml (+ ablation fragments) with placeholder data/text-memory paths: CGCLIP
reads neither path, so these tests do not depend on the synthetic dataset or on text-memory files."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F
from fakes import FakeBackbone

import cgclip.model.cgclip as cgclip_module
from cgclip.config import Config, load_config
from cgclip.model.cgclip import CGCLIP

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTHETIC_YAML = os.path.join(REPO_ROOT, "configs", "synthetic.yaml")
ABLATION_DIR = os.path.join(REPO_ROOT, "configs", "ablations")
ABLATIONS = sorted(f[: -len(".yaml")] for f in os.listdir(ABLATION_DIR) if f.endswith(".yaml"))

Y, CAMS, B, T = 5, 3, 4, 2
E, WV = 16, 32  # synthetic.yaml embed_dim / vision_width
N_TOKENS = 9  # 32x16 input, patch 8 -> 4x2 grid + CLS


def make_cfg(*fragments: str, overrides: tuple[str, ...] = ()) -> Config:
    paths = [SYNTHETIC_YAML] + [os.path.join(ABLATION_DIR, f"{name}.yaml") for name in fragments]
    base = ["data.index_path=/unused/cgclip_index.json", "memory.text_memory_dir=/unused/text_memory", "run.name=tiny"]
    return load_config(paths, base + list(overrides))


@pytest.fixture
def fake_backbone(monkeypatch):
    monkeypatch.setattr(cgclip_module, "VisualBackbone", FakeBackbone)


def build(cfg: Config, set_memories: bool = True) -> CGCLIP:
    torch.manual_seed(0)
    model = CGCLIP(cfg, Y, CAMS)
    if set_memories:
        if model.image_memory is not None:
            model.set_image_memory(torch.randn(Y, E))
        if model.text_memory is not None:
            model.set_text_memory(F.normalize(torch.randn(Y, E), dim=1))
    return model


def batch(cfg: Config) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(1)
    images = torch.randn(B, T, 3, cfg.data.height, cfg.data.width, generator=gen)
    labels = torch.tensor([0, 0, 3, 3])
    camids = torch.randint(0, CAMS, (B,), generator=gen)
    return images, labels, camids


def run_forward(model: CGCLIP, cfg: Config):
    images, labels, camids = batch(cfg)
    return model(images, labels, camids if cfg.model.sie else None)


@pytest.mark.parametrize("backbone", ["fake", "real"])
@pytest.mark.parametrize("fragment", [None] + ABLATIONS)
def test_every_ablation_builds_and_forwards(monkeypatch, backbone, fragment):
    if backbone == "fake":
        monkeypatch.setattr(cgclip_module, "VisualBackbone", FakeBackbone)
    cfg = make_cfg() if fragment is None else make_cfg(fragment)
    model = build(cfg)
    out = run_forward(model, cfg)

    assert out.memory_logits.shape == (B, Y) and out.memory_logits.dtype == torch.float32
    assert torch.isfinite(out.memory_logits).all()
    assert out.b.shape == (B, E) and out.cls768.shape == (B, WV)
    expected_branches = (
        ["b"] + (["b_hat"] if cfg.model.tfe.enabled else []) + (["cls768"] if cfg.model.heads.cls768_branch else [])
    )
    assert list(out.triplet_feats) == expected_branches
    assert out.triplet_feats["b"] is out.b
    assert list(out.cls_logits) == expected_branches + (["frame"] if cfg.model.heads.frame_ce else [])
    for name in expected_branches:
        assert out.cls_logits[name].shape == (B, Y) and out.cls_logits[name].dtype == torch.float32
    if cfg.model.heads.frame_ce:
        assert out.cls_logits["frame"].shape == (B * T, Y)
    if cfg.model.tfe.enabled:
        assert out.b_hat.shape == (B, WV) and out.frame_feats.shape == (B, T, WV)
    else:
        assert out.b_hat is None and out.frame_feats is None
    per_tracklet = cfg.memory.type == "refined" and cfg.model.cmr.kv_mode == "tracklet"
    assert out.memory_bank.shape == ((B, Y, E) if per_tracklet else (1, Y, E))
    assert out.memory_bank.dtype == torch.float32

    loss = out.memory_logits.logsumexp(1).sum() + sum(v.square().mean() for v in out.cls_logits.values())
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    model.update_image_memory(out.b.detach().float(), batch(cfg)[1])
    feat = model.forward_features(batch(cfg)[0], batch(cfg)[2], cfg.eval.feat)
    assert feat.dtype == torch.float32 and feat.shape[0] == B


def test_refined_zero_init_bank_equals_image_memory(fake_backbone):
    for fragments, shape in (((), (B, Y, E)), (("kv_batch",), (1, Y, E))):
        cfg = make_cfg(*fragments)
        model = build(cfg)
        out = run_forward(model, cfg)
        assert out.memory_bank.shape == shape
        assert torch.equal(out.memory_bank, model.image_memory.memory.expand(shape))


def test_cosine_logits_value(fake_backbone):
    cfg = make_cfg("m1_baseline")
    model = build(cfg)
    out = run_forward(model, cfg)
    expected = F.normalize(out.b.detach(), dim=1) @ model.image_memory.memory.t() / cfg.memory.temperature
    torch.testing.assert_close(out.memory_logits.detach(), expected)


def test_per_tracklet_logits_use_own_bank(fake_backbone):
    cfg = make_cfg("out_init_trunc")
    model = build(cfg)
    out = run_forward(model, cfg)
    bn = F.normalize(out.b.detach(), dim=1)
    mn = F.normalize(out.memory_bank.detach(), dim=-1)
    expected = torch.stack([mn[i] @ bn[i] for i in range(B)]) / cfg.memory.temperature
    torch.testing.assert_close(out.memory_logits.detach(), expected)
    assert not torch.allclose(out.memory_bank[0], out.memory_bank[1])


def test_tfclip_like_dot_logits_and_image_queries(fake_backbone):
    cfg = make_cfg("tfclip_like")
    model = build(cfg)
    assert model.text_memory is None and model.id_embedding is None
    raw = torch.randn(Y, E) * 3.0
    model.set_image_memory(raw)
    assert torch.equal(model.image_memory.memory, raw)  # raw identity means in tfclip_dot mode
    model.eval()  # CMR dropout off for the reference recompute
    images, _, camids = batch(cfg)
    out = run_forward(model, cfg)
    f_hat = model.backbone(images.flatten(0, 1), camids.repeat_interleave(T)).tokens_proj
    expected_bank = model.cmr(raw, f_hat.view(B, T, N_TOKENS, E).mean(1)) + raw
    torch.testing.assert_close(out.memory_bank, expected_bank)
    expected_logits = torch.einsum("be,bye->by", out.b, out.memory_bank)
    torch.testing.assert_close(out.memory_logits, expected_logits)
    feat = model.forward_features(batch(cfg)[0], batch(cfg)[2], "cat2048")
    assert feat.shape == (B, 2 * WV + E)


def test_text_memory_plus_id_embedding_and_id_embedding_alone(fake_backbone):
    cfg = make_cfg("mem_text", "text_caption_idemb")
    model = build(cfg)
    out = run_forward(model, cfg)
    torch.testing.assert_close(out.memory_bank[0], model.text_memory + model.id_embedding)
    out.memory_logits.sum().backward()
    assert model.id_embedding.grad.abs().sum() > 0

    cfg = make_cfg("mem_text", "text_idemb")
    model = build(cfg)
    assert model.text_memory is None and model.text_memory_ready is None
    out = run_forward(model, cfg)
    torch.testing.assert_close(out.memory_bank[0], model.id_embedding)


def test_naive_bank(fake_backbone):
    cfg = make_cfg("mem_naive")
    model = build(cfg)
    out = run_forward(model, cfg)
    torch.testing.assert_close(out.memory_bank[0], model.image_memory.memory + model.text_memory)


def test_cmr_gradient_reaches_backbone_through_kv(fake_backbone):
    cfg = make_cfg("out_init_trunc", "m2_cmr")
    model = build(cfg)
    out = run_forward(model, cfg)
    out.memory_logits.logsumexp(1).sum().backward()
    assert model.cmr.memory_proj[1].weight.grad.abs().sum() > 0
    assert model.backbone.conv.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "fragments,dims",
    [((), {"cat": E + WV, "b": E, "b_hat": WV, "cat2048": 2 * WV + E}), (("m2_cmr",), {"cat": E, "b": E})],
)
def test_forward_features_dims(fake_backbone, fragments, dims):
    cfg = make_cfg(*fragments)
    model = build(cfg).eval()
    images, _, camids = batch(cfg)
    with torch.no_grad():
        b, cls768, b_hat = model.encode(images, camids)
        for feat, dim in dims.items():
            out = model.forward_features(images, camids, feat)
            assert out.shape == (B, dim) and out.dtype == torch.float32
        torch.testing.assert_close(model.forward_features(images, camids, "b"), b)
        if b_hat is not None:
            torch.testing.assert_close(model.forward_features(images, camids, "cat"), torch.cat([b, b_hat], 1))
            torch.testing.assert_close(
                model.forward_features(images, camids, "cat2048"), torch.cat([cls768, b, b_hat], 1)
            )
        else:
            for feat in ("b_hat", "cat2048"):
                with pytest.raises(ValueError, match="TFE disabled"):
                    model.forward_features(images, camids, feat)
    with pytest.raises(ValueError, match="feat='bogus'"):
        model.forward_features(images, camids, "bogus")


def test_eval_features_match_training_path(fake_backbone):
    cfg = make_cfg()
    model = build(cfg).eval()
    images, labels, camids = batch(cfg)
    with torch.no_grad():
        out = model(images, labels, camids)
        torch.testing.assert_close(model.forward_features(images, camids, "cat"), torch.cat([out.b, out.b_hat], 1))


def test_sie_rules(fake_backbone):
    cfg = make_cfg()
    model = build(cfg).eval()
    images, labels, camids = batch(cfg)
    with pytest.raises(ValueError, match="camids is None"):
        model(images, labels, None)
    with pytest.raises(ValueError, match="camids is None"):
        model.forward_features(images, None, "cat")
    with torch.no_grad():
        no_sie = model.forward_features(images, None, "b", allow_no_sie=True)
        with_sie = model.forward_features(images, camids, "b")
        torch.testing.assert_close(model.memory_features(images), no_sie)
    assert not torch.allclose(no_sie, with_sie)

    cfg_off = make_cfg("sie_off")
    model_off = build(cfg_off)
    assert model_off.backbone.sie_embed is None
    out = model_off(images, labels, None)
    assert torch.isfinite(out.memory_logits).all()
    # SIE disabled: camids are not used, the backbone's SIE-free path runs.
    torch.testing.assert_close(
        model_off.forward_features(images, camids, "b"), model_off.forward_features(images, None, "b")
    )


def test_runtime_error_if_memories_not_set(fake_backbone):
    cfg = make_cfg()
    model = build(cfg, set_memories=False)
    with pytest.raises(RuntimeError, match="image memory is not initialised"):
        run_forward(model, cfg)
    model.set_image_memory(torch.randn(Y, E))
    with pytest.raises(RuntimeError, match="text memory is not initialised"):
        run_forward(model, cfg)
    model.set_text_memory(F.normalize(torch.randn(Y, E), dim=1))
    assert torch.isfinite(run_forward(model, cfg).memory_logits).all()


def test_set_memory_errors(fake_backbone):
    model = build(make_cfg(), set_memories=False)
    with pytest.raises(ValueError, match="unit-norm"):
        model.set_text_memory(torch.randn(Y, E) * 2)
    with pytest.raises(ValueError, match="expected shape"):
        model.set_text_memory(F.normalize(torch.randn(Y + 1, E), dim=1))
    image_only = build(make_cfg("m3_tfe"), set_memories=False)
    with pytest.raises(RuntimeError, match="no text memory"):
        image_only.set_text_memory(F.normalize(torch.randn(Y, E), dim=1))
    text_only = build(make_cfg("mem_text"), set_memories=False)
    assert text_only.image_memory is None
    with pytest.raises(RuntimeError, match="no image memory"):
        text_only.set_image_memory(torch.randn(Y, E))


def test_update_image_memory(fake_backbone):
    cfg = make_cfg()
    model = build(cfg)
    before = model.image_memory.memory.clone()
    out = run_forward(model, cfg)
    model.update_image_memory(out.b.detach().float(), batch(cfg)[1])
    changed = (model.image_memory.memory != before).any(dim=1)
    assert changed.tolist() == [True, False, False, True, False]

    text_only = build(make_cfg("mem_text"))
    out = run_forward(text_only, make_cfg("mem_text"))
    text_only.update_image_memory(out.b.detach().float(), batch(cfg)[1])  # no image memory: no-op


def test_labels_validated(fake_backbone):
    cfg = make_cfg()
    model = build(cfg)
    images, _, camids = batch(cfg)
    with pytest.raises(ValueError, match=r"labels must lie in \[0, 5\)"):
        model(images, torch.tensor([0, 1, 2, Y]), camids)


def test_heads_fp32_under_autocast(fake_backbone):
    cfg = make_cfg("tfclip_like")
    model = build(cfg)
    images, labels, camids = batch(cfg)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = model(images, labels, camids)
    assert out.memory_logits.dtype == torch.float32
    assert out.memory_bank.dtype == torch.float32
    assert all(v.dtype == torch.float32 for v in out.cls_logits.values())


def test_heads_init_and_frozen_bn_bias(fake_backbone):
    model = build(make_cfg("tfclip_like"))
    heads = model.heads
    assert heads.branches == ["b", "b_hat", "cls768"]
    for name in ("b", "b_hat", "cls768", "frame"):
        bn = getattr(heads, f"bn_{name}")
        assert torch.all(bn.weight == 1) and torch.all(bn.bias == 0) and not bn.bias.requires_grad
    for name in ("b", "b_hat", "cls768"):
        cls = getattr(heads, f"cls_{name}")
        assert cls.bias is None and abs(cls.weight.std().item() - 0.001) < 0.0003
    assert not hasattr(heads, "cls_frame")


def test_state_dict_prefixes(fake_backbone):
    allowed = ("backbone.", "tfe.", "cmr.", "heads.", "image_memory.")
    exact = {"text_memory", "text_memory_ready", "id_embedding"}
    model = build(make_cfg("text_caption_idemb"))
    keys = set(model.state_dict())
    assert all(k.startswith(allowed) or k in exact for k in keys), sorted(keys)
    assert exact <= keys
    assert {"image_memory.memory", "image_memory.ready"} <= keys
    assert any(k.startswith("cmr.") for k in keys) and any(k.startswith("tfe.") for k in keys)
    assert "heads.cls_b_hat.weight" in keys
    assert not any(k.startswith("cmr.") for k in build(make_cfg("m3_tfe")).state_dict())


def test_state_dict_roundtrip_includes_memories(fake_backbone):
    cfg = make_cfg()
    model = build(cfg)
    fresh = build(cfg, set_memories=False)
    fresh.load_state_dict(model.state_dict(), strict=True)
    assert bool(fresh.text_memory_ready) and bool(fresh.image_memory.ready)
    assert torch.equal(fresh.text_memory, model.text_memory)


def test_inference_only(fake_backbone):
    cfg = make_cfg()
    model = CGCLIP(cfg, None, CAMS, inference_only=True)
    keys = set(model.state_dict())
    assert keys and all(k.startswith(("backbone.", "tfe.")) for k in keys)
    assert model.heads is None and model.cmr is None and model.image_memory is None
    images, labels, camids = batch(cfg)
    assert model.forward_features(images, camids, "cat").shape == (B, E + WV)
    with pytest.raises(RuntimeError, match="inference_only"):
        model(images, labels, camids)
    with pytest.raises(ValueError, match="num_classes=None"):
        CGCLIP(cfg, None, CAMS)


def test_real_backbone_forward_and_features():
    cfg = make_cfg()
    torch.manual_seed(0)
    model = CGCLIP(cfg, Y, CAMS)
    assert model.backbone.num_tokens == N_TOKENS
    model.set_image_memory(torch.randn(Y, E))
    model.set_text_memory(F.normalize(torch.randn(Y, E), dim=1))
    out = run_forward(model, cfg)
    assert out.memory_logits.shape == (B, Y) and torch.isfinite(out.memory_logits).all()
    assert torch.equal(out.memory_bank, model.image_memory.memory.expand(B, Y, E))
    out.memory_logits.logsumexp(1).sum().backward()
    images, _, camids = batch(cfg)
    assert model.forward_features(images, camids, "cat2048").shape == (B, 2 * WV + E)
    assert model.memory_features(images).shape == (B, E)
