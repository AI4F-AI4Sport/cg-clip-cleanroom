"""Inference export and CGCLIPInference."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from cgclip.config import config_to_dict
from cgclip.data.transforms import build_test_transform
from cgclip.export.inference import CGCLIPInference, export_inference_model
from cgclip.model.cgclip import CGCLIP


def _train_checkpoint(cfg, index, run_dir, metrics=True):
    """A model-only training checkpoint (+ final_metrics.json) of a tiny random CGCLIP; returns (path, model)."""

    torch.manual_seed(0)
    model = CGCLIP(cfg, index.num_classes, index.num_cams)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(str(run_dir), "last.pt")
    torch.save(
        {
            "format": "cgclip-train/1",
            "epoch": 1,
            "model": model.state_dict(),
            "optimizer": None,
            "scheduler": None,
            "best": {"score": 0.0, "epoch": 0},
            "config": config_to_dict(cfg),
            "rng": None,
            "index_sha256": index.content_sha256(),
            "text_memory_sha256": None,
            "num_classes": index.num_classes,
            "num_cams": index.num_cams,
            "resumable": False,
        },
        path,
    )
    if metrics:
        with open(os.path.join(str(run_dir), "final_metrics.json"), "w") as f:
            json.dump({"mAP": 12.5, "R1": 25.0, "mode": "dense", "feat": cfg.eval.feat}, f)
    return path, model.eval()


@pytest.fixture
def exported(tiny_cfg, synthetic_index, tmp_path):
    cfg = tiny_cfg()
    train_path, model = _train_checkpoint(cfg, synthetic_index, tmp_path / "run")
    out = str(tmp_path / "run" / "inference")
    config = export_inference_model(train_path, out)
    return cfg, model, out, config


def _images(cfg, *lead, seed=1):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*lead, 3, cfg.data.height, cfg.data.width, generator=gen)


def test_export_folder_contract(exported, synthetic_index):
    cfg, model, out, returned = exported
    assert sorted(os.listdir(out)) == ["config.json", "model.safetensors"]
    with open(os.path.join(out, "config.json")) as f:
        config = json.load(f)
    assert config == returned
    assert set(config) == {"format", "model", "num_cams", "feat", "dim", "preprocess", "final_metrics"}
    assert config["format"] == "cgclip-inference/2"
    weights = load_file(os.path.join(out, "model.safetensors"))
    expected = {k: v for k, v in model.state_dict().items() if k.startswith(("backbone.", "tfe."))}
    assert set(weights) == set(expected)
    for k, v in expected.items():
        assert torch.equal(weights[k], v), k
    assert config["feat"] == "cat" and config["dim"] == cfg.model.clip.embed_dim + cfg.model.clip.vision_width
    assert config["num_cams"] == synthetic_index.num_cams
    assert config["model"] == config_to_dict(cfg)["model"]
    assert config["preprocess"] == {
        "height": cfg.data.height,
        "width": cfg.data.width,
        "channel_order": "RGB",
        "resize": "PIL_BILINEAR_stretch",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }
    assert config["final_metrics"]["mAP"] == 12.5


def test_from_pretrained_subfolder_and_format_check(exported, tmp_path):
    cfg, _, out, _ = exported
    x = _images(cfg, 2)
    direct = CGCLIPInference.from_pretrained(out, sie_mode="skip")(x)
    via_subfolder = CGCLIPInference.from_pretrained(os.path.dirname(out), subfolder="inference", sie_mode="skip")(x)
    torch.testing.assert_close(via_subfolder, direct, atol=0, rtol=0)
    with open(os.path.join(out, "config.json")) as f:
        config = json.load(f)
    config["format"] = "cgclip-infer/1"
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f)
    with pytest.raises(ValueError, match="cgclip-inference/2"):
        CGCLIPInference.from_pretrained(out, sie_mode="skip")


def test_export_requires_final_metrics_and_train_format(tiny_cfg, synthetic_index, tmp_path):
    cfg = tiny_cfg()
    train_path, _ = _train_checkpoint(cfg, synthetic_index, tmp_path / "nometrics", metrics=False)
    with pytest.raises(FileNotFoundError, match="final_metrics.json"):
        export_inference_model(train_path, str(tmp_path / "x"))
    bogus = str(tmp_path / "bogus.pt")
    torch.save({"format": "something-else"}, bogus)
    with pytest.raises(ValueError, match="not a training checkpoint"):
        export_inference_model(bogus, str(tmp_path / "y"))


def test_inference_parity_4d_and_5d_skip_sie(exported):
    cfg, model, out, _ = exported
    assert cfg.model.sie
    inf = CGCLIPInference.from_pretrained(out, sie_mode="skip")
    x4 = _images(cfg, 5)
    with torch.no_grad():
        ref4 = model.forward_features(x4.unsqueeze(1), None, "cat", allow_no_sie=True)
    got4 = inf(x4, temporal=False)
    assert got4.shape == (5, inf.dim) and got4.dtype == torch.float32
    torch.testing.assert_close(got4, ref4, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(inf(x4), ref4, atol=1e-5, rtol=1e-5)

    x5 = _images(cfg, 3, 4, seed=2)
    with torch.no_grad():
        ref5 = model.forward_features(x5, None, "cat", allow_no_sie=True)
    torch.testing.assert_close(inf(x5), ref5, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(inf(x5, temporal=True), ref5, atol=1e-5, rtol=1e-5)


def test_inference_parity_camid_mode(exported):
    cfg, model, out, _ = exported
    inf = CGCLIPInference.from_pretrained(out, sie_mode="camid:1")
    x5 = _images(cfg, 2, 3, seed=3)
    with torch.no_grad():
        ref = model.forward_features(x5, torch.ones(2, dtype=torch.long), "cat")
        no_sie = model.forward_features(x5, None, "cat", allow_no_sie=True)
    torch.testing.assert_close(inf(x5), ref, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(ref, no_sie, atol=1e-4), "camera embedding must change the feature"


def test_sie_mode_rules(exported, tiny_cfg, synthetic_index, tmp_path):
    _, _, out, _ = exported
    with pytest.raises(ValueError, match="SIE"):
        CGCLIPInference.from_pretrained(out, sie_mode="error")
    with pytest.raises(ValueError, match="camera id"):
        CGCLIPInference.from_pretrained(out, sie_mode="camid:2")
    with pytest.raises(ValueError, match="sie_mode"):
        CGCLIPInference.from_pretrained(out, sie_mode="cam1")
    cfg = tiny_cfg("sie_off")
    train_path, model = _train_checkpoint(cfg, synthetic_index, tmp_path / "nosie")
    nosie = str(tmp_path / "nosie" / "inference")
    export_inference_model(train_path, nosie)
    with pytest.raises(ValueError, match="no SIE"):
        CGCLIPInference.from_pretrained(nosie, sie_mode="camid:0")
    x = _images(cfg, 2)
    with torch.no_grad():
        ref = model.forward_features(x.unsqueeze(1), None, "cat")
    for mode in ("error", "skip"):
        torch.testing.assert_close(CGCLIPInference.from_pretrained(nosie, sie_mode=mode)(x), ref, atol=1e-5, rtol=1e-5)


def test_feat_variants_and_dims(tiny_cfg, synthetic_index, tmp_path):
    e, w = 16, 32
    for fragments, overrides, dim in (
        (("m1_baseline",), (), e),
        ((), ("eval.feat=cat2048",), 2 * w + e),
        ((), ("eval.feat=b_hat",), w),
    ):
        cfg = tiny_cfg(*fragments, overrides=overrides)
        assert (cfg.model.clip.embed_dim, cfg.model.clip.vision_width) == (e, w)
        run = tmp_path / f"run_{cfg.eval.feat}"
        train_path, model = _train_checkpoint(cfg, synthetic_index, run)
        out = str(run / "inference")
        assert export_inference_model(train_path, out)["dim"] == dim
        inf = CGCLIPInference.from_pretrained(out, sie_mode="skip")
        x = _images(cfg, 2, 2)
        with torch.no_grad():
            ref = model.forward_features(x, None, cfg.eval.feat, allow_no_sie=True)
        assert inf(x).shape == (2, dim)
        torch.testing.assert_close(inf(x), ref, atol=1e-5, rtol=1e-5)


def test_forward_rejects_bad_shapes_and_temporal_flags(exported):
    cfg, _, out, _ = exported
    inf = CGCLIPInference.from_pretrained(out, sie_mode="skip")
    with pytest.raises(ValueError, match="temporal=True"):
        inf(_images(cfg, 2), temporal=True)
    with pytest.raises(ValueError, match="temporal=False"):
        inf(_images(cfg, 1, 2), temporal=False)
    with pytest.raises(ValueError, match="shape"):
        inf(torch.zeros(3, cfg.data.height, cfg.data.width))


def test_preprocess_matches_test_transform(exported):
    cfg, _, out, _ = exported
    inf = CGCLIPInference.from_pretrained(out, sie_mode="skip")
    rng = np.random.default_rng(0)
    crops = [
        Image.fromarray(rng.integers(0, 256, (53, 23, 3), dtype=np.uint8), "RGB"),
        Image.fromarray(rng.integers(0, 256, (cfg.data.height, cfg.data.width, 3), dtype=np.uint8), "RGB"),
    ]
    got = inf.preprocess(crops)
    ref = build_test_transform(cfg)(crops)
    assert got.shape == (2, 3, cfg.data.height, cfg.data.width) and got.dtype == torch.float32
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match="mode"):
        inf.preprocess([crops[0].convert("L")])
