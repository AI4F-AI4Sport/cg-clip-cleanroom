"""Checkpoints: bit-exact resume (CPU, fp32), model-only retention, warm start, resume guard.

The end-to-end Trainer resume check (synthetic dataset, real CGCLIP) lives in test_smoke_train.py because it needs
every other package; here the checkpoint machinery is exercised on a toy model that draws from all RNGs the trainer
uses (python `random` for augmentation, torch for dropout / data) and carries a momentum-updated memory buffer."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from cgclip.config import config_to_dict, load_config
from cgclip.engine.checkpoint import (
    config_diff_for_resume,
    load_init_weights,
    load_training_checkpoint,
    read_training_checkpoint,
    save_training_checkpoint,
    strip_to_model_only,
)
from cgclip.engine.optim import WarmupMultiStepLR, build_optimizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTHETIC_YAML = os.path.join(REPO, "configs", "synthetic.yaml")
PATH_OVERRIDES = ["data.index_path=/unused/index.json", "memory.text_memory_dir=/unused", "run.name=t"]
ITERS = 3


class _ToyModel(nn.Module):
    def __init__(self, hidden: int = 8, with_cmr: bool = True) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(6, hidden), nn.Dropout(0.3))
        self.tfe = nn.Linear(hidden, hidden)
        self.cmr = nn.Linear(hidden, hidden) if with_cmr else None
        self.heads = nn.ModuleDict({"bn_b": nn.BatchNorm1d(hidden), "cls_b": nn.Linear(hidden, 3, bias=False)})
        self.heads["bn_b"].bias.requires_grad_(False)
        self.register_buffer("memory", F.normalize(torch.randn(3, hidden), dim=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.tfe(self.backbone(x))
        if self.cmr is not None:
            f = f + self.cmr(f)
        return f, self.heads["cls_b"](self.heads["bn_b"](f))


def _cfg(*overrides: str):
    return load_config([SYNTHETIC_YAML], PATH_OVERRIDES + list(overrides))


def _build(cfg, seed: int):
    torch.manual_seed(seed)
    model = _ToyModel()
    opt = build_optimizer(model, cfg)
    sched = WarmupMultiStepLR(
        opt, cfg.optim.milestones, cfg.optim.gamma, cfg.optim.warmup_factor, cfg.optim.warmup_epochs
    )
    return model, opt, sched


def _train_epoch(model, opt, sched) -> list[float]:
    model.train()
    losses = []
    for _ in range(ITERS):
        x = torch.randn(4, 6) * (1.0 + random.random()) + float(np.random.rand())  # torch + python + numpy RNG
        labels = torch.tensor([0, 0, 1, 2])
        feats, logits = model(x)
        loss = F.cross_entropy(logits, labels) + (1 - F.normalize(feats, dim=1) @ model.memory[labels].t()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            model.memory[labels] = F.normalize(0.2 * model.memory[labels] + 0.8 * F.normalize(feats.detach(), dim=1))
        opt.step()
        losses.append(loss.item())
    sched.step()
    return losses


def _save(path, model, opt, sched, cfg, epoch=0, best=None):
    save_training_checkpoint(
        path,
        model,
        opt,
        sched,
        epoch,
        best or {"score": 12.5, "epoch": epoch},
        cfg,
        "idx_sha",
        "tm_sha",
        num_classes=3,
        num_cams=2,
    )


def test_resume_is_bit_exact(tmp_path):
    cfg = _cfg()
    random.seed(7)
    np.random.seed(7)
    model, opt, sched = _build(cfg, seed=0)
    _train_epoch(model, opt, sched)
    uninterrupted = _train_epoch(model, opt, sched)

    random.seed(7)
    np.random.seed(7)
    model, opt, sched = _build(cfg, seed=0)
    _train_epoch(model, opt, sched)
    path = str(tmp_path / "last.pt")
    _save(path, model, opt, sched, cfg)
    random.seed(99)  # a fresh process: different RNG state and freshly initialised weights
    np.random.seed(99)
    model2, opt2, sched2 = _build(cfg, seed=123)
    state = load_training_checkpoint(path, model2, opt2, sched2)
    assert state["epoch"] == 0
    assert state["best"] == {"score": 12.5, "epoch": 0}
    assert state["num_classes"] == 3 and state["num_cams"] == 2
    assert state["index_sha256"] == "idx_sha" and state["text_memory_sha256"] == "tm_sha"
    assert sched2.last_epoch == 1
    resumed = _train_epoch(model2, opt2, sched2)
    assert resumed == pytest.approx(uninterrupted, abs=1e-6)
    assert resumed == uninterrupted  # CPU fp32, same op order: exactly equal


def test_checkpoint_format_and_atomic_write(tmp_path):
    cfg = _cfg()
    model, opt, sched = _build(cfg, seed=0)
    path = str(tmp_path / "last.pt")
    _save(path, model, opt, sched, cfg, epoch=4)
    assert not os.path.exists(path + ".tmp")
    ckpt = read_training_checkpoint(path)
    assert ckpt["format"] == "cgclip-train/1"
    assert ckpt["resumable"] is True and ckpt["epoch"] == 4
    assert ckpt["config"] == config_to_dict(cfg)
    assert set(ckpt["rng"]) == {"python", "numpy", "torch", "cuda"}
    assert "memory" in ckpt["model"]


def test_model_only_checkpoint_and_strip(tmp_path):
    cfg = _cfg()
    model, opt, sched = _build(cfg, seed=0)
    best_path = str(tmp_path / "best.pt")
    save_training_checkpoint(best_path, model, None, None, 1, {"score": 3.0, "epoch": 1}, cfg, "i", None, 3, 2)
    best = read_training_checkpoint(best_path)
    assert best["resumable"] is False
    assert best["optimizer"] is None and best["scheduler"] is None and best["rng"] is None
    assert best["num_classes"] == 3 and best["num_cams"] == 2
    with pytest.raises(ValueError, match="model-only"):
        load_training_checkpoint(best_path, *_build(cfg, seed=1))

    last_path = str(tmp_path / "last.pt")
    _save(last_path, model, opt, sched, cfg)
    strip_to_model_only(last_path)
    last = read_training_checkpoint(last_path)
    assert last["resumable"] is False and last["optimizer"] is None and last["rng"] is None
    assert torch.equal(last["model"]["memory"], model.memory)
    with pytest.raises(ValueError, match="model-only"):
        load_training_checkpoint(last_path, *_build(cfg, seed=1))

    with pytest.raises(ValueError, match="both optimizer and scheduler"):
        save_training_checkpoint(best_path, model, opt, None, 1, {"score": 3.0, "epoch": 1}, cfg, "i", None, 3, 2)


def test_read_rejects_foreign_files(tmp_path):
    path = str(tmp_path / "x.pt")
    torch.save({"state_dict": {}}, path)
    with pytest.raises(ValueError, match="not a cgclip-train/1"):
        read_training_checkpoint(path)
    with pytest.raises(FileNotFoundError):
        read_training_checkpoint(str(tmp_path / "missing.pt"))


def test_load_init_weights_copies_only_backbone_tfe_cmr(tmp_path):
    cfg = _cfg()
    torch.manual_seed(0)
    src = _ToyModel()
    path = str(tmp_path / "src.pt")
    save_training_checkpoint(path, src, None, None, 9, {"score": 1.0, "epoch": 9}, cfg, "i", None, 3, 2)
    torch.manual_seed(1)
    dst = _ToyModel()
    heads_before = {k: v.clone() for k, v in dst.state_dict().items() if k.startswith("heads.")}
    memory_before = dst.memory.clone()
    report = load_init_weights(dst, path)
    for k, v in dst.state_dict().items():
        if k.startswith(("backbone.", "tfe.", "cmr.")):
            assert torch.equal(v, src.state_dict()[k]), k
    for k, v in heads_before.items():
        assert torch.equal(dst.state_dict()[k], v), k
    assert torch.equal(dst.memory, memory_before)
    assert report["copied"] == 6 and report["skipped"] == []


def test_load_init_weights_skips_missing_cmr_but_requires_backbone(tmp_path):
    cfg = _cfg()
    path = str(tmp_path / "src.pt")
    save_training_checkpoint(
        path, _ToyModel(with_cmr=False), None, None, 0, {"score": 0.0, "epoch": 0}, cfg, "i", None, 3, 2
    )
    report = load_init_weights(_ToyModel(with_cmr=True), path)
    assert report["skipped"] == ["cmr.bias", "cmr.weight"]

    wide = str(tmp_path / "wide.pt")
    save_training_checkpoint(
        wide, _ToyModel(hidden=10), None, None, 0, {"score": 0.0, "epoch": 0}, cfg, "i", None, 3, 2
    )
    with pytest.raises(ValueError, match="backbone.0.weight"):
        load_init_weights(_ToyModel(hidden=8), wide)


def test_config_diff_for_resume():
    saved = config_to_dict(_cfg())
    same = config_to_dict(
        _cfg(
            "eval.period=3", "train.log_period=7", "run.device=cuda", "data.num_workers=4", "data.root_override=/stage"
        )
    )
    assert config_diff_for_resume(saved, same) == [
        "data.num_workers",
        "data.root_override",
        "eval.period",
        "run.device",
        "train.log_period",
    ]
    assert config_diff_for_resume(saved, config_to_dict(_cfg())) == []
    with pytest.raises(ValueError, match=r"optim\.lr"):
        config_diff_for_resume(saved, config_to_dict(_cfg("optim.lr=1.0e-5")))
    with pytest.raises(ValueError, match=r"model\.tfe\.num_queries"):
        config_diff_for_resume(saved, config_to_dict(_cfg("model.tfe.num_queries=4", "eval.period=2")))
