"""Optimiser param groups and the per-epoch warmup multi-step schedule."""

from __future__ import annotations

import os

import pytest
import torch
from torch import nn

from cgclip.config import load_config
from cgclip.engine.optim import WarmupMultiStepLR, build_optimizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARS_YAML = os.path.join(REPO, "configs", "mars.yaml")


class _Heads(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bn_b = nn.BatchNorm1d(4)
        self.bn_b.bias.requires_grad_(False)
        self.cls_b = nn.Linear(4, 3, bias=False)
        self.bn_b_hat = nn.BatchNorm1d(6)
        self.bn_b_hat.bias.requires_grad_(False)
        self.cls_b_hat = nn.Linear(6, 3, bias=False)


class _ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Linear(5, 4)
        self.tfe = nn.Sequential(nn.Linear(4, 6), nn.LayerNorm(6))
        self.heads = _Heads()
        self.register_buffer("image_memory", torch.zeros(3, 4))


@pytest.fixture
def mars_cfg(monkeypatch):
    monkeypatch.setenv("CGCLIP_DATA", "/data")
    monkeypatch.setenv("CGCLIP_RUNS", "/runs")
    return load_config([MARS_YAML], ["run.name=t"])


def test_param_groups(mars_cfg):
    model = _ToyModel()
    opt = build_optimizer(model, mars_cfg)
    assert isinstance(opt, torch.optim.Adam)
    groups = {g["name"]: g for g in opt.param_groups}
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert set(groups) == trainable
    assert all(len(g["params"]) == 1 for g in opt.param_groups)
    assert "heads.bn_b.bias" not in groups and "heads.bn_b_hat.bias" not in groups  # frozen BN biases
    assert not any("image_memory" in n for n in groups)  # buffers
    base, wd, wd_bias = 5e-6, 1e-4, 1e-4
    for name, group in groups.items():
        if name.endswith("bias"):
            assert group["lr"] == pytest.approx(2 * base)
            assert group["weight_decay"] == wd_bias
        elif name == "heads.cls_b_hat.weight":
            assert group["lr"] == pytest.approx(10 * base)
            assert group["weight_decay"] == wd
        else:
            assert group["lr"] == pytest.approx(base)
            assert group["weight_decay"] == wd
        assert group["betas"] == (0.9, 0.999)
        assert group["eps"] == 1e-8


def test_bias_weight_decay_uses_weight_decay_bias(monkeypatch):
    monkeypatch.setenv("CGCLIP_DATA", "/data")
    monkeypatch.setenv("CGCLIP_RUNS", "/runs")
    cfg = load_config([MARS_YAML], ["run.name=t", "optim.weight_decay_bias=0.0", "optim.bias_lr_factor=3.0"])
    groups = {g["name"]: g for g in build_optimizer(_ToyModel(), cfg).param_groups}
    assert groups["backbone.bias"]["weight_decay"] == 0.0
    assert groups["backbone.bias"]["lr"] == pytest.approx(3 * 5e-6)
    assert groups["backbone.weight"]["weight_decay"] == 1e-4


def _lr_per_epoch(base_lr: float, milestones: list[int], epochs: int) -> list[float]:
    param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([param], lr=base_lr)
    sched = WarmupMultiStepLR(opt, milestones, gamma=0.1, warmup_factor=0.1, warmup_epochs=10)
    lrs = []
    for _ in range(epochs):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return lrs


def test_schedule_values_mars():
    lrs = _lr_per_epoch(5e-6, [30, 50, 70], 80)
    expected = {
        0: 5.0e-7,
        1: 9.5e-7,
        5: 2.75e-6,
        9: 4.55e-6,
        10: 5e-6,
        29: 5e-6,
        30: 5e-7,
        49: 5e-7,
        50: 5e-8,
        69: 5e-8,
        70: 5e-9,
        79: 5e-9,
    }
    for epoch, lr in expected.items():
        assert lrs[epoch] == pytest.approx(lr, rel=1e-9), epoch


def test_schedule_scales_every_group_and_state_roundtrip(mars_cfg):
    model = _ToyModel()
    opt = build_optimizer(model, mars_cfg)
    sched = WarmupMultiStepLR(opt, [30, 50, 70], 0.1, 0.1, 10)
    initial = {g["name"]: g["initial_lr"] for g in opt.param_groups}
    for _ in range(31):
        opt.step()
        sched.step()
    for g in opt.param_groups:
        assert g["lr"] == pytest.approx(initial[g["name"]] * 0.1, rel=1e-9)
    assert sched.lr_factor(31) == pytest.approx(0.1)
    opt2 = build_optimizer(_ToyModel(), mars_cfg)
    sched2 = WarmupMultiStepLR(opt2, [30, 50, 70], 0.1, 0.1, 10)
    sched2.load_state_dict(sched.state_dict())
    assert sched2.last_epoch == 31


def test_schedule_rejects_unsorted_milestones():
    opt = torch.optim.Adam([nn.Parameter(torch.zeros(1))], lr=1.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        WarmupMultiStepLR(opt, [50, 30], 0.1, 0.1, 10)


def test_schedule_without_warmup():
    opt = torch.optim.Adam([nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = WarmupMultiStepLR(opt, [2], 0.1, 0.1, 0)
    assert sched.lr_factor(0) == 1.0
    assert sched.lr_factor(2) == pytest.approx(0.1)
