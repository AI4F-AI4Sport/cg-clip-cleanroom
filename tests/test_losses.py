"""Losses: toy values, batch-denominator loss vs a double loop, CGCLIPLoss keys and weights."""

from __future__ import annotations

import math
import os

import pytest
import torch
import torch.nn.functional as F

from cgclip.config import load_config
from cgclip.losses.ce import CrossEntropyLabelSmooth
from cgclip.losses.total import CGCLIPLoss
from cgclip.losses.triplet import TripletLoss, pairwise_distance
from cgclip.losses.v2m import v2m_batch_loss, v2m_loss
from cgclip.types import ModelOutput

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTHETIC_YAML = os.path.join(REPO, "configs", "synthetic.yaml")
ABLATIONS = os.path.join(REPO, "configs", "ablations")
PATH_OVERRIDES = ["data.index_path=/unused/index.json", "memory.text_memory_dir=/unused", "run.name=t"]

TRIPLET_FEATS = torch.tensor([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [-0.6, 0.8]])
TRIPLET_LABELS = torch.tensor([0, 0, 1, 1])


def _cfg(*fragments: str, overrides: tuple[str, ...] = ()):
    paths = [SYNTHETIC_YAML] + [os.path.join(ABLATIONS, f"{f}.yaml") for f in fragments]
    return load_config(paths, PATH_OVERRIDES + list(overrides))


def test_ce_label_smooth_toy():
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    targets = torch.tensor([0, 2])
    assert CrossEntropyLabelSmooth(0.1)(logits, targets).item() == pytest.approx(0.9454947, abs=1e-6)
    assert CrossEntropyLabelSmooth(0.0)(logits, targets).item() == pytest.approx(0.8954948, abs=1e-6)


def test_ce_label_smooth_rejects_bad_epsilon_and_shapes():
    with pytest.raises(ValueError, match="epsilon"):
        CrossEntropyLabelSmooth(1.0)
    with pytest.raises(ValueError, match="targets"):
        CrossEntropyLabelSmooth(0.1)(torch.zeros(2, 3), torch.zeros(3, dtype=torch.long))


def test_triplet_toy_cosine_and_euclidean():
    assert TripletLoss(0.3, "cosine")(TRIPLET_FEATS, TRIPLET_LABELS).item() == pytest.approx(0.05, abs=1e-6)
    assert TripletLoss(0.3, "euclidean")(TRIPLET_FEATS, TRIPLET_LABELS).item() == pytest.approx(0.0190142, abs=1e-6)


def test_triplet_equals_margin_ranking_loss_on_random_batch():
    gen = torch.Generator().manual_seed(0)
    feats = torch.randn(8, 5, generator=gen)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    for metric in ("cosine", "euclidean"):
        dist = pairwise_distance(feats, metric)
        same = labels[:, None] == labels[None, :]
        d_ap = torch.stack([dist[i][same[i]].max() for i in range(8)])
        d_an = torch.stack([dist[i][~same[i]].min() for i in range(8)])
        ref = F.margin_ranking_loss(d_an, d_ap, torch.ones(8), margin=0.3)
        assert TripletLoss(0.3, metric)(feats, labels).item() == pytest.approx(ref.item(), abs=1e-6)


def test_pairwise_distance_definitions():
    x = torch.tensor([[3.0, 4.0], [0.0, 1.0]])
    cos = pairwise_distance(x, "cosine")
    assert cos[0, 1].item() == pytest.approx(1 - 0.8, abs=1e-6)
    assert cos[0, 0].item() == pytest.approx(0.0, abs=1e-6)
    euc = pairwise_distance(x, "euclidean")
    assert euc[0, 1].item() == pytest.approx(math.sqrt(9 + 9), abs=1e-5)
    assert euc[1, 1].item() == pytest.approx(1e-6, abs=1e-7)  # sqrt of the 1e-12 clamp
    with pytest.raises(ValueError, match="manhattan"):
        pairwise_distance(x, "manhattan")


def test_triplet_without_negatives_raises():
    with pytest.raises(ValueError, match="no negative"):
        TripletLoss(0.3, "cosine")(TRIPLET_FEATS, torch.zeros(4, dtype=torch.long))


def test_v2m_toy():
    b = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    memory = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    logits = F.normalize(b, dim=1) @ F.normalize(memory, dim=1).t() / 0.05
    assert torch.allclose(logits, torch.tensor([[20.0, 0.0, 12.0], [0.0, 20.0, 16.0]]), atol=1e-4)
    assert v2m_loss(logits, torch.tensor([0, 1]), 0.0).item() == pytest.approx(0.0092427, abs=1e-6)
    smoothed = v2m_loss(logits, torch.tensor([0, 1]), 0.1).item()
    assert smoothed == pytest.approx(CrossEntropyLabelSmooth(0.1)(logits, torch.tensor([0, 1])).item(), abs=1e-7)


def test_v2m_batch_loss_matches_double_loop():
    gen = torch.Generator().manual_seed(3)
    B, Y, E, tau = 8, 5, 6, 0.05
    b = torch.randn(B, E, generator=gen, dtype=torch.float64)
    bank = torch.randn(1, Y, E, generator=gen, dtype=torch.float64)
    labels = torch.tensor([0, 0, 3, 3, 1, 1, 4, 4])
    s = [[(b[j] @ bank[0, y] / (b[j].norm() * bank[0, y].norm())).item() / tau for y in range(Y)] for j in range(B)]
    per_class = []
    for y in sorted(set(labels.tolist())):
        log_z = math.log(sum(math.exp(s[j][y]) for j in range(B)))
        members = [p for p in range(B) if labels[p].item() == y]
        per_class.append(-sum(s[p][y] - log_z for p in members) / len(members))
    expected = sum(per_class) / len(per_class)
    assert v2m_batch_loss(b, bank, labels, tau).item() == pytest.approx(expected, abs=1e-6)
    with pytest.raises(ValueError, match=r"\(1, Y, E\)"):
        v2m_batch_loss(b, bank.expand(B, -1, -1), labels, tau)


def _fake_output(B: int, T: int, Y: int, branches: dict[str, int], frame: bool, gen: torch.Generator) -> ModelOutput:
    feats = {n: torch.randn(B, d, generator=gen) for n, d in branches.items()}
    logits = {n: torch.randn(B, Y, generator=gen) for n in branches}
    if frame:
        logits["frame"] = torch.randn(B * T, Y, generator=gen)
    return ModelOutput(
        b=feats["b"],
        cls768=torch.randn(B, 32, generator=gen),
        b_hat=feats.get("b_hat"),
        frame_feats=None,
        cls_logits=logits,
        triplet_feats=feats,
        memory_logits=torch.randn(B, Y, generator=gen) * 5,
        memory_bank=torch.randn(1, Y, branches["b"], generator=gen),
    )


def test_cgclip_loss_keys_and_weighting_with_frame_ce():
    cfg = _cfg("frame_ce")
    B, T, Y = 4, 2, 4
    gen = torch.Generator().manual_seed(1)
    out = _fake_output(B, T, Y, {"b": 16, "b_hat": 32}, frame=True, gen=gen)
    labels = torch.tensor([0, 0, 2, 2])
    losses = CGCLIPLoss(cfg, Y)(out, labels, T)
    assert set(losses) == {
        "total",
        "v2m",
        "tri",
        "ce",
        "ce_frame",
        "tri/b",
        "tri/b_hat",
        "ce/b",
        "ce/b_hat",
        "acc_mem",
        "acc_ce_b",
    }
    assert all(v.dtype == torch.float32 and v.dim() == 0 for v in losses.values())
    ce = CrossEntropyLabelSmooth(0.1)
    tri = TripletLoss(0.3, "cosine")
    assert losses["ce/b_hat"].item() == pytest.approx(ce(out.cls_logits["b_hat"], labels).item(), abs=1e-6)
    assert losses["tri/b"].item() == pytest.approx(tri(out.triplet_feats["b"], labels).item(), abs=1e-6)
    assert losses["ce_frame"].item() == pytest.approx(
        ce(out.cls_logits["frame"], labels.repeat_interleave(T)).item(), abs=1e-6
    )
    assert losses["v2m"].item() == pytest.approx(F.cross_entropy(out.memory_logits, labels).item(), abs=1e-6)
    expected = (
        1.0 * losses["v2m"]
        + 1.0 * (losses["tri/b"] + losses["tri/b_hat"])
        + 0.25 * (losses["ce/b"] + losses["ce/b_hat"])
        + losses["ce_frame"] / T
    )
    assert losses["total"].item() == pytest.approx(expected.item(), abs=1e-6)
    assert losses["acc_mem"].item() == pytest.approx((out.memory_logits.argmax(1) == labels).float().mean().item())


def test_cgclip_loss_weights_come_from_config():
    cfg = _cfg(overrides=("loss.w_v2m=2.0", "loss.w_tri=0.5", "loss.w_ce=3.0"))
    gen = torch.Generator().manual_seed(2)
    out = _fake_output(4, 2, 4, {"b": 16, "b_hat": 32}, frame=False, gen=gen)
    losses = CGCLIPLoss(cfg, 4)(out, torch.tensor([1, 1, 3, 3]), 2)
    assert "ce_frame" not in losses
    expected = 2.0 * losses["v2m"] + 0.5 * losses["tri"] + 3.0 * losses["ce"]
    assert losses["total"].item() == pytest.approx(expected.item(), abs=1e-6)
    assert losses["ce"].item() == pytest.approx((losses["ce/b"] + losses["ce/b_hat"]).item(), abs=1e-6)


def test_cgclip_loss_tfclip_like_branches_and_smoothing():
    cfg = _cfg("tfclip_like")
    gen = torch.Generator().manual_seed(4)
    out = _fake_output(4, 2, 4, {"b": 16, "b_hat": 32, "cls768": 32}, frame=True, gen=gen)
    labels = torch.tensor([0, 0, 1, 1])
    losses = CGCLIPLoss(cfg, 4)(out, labels, 2)
    assert {"tri/cls768", "ce/cls768", "ce_frame"} <= set(losses)
    assert losses["v2m"].item() == pytest.approx(
        CrossEntropyLabelSmooth(0.1)(out.memory_logits, labels).item(), abs=1e-6
    )
    assert losses["tri/b"].item() == pytest.approx(
        TripletLoss(0.3, "euclidean")(out.triplet_feats["b"], labels).item(), abs=1e-6
    )


def test_cgclip_loss_batch_denominator_uses_bank():
    cfg = _cfg("kv_batch", overrides=("memory.denominator=batch",))
    gen = torch.Generator().manual_seed(5)
    out = _fake_output(4, 2, 4, {"b": 16, "b_hat": 32}, frame=False, gen=gen)
    labels = torch.tensor([0, 0, 1, 1])
    losses = CGCLIPLoss(cfg, 4)(out, labels, 2)
    assert losses["v2m"].item() == pytest.approx(v2m_batch_loss(out.b, out.memory_bank, labels, 0.05).item(), abs=1e-6)


def test_cgclip_loss_rejects_mismatched_branches_and_shapes():
    cfg = _cfg("m1_baseline")  # TFE disabled: only branch "b"
    gen = torch.Generator().manual_seed(6)
    out = _fake_output(4, 2, 4, {"b": 16, "b_hat": 32}, frame=False, gen=gen)
    with pytest.raises(ValueError, match="branches"):
        CGCLIPLoss(cfg, 4)(out, torch.tensor([0, 0, 1, 1]), 2)
    with pytest.raises(ValueError, match="memory_logits shape"):
        CGCLIPLoss(_cfg(), 5)(out, torch.tensor([0, 0, 1, 1]), 2)
