"""Image memory and its hard-sample momentum update."""

from __future__ import annotations

import pytest
import torch

from cgclip.model.memory import ImageMemory


def _toy(update: str) -> ImageMemory:
    mem = ImageMemory(2, 2, update=update, momentum=0.2, normalize=True)
    mem.set(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    return mem


TOY_FEATS = torch.tensor([[0.6, 0.8], [1.0, 0.0]])
TOY_LABELS = torch.tensor([0, 0])


def test_hard_update_toy():
    mem = _toy("hard")
    mem.update(TOY_FEATS, TOY_LABELS)
    torch.testing.assert_close(mem.memory[0], torch.tensor([0.7282, 0.68536]), atol=1e-4, rtol=0)
    assert torch.equal(mem.memory[1], torch.tensor([0.0, 1.0]))


def test_mean_update_toy():
    mem = _toy("mean")
    mem.update(TOY_FEATS, TOY_LABELS)
    torch.testing.assert_close(mem.memory[0], torch.tensor([0.93449, 0.35600]), atol=1e-4, rtol=0)
    assert torch.equal(mem.memory[1], torch.tensor([0.0, 1.0]))


def test_hard_update_normalises_feats_and_handles_several_ids():
    mem = _toy("hard")
    mem.update(torch.tensor([[3.0, 4.0], [0.0, 5.0], [-1.0, 1.0]]), torch.tensor([0, 1, 1]))
    torch.testing.assert_close(mem.memory[0], torch.tensor([0.7282, 0.68536]), atol=1e-4, rtol=0)
    x = torch.tensor([-1.0, 1.0]) / 2**0.5
    new = 0.2 * torch.tensor([0.0, 1.0]) + 0.8 * x
    torch.testing.assert_close(mem.memory[1], new / new.norm())


def test_update_none_is_noop():
    mem = _toy("none")
    before = mem.memory.clone()
    mem.update(TOY_FEATS, TOY_LABELS)
    assert torch.equal(mem.memory, before)


def test_buffers_not_parameters():
    mem = _toy("hard")
    assert list(mem.parameters()) == []
    assert set(dict(mem.named_buffers())) == {"memory", "ready"}
    assert set(mem.state_dict()) == {"memory", "ready"}
    assert mem.memory.dtype == torch.float32 and not mem.memory.requires_grad


def test_set_normalises_iff_requested():
    raw = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    normed = ImageMemory(2, 2, "hard", 0.2, normalize=True)
    assert not bool(normed.ready)
    normed.set(raw)
    assert bool(normed.ready)
    torch.testing.assert_close(normed.memory, torch.tensor([[0.6, 0.8], [0.0, 1.0]]))
    plain = ImageMemory(2, 2, "none", 0.2, normalize=False)
    plain.set(raw)
    assert torch.equal(plain.memory, raw)


def test_errors():
    with pytest.raises(ValueError, match="update='bogus'"):
        ImageMemory(2, 2, "bogus", 0.2, True)
    with pytest.raises(ValueError, match="momentum=1.5"):
        ImageMemory(2, 2, "hard", 1.5, True)
    with pytest.raises(ValueError, match=r"expected shape \(2, 2\)"):
        ImageMemory(2, 2, "hard", 0.2, True).set(torch.zeros(3, 2))
    with pytest.raises(RuntimeError, match="before ImageMemory.set"):
        ImageMemory(2, 2, "hard", 0.2, True).update(TOY_FEATS, TOY_LABELS)
    with pytest.raises(ValueError, match="detached"):
        _toy("hard").update(TOY_FEATS.clone().requires_grad_(True), TOY_LABELS)
    with pytest.raises(ValueError, match="dtype"):
        _toy("hard").update(TOY_FEATS.double(), TOY_LABELS)
