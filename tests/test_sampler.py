from collections import Counter

import pytest

from cgclip.data.sampler import RandomIdentitySampler

BATCH, K = 32, 4


def _labels():
    """20 identities with 1..10 tracklets each (ids 0, 10 have a single tracklet)."""

    return [label for label in range(20) for _ in range(label % 10 + 1)]


def _blocks(indices, batch):
    assert len(indices) % batch == 0
    return [indices[i : i + batch] for i in range(0, len(indices), batch)]


def test_pk_property_full_epoch():
    labels = _labels()
    sampler = RandomIdentitySampler(labels, BATCH, K, seed=1, iters_per_epoch=None)
    indices = list(sampler)
    assert len(indices) > 0
    for block in _blocks(indices, BATCH):
        counts = Counter(labels[i] for i in block)
        assert len(counts) == BATCH // K and set(counts.values()) == {K}


def test_full_epoch_len_is_exact():
    labels = _labels()
    sampler = RandomIdentitySampler(labels, BATCH, K, seed=1, iters_per_epoch=None)
    upper = sum(max(n, K) - max(n, K) % K for n in Counter(labels).values())
    for epoch in range(3):
        sampler.set_epoch(epoch)
        assert len(sampler) == len(list(sampler)) < upper


def test_single_tracklet_ids_replicated():
    labels = _labels()
    sampler = RandomIdentitySampler(labels, BATCH, K, seed=2, iters_per_epoch=50)
    single = {labels.index(0), labels.index(10)}
    seen = False
    for block in _blocks(list(sampler), BATCH):
        for idx in single:
            n = block.count(idx)
            assert n in (0, K)
            seen |= n == K
    assert seen


def test_determinism_and_epoch_dependence():
    labels = _labels()
    a = RandomIdentitySampler(labels, BATCH, K, seed=3, iters_per_epoch=None)
    b = RandomIdentitySampler(labels, BATCH, K, seed=3, iters_per_epoch=None)
    assert list(a) == list(b)
    a.set_epoch(1)
    assert list(a) != list(b)
    b.set_epoch(1)
    assert list(a) == list(b)
    c = RandomIdentitySampler(labels, BATCH, K, seed=4, iters_per_epoch=None)
    c.set_epoch(1)
    assert list(c) != list(a)


@pytest.mark.parametrize("iters", [1, 7, 40])
def test_iters_per_epoch_exact_length(iters):
    labels = _labels()
    sampler = RandomIdentitySampler(labels, BATCH, K, seed=5, iters_per_epoch=iters)
    indices = list(sampler)
    assert len(sampler) == len(indices) == iters * BATCH
    for block in _blocks(indices, BATCH):
        counts = Counter(labels[i] for i in block)
        assert len(counts) == BATCH // K and set(counts.values()) == {K}


def test_invalid_arguments():
    with pytest.raises(ValueError, match="multiple of num_instances"):
        RandomIdentitySampler([0, 1], 6, 4, seed=0, iters_per_epoch=None)
    with pytest.raises(ValueError, match="distinct labels"):
        RandomIdentitySampler([0, 0, 1], 32, 4, seed=0, iters_per_epoch=None)
    with pytest.raises(ValueError, match="iters_per_epoch"):
        RandomIdentitySampler(_labels(), 32, 4, seed=0, iters_per_epoch=0)
