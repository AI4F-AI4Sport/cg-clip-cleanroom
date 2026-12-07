import dataclasses
import json
import os
import random

import pytest
import torch

from cgclip.types import INDEX_SCHEMA, BackboneOutput, DatasetIndex, ModelOutput, Tracklet


def _make_index(root: str, num_ids: int = 6, per_id: int = 2) -> DatasetIndex:
    pids = [f"p{i:02d}" for i in range(num_ids)]
    train = []
    for label, pid in enumerate(pids):
        for k in range(per_id):
            frames = tuple(os.path.join(root, "train", pid, f"t{k}_{f}.jpg") for f in range(3))
            train.append(Tracklet(frames=frames, pid=pid, label=label, camid=k % 2, tid=len(train)))
    query = [Tracklet(frames=(os.path.join(root, "test", "q0.jpg"),), pid="q0", label=-1, camid=0, tid=0)]
    gallery = [
        Tracklet(frames=(os.path.join(root, "test", f"g{i}.jpg"),), pid="q0", label=-1, camid=1, tid=i)
        for i in range(2)
    ]
    return DatasetIndex(
        dataset="synthetic",
        root=root,
        split_id=0,
        train_pids=pids,
        num_cams=2,
        train=train,
        query=query,
        gallery=gallery,
        meta={"builder": "test"},
    )


@pytest.fixture
def index(tmp_path) -> DatasetIndex:
    return _make_index(str(tmp_path / "ds"))


@pytest.fixture
def saved(index, tmp_path) -> str:
    path = str(tmp_path / "out" / "index.json")
    index.save(path)
    return path


def _rewrite(path, mutate):
    with open(path) as f:
        d = json.load(f)
    mutate(d)
    with open(path, "w") as f:
        json.dump(d, f)


def test_roundtrip(index, saved, tmp_path):
    with open(saved) as f:
        raw = json.load(f)
    assert raw["schema"] == INDEX_SCHEMA
    assert raw["root"] == index.root
    assert raw["splits"]["train"][0]["frames"][0] == os.path.join("train", "p00", "t0_0.jpg")
    assert set(raw["splits"]["train"][0]) == {"pid", "label", "camid", "frames"}
    assert not os.path.exists(saved + ".tmp")

    loaded = DatasetIndex.load(saved)
    assert loaded.train == index.train and loaded.query == index.query and loaded.gallery == index.gallery
    assert [t.tid for t in loaded.train] == list(range(len(index.train)))
    assert [t.tid for t in loaded.gallery] == [0, 1]
    assert loaded.num_classes == 6 and loaded.meta == {"builder": "test"}
    assert all(os.path.isabs(fr) for t in loaded.train for fr in t.frames)


def test_root_override(index, saved):
    loaded = DatasetIndex.load(saved, root_override="/staged")
    assert loaded.root == "/staged"
    assert loaded.train[0].frames[0] == os.path.join("/staged", "train", "p00", "t0_0.jpg")
    assert loaded.content_sha256() == index.content_sha256()


def test_relative_frames_and_outside_root(index, tmp_path):
    rel = Tracklet(frames=("train/p00/x.jpg",), pid="p00", label=0, camid=0, tid=0)
    index.train[0] = rel
    path = str(tmp_path / "rel.json")
    index.save(path)
    assert DatasetIndex.load(path).train[0].frames == (os.path.join(index.root, "train", "p00", "x.jpg"),)
    index.train[0] = Tracklet(frames=("/elsewhere/x.jpg",), pid="p00", label=0, camid=0, tid=0)
    with pytest.raises(ValueError, match="not under index root"):
        index.save(path)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda d: d["splits"]["train"][1].update(label=5), "label 5"),
        (lambda d: d["splits"]["train"][0].update(pid="zz"), "not in train_pids"),
        (lambda d: d["splits"]["query"][0].update(label=0), "!= -1"),
        (lambda d: d["splits"]["gallery"][0].update(camid=2), r"camid 2 outside \[0, 2\)"),
        (lambda d: d["splits"]["train"][0].update(camid=-1), "camid -1"),
        (lambda d: d["splits"]["train"][0].update(frames=[]), "no frames"),
        (lambda d: d.update(train_pids=list(reversed(d["train_pids"]))), "not sorted"),
        (lambda d: d.update(train_pids=d["train_pids"] + d["train_pids"][-1:]), "duplicates"),
        (lambda d: d.update(schema="cgclip-index/0"), "schema"),
        (lambda d: d.pop("num_cams"), "index keys"),
        (lambda d: d["splits"]["train"][0].update(extra=1), "keys must be"),
        (lambda d: d["splits"].pop("gallery"), "splits must be"),
    ],
)
def test_load_validation(saved, mutate, match):
    _rewrite(saved, mutate)
    with pytest.raises(ValueError, match=match):
        DatasetIndex.load(saved)


def test_save_validates(index, tmp_path):
    index.train_pids = list(reversed(index.train_pids))
    with pytest.raises(ValueError, match="not sorted"):
        index.save(str(tmp_path / "x.json"))
    assert not os.path.exists(tmp_path / "x.json")


def test_content_sha256(index, saved, tmp_path):
    h = index.content_sha256()
    assert len(h) == 64 and h == index.content_sha256()
    assert DatasetIndex.load(saved).content_sha256() == h
    index.meta["note"] = "meta is not hashed"
    assert index.content_sha256() == h
    other = _make_index(index.root)
    other.train[0] = Tracklet(frames=other.train[0].frames[:2], pid="p00", label=0, camid=0, tid=0)
    assert other.content_sha256() != h
    relabelled = _make_index(index.root)
    relabelled.gallery[0] = Tracklet(frames=relabelled.gallery[0].frames, pid="q0", label=-1, camid=0, tid=0)
    assert relabelled.content_sha256() != h


def test_subsample_identities(index):
    sub = index.subsample_identities(0.5, 0)
    expected_kept = sorted(random.Random(0).sample(index.train_pids, 3))
    assert sub.train_pids == expected_kept
    assert sub.num_classes == 3
    kept_tracklets = [t for t in index.train if t.pid in expected_kept]
    assert [t.frames for t in sub.train] == [t.frames for t in kept_tracklets]
    assert [t.label for t in sub.train] == [expected_kept.index(t.pid) for t in kept_tracklets]
    assert sorted({t.label for t in sub.train}) == [0, 1, 2]
    assert [t.tid for t in sub.train] == list(range(len(sub.train)))
    assert sub.query == index.query and sub.gallery == index.gallery
    assert sub.meta["id_fraction"] == 0.5 and "id_fraction" not in index.meta
    assert sub.train_pids == index.subsample_identities(0.5, 0).train_pids  # deterministic
    assert index.train_pids == [f"p{i:02d}" for i in range(6)]  # source untouched


def test_subsample_edge_cases(index, tmp_path):
    assert index.subsample_identities(1.0, 0) is index
    assert index.subsample_identities(0.01, 3).num_classes == 1  # k = max(1, round(...))
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="fraction"):
            index.subsample_identities(bad, 0)
    sub = index.subsample_identities(0.5, 1)
    path = str(tmp_path / "sub.json")
    sub.save(path)
    assert DatasetIndex.load(path).train == sub.train


def test_output_dataclasses():
    bo = BackboneOutput(tokens=torch.zeros(2, 9, 32), tokens_proj=torch.zeros(2, 9, 16))
    assert bo.tokens.shape == (2, 9, 32)
    out = ModelOutput(
        b=torch.zeros(2, 16),
        cls768=torch.zeros(2, 32),
        b_hat=None,
        frame_feats=None,
        cls_logits={},
        triplet_feats={},
        memory_logits=torch.zeros(2, 4),
        memory_bank=torch.zeros(1, 4, 16),
    )
    assert out.b_hat is None and out.memory_bank.shape == (1, 4, 16)
    with pytest.raises(dataclasses.FrozenInstanceError):
        Tracklet(frames=("a",), pid="x", label=0, camid=0, tid=0).label = 1  # frozen
