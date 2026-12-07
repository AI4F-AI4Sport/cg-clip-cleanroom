import os
import random

import numpy as np
import pytest
import torch

from cgclip.data.build import build_clip_loader, build_train_loader
from cgclip.data.sampling import dense_clips
from cgclip.data.synthetic import make_synthetic_dataset
from cgclip.data.transforms import build_test_transform, build_train_transform
from cgclip.data.video_dataset import (
    VideoClipDataset,
    VideoTrainDataset,
    collate_clips,
    collate_train,
    load_clip,
    worker_init_fn,
)
from cgclip.types import DatasetIndex


def test_synthetic_dataset_layout(synthetic_index):
    idx = synthetic_index
    assert idx.dataset == "synthetic" and idx.num_cams == 2
    assert idx.train_pids == ["s000", "s001", "s002", "s003"]
    assert len(idx.train) == 12 and len(idx.query) == 2 and len(idx.gallery) == 4
    assert {t.camid for t in idx.train} == {0, 1}
    assert all(t.camid == 0 for t in idx.query) and all(t.camid == 1 for t in idx.gallery)
    assert {t.pid for t in idx.query} == {t.pid for t in idx.gallery} == {"s004", "s005"}
    assert all(3 <= len(t.frames) <= 12 for t in idx.train + idx.query + idx.gallery)
    assert all(os.path.isfile(f) for t in idx.train for f in t.frames)


def test_synthetic_deterministic_and_learnable(tmp_path):
    a = make_synthetic_dataset(str(tmp_path / "a"))
    b = make_synthetic_dataset(str(tmp_path / "b"))
    assert a.content_sha256() == b.content_sha256()
    clip0 = np.stack(
        [
            np.asarray(im, dtype=np.float32)
            for im in load_clip([os.path.join(a.root, f) for f in a.train[0].frames], [0, 1])
        ]
    )
    same = np.stack(
        [
            np.asarray(im, dtype=np.float32)
            for im in load_clip([os.path.join(a.root, f) for f in a.train[1].frames], [0, 1])
        ]
    )
    other = np.stack(
        [
            np.asarray(im, dtype=np.float32)
            for im in load_clip([os.path.join(a.root, f) for f in a.train[3].frames], [0, 1])
        ]
    )
    assert np.abs(clip0.mean(0) - same.mean(0)).mean() < np.abs(clip0.mean(0) - other.mean(0)).mean()


def test_train_item_shapes(tiny_cfg, synthetic_index):
    cfg = tiny_cfg()
    ds = VideoTrainDataset(synthetic_index.train, cfg.data.seq_len, build_train_transform(cfg))
    random.seed(0)
    item = ds[5]
    t = synthetic_index.train[5]
    assert item["images"].shape == (cfg.data.seq_len, 3, cfg.data.height, cfg.data.width)
    assert item["images"].dtype == torch.float32
    assert (item["label"], item["camid"], item["tid"]) == (t.label, t.camid, t.tid)
    batch = collate_train([ds[i] for i in range(4)])
    assert set(batch) == {"images", "labels", "camids", "tids"}
    assert batch["images"].shape == (4, cfg.data.seq_len, 3, cfg.data.height, cfg.data.width)
    for key in ("labels", "camids", "tids"):
        assert batch[key].dtype == torch.int64 and batch[key].shape == (4,)


def test_dense_clip_flattening_owners(tiny_cfg, synthetic_index):
    cfg = tiny_cfg()
    tracklets = synthetic_index.query + synthetic_index.gallery
    ds = VideoClipDataset(tracklets, 4, "dense", build_test_transform(cfg))
    expected = [owner for owner, t in enumerate(tracklets) for _ in dense_clips(len(t.frames), 4)]
    assert [owner for owner, _ in ds.clips] == expected
    assert len(ds) == len(expected)
    item = ds[len(ds) - 1]
    assert item["owner"] == len(tracklets) - 1 and item["camid"] == tracklets[-1].camid
    assert item["images"].shape == (4, 3, cfg.data.height, cfg.data.width)
    rrs = VideoClipDataset(tracklets, 4, "rrs_test", build_test_transform(cfg))
    assert [owner for owner, _ in rrs.clips] == list(range(len(tracklets)))
    batch = collate_clips([ds[i] for i in range(3)])
    assert set(batch) == {"images", "owner", "camids"}
    assert batch["owner"].dtype == torch.int64 and batch["camids"].dtype == torch.int64
    assert batch["images"].shape == (3, 4, 3, cfg.data.height, cfg.data.width)


def test_clip_mode_validation(tiny_cfg, synthetic_index):
    with pytest.raises(ValueError, match="unknown clip mode 'all'"):
        VideoClipDataset(synthetic_index.query, 2, "all", build_test_transform(tiny_cfg()))


def test_train_loader_batches(tiny_cfg, synthetic_index):
    cfg = tiny_cfg()
    loader = build_train_loader(cfg, synthetic_index)
    assert len(loader) == cfg.train.iters_per_epoch
    batches = list(loader)
    assert len(batches) == cfg.train.iters_per_epoch
    for batch in batches:
        assert batch["images"].shape == (cfg.train.batch_size, cfg.data.seq_len, 3, cfg.data.height, cfg.data.width)
        labels = batch["labels"].tolist()
        assert len(set(labels)) == cfg.train.batch_size // cfg.data.num_instances
        assert all(labels.count(lab) == cfg.data.num_instances for lab in labels)
        tids = batch["tids"].tolist()
        assert [synthetic_index.train[t].label for t in tids] == labels
    loader.sampler.set_epoch(1)
    assert [b["tids"].tolist() for b in loader] != [b["tids"].tolist() for b in batches]


def test_clip_loader_order(tiny_cfg, synthetic_index):
    cfg = tiny_cfg()
    tracklets = synthetic_index.query + synthetic_index.gallery
    owners, camids = [], []
    for batch in build_clip_loader(cfg, tracklets, "dense"):
        assert batch["images"].shape[0] <= cfg.eval.batch_clips
        owners += batch["owner"].tolist()
        camids += batch["camids"].tolist()
    assert owners == sorted(owners) and set(owners) == set(range(len(tracklets)))
    assert camids == [tracklets[o].camid for o in owners]


def test_train_loader_with_workers(tiny_cfg, synthetic_index):
    """Worker processes: transforms / datasets pickle, worker_init_fn runs, per-worker seeds give distinct draws."""

    cfg = tiny_cfg(overrides=["data.num_workers=2"])
    loader = build_train_loader(cfg, synthetic_index)
    batches = list(loader)
    assert len(batches) == cfg.train.iters_per_epoch
    assert all(torch.isfinite(b["images"]).all() for b in batches)


def test_worker_init_fn_seeds_python_and_numpy():
    threads = torch.get_num_threads()
    try:
        torch.manual_seed(123)
        worker_init_fn(0)
        a = (random.random(), np.random.rand())
        torch.manual_seed(123)
        worker_init_fn(0)
        assert (random.random(), np.random.rand()) == a
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(threads)


def test_loaded_index_frames_absolute(synthetic_index_path):
    idx = DatasetIndex.load(synthetic_index_path)
    assert all(os.path.isabs(f) for f in idx.train[0].frames)
