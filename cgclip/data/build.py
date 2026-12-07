"""DataLoader factories."""

from __future__ import annotations

from typing import Sequence

import torch
from torch.utils.data import DataLoader

from cgclip.config import Config
from cgclip.data.sampler import RandomIdentitySampler
from cgclip.data.transforms import build_test_transform, build_train_transform
from cgclip.data.video_dataset import VideoClipDataset, VideoTrainDataset, collate_clips, collate_train, worker_init_fn
from cgclip.types import DatasetIndex, Tracklet


def _pin_memory(cfg: Config) -> bool:
    return cfg.run.device.startswith("cuda")


def build_train_loader(cfg: Config, index: DatasetIndex) -> DataLoader:
    """PK-sampled train loader over index.train; batches follow the train batch dict.
    The sampler is `loader.sampler` (call `set_epoch` every epoch)."""

    dataset = VideoTrainDataset(index.train, cfg.data.seq_len, build_train_transform(cfg))
    sampler = RandomIdentitySampler(
        [t.label for t in index.train],
        cfg.train.batch_size,
        cfg.data.num_instances,
        cfg.run.seed,
        cfg.train.iters_per_epoch,
    )
    generator = torch.Generator()
    generator.manual_seed(cfg.run.seed)
    return DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        sampler=sampler,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_train,
        drop_last=True,
        pin_memory=_pin_memory(cfg),
        persistent_workers=cfg.data.num_workers > 0,
        worker_init_fn=worker_init_fn,
        generator=generator,
    )


def build_clip_loader(cfg: Config, tracklets: Sequence[Tracklet], mode: str) -> DataLoader:
    """Sequential clip loader (mode "rrs_test" | "dense", test transform) in batches of cfg.eval.batch_clips;
    batches follow the clip batch dict, `owner` indexes `tracklets`."""

    dataset = VideoClipDataset(tracklets, cfg.data.seq_len, mode, build_test_transform(cfg))
    return DataLoader(
        dataset,
        batch_size=cfg.eval.batch_clips,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_clips,
        drop_last=False,
        pin_memory=_pin_memory(cfg),
        worker_init_fn=worker_init_fn,
    )
