"""iLIDS-VID index builders (sequence-level protocol, torchreid split convention)."""

from __future__ import annotations

import os

import numpy as np
from scipy.io import loadmat

from cgclip.registry import DATASET_BUILDERS
from cgclip.types import DatasetIndex, Tracklet

SEQ_DIR = os.path.join("i-LIDS-VID", "sequences")
SPLIT_MAT = os.path.join("train-test people splits", "train_test_splits_ilidsvid.mat")
CAMS = ("cam1", "cam2")


def _persons(root: str) -> list[str]:
    """Sorted person folder names of cam1; cam2 must hold the same set."""

    lists = {}
    for cam in CAMS:
        path = os.path.join(root, SEQ_DIR, cam)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"iLIDS-VID camera folder missing: {path}")
        lists[cam] = sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))
    if lists["cam1"] != lists["cam2"]:
        diff = sorted(set(lists["cam1"]) ^ set(lists["cam2"]))
        raise ValueError(f"iLIDS-VID cam1/cam2 person folders differ: {diff[:10]}")
    if not lists["cam1"]:
        raise ValueError(f"iLIDS-VID: no person folders under {os.path.join(root, SEQ_DIR, 'cam1')}")
    return lists["cam1"]


def _frames(root: str, cam: str, person: str) -> tuple[str, ...]:
    rel_dir = os.path.join(SEQ_DIR, cam, person)
    names = sorted(n for n in os.listdir(os.path.join(root, rel_dir)) if n.endswith(".png"))
    if not names:
        raise ValueError(f"iLIDS-VID: no .png frames in {os.path.join(root, rel_dir)}")
    return tuple(os.path.join(rel_dir, n) for n in names)


def num_ilidsvid_splits(root: str) -> int:
    """Number of rows of `ls_set` in the official split file."""

    return _load_splits(os.path.abspath(root)).shape[0]


def _load_splits(root: str) -> np.ndarray:
    path = os.path.join(root, SPLIT_MAT)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"iLIDS-VID split file missing: {path} (no implicit random split)")
    mat = loadmat(path)
    if "ls_set" not in mat:
        raise KeyError(f"{path}: key 'ls_set' not found; keys: {sorted(k for k in mat if not k.startswith('__'))}")
    return np.asarray(mat["ls_set"]).astype(np.int64)


@DATASET_BUILDERS.register("ilidsvid")
def build_ilidsvid_index(root: str, split_id: int) -> DatasetIndex:
    """Split `split_id` of `ls_set` (1-based indices into sorted cam1 person folders): test = first half of the row,
    train = second half. Train = both cams of train ids (cam1 camid 0, cam2 camid 1); query = cam1 of test ids
    (camid 0); gallery = cam2 of test ids (camid 1)."""

    root = os.path.abspath(root)
    persons = _persons(root)
    ls_set = _load_splits(root)
    if ls_set.ndim != 2 or ls_set.shape[1] != len(persons) or len(persons) % 2:
        raise ValueError(f"iLIDS-VID ls_set shape {ls_set.shape} does not match {len(persons)} persons (even count)")
    if not 0 <= split_id < ls_set.shape[0]:
        raise ValueError(f"iLIDS-VID split_id {split_id} outside [0, {ls_set.shape[0]})")
    row = ls_set[split_id].tolist()
    if sorted(row) != list(range(1, len(persons) + 1)):
        raise ValueError(f"iLIDS-VID ls_set[{split_id}] is not a permutation of 1..{len(persons)}")
    half = len(persons) // 2
    test_pids = sorted(persons[i - 1] for i in row[:half])
    train_pids = sorted(persons[i - 1] for i in row[half:])
    train = []
    for label, pid in enumerate(train_pids):
        for camid, cam in enumerate(CAMS):
            train.append(Tracklet(frames=_frames(root, cam, pid), pid=pid, label=label, camid=camid, tid=len(train)))
    query = [
        Tracklet(frames=_frames(root, CAMS[0], pid), pid=pid, label=-1, camid=0, tid=i)
        for i, pid in enumerate(test_pids)
    ]
    gallery = [
        Tracklet(frames=_frames(root, CAMS[1], pid), pid=pid, label=-1, camid=1, tid=i)
        for i, pid in enumerate(test_pids)
    ]
    meta = {
        "builder": "ilidsvid",
        "split_id": split_id,
        "counts": {
            "train_ids": len(train_pids),
            "train_tracklets": len(train),
            "query": len(query),
            "gallery": len(gallery),
            "frames": sum(len(t.frames) for t in train + query + gallery),
        },
    }
    return DatasetIndex(
        dataset="ilidsvid",
        root=root,
        split_id=split_id,
        train_pids=train_pids,
        num_cams=len(CAMS),
        train=train,
        query=query,
        gallery=gallery,
        meta=meta,
    )


def build_ilidsvid_caption_index(root: str) -> DatasetIndex:
    """Helper index for caption frame selection only: train = every identity x both cams, labels over all sorted
    pids, empty query/gallery; needs no split file."""

    root = os.path.abspath(root)
    persons = _persons(root)
    train = []
    for label, pid in enumerate(persons):
        for camid, cam in enumerate(CAMS):
            train.append(Tracklet(frames=_frames(root, cam, pid), pid=pid, label=label, camid=camid, tid=len(train)))
    meta = {
        "builder": "ilidsvid_caption",
        "counts": {
            "train_ids": len(persons),
            "train_tracklets": len(train),
            "frames": sum(len(t.frames) for t in train),
        },
    }
    return DatasetIndex(
        dataset="ilidsvid",
        root=root,
        split_id=0,
        train_pids=persons,
        num_cams=len(CAMS),
        train=train,
        query=[],
        gallery=[],
        meta=meta,
    )
