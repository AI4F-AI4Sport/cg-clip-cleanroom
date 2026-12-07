"""MARS index builder (torchreid / TF-CLIP protocol)."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from scipy.io import loadmat

from cgclip.registry import DATASET_BUILDERS
from cgclip.types import DatasetIndex, Tracklet

MARS_OFFICIAL_COUNTS = {
    "train_names": 509914,
    "test_names": 681089,
    "train_tracklets": 8298,
    "train_ids": 625,
    "test_rows": 12180,
    "query_rows": 1980,
}
NUM_CAMS = 6
JUNK_PID = -1


def _read_names(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _load_info(path: str, key: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"MARS info file missing: {path}")
    mat = loadmat(path)
    if key not in mat:
        raise KeyError(f"{path}: key {key!r} not found; keys: {sorted(k for k in mat if not k.startswith('__'))}")
    return np.asarray(mat[key])


def _check_count(expected: Optional[dict], key: str, value: int) -> None:
    if expected is not None and expected[key] != value:
        raise ValueError(f"MARS count {key} = {value}, expected {expected[key]}")


def _tracklets(rows: np.ndarray, names: list[str], subdir: str, what: str) -> list[tuple[str, int, tuple[str, ...]]]:
    """[(pid key, camid, relative frames)] for every row with pid != -1, in row order."""

    out = []
    for r, (start, end, pid, cam) in enumerate(rows.astype(np.int64).tolist()):
        if pid == JUNK_PID:
            continue
        if not 1 <= cam <= NUM_CAMS:
            raise ValueError(f"MARS {what} row {r}: camera {cam} outside 1..{NUM_CAMS}")
        if not 1 <= start <= end <= len(names):
            raise ValueError(f"MARS {what} row {r}: name range [{start}, {end}] outside 1..{len(names)}")
        tnames = names[start - 1 : end]
        key = f"{pid:04d}"
        bad = [n for n in tnames if n[:4] != key or n[5] != str(cam)]
        if bad:
            raise ValueError(
                f"MARS {what} row {r} (pid {pid}, cam {cam}): names disagree with the row, e.g. {bad[0]!r}"
            )
        out.append((key, cam - 1, tuple(os.path.join(subdir, n[:4], n) for n in tnames)))
    return out


def _check_images(root: str, tracklets: list[tuple[str, int, tuple[str, ...]]]) -> None:
    """Every frame must exist; one directory listing per identity folder."""

    listings: dict[str, set[str]] = {}
    for _, _, frames in tracklets:
        for rel in frames:
            folder, name = os.path.split(rel)
            if folder not in listings:
                path = os.path.join(root, folder)
                if not os.path.isdir(path):
                    raise FileNotFoundError(f"MARS image folder missing: {path}")
                listings[folder] = set(os.listdir(path))
            if name not in listings[folder]:
                raise FileNotFoundError(f"MARS image missing: {os.path.join(root, rel)}")


@DATASET_BUILDERS.register("mars")
def build_mars_index(
    root: str, split_id: int = 0, expected_counts: Optional[dict] = MARS_OFFICIAL_COUNTS
) -> DatasetIndex:
    """Index from root/info/{tracks_train_info.mat, tracks_test_info.mat, query_IDX.mat, train_name.txt,
    test_name.txt} and images root/bbox_{train,test}/<pid4>/<name>. Junk rows (pid -1) are dropped, distractors
    (pid 0, key "0000") stay in the gallery; camid = cam - 1. `expected_counts` (None skips) is checked before junk
    removal for names/rows and after it for train tracklets/ids."""

    if split_id != 0:
        raise ValueError(f"MARS has a single split (0), got split_id={split_id}")
    root = os.path.abspath(root)
    info = os.path.join(root, "info")
    for f in ("train_name.txt", "test_name.txt"):
        if not os.path.isfile(os.path.join(info, f)):
            raise FileNotFoundError(f"MARS info file missing: {os.path.join(info, f)}")
    train_names = _read_names(os.path.join(info, "train_name.txt"))
    test_names = _read_names(os.path.join(info, "test_name.txt"))
    train_rows = _load_info(os.path.join(info, "tracks_train_info.mat"), "track_train_info")
    test_rows = _load_info(os.path.join(info, "tracks_test_info.mat"), "track_test_info")
    query_idx = _load_info(os.path.join(info, "query_IDX.mat"), "query_IDX").squeeze().astype(np.int64) - 1
    for name, rows in (("track_train_info", train_rows), ("track_test_info", test_rows)):
        if rows.ndim != 2 or rows.shape[1] != 4:
            raise ValueError(f"MARS {name} must have shape (N, 4), got {rows.shape}")
    query_set = set(query_idx.reshape(-1).tolist())
    if len(query_set) != query_idx.size or min(query_set) < 0 or max(query_set) >= len(test_rows):
        raise ValueError(f"MARS query_IDX must hold unique rows in 1..{len(test_rows)}")

    _check_count(expected_counts, "train_names", len(train_names))
    _check_count(expected_counts, "test_names", len(test_names))
    _check_count(expected_counts, "test_rows", len(test_rows))
    _check_count(expected_counts, "query_rows", len(query_set))

    train_t = _tracklets(train_rows, train_names, "bbox_train", "train")
    is_query = np.zeros(len(test_rows), dtype=bool)
    is_query[sorted(query_set)] = True
    query_t = _tracklets(test_rows[is_query], test_names, "bbox_test", "query")
    gallery_t = _tracklets(test_rows[~is_query], test_names, "bbox_test", "gallery")
    train_pids = sorted({pid for pid, _, _ in train_t})
    _check_count(expected_counts, "train_tracklets", len(train_t))
    _check_count(expected_counts, "train_ids", len(train_pids))
    _check_images(root, train_t + query_t + gallery_t)

    label_of = {pid: i for i, pid in enumerate(train_pids)}
    train = [Tracklet(frames=f, pid=p, label=label_of[p], camid=c, tid=i) for i, (p, c, f) in enumerate(train_t)]
    query = [Tracklet(frames=f, pid=p, label=-1, camid=c, tid=i) for i, (p, c, f) in enumerate(query_t)]
    gallery = [Tracklet(frames=f, pid=p, label=-1, camid=c, tid=i) for i, (p, c, f) in enumerate(gallery_t)]
    meta = {
        "builder": "mars",
        "expected_counts": expected_counts,
        "counts": {
            "train_names": len(train_names),
            "test_names": len(test_names),
            "test_rows": len(test_rows),
            "query_rows": len(query_set),
            "train_tracklets": len(train),
            "train_ids": len(train_pids),
            "query": len(query),
            "gallery": len(gallery),
            "junk_rows_dropped": int((train_rows[:, 2] == JUNK_PID).sum() + (test_rows[:, 2] == JUNK_PID).sum()),
        },
    }
    return DatasetIndex(
        dataset="mars",
        root=root,
        split_id=0,
        train_pids=train_pids,
        num_cams=NUM_CAMS,
        train=train,
        query=query,
        gallery=gallery,
        meta=meta,
    )
