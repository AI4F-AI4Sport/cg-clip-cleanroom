import os

import numpy as np
import pytest
from scipy.io import savemat

from cgclip.data.mars import build_mars_index
from cgclip.registry import DATASET_BUILDERS
from cgclip.types import DatasetIndex


def _name(pid, cam, t, f):
    key = "00-1" if pid == -1 else f"{pid:04d}"
    return f"{key}C{cam}T{t:04d}F{f:03d}.jpg"


def _write_split(root, subdir, specs):
    """specs: [(pid, cam, num_frames)] -> (names, rows [start, end, pid, cam] 1-based) and the image files."""

    names, rows = [], []
    for t, (pid, cam, n) in enumerate(specs, 1):
        start = len(names) + 1
        for f in range(1, n + 1):
            name = _name(pid, cam, t, f)
            names.append(name)
            if pid != -1:
                folder = os.path.join(root, subdir, name[:4])
                os.makedirs(folder, exist_ok=True)
                open(os.path.join(folder, name), "wb").close()
        rows.append([start, len(names), pid, cam])
    return names, np.array(rows, dtype=np.float64)


TRAIN_SPECS = [(1, 1, 3), (1, 2, 2), (3, 1, 4), (3, 6, 1), (5, 2, 2)]
TEST_SPECS = [(2, 1, 2), (2, 2, 3), (2, 3, 1), (4, 1, 2), (4, 5, 2), (-1, 3, 2), (0, 4, 3)]
QUERY_IDX = [1, 4]  # 1-based rows of TEST_SPECS


@pytest.fixture
def mars_root(tmp_path):
    root = str(tmp_path / "MARS")
    info = os.path.join(root, "info")
    os.makedirs(info)
    train_names, train_rows = _write_split(root, "bbox_train", TRAIN_SPECS)
    test_names, test_rows = _write_split(root, "bbox_test", TEST_SPECS)
    for fname, names in (("train_name.txt", train_names), ("test_name.txt", test_names)):
        with open(os.path.join(info, fname), "w") as f:
            f.write("\n".join(names) + "\n")
    savemat(os.path.join(info, "tracks_train_info.mat"), {"track_train_info": train_rows})
    savemat(os.path.join(info, "tracks_test_info.mat"), {"track_test_info": test_rows})
    savemat(os.path.join(info, "query_IDX.mat"), {"query_IDX": np.array([QUERY_IDX], dtype=np.float64)})
    return root


def test_counts_junk_distractor_and_split(mars_root, tmp_path):
    idx = build_mars_index(mars_root, expected_counts=None)
    assert idx.dataset == "mars" and idx.num_cams == 6 and idx.split_id == 0
    assert idx.train_pids == ["0001", "0003", "0005"]
    assert [t.label for t in idx.train] == [0, 0, 1, 1, 2]
    assert [t.camid for t in idx.train] == [0, 1, 0, 5, 1]
    assert [len(t.frames) for t in idx.train] == [3, 2, 4, 1, 2]
    assert idx.train[0].frames[0] == os.path.join("bbox_train", "0001", "0001C1T0001F001.jpg")
    assert [(t.pid, t.camid) for t in idx.query] == [("0002", 0), ("0004", 0)]
    assert [(t.pid, t.camid) for t in idx.gallery] == [("0002", 1), ("0002", 2), ("0004", 4), ("0000", 3)]
    assert all(t.label == -1 for t in idx.query + idx.gallery)
    assert "00-1" not in {t.pid for t in idx.query + idx.gallery}
    counts = idx.meta["counts"]
    assert counts["test_rows"] == 7 and counts["query_rows"] == 2 and counts["junk_rows_dropped"] == 1
    assert counts["train_tracklets"] == 5 and counts["train_ids"] == 3
    path = str(tmp_path / "idx.json")
    idx.save(path)
    loaded = DatasetIndex.load(path)
    assert os.path.isfile(loaded.gallery[-1].frames[0])


def test_expected_counts(mars_root):
    good = {"train_names": 12, "test_names": 15, "train_tracklets": 5, "train_ids": 3, "test_rows": 7, "query_rows": 2}
    build_mars_index(mars_root, expected_counts=good)
    for key in good:
        bad = dict(good, **{key: good[key] + 1})
        with pytest.raises(ValueError, match=f"MARS count {key}"):
            build_mars_index(mars_root, expected_counts=bad)


def test_default_expects_official_counts(mars_root):
    with pytest.raises(ValueError, match="train_names = 12, expected 509914"):
        DATASET_BUILDERS.get("mars")(mars_root, 0)


def test_missing_image_raises(mars_root):
    os.remove(os.path.join(mars_root, "bbox_test", "0004", _name(4, 5, 5, 2)))
    with pytest.raises(FileNotFoundError, match="0004C5T0005F002.jpg"):
        build_mars_index(mars_root, expected_counts=None)


def test_inconsistent_tracklet_names_raise(mars_root):
    path = os.path.join(mars_root, "info", "train_name.txt")
    names = open(path).read().split()
    names[1] = names[1][:5] + "2" + names[1][6:]
    with open(path, "w") as f:
        f.write("\n".join(names))
    with pytest.raises(ValueError, match="names disagree"):
        build_mars_index(mars_root, expected_counts=None)


def test_missing_info_raises(mars_root):
    os.remove(os.path.join(mars_root, "info", "query_IDX.mat"))
    with pytest.raises(FileNotFoundError, match="query_IDX.mat"):
        build_mars_index(mars_root, expected_counts=None)


def test_bad_camera_raises(mars_root):
    names, rows = _write_split(mars_root, "bbox_train", TRAIN_SPECS)
    rows[0, 3] = 7
    savemat(os.path.join(mars_root, "info", "tracks_train_info.mat"), {"track_train_info": rows})
    with pytest.raises(ValueError, match="camera 7"):
        build_mars_index(mars_root, expected_counts=None)
