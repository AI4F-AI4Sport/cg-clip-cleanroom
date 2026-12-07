import json
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import savemat

from cgclip.data.ilidsvid import build_ilidsvid_caption_index, build_ilidsvid_index
from cgclip.types import DatasetIndex

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERSONS = [f"person{i:03d}" for i in (1, 2, 5, 7, 8, 9)]


def _ls_set():
    rng = np.random.default_rng(0)
    rows = [[3, 1, 5, 2, 4, 6]] + [list(rng.permutation(6) + 1) for _ in range(9)]
    return np.array(rows, dtype=np.float64)


@pytest.fixture
def ilids_root(tmp_path):
    root = tmp_path / "iLIDS-VID"
    for c, cam in enumerate(("cam1", "cam2")):
        for p, person in enumerate(PERSONS):
            folder = root / "i-LIDS-VID" / "sequences" / cam / person
            folder.mkdir(parents=True)
            for f in range(3 + p + c):
                (folder / f"{cam}_{person}_{f:05d}.png").write_bytes(b"")
            (folder / "notes.txt").write_bytes(b"")
    split_dir = root / "train-test people splits"
    split_dir.mkdir()
    savemat(str(split_dir / "train_test_splits_ilidsvid.mat"), {"ls_set": _ls_set()})
    return str(root)


def test_split_zero(ilids_root):
    idx = build_ilidsvid_index(ilids_root, 0)
    # ls_set[0] = [3, 1, 5, 2, 4, 6]: test = persons 3,1,5 (1-based), train = persons 2,4,6
    assert idx.train_pids == ["person002", "person007", "person009"]
    assert [t.pid for t in idx.query] == ["person001", "person005", "person008"]
    assert [t.pid for t in idx.gallery] == ["person001", "person005", "person008"]
    assert all(t.camid == 0 for t in idx.query) and all(t.camid == 1 for t in idx.gallery)
    assert [(t.pid, t.label, t.camid) for t in idx.train] == [
        ("person002", 0, 0),
        ("person002", 0, 1),
        ("person007", 1, 0),
        ("person007", 1, 1),
        ("person009", 2, 0),
        ("person009", 2, 1),
    ]
    q = idx.query[0]
    assert q.frames == tuple(
        os.path.join("i-LIDS-VID", "sequences", "cam1", "person001", f"cam1_person001_{f:05d}.png") for f in range(3)
    )
    assert len(idx.gallery[0].frames) == 4
    assert idx.num_cams == 2 and idx.split_id == 0


def test_other_splits_differ_and_cover(ilids_root):
    seen = set()
    for split in range(10):
        idx = build_ilidsvid_index(ilids_root, split)
        test = {t.pid for t in idx.query}
        assert len(test) == 3 and not test & set(idx.train_pids)
        assert test | set(idx.train_pids) == set(PERSONS)
        seen.add(tuple(sorted(test)))
    assert len(seen) > 1
    with pytest.raises(ValueError, match="split_id 10"):
        build_ilidsvid_index(ilids_root, 10)


def test_missing_mat_raises(ilids_root):
    os.remove(os.path.join(ilids_root, "train-test people splits", "train_test_splits_ilidsvid.mat"))
    with pytest.raises(FileNotFoundError, match="no implicit random split"):
        build_ilidsvid_index(ilids_root, 0)


def test_bad_ls_set_raises(ilids_root):
    bad = _ls_set()
    bad[0, 0] = 1
    savemat(os.path.join(ilids_root, "train-test people splits", "train_test_splits_ilidsvid.mat"), {"ls_set": bad})
    with pytest.raises(ValueError, match="not a permutation"):
        build_ilidsvid_index(ilids_root, 0)


def test_camera_folders_must_match(ilids_root):
    os.rename(
        os.path.join(ilids_root, "i-LIDS-VID", "sequences", "cam2", "person009"),
        os.path.join(ilids_root, "i-LIDS-VID", "sequences", "cam2", "person010"),
    )
    with pytest.raises(ValueError, match="person009"):
        build_ilidsvid_index(ilids_root, 0)


def test_caption_index(ilids_root):
    idx = build_ilidsvid_caption_index(ilids_root)
    assert idx.train_pids == PERSONS and len(idx.train) == 12
    assert [t.label for t in idx.train] == [i // 2 for i in range(12)]
    assert idx.query == [] and idx.gallery == []


def test_cli_all_splits_and_caption_index(ilids_root, tmp_path):
    out = str(tmp_path / "out")
    env = dict(os.environ, PYTHONPATH=REPO)
    script = os.path.join(REPO, "scripts", "build_index.py")
    for mode in ("--all-splits", "--caption-index"):
        subprocess.run(
            [sys.executable, script, "--dataset", "ilidsvid", "--root", ilids_root, "--out", out, mode],
            check=True,
            env=env,
            capture_output=True,
        )
    for split in range(10):
        idx = DatasetIndex.load(os.path.join(out, f"cgclip_index_split{split}.json"))
        assert idx.split_id == split and len(idx.query) == 3
    cap = DatasetIndex.load(os.path.join(out, "cgclip_index_captions.json"))
    assert len(cap.train) == 12
    single = os.path.join(out, "split3.json")
    subprocess.run(
        [sys.executable, script, "--dataset", "ilidsvid", "--root", ilids_root, "--out", single, "--split-id", "3"],
        check=True,
        env=env,
        capture_output=True,
    )
    with open(single) as f:
        assert json.load(f)["split_id"] == 3
    res = subprocess.run(
        [sys.executable, script, "--dataset", "synthetic", "--root", ilids_root, "--out", out, "--all-splits"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0 and "only defined for --dataset ilidsvid" in res.stderr
