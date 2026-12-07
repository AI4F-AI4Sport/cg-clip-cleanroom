"""MOT -> video ReID builder (SportsMOT / DanceTrack), on fake raw trees."""

import json
import os
import shutil
import subprocess
import sys
import zlib

import numpy as np
import pytest
from PIL import Image

from cgclip.data.mot_vreid import build_mot_vreid, crop_box, eval_split, split_runs
from cgclip.types import DatasetIndex

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IM_W, IM_H = 64, 48


def _frame_pixels(seq, frame, w=IM_W, h=IM_H):
    rng = np.random.default_rng(zlib.crc32(f"{seq}/{frame}".encode()))
    base = rng.integers(0, 256, size=(h // 8, w // 8, 3), dtype=np.uint8)
    return np.kron(base, np.ones((8, 8, 1), dtype=np.uint8))  # 8x8 blocks survive JPEG well


def _write_seq(part_dir, seq, rows, num_frames, digits=6, conf=1):
    """rows: [(frame, track_id, x, y, w, h)] -> MOT-style sequence folder with JPEG frames 1..num_frames."""

    seq_dir = os.path.join(part_dir, seq)
    os.makedirs(os.path.join(seq_dir, "gt"))
    os.makedirs(os.path.join(seq_dir, "img1"))
    with open(os.path.join(seq_dir, "seqinfo.ini"), "w") as f:
        f.write(
            f"[Sequence]\nname={seq}\nimDir=img1\nframeRate=25\nseqLength={num_frames}\n"
            f"imWidth={IM_W}\nimHeight={IM_H}\nimExt=.jpg\n"
        )
    with open(os.path.join(seq_dir, "gt", "gt.txt"), "w") as f:
        for frame, tid, x, y, w, h in rows:
            f.write(f"{frame},{tid},{x},{y},{w},{h},{conf},1,1\n")
    for frame in range(1, num_frames + 1):
        Image.fromarray(_frame_pixels(seq, frame)).save(
            os.path.join(seq_dir, "img1", f"{frame:0{digits}d}.jpg"), quality=98
        )
    return seq_dir


def _track(tid, frames, box=(10, 10, 20, 30)):
    return [(f, tid, *box) for f in frames]


def _sportsmot_tree(raw):
    train_rows = (
        _track(1, range(1, 108))  # 107 -> 50 + 50 + 7
        + _track(2, [1, 2, 3, 4, 5, 15, 26])  # gap 10 keeps, 11 breaks
        + [(f, 3, 30, 5, 10, 10 if f in (1, 2, 3, 7, 8, 9) else 5) for f in range(1, 10)]
        + _track(0, [1, 2, 3], box=(-5, 40, 20, 20))  # clamped left/bottom
        + _track(4, [1, 2], box=(70, 5, 20, 20))
    )  # fully outside -> dropped
    _write_seq(os.path.join(raw, "train"), "v_aaa_c001", train_rows, 107)
    _write_seq(
        os.path.join(raw, "val"),
        "v_bbb_c001",
        _track(1, list(range(1, 11)) + list(range(30, 41))) + _track(2, range(5, 9)),
        40,
    )
    _write_seq(os.path.join(raw, "val"), "v_ccc_c002", _track(1, list(range(20, 26)) + list(range(40, 46))), 45)


@pytest.fixture(scope="module")
def sports(tmp_path_factory):
    base = tmp_path_factory.mktemp("sports")
    raw, out = str(base / "raw"), str(base / "out")
    _sportsmot_tree(raw)
    index = build_mot_vreid("sportsmot", raw, out, min_height=8, max_gap=10, chunk_len=50, workers=2)
    return raw, out, index


def test_split_runs_rules():
    assert split_runs([1, 2, 3, 4, 5, 15, 26], 10, 50) == [[1, 2, 3, 4, 5, 15], [26]]
    assert [len(c) for c in split_runs(list(range(107)), 10, 50)] == [50, 50, 7]
    with pytest.raises(ValueError, match="strictly increasing"):
        split_runs([3, 3], 10, 50)


def test_crop_box_clamping():
    assert crop_box(-5, 40, 20, 20, 64, 48) == (0, 40, 15, 48)
    assert crop_box(10.4, 10.6, 20, 30, 64, 48) == (10, 11, 30, 41)
    assert crop_box(70, 5, 20, 20, 64, 48) is None
    assert crop_box(5, 5, 0.2, 10, 64, 48) is None


def test_train_tracklets(sports):
    _, out, idx = sports
    assert idx.dataset == "sportsv" and idx.num_cams == 2
    assert idx.train_pids == ["v_aaa_c001:0", "v_aaa_c001:1", "v_aaa_c001:2", "v_aaa_c001:3"]
    by_pid = {}
    for t in idx.train:
        by_pid.setdefault(t.pid, []).append(t)
        assert t.camid == 0 and t.label == idx.train_pids.index(t.pid)
    assert [len(t.frames) for t in by_pid["v_aaa_c001:1"]] == [50, 50, 7]
    frames_of = lambda t: [int(os.path.basename(f)[:-4]) for f in t.frames]  # noqa: E731
    assert [frames_of(t) for t in by_pid["v_aaa_c001:2"]] == [[1, 2, 3, 4, 5, 15], [26]]
    assert [frames_of(t) for t in by_pid["v_aaa_c001:3"]] == [[1, 2, 3, 7, 8, 9]]  # small boxes dropped first
    assert by_pid["v_aaa_c001:1"][0].frames[0] == os.path.join("crops", "train", "v_aaa_c001", "0001", "000001.jpg")


def test_eval_protocol(sports):
    _, _, idx = sports
    assert [(t.pid, int(os.path.basename(t.frames[0])[:-4])) for t in idx.query] == [
        ("v_bbb_c001:1", 1),
        ("v_bbb_c001:2", 5),
        ("v_ccc_c002:1", 20),
    ]
    assert [(t.pid, int(os.path.basename(t.frames[0])[:-4])) for t in idx.gallery] == [
        ("v_bbb_c001:1", 30),
        ("v_ccc_c002:1", 40),
    ]  # pooled across sequences
    assert all(t.camid == 0 and t.label == -1 for t in idx.query)
    assert all(t.camid == 1 and t.label == -1 for t in idx.gallery)


def test_eval_split_picks_earliest_start():
    q, g = eval_split([("a", 30, ("x",)), ("a", 10, ("y",)), ("b", 5, ("z",)), ("a", 20, ("w",))])
    assert [(t.pid, t.frames) for t in q] == [("a", ("y",)), ("b", ("z",))]
    assert [t.frames for t in g] == [("w",), ("x",)]
    assert [t.tid for t in g] == [0, 1]


def test_crops_and_stats(sports):
    raw, out, idx = sports
    for t in idx.train + idx.query + idx.gallery:
        for rel in t.frames:
            with Image.open(os.path.join(out, rel)) as img:
                assert img.size == (128, 256) and img.mode == "RGB"
    src = Image.open(os.path.join(raw, "train", "v_aaa_c001", "img1", "000002.jpg")).convert("RGB")
    expected = np.asarray(src.crop((0, 40, 15, 48)).resize((128, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    got = np.asarray(
        Image.open(os.path.join(out, "crops", "train", "v_aaa_c001", "0000", "000002.jpg")), dtype=np.float32
    )
    assert np.abs(got - expected).mean() < 4.0
    other = np.asarray(src.crop((10, 10, 30, 40)).resize((128, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    assert np.abs(got - other).mean() > 4 * np.abs(got - expected).mean()
    assert not os.path.exists(os.path.join(out, "crops", "train", "v_aaa_c001", "0004"))
    with open(os.path.join(out, "build_stats.json")) as f:
        stats = json.load(f)
    train = stats["splits"]["train"]
    assert train["dropped_small"] == 3 and train["dropped_degenerate"] == 2
    assert train["ids"] == 4 and train["tracklets"] == 3 + 2 + 1 + 1
    assert train["images"] == 107 + 7 + 6 + 3 and train["sequences"] == 1
    assert stats["splits"]["val"]["ids"] == 3 and stats["splits"]["val"]["images"] == 21 + 4 + 12
    assert stats["query"] == 3 and stats["gallery"] == 2 and stats["val_single_tracklet_ids"] == 1
    loaded = DatasetIndex.load(os.path.join(out, "cgclip_index.json"))
    assert loaded.content_sha256() == idx.content_sha256()


def test_single_worker_same_index_and_resume(sports, tmp_path):
    raw, out, idx = sports
    out1 = str(tmp_path / "out1")
    assert build_mot_vreid("sportsmot", raw, out1, 8, 10, 50, workers=1).content_sha256() == idx.content_sha256()
    crop = os.path.join(out1, "crops", "val", "v_ccc_c002", "0001", "000041.jpg")
    os.remove(crop)
    again = build_mot_vreid("sportsmot", raw, out1, 8, 10, 50, workers=1)
    assert again.content_sha256() == idx.content_sha256()
    assert not os.path.exists(crop)  # finished sequences are reused, not re-cropped
    with pytest.raises(ValueError, match="delete"):
        build_mot_vreid("sportsmot", raw, out1, 8, 5, 50, workers=1)


def test_dancetrack_layout_and_no_height_filter(tmp_path):
    raw, out = str(tmp_path / "raw"), str(tmp_path / "out")
    _write_seq(os.path.join(raw, "train1"), "dancetrack0001", _track(1, range(1, 6), box=(1, 1, 3, 3)), 5, digits=8)
    _write_seq(os.path.join(raw, "train2"), "dancetrack0002", _track(7, range(1, 4)), 3, digits=8)
    _write_seq(os.path.join(raw, "val"), "dancetrack0003", _track(2, [1, 2, 20]), 20, digits=8)
    os.makedirs(os.path.join(raw, "val"), exist_ok=True)
    open(os.path.join(raw, "val", ".DS_Store"), "w").close()
    idx = build_mot_vreid("dancetrack", raw, out, min_height=0, max_gap=10, chunk_len=50, workers=1)
    assert idx.dataset == "dancev"
    assert idx.train_pids == ["dancetrack0001:1", "dancetrack0002:7"]
    assert len(idx.query) == 1 and len(idx.gallery) == 1


def test_max_seqs_and_cli(tmp_path):
    raw, out = str(tmp_path / "raw"), str(tmp_path / "out")
    _sportsmot_tree(raw)
    env = dict(os.environ, PYTHONPATH=REPO)
    subprocess.run(
        [
            sys.executable,
            os.path.join(REPO, "scripts", "build_mot_vreid.py"),
            "--source",
            "sportsmot",
            "--raw",
            raw,
            "--out",
            out,
            "--min-height",
            "8",
            "--max-gap",
            "10",
            "--chunk-len",
            "50",
            "--workers",
            "1",
            "--max-seqs",
            "1",
        ],
        check=True,
        env=env,
        capture_output=True,
    )
    idx = DatasetIndex.load(os.path.join(out, "cgclip_index.json"))
    assert {t.pid.split(":")[0] for t in idx.query} == {"v_bbb_c001"}


def test_invalid_inputs(tmp_path):
    raw = str(tmp_path / "raw")
    _write_seq(os.path.join(raw, "train"), "s1", _track(1, [1, 2]), 2, conf=0)
    _write_seq(os.path.join(raw, "val"), "s2", _track(1, [1, 5]), 3)
    with pytest.raises(ValueError, match="conf flag"):
        build_mot_vreid("sportsmot", raw, str(tmp_path / "o1"), 0, 10, 50, workers=1)
    shutil.rmtree(os.path.join(raw, "train", "s1"))
    _write_seq(os.path.join(raw, "train"), "s1", _track(1, [1, 2]), 2)
    with pytest.raises(FileNotFoundError, match="no image for GT frame 5"):
        build_mot_vreid("sportsmot", raw, str(tmp_path / "o2"), 0, 10, 50, workers=1)
    with pytest.raises(FileNotFoundError, match="split folder missing"):
        build_mot_vreid("dancetrack", raw, str(tmp_path / "o3"), 0, 10, 50, workers=1)
    with pytest.raises(ValueError, match="unknown source"):
        build_mot_vreid("mot17", raw, str(tmp_path / "o4"), 0, 10, 50, workers=1)
