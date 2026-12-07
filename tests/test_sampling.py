import random
import subprocess
import sys

import numpy as np
import pytest

from cgclip.data.sampling import dense_clips, linspace_indices, rrs_test_indices, rrs_train_indices, strips


@pytest.mark.parametrize(
    "num, expected",
    [
        (1, [0] * 8),
        (3, [0, 1, 2, 2, 2, 2, 2, 2]),
        (5, [0, 1, 2, 3, 4, 4, 4, 4]),
        (16, [0, 2, 4, 6, 8, 10, 12, 14]),
        (17, [0, 3, 6, 9, 12, 15, 16, 16]),
        (20, [0, 3, 6, 9, 12, 15, 18, 19]),
    ],
)
def test_rrs_test_expected(num, expected):
    assert rrs_test_indices(num, 8) == expected


@pytest.mark.parametrize(
    "num, expected",
    [
        (3, [[0, 1, 2, 0, 1, 2, 0, 1]]),
        (16, [list(range(8)), list(range(8, 16))]),
        (17, [list(range(8)), list(range(8, 16)), [16] * 8]),
        (20, [list(range(8)), list(range(8, 16)), [16, 17, 18, 19, 16, 17, 18, 19]]),
        (8, [list(range(8))]),
        (1, [[0] * 8]),
    ],
)
def test_dense_expected(num, expected):
    assert dense_clips(num, 8) == expected


@pytest.mark.parametrize("num", range(1, 60))
def test_dense_covers_every_frame_once(num):
    clips = dense_clips(num, 8)
    assert all(len(c) == 8 for c in clips)
    assert sorted(set(i for c in clips for i in c)) == list(range(num))
    assert [i for c in clips[:-1] for i in c] == list(range(8 * (len(clips) - 1)))


def test_strips_shape():
    assert strips(3, 8) == [[0], [1], [2], [2], [2], [2], [2], [2]]
    assert strips(17, 8) == [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [9, 10, 11],
        [12, 13, 14],
        [15, 16, 16],
        [16, 16, 16],
        [16, 16, 16],
    ]
    for num in range(1, 50):
        s = strips(num, 8)
        assert len(s) == 8 and len({len(x) for x in s}) == 1


@pytest.mark.parametrize("num", [1, 3, 7, 8, 9, 17, 20, 50, 191])
def test_rrs_train_one_per_strip_and_deterministic(num):
    s = strips(num, 8)
    for seed in range(20):
        picks = rrs_train_indices(num, 8, random.Random(seed))
        assert len(picks) == 8
        assert all(p in strip for p, strip in zip(picks, s))
        assert picks == sorted(picks)
        assert picks == rrs_train_indices(num, 8, random.Random(seed))


def test_rrs_train_varies_with_seed():
    draws = {tuple(rrs_train_indices(50, 8, random.Random(seed))) for seed in range(10)}
    assert len(draws) > 1


@pytest.mark.parametrize("num", [1, 2, 7, 8, 9, 31, 32, 100, 1000])
@pytest.mark.parametrize("seq_len", [1, 8, 32])
def test_linspace_matches_numpy(num, seq_len):
    assert linspace_indices(num, seq_len) == [int(v) for v in np.round(np.linspace(0, num - 1, seq_len))]


@pytest.mark.parametrize("fn", [rrs_test_indices, dense_clips, linspace_indices, strips])
def test_empty_tracklet_raises(fn):
    with pytest.raises(ValueError, match="num=0"):
        fn(0, 8)


def test_sampling_import_is_light():
    """Caption venv rule: importing cgclip.data.sampling pulls no torchvision / CLIP / model code."""

    code = (
        "import sys, cgclip.data.sampling; "
        "bad = [m for m in sys.modules if m.split('.')[0] == 'torchvision' "
        "or m.startswith(('cgclip.clip', 'cgclip.model', 'cgclip.data.build', 'cgclip.data.transforms'))]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
