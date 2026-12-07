"""scripts/aggregate_splits.py: mean / std over iLIDS-VID splits, with every split present once."""

from __future__ import annotations

import importlib.util
import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("aggregate_splits", os.path.join(REPO, "scripts", "aggregate_splits.py"))
agg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg)


def result(split_id, r1):
    return {
        "mode": "dense",
        "feat": "cat",
        "split_id": split_id,
        "mAP": r1,
        "R1": r1,
        "R5": 99.0,
        "R10": 99.5,
        "R20": 100.0,
    }


def test_mean_std_over_distinct_splits():
    out = agg.aggregate([result(0, 90.0), result(1, 94.0)], ["a.json", "b.json"])
    assert out["split_ids"] == [0, 1] and out["num_splits"] == 2
    assert out["R1"]["mean"] == pytest.approx(92.0) and out["R1"]["std"] == pytest.approx(2.8284271)


def test_rejects_duplicate_or_missing_split_ids():
    with pytest.raises(ValueError, match="duplicate split ids"):
        agg.aggregate([result(0, 90.0), result(0, 90.0)], ["a.json", "a.json"])
    unlabeled = result(1, 94.0)
    del unlabeled["split_id"]
    with pytest.raises(ValueError, match="'split_id' missing"):
        agg.aggregate([result(0, 90.0), unlabeled], ["a.json", "b.json"])
