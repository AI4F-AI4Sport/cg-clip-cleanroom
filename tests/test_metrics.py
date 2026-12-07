"""Retrieval metrics (CMC, mAP)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cgclip.eval.metrics import compute_distmat, eval_cmc_map

TOY_DISTMAT = np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.5, 0.1, 0.4, 0.2, 0.3], [0.3, 0.2, 0.1, 0.5, 0.4]])
TOY_Q_PIDS = np.array([1, 2, 3])
TOY_Q_CAMS = np.array([0, 0, 0])
TOY_G_PIDS = np.array([1, 2, 1, 2, 9])
TOY_G_CAMS = np.array([0, 1, 1, 1, 1])


def test_toy_spec_values():
    cmc, mean_ap, num_valid = eval_cmc_map(TOY_DISTMAT, TOY_Q_PIDS, TOY_G_PIDS, TOY_Q_CAMS, TOY_G_CAMS, max_rank=5)
    np.testing.assert_allclose(cmc, [0.5, 1, 1, 1, 1])
    assert mean_ap == pytest.approx(0.75)
    assert num_valid == 2


def test_cmc_padded_with_last_value_beyond_gallery():
    # query 0 keeps 4 gallery items after removing (pid 1, cam 0); max_rank 8 pads ranks 5..8
    cmc, _, _ = eval_cmc_map(TOY_DISTMAT[:1], TOY_Q_PIDS[:1], TOY_G_PIDS, TOY_Q_CAMS[:1], TOY_G_CAMS, max_rank=8)
    np.testing.assert_allclose(cmc, [0, 1, 1, 1, 1, 1, 1, 1])


def test_cmc_truncated_to_max_rank():
    cmc, mean_ap, _ = eval_cmc_map(TOY_DISTMAT, TOY_Q_PIDS, TOY_G_PIDS, TOY_Q_CAMS, TOY_G_CAMS, max_rank=1)
    np.testing.assert_allclose(cmc, [0.5])
    assert mean_ap == pytest.approx(0.75)


def test_ap_averages_precision_over_all_relevant_positions():
    # ranked: miss, hit, miss, hit -> AP = (1/2 + 2/4) / 2 = 0.5
    distmat = np.array([[0.1, 0.2, 0.3, 0.4]])
    cmc, mean_ap, _ = eval_cmc_map(
        distmat, np.array([1]), np.array([5, 1, 6, 1]), np.array([0]), np.array([1, 1, 1, 1]), max_rank=4
    )
    assert mean_ap == pytest.approx(0.5)
    np.testing.assert_allclose(cmc, [0, 1, 1, 1])


def test_ties_broken_stably_by_gallery_order():
    distmat = np.array([[0.2, 0.2]])
    _, ap_first_wrong, _ = eval_cmc_map(distmat, np.array([1]), np.array([2, 1]), np.array([0]), np.array([1, 1]), 2)
    _, ap_first_right, _ = eval_cmc_map(distmat, np.array([1]), np.array([1, 2]), np.array([0]), np.array([1, 1]), 2)
    assert ap_first_wrong == pytest.approx(0.5)
    assert ap_first_right == pytest.approx(1.0)


def test_gallery_includes_query_self_match_removed_by_same_cam_rule():
    # MARS protocol: gallery = query + gallery. Query 0 (pid 1, cam 0) is its own nearest neighbour at
    # distance 0; the same-pid-same-cam rule must remove it, so its first hit is the cam-1 tracklet of pid 1.
    feats = F.normalize(
        torch.tensor(
            [
                [1.0, 0.0, 0.0],  # query  pid 1 cam 0
                [0.0, 1.0, 0.0],  # query  pid 2 cam 0
                [0.0, 0.6, 0.8],  # gallery pid 1 cam 1  (far from query 0)
                [0.9, 0.1, 0.0],  # gallery pid 3 cam 1  (close to query 0)
                [0.1, 0.9, 0.0],
            ]
        ),  # gallery pid 2 cam 1
        dim=1,
    )
    pids = np.array([1, 2, 1, 3, 2])
    cams = np.array([0, 0, 1, 1, 1])
    distmat = compute_distmat(feats[:2], feats)
    assert distmat[0, 0] == pytest.approx(0.0, abs=1e-6)
    cmc, mean_ap, num_valid = eval_cmc_map(distmat, pids[:2], pids, cams[:2], cams, max_rank=4)
    assert num_valid == 2
    # query 0 after removing itself: g3 (pid 3), g4 (pid 2), q1 (pid 2; tie at 1.0 with g2, earlier index first),
    # g2 (pid 1) -> first hit at rank 4, AP 1/4. Query 1 after removing itself: g4 (pid 2) first -> rank 1, AP 1.
    np.testing.assert_allclose(cmc, [0.5, 0.5, 0.5, 1.0])
    assert mean_ap == pytest.approx((0.25 + 1.0) / 2)


def test_query_without_match_is_skipped_and_all_invalid_raises():
    distmat = np.array([[0.1, 0.2]])
    with pytest.raises(ValueError, match="no valid query"):
        eval_cmc_map(distmat, np.array([1]), np.array([1, 2]), np.array([0]), np.array([0, 1]), 2)


def test_shape_and_dtype_validation():
    with pytest.raises(ValueError, match="q_pids"):
        eval_cmc_map(TOY_DISTMAT, TOY_Q_PIDS[:2], TOY_G_PIDS, TOY_Q_CAMS, TOY_G_CAMS, 5)
    with pytest.raises(ValueError, match="integer"):
        eval_cmc_map(TOY_DISTMAT, TOY_Q_PIDS.astype(str), TOY_G_PIDS, TOY_Q_CAMS, TOY_G_CAMS, 5)
    with pytest.raises(ValueError, match="max_rank"):
        eval_cmc_map(TOY_DISTMAT, TOY_Q_PIDS, TOY_G_PIDS, TOY_Q_CAMS, TOY_G_CAMS, 0)


def test_compute_distmat_cosine():
    gen = torch.Generator().manual_seed(0)
    qf = F.normalize(torch.randn(4, 8, generator=gen), dim=1)
    gf = F.normalize(torch.randn(6, 8, generator=gen), dim=1)
    dist = compute_distmat(qf, gf)
    assert isinstance(dist, np.ndarray) and dist.shape == (4, 6) and dist.dtype == np.float32
    expected = 1.0 - F.cosine_similarity(qf[:, None, :], gf[None, :, :], dim=2)
    np.testing.assert_allclose(dist, expected.numpy(), atol=1e-6)


def test_compute_distmat_rejects_unnormalised_and_wrong_dtype():
    with pytest.raises(ValueError, match="L2-normalised"):
        compute_distmat(torch.ones(2, 3), F.normalize(torch.ones(2, 3), dim=1))
    with pytest.raises(ValueError, match="float32"):
        compute_distmat(F.normalize(torch.ones(2, 3), dim=1).double(), F.normalize(torch.ones(2, 3), dim=1))
    with pytest.raises(ValueError, match="dims differ"):
        compute_distmat(F.normalize(torch.ones(2, 3), dim=1), F.normalize(torch.ones(2, 4), dim=1))


def test_compute_distmat_rejects_non_finite_rows():
    gen = torch.Generator().manual_seed(0)
    qf = F.normalize(torch.randn(3, 4, generator=gen), dim=1)
    gf = F.normalize(torch.randn(5, 4, generator=gen), dim=1)
    nan_q = qf.clone()
    nan_q[1] = float("nan")
    with pytest.raises(ValueError, match=r"qf has 1 non-finite rows, first \[1\]"):
        compute_distmat(nan_q, gf)
    inf_g = gf.clone()
    inf_g[2, 0] = float("inf")
    with pytest.raises(ValueError, match=r"gf has 1 non-finite rows, first \[2\]"):
        compute_distmat(qf, inf_g)
