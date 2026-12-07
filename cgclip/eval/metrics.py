"""Retrieval metrics: cosine distance matrix, CMC and mAP.

Protocol (TF-CLIP / Market-1501 lineage): per query, gallery entries with the same pid AND the same camid are removed
(this also removes the query itself when the gallery includes the query set); queries without any remaining
match are skipped; AP is the mean over the relevant positions of precision@k.
"""

from __future__ import annotations

import numpy as np
import torch

NORM_TOL = 1e-3


def compute_distmat(qf: torch.Tensor, gf: torch.Tensor) -> np.ndarray:
    """qf (Q, D), gf (G, D) L2-normalised fp32 -> cosine distance `1 - qf @ gf.T` as float32 ndarray (Q, G)."""

    for name, x in (("qf", qf), ("gf", gf)):
        if x.dim() != 2:
            raise ValueError(f"{name} must be 2-D (N, D), got shape {tuple(x.shape)}")
        if x.dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {x.dtype}")
        finite_rows = torch.isfinite(x).all(dim=1)
        if not finite_rows.all():
            bad = (~finite_rows).nonzero().flatten()
            raise ValueError(f"{name} has {bad.numel()} non-finite rows, first {bad[:10].tolist()}")
        if x.shape[0] > 0:
            err = (x.norm(dim=1) - 1.0).abs().max().item()
            if err > NORM_TOL:
                raise ValueError(f"{name} rows must be L2-normalised; max |norm - 1| = {err:.3g}")
    if qf.shape[1] != gf.shape[1]:
        raise ValueError(f"feature dims differ: qf {tuple(qf.shape)} vs gf {tuple(gf.shape)}")
    return (1.0 - qf @ gf.T).cpu().numpy()


def eval_cmc_map(
    distmat: np.ndarray,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
    q_camids: np.ndarray,
    g_camids: np.ndarray,
    max_rank: int,
) -> tuple[np.ndarray, float, int]:
    """distmat (Q, G); pids / camids int arrays (Q,) and (G,) (pid strings are mapped to ints by the caller with one
    dict over query ∪ gallery). Returns (cmc (max_rank,) float64 in [0, 1], mAP in [0, 1], num_valid_q).

    Ranking uses `np.argsort(kind="stable")`. A query's CMC row is truncated to max_rank and padded with its last
    value when fewer gallery items remain after the same-pid-same-camid removal. Raises ValueError if no query has
    a valid match (mAP undefined)."""

    distmat = np.asarray(distmat)
    q_pids, g_pids = np.asarray(q_pids), np.asarray(g_pids)
    q_camids, g_camids = np.asarray(q_camids), np.asarray(g_camids)
    num_q, num_g = distmat.shape
    if q_pids.shape != (num_q,) or q_camids.shape != (num_q,):
        raise ValueError(f"q_pids {q_pids.shape} / q_camids {q_camids.shape} must be ({num_q},) to match distmat")
    if g_pids.shape != (num_g,) or g_camids.shape != (num_g,):
        raise ValueError(f"g_pids {g_pids.shape} / g_camids {g_camids.shape} must be ({num_g},) to match distmat")
    for name, arr in (("q_pids", q_pids), ("g_pids", g_pids), ("q_camids", q_camids), ("g_camids", g_camids)):
        if arr.size and not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{name} must be an integer array, got dtype {arr.dtype}")
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")

    order = np.argsort(distmat, axis=1, kind="stable")
    all_cmc = []
    all_ap = []
    for qi in range(num_q):
        ranked = order[qi]
        keep = ~((g_pids[ranked] == q_pids[qi]) & (g_camids[ranked] == q_camids[qi]))
        matches = (g_pids[ranked][keep] == q_pids[qi]).astype(np.float64)
        if not matches.any():
            continue
        cmc = np.minimum(matches.cumsum(), 1.0)
        if len(cmc) >= max_rank:
            cmc = cmc[:max_rank]
        else:
            cmc = np.concatenate([cmc, np.full(max_rank - len(cmc), cmc[-1])])
        all_cmc.append(cmc)
        hits = matches.cumsum()
        precision_at_k = hits / np.arange(1, len(matches) + 1)
        all_ap.append(float((precision_at_k * matches).sum() / matches.sum()))
    num_valid = len(all_cmc)
    if num_valid == 0:
        raise ValueError(
            f"no valid query: none of the {num_q} queries has a gallery match after removing "
            f"same-pid-same-camid entries"
        )
    return np.mean(np.stack(all_cmc), axis=0), float(np.mean(all_ap)), num_valid
