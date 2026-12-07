"""Dataset evaluation: query/gallery features -> CMC / mAP for one or all feature variants."""

from __future__ import annotations

import numpy as np
import torch.nn.functional as F

from cgclip.config import Config
from cgclip.eval.extract import extract_features, valid_feature_variants
from cgclip.eval.metrics import compute_distmat, eval_cmc_map
from cgclip.model.cgclip import CGCLIP
from cgclip.types import DatasetIndex

REPORTED_RANKS = (1, 5, 10, 20)


def evaluate(model: CGCLIP, index: DatasetIndex, cfg: Config, mode: str) -> dict:
    """Evaluate `model` on `index.query` vs the gallery. Gallery = query + gallery tracklets if
    `cfg.eval.gallery_includes_query` (MARS protocol; query features are computed once and reused) else gallery.
    Features are L2-normalised, cosine distance. Metrics are percentages (0-100).

    Returns {"mAP", "R1", "R5", "R10", "R20", "num_query", "num_gallery", "num_query_valid", "mode", "feat"} for
    `cfg.eval.feat`, plus "per_feat": {variant: {"mAP", "R1", "R5", "R10", "R20", "num_query_valid"}} over every valid
    variant if `cfg.eval.log_all_feats`. The model runs on the device of its parameters.

    The CMC is computed to max(eval.max_rank, 20) so that R20 is always reported; max_rank only truncates the CMC,
    so a longer CMC leaves every rank <= max_rank unchanged."""

    if len(index.query) == 0:
        raise ValueError(f"{index.dataset}: index has no query tracklets")
    if len(index.gallery) == 0:
        raise ValueError(f"{index.dataset}: index has no gallery tracklets")
    query = index.query
    gallery = (index.query + index.gallery) if cfg.eval.gallery_includes_query else index.gallery
    num_gallery = len(gallery)
    cmc_len = max(cfg.eval.max_rank, REPORTED_RANKS[-1])

    variants = valid_feature_variants(cfg) if cfg.eval.log_all_feats else [cfg.eval.feat]
    if cfg.eval.feat not in variants:
        raise ValueError(f"eval.feat={cfg.eval.feat!r} is not a valid variant for this model ({variants})")
    device = next(model.parameters()).device
    feats = extract_features(model, list(index.query) + list(index.gallery), cfg, mode, variants, device)

    pid_to_int = {pid: i for i, pid in enumerate(sorted({t.pid for t in list(index.query) + list(index.gallery)}))}
    q_pids = np.array([pid_to_int[t.pid] for t in query], dtype=np.int64)
    g_pids = np.array([pid_to_int[t.pid] for t in gallery], dtype=np.int64)
    q_camids = np.array([t.camid for t in query], dtype=np.int64)
    g_camids = np.array([t.camid for t in gallery], dtype=np.int64)

    num_q = len(query)
    per_feat = {}
    for name in variants:
        all_f = F.normalize(feats[name], dim=1)
        qf = all_f[:num_q]
        gf = all_f if cfg.eval.gallery_includes_query else all_f[num_q:]
        distmat = compute_distmat(qf, gf)
        cmc, mean_ap, num_valid = eval_cmc_map(distmat, q_pids, g_pids, q_camids, g_camids, cmc_len)
        entry = {"mAP": 100.0 * mean_ap}
        for k in REPORTED_RANKS:
            entry[f"R{k}"] = 100.0 * float(cmc[k - 1])
        entry["num_query_valid"] = num_valid
        per_feat[name] = entry

    primary = per_feat[cfg.eval.feat]
    out = {key: primary[key] for key in ("mAP", "R1", "R5", "R10", "R20")}
    out.update(
        {
            "num_query": num_q,
            "num_gallery": num_gallery,
            "num_query_valid": primary["num_query_valid"],
            "mode": mode,
            "feat": cfg.eval.feat,
        }
    )
    if cfg.eval.log_all_feats:
        out["per_feat"] = per_feat
    return out
