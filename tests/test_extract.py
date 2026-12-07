"""Feature extraction and dataset evaluation on the synthetic dataset."""

from __future__ import annotations

import pytest
import torch

from cgclip.data.build import build_clip_loader
from cgclip.eval.evaluate import evaluate
from cgclip.eval.extract import extract_features, valid_feature_variants
from cgclip.model.cgclip import CGCLIP

METRIC_KEYS = {"mAP", "R1", "R5", "R10", "R20", "num_query", "num_gallery", "num_query_valid", "mode", "feat"}


def _model(cfg, index):
    torch.manual_seed(0)
    return CGCLIP(cfg, index.num_classes, index.num_cams)


def _expected_dims(cfg):
    e, w = cfg.model.clip.embed_dim, cfg.model.clip.vision_width
    return {"cat": e + w, "b": e, "b_hat": w, "cat2048": 2 * w + e}


@pytest.mark.parametrize("mode", ["rrs_test", "dense"])
def test_all_variants_in_one_pass_match_per_clip_forward_features(tiny_cfg, synthetic_index, monkeypatch, mode):
    cfg = tiny_cfg()
    model = _model(cfg, synthetic_index)
    tracklets = synthetic_index.query + synthetic_index.gallery
    variants = ["cat", "b", "b_hat", "cat2048"]

    # reference: per variant, forward_features on every clip, averaged per owner tracklet
    model.eval()
    ref = {}
    with torch.no_grad():
        for name in variants:
            sums = torch.zeros(len(tracklets), _expected_dims(cfg)[name])
            counts = torch.zeros(len(tracklets))
            for batch in build_clip_loader(cfg, tracklets, mode):
                f = model.forward_features(batch["images"], batch["camids"], name)
                sums.index_add_(0, batch["owner"], f)
                counts.index_add_(0, batch["owner"], torch.ones(len(batch["owner"])))
            ref[name] = sums / counts[:, None]
    model.train()

    num_batches = len(build_clip_loader(cfg, tracklets, mode))
    calls = {"encode": 0}
    real_encode = model.encode

    def counting_encode(*args, **kwargs):
        calls["encode"] += 1
        return real_encode(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("extract_features must not call forward_features")

    monkeypatch.setattr(model, "encode", counting_encode)
    monkeypatch.setattr(model, "forward_features", forbidden)
    out = extract_features(model, tracklets, cfg, mode, variants, "cpu")

    assert calls["encode"] == num_batches
    assert model.training, "the model's train mode must be restored"
    assert set(out) == set(variants)
    for name in variants:
        assert out[name].shape == (len(tracklets), _expected_dims(cfg)[name])
        assert out[name].dtype == torch.float32 and out[name].device.type == "cpu"
        torch.testing.assert_close(out[name], ref[name], atol=1e-5, rtol=1e-5)


def test_camids_passed_iff_sie(tiny_cfg, synthetic_index, monkeypatch):
    for overrides, expect_camids in ((["model.sie=true"], True), (["model.sie=false"], False)):
        cfg = tiny_cfg(overrides=overrides)
        model = _model(cfg, synthetic_index)
        seen = []
        real_encode = model.encode

        def spy(images, camids, *args, **kwargs):
            seen.append(camids)
            return real_encode(images, camids, *args, **kwargs)

        monkeypatch.setattr(model, "encode", spy)
        extract_features(model, synthetic_index.query, cfg, "rrs_test", ["b"], "cpu")
        assert seen and all((c is not None) == expect_camids for c in seen)


def test_invalid_requests_raise(tiny_cfg, synthetic_index):
    cfg = tiny_cfg("m1_baseline")
    model = _model(cfg, synthetic_index)
    assert valid_feature_variants(cfg) == ["cat", "b"]
    with pytest.raises(ValueError, match="not available"):
        extract_features(model, synthetic_index.query, cfg, "dense", ["b_hat"], "cpu")
    with pytest.raises(ValueError, match="mode"):
        extract_features(model, synthetic_index.query, cfg, "all_frames", ["b"], "cpu")
    with pytest.raises(ValueError, match="duplicate"):
        extract_features(model, synthetic_index.query, cfg, "dense", ["b", "b"], "cpu")


def test_evaluate_keys_and_ranges(tiny_cfg, synthetic_index):
    cfg = tiny_cfg()
    model = _model(cfg, synthetic_index)
    out = evaluate(model, synthetic_index, cfg, "dense")
    assert METRIC_KEYS | {"per_feat"} == set(out)
    assert out["mode"] == "dense" and out["feat"] == cfg.eval.feat
    assert out["num_query"] == len(synthetic_index.query)
    assert out["num_gallery"] == len(synthetic_index.gallery)
    assert set(out["per_feat"]) == {"cat", "b", "b_hat", "cat2048"}
    for entry in [out] + list(out["per_feat"].values()):
        for key in ("mAP", "R1", "R5", "R10", "R20"):
            assert 0.0 <= entry[key] <= 100.0
        assert entry["R1"] <= entry["R5"] <= entry["R10"] <= entry["R20"]
        assert 1 <= entry["num_query_valid"] <= len(synthetic_index.query)
    for key in ("mAP", "R1", "R5", "R10", "R20", "num_query_valid"):
        assert out[key] == out["per_feat"][cfg.eval.feat][key]


def test_evaluate_without_tfe_and_single_feat(tiny_cfg, synthetic_index):
    cfg = tiny_cfg("m1_baseline", overrides=["eval.log_all_feats=false"])
    out = evaluate(_model(cfg, synthetic_index), synthetic_index, cfg, "rrs_test")
    assert "per_feat" not in out and out["feat"] == "b"
    cfg = tiny_cfg("m1_baseline")
    out = evaluate(_model(cfg, synthetic_index), synthetic_index, cfg, "rrs_test")
    assert set(out["per_feat"]) == {"cat", "b"}


def test_evaluate_gallery_includes_query(tiny_cfg, synthetic_index):
    cfg = tiny_cfg(overrides=["eval.gallery_includes_query=true"])
    out = evaluate(_model(cfg, synthetic_index), synthetic_index, cfg, "rrs_test")
    assert out["num_gallery"] == len(synthetic_index.query) + len(synthetic_index.gallery)


def test_evaluate_r20_independent_of_max_rank(tiny_cfg, synthetic_index):
    """max_rank only truncates the CMC, so every reported rank (R20 included) is the same for max_rank 2 and 50."""

    model = _model(tiny_cfg(), synthetic_index)
    short = evaluate(model, synthetic_index, tiny_cfg(overrides=["eval.max_rank=2"]), "rrs_test")
    long = evaluate(model, synthetic_index, tiny_cfg(overrides=["eval.max_rank=50"]), "rrs_test")
    assert len(synthetic_index.gallery) > 2
    assert short == long


def test_evaluate_perfect_features_give_perfect_scores(tiny_cfg, synthetic_index, monkeypatch):
    """Metric plumbing check: identity-coded features must give mAP = R1 = 100."""

    cfg = tiny_cfg(overrides=["eval.log_all_feats=false", "eval.feat=b"])
    model = _model(cfg, synthetic_index)
    pids = sorted({t.pid for t in synthetic_index.query + synthetic_index.gallery})
    tracklets = synthetic_index.query + synthetic_index.gallery

    def fake_extract(model_, tracklets_, cfg_, mode_, feats_, device_):
        assert [t.tid for t in tracklets_] == [t.tid for t in tracklets]
        one_hot = torch.zeros(len(tracklets_), len(pids))
        for i, t in enumerate(tracklets_):
            one_hot[i, pids.index(t.pid)] = 3.0
        return {"b": one_hot}

    monkeypatch.setattr("cgclip.eval.evaluate.extract_features", fake_extract)
    out = evaluate(model, synthetic_index, cfg, "dense")
    assert out["mAP"] == pytest.approx(100.0) and out["R1"] == pytest.approx(100.0)
