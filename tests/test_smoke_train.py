"""Smoke training (slow): end-to-end Trainer on the synthetic dataset for the 10 smoke configs, the
Trainer-level resume check (test_checkpoint, needs every package) and the scripts/train.py CLI."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from dataclasses import replace

import pytest
import torch

from cgclip.engine.trainer import Trainer
from cgclip.types import DatasetIndex

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMOKE_CONFIGS = [
    (),
    ("m1_baseline",),
    ("m2_cmr",),
    ("m3_tfe",),
    ("mem_text",),
    ("mem_naive",),
    ("fusion_a",),
    ("text_idemb",),
    ("kv_batch",),
    ("tfclip_like",),
]
TRAIN_KEYS = {
    "type",
    "epoch",
    "iter",
    "lr",
    "loss",
    "v2m",
    "tri",
    "ce",
    "acc_mem",
    "acc_ce_b",
    "s_per_it",
    "data_s_per_it",
    "gpu_mem_gb",
}
EVAL_KEYS = {"type", "kind", "epoch", "mode", "feat", "mAP", "R1", "R5", "R10", "R20", "num_query_valid", "per_feat"}
FINAL_KEYS = {
    "split_id",
    "mAP",
    "R1",
    "R5",
    "R10",
    "R20",
    "num_query",
    "num_gallery",
    "num_query_valid",
    "mode",
    "feat",
    "per_feat",
    "epoch",
    "selection",
    "best_checkpoint",
}


def _records(run_dir: str) -> list[dict]:
    with open(os.path.join(run_dir, "metrics.jsonl"), "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _assert_model_only(path: str) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["format"] == "cgclip-train/1"
    assert ckpt["resumable"] is False
    assert ckpt["optimizer"] is None and ckpt["scheduler"] is None and ckpt["rng"] is None
    assert ckpt["num_classes"] == 4 and ckpt["num_cams"] == 2
    return ckpt


@pytest.mark.slow
@pytest.mark.parametrize("fragments", SMOKE_CONFIGS, ids=lambda f: "+".join(f) or "m4_default")
def test_smoke_train(tiny_cfg, fragments, capsys):
    cfg = tiny_cfg(*fragments)
    trainer = Trainer(cfg)
    trainer.setup()
    has_image_memory = trainer.model.image_memory is not None
    initial_memory = trainer.model.image_memory.memory.detach().clone().cpu() if has_image_memory else None
    final = trainer.fit()
    run_dir = trainer.run_dir

    for name in (
        "config.yaml",
        "env.json",
        "train.log",
        "metrics.jsonl",
        "last.pt",
        "best.pt",
        "final_metrics.json",
        "inference/config.json",
        "inference/model.safetensors",
    ):
        assert os.path.isfile(os.path.join(run_dir, name)), name
    last = _assert_model_only(os.path.join(run_dir, "last.pt"))
    _assert_model_only(os.path.join(run_dir, "best.pt"))
    assert last["epoch"] == cfg.train.epochs - 1

    if has_image_memory:
        final_memory = last["model"]["image_memory.memory"]
        if "tfclip_like" in fragments:
            assert torch.equal(final_memory, initial_memory)  # update: none
        else:
            assert not torch.allclose(final_memory, initial_memory)
    else:
        assert "mem_text" in fragments

    records = _records(run_dir)
    train = [r for r in records if r["type"] == "train"]
    evals = [r for r in records if r["type"] == "eval"]
    assert len(train) == cfg.train.epochs * cfg.train.iters_per_epoch
    for r in train:
        assert set(r) == TRAIN_KEYS
        assert all(math.isfinite(r[k]) for k in ("loss", "v2m", "tri", "ce", "lr", "s_per_it", "data_s_per_it"))
    assert [r["kind"] for r in evals[: cfg.train.epochs]] == ["eval"] * cfg.train.epochs
    assert evals[cfg.train.epochs]["kind"] == "final"
    for r in evals:
        assert set(r) == EVAL_KEYS

    with open(os.path.join(run_dir, "final_metrics.json"), "r", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved == final
    assert set(saved) == FINAL_KEYS
    assert saved["mode"] == cfg.eval.final_mode and saved["feat"] == cfg.eval.feat
    assert saved["best_checkpoint"]["selected_on_test"] is True

    with open(os.path.join(run_dir, "inference", "config.json"), encoding="utf-8") as f:
        infer = json.load(f)
    assert infer["format"] == "cgclip-inference/2" and infer["feat"] == cfg.eval.feat
    assert "CGCLIP_TRAIN_DONE" in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.parametrize("fragments", [(), ("tfclip_like",)], ids=["m4_default", "tfclip_like"])
def test_trainer_resume_matches_uninterrupted(tiny_cfg, fragments):
    """tfclip_like has a trunc_normal-initialised CMR output, so CMR dropout (global torch RNG) affects the loss."""

    uninterrupted = Trainer(tiny_cfg(*fragments, overrides=["run.name=a"]))
    uninterrupted.setup()
    uninterrupted.run_epoch(0)
    expected = uninterrupted.train_one_epoch(1)["iter_losses"]

    interrupted = Trainer(tiny_cfg(*fragments, overrides=["run.name=b"]))
    interrupted.setup()
    interrupted.run_epoch(0)
    last_pt = os.path.join(interrupted.run_dir, "last.pt")

    with pytest.raises(ValueError, match=r"optim\.lr"):
        Trainer(tiny_cfg(*fragments, overrides=["run.name=b", "optim.lr=1.0e-5"]), resume=last_pt).setup()

    resumed = Trainer(tiny_cfg(*fragments, overrides=["run.name=b", "eval.period=2"]), resume=last_pt)
    resumed.setup()
    assert resumed.start_epoch == 1
    got = resumed.train_one_epoch(1)["iter_losses"]
    assert len(got) == len(expected) == 2
    assert got == pytest.approx(expected, abs=1e-6)
    assert got == expected  # CPU fp32, same op order and RNG streams: exactly equal


@pytest.mark.slow
def test_new_run_refuses_existing_dir(tiny_cfg):
    Trainer(tiny_cfg()).setup()
    with pytest.raises(FileExistsError):
        Trainer(tiny_cfg()).setup()


@pytest.mark.slow
def test_sie_rejected_when_eval_cameras_are_untrained(tiny_cfg, synthetic_index_path, tmp_path):
    index = DatasetIndex.load(synthetic_index_path)
    index.train = [replace(t, camid=0) for t in index.train]
    path = str(tmp_path / "train_cam0.json")
    index.save(path)
    with pytest.raises(ValueError, match=r"eval camera ids \[1\]"):
        Trainer(tiny_cfg(overrides=[f"data.index_path={path}"])).setup()


@pytest.mark.slow
def test_train_cli(synthetic_index_path, tiny_text_memory, tmp_path):
    spec = importlib.util.spec_from_file_location("train_cli", os.path.join(REPO, "scripts", "train.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    final = module.main(
        [
            "--config",
            os.path.join(REPO, "configs", "synthetic.yaml"),
            "--config",
            os.path.join(REPO, "configs", "ablations", "m1_baseline.yaml"),
            "--name",
            "1234",
            "--set",
            f"data.index_path={synthetic_index_path}",
            f"memory.text_memory_dir={tiny_text_memory}",
            "--set",
            f"run.output_root={tmp_path / 'cli_runs'}",
            "train.epochs=2",
            "--device",
            "cpu",
        ]
    )
    assert os.path.isfile(tmp_path / "cli_runs" / "1234" / "inference" / "model.safetensors")
    assert final["feat"] == "b"

    # scripts/evaluate.py scores the checkpoint on its own index and refuses any other one
    spec = importlib.util.spec_from_file_location("evaluate_cli", os.path.join(REPO, "scripts", "evaluate.py"))
    evaluate_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate_cli)
    ckpt = str(tmp_path / "cli_runs" / "1234" / "last.pt")

    def run_eval(index_path, out):
        argv = ["evaluate.py", "--ckpt", ckpt, "--out", str(tmp_path / out), "--set", f"data.index_path={index_path}"]
        argv += ["run.device=cpu"]
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("sys.argv", argv)
            evaluate_cli.main()

    run_eval(synthetic_index_path, "same.json")
    with open(tmp_path / "same.json", encoding="utf-8") as f:
        assert json.load(f)["mAP"] == pytest.approx(final["mAP"])
    index = DatasetIndex.load(synthetic_index_path)
    other = os.path.join(os.path.dirname(synthetic_index_path), "other_index.json")
    replace(index, gallery=index.gallery[:-1]).save(other)
    with pytest.raises(ValueError, match="not the index the checkpoint was trained with"):
        run_eval(other, "other.json")
