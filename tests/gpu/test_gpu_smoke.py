"""GPU smoke test: full-size ViT-B/16 with the real OpenAI weights at 256x128, T=8, B=32 (P8 x K4),
3 bf16 training iterations of M4 (default config) on a synthetic dataset through the real Trainer. Prints s/it and
`torch.cuda.max_memory_allocated()`; asserts < 40 GB. Run with
`pytest -m gpu -s tests/gpu/test_gpu_smoke.py`."""

from __future__ import annotations

import dataclasses
import json
import math
import os

import pytest
import torch
import torch.nn.functional as F

from cgclip.config import ClipConfig, load_config
from cgclip.data.synthetic import make_synthetic_dataset
from cgclip.engine.trainer import Trainer

pytestmark = pytest.mark.gpu

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SYNTHETIC_YAML = os.path.join(REPO, "configs", "synthetic.yaml")
ITERS = 3
PEAK_LIMIT_BYTES = 40e9


def _write_text_memory(path: str, pids: list[str], embed_dim: int) -> None:
    memory = F.normalize(torch.randn(len(pids), embed_dim, generator=torch.Generator().manual_seed(0)), dim=1)
    torch.save(
        {
            "format": "cgclip-textmem/1",
            "memory": memory,
            "pids": list(pids),
            "num_texts": torch.ones(len(pids), dtype=torch.long),
            "mode": "idtext",
            "dataset": "synthetic",
            "split_id": 0,
            "index_sha256": "gpu_smoke",
            "clip_sha256": "gpu_smoke",
            "captions_sha256": None,
            "paraphrases_sha256": None,
            "id_text_template": "The person's ID is {id}.",
        },
        path,
    )


def test_gpu_smoke_full_size_m4(tmp_path):
    assert torch.cuda.is_available(), "GPU test needs CUDA"
    index = make_synthetic_dataset(
        str(tmp_path / "synthetic"), num_ids=12, tracklets_per_id=4, frames=(8, 24), height=256, width=128
    )
    assert index.num_classes >= 8, f"need >= 8 train identities for P=8, got {index.num_classes}"
    index_path = str(tmp_path / "synthetic" / "cgclip_index.json")
    index.save(index_path)
    text_dir = tmp_path / "text_memory"
    text_dir.mkdir()
    full_clip = dataclasses.asdict(ClipConfig())  # defaults = ViT-B/16 with the OpenAI weights
    _write_text_memory(str(text_dir / "idtext.pt"), index.train_pids, full_clip["embed_dim"])

    overrides = [f"model.clip.{k}={json.dumps(v)}" for k, v in full_clip.items()] + [
        f"data.index_path={index_path}",
        f"memory.text_memory_dir={text_dir}",
        "memory.text_memory=idtext",
        f"run.output_root={tmp_path / 'runs'}",
        "run.name=gpu_smoke",
        "run.device=cuda",
        "model.tfe.num_queries=15",
        "model.tfe.num_heads=12",
        "model.cmr.num_heads=8",
        "data.seq_len=8",
        "data.height=256",
        "data.width=128",
        "data.num_instances=4",
        "data.num_workers=4",
        "train.batch_size=32",
        "train.amp_dtype=bf16",
        f"train.iters_per_epoch={ITERS}",
        "train.log_period=1",
        "eval.batch_clips=64",
    ]
    cfg = load_config([SYNTHETIC_YAML], overrides)
    trainer = Trainer(cfg)
    trainer.setup()
    torch.cuda.reset_peak_memory_stats()
    stats = trainer.train_one_epoch(0)
    peak = torch.cuda.max_memory_allocated()

    assert stats["iters"] == ITERS
    assert all(math.isfinite(x) for x in stats["iter_losses"])
    with open(os.path.join(trainer.run_dir, "metrics.jsonl"), "r", encoding="utf-8") as f:
        train = [r for r in map(json.loads, f) if r["type"] == "train"]
    steady = train[1:]  # iteration 1 includes cuDNN autotuning / allocator warm-up
    s_per_it = sum(r["s_per_it"] for r in steady) / len(steady)
    data_s_per_it = sum(r["data_s_per_it"] for r in steady) / len(steady)
    print(
        f"GPU_SMOKE s_per_it={s_per_it:.3f} data_s_per_it={data_s_per_it:.3f} "
        f"first_it_s={train[0]['s_per_it']:.3f} max_memory_allocated_gb={peak / 1e9:.2f} "
        f"gpu={torch.cuda.get_device_name()}",
        flush=True,
    )
    assert peak < PEAK_LIMIT_BYTES, f"peak allocated {peak / 1e9:.2f} GB >= 40 GB"
