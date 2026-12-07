"""Shared pytest fixtures. Markers `gpu` / `slow` and the default `-m 'not gpu'` live in pyproject.toml."""

from __future__ import annotations

import os
from typing import Callable, Sequence

import pytest
import torch
import yaml

from cgclip.config import Config, load_config
from cgclip.types import DatasetIndex

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO_ROOT, "configs")
ABLATION_DIR = os.path.join(CONFIG_DIR, "ablations")
SYNTHETIC_YAML = os.path.join(CONFIG_DIR, "synthetic.yaml")
TEXT_MEMORY_MODES = ("caption_idtext", "caption", "idtext")
ID_TEXT_TEMPLATE = "The person's ID is {id}."


@pytest.fixture
def ablation_names() -> list[str]:
    """Stems of every fragment in configs/ablations/, sorted."""

    return sorted(f[: -len(".yaml")] for f in os.listdir(ABLATION_DIR) if f.endswith(".yaml"))


@pytest.fixture
def synthetic_index_path(tmp_path) -> str:
    """Builds the synthetic dataset (WP5 `make_synthetic_dataset`) under tmp_path/synthetic and saves its index JSON."""

    from cgclip.data.synthetic import make_synthetic_dataset

    root = str(tmp_path / "synthetic")
    index = make_synthetic_dataset(root)
    path = os.path.join(root, "cgclip_index.json")
    index.save(path)
    return path


@pytest.fixture
def synthetic_index(synthetic_index_path) -> DatasetIndex:
    """The synthetic index as every consumer sees it: loaded from JSON (absolute frames, tids assigned)."""

    return DatasetIndex.load(synthetic_index_path)


@pytest.fixture
def tiny_text_memory(synthetic_index, tmp_path) -> str:
    """Directory holding `<mode>.pt` for modes caption_idtext / caption / idtext, with random
    unit rows (Y, E) keyed by the synthetic index pids. Pure torch (no CLIP).
    E = synthetic.yaml model.clip.embed_dim."""

    with open(SYNTHETIC_YAML, "r", encoding="utf-8") as f:
        embed_dim = yaml.safe_load(f)["model"]["clip"]["embed_dim"]
    out_dir = tmp_path / "text_memory"
    out_dir.mkdir()
    num_ids = synthetic_index.num_classes
    for seed, mode in enumerate(TEXT_MEMORY_MODES):
        gen = torch.Generator().manual_seed(seed)
        memory = torch.nn.functional.normalize(torch.randn(num_ids, embed_dim, generator=gen), dim=1)
        texts_per_id = 1 if mode == "idtext" else 4
        torch.save(
            {
                "format": "cgclip-textmem/1",
                "memory": memory,
                "pids": list(synthetic_index.train_pids),
                "num_texts": torch.full((num_ids,), texts_per_id, dtype=torch.long),
                "mode": mode,
                "dataset": synthetic_index.dataset,
                "split_id": synthetic_index.split_id,
                "index_sha256": synthetic_index.content_sha256(),
                "clip_sha256": "random_init",
                "captions_sha256": None,
                "paraphrases_sha256": None,
                "id_text_template": None if mode == "caption" else ID_TEXT_TEMPLATE,
            },
            str(out_dir / f"{mode}.pt"),
        )
    return str(out_dir)


@pytest.fixture
def tiny_cfg(synthetic_index_path, tiny_text_memory, tmp_path) -> Callable[..., Config]:
    """Factory: `tiny_cfg(*fragments, overrides=())` loads configs/synthetic.yaml, then each named ablation fragment
    (stem in configs/ablations/), with index_path / text_memory_dir / run dir pointing into tmp_path, then the extra
    `overrides` ("a.b=VALUE"). Returns a validated Config."""

    def make(*fragments: str, overrides: Sequence[str] = ()) -> Config:
        paths = [SYNTHETIC_YAML]
        for name in fragments:
            path = os.path.join(ABLATION_DIR, f"{name}.yaml")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"unknown ablation fragment {name!r}: {path} does not exist")
            paths.append(path)
        base = [
            f"data.index_path={synthetic_index_path}",
            f"memory.text_memory_dir={tiny_text_memory}",
            f"run.output_root={tmp_path / 'runs'}",
            "run.name=tiny",
        ]
        return load_config(paths, base + list(overrides))

    return make
