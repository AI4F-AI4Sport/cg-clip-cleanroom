"""Evaluate a training checkpoint on its dataset.

python scripts/evaluate.py --ckpt RUN/last.pt --mode dense [--feat X|all] [--set k=v ...] --out metrics.json

The model and data settings come from the checkpoint's config; only `eval.*`, `data.index_path`,
`data.root_override`, `data.num_workers` and `run.device` may be overridden. `--feat X` sets `eval.feat`;
`--feat all` sets `eval.log_all_feats=true`. The CLIP tower is built random-init and overwritten strictly by the
checkpoint's `backbone.` / `tfe.` weights (no OpenAI file needed).
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile

import torch

from cgclip.config import Config, config_from_dict, expand_path, load_config, save_config
from cgclip.eval.evaluate import evaluate
from cgclip.export.inference import INFERENCE_PREFIXES, TRAIN_FORMAT
from cgclip.model.cgclip import CGCLIP
from cgclip.types import DatasetIndex

OVERRIDABLE_KEYS = ("data.index_path", "data.root_override", "data.num_workers", "run.device")
OVERRIDABLE_PREFIXES = ("eval.",)


def check_override(override: str) -> None:
    if "=" not in override:
        raise ValueError(f"override {override!r} must look like key=value")
    key = override.split("=", 1)[0].strip()
    if key not in OVERRIDABLE_KEYS and not key.startswith(OVERRIDABLE_PREFIXES):
        raise ValueError(f"override {key!r} not allowed for evaluation; allowed: {list(OVERRIDABLE_KEYS)} and eval.*")


def config_from_checkpoint(saved: dict, overrides: list[str]) -> Config:
    """Checkpoint config dict + allowed overrides -> validated Config (through load_config's own parsing)."""

    for override in overrides:
        check_override(override)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "checkpoint_config.yaml")
        save_config(config_from_dict(saved), path)
        return load_config([path], overrides)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="training checkpoint (cgclip-train/1)")
    ap.add_argument("--mode", default="dense", choices=["rrs_test", "dense"])
    ap.add_argument("--feat", default=None, choices=["cat", "b", "b_hat", "cat2048", "all"])
    ap.add_argument("--set", dest="overrides", nargs="+", action="extend", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", required=True, help="output metrics JSON")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("format") != TRAIN_FORMAT:
        got = ckpt.get("format") if isinstance(ckpt, dict) else type(ckpt).__name__
        raise ValueError(f"{args.ckpt}: not a training checkpoint (format {got!r}, expected {TRAIN_FORMAT!r})")
    overrides = list(args.overrides)
    if args.feat == "all":
        overrides.append("eval.log_all_feats=true")
    elif args.feat is not None:
        overrides.append(f"eval.feat={args.feat}")
    cfg = config_from_checkpoint(ckpt["config"], overrides)

    index_path = expand_path(cfg.data.index_path, cfg.data.split_id)
    root_override = expand_path(cfg.data.root_override) if cfg.data.root_override is not None else None
    index = DatasetIndex.load(index_path, root_override)
    if index.dataset != cfg.data.name:
        raise ValueError(f"{index_path}: dataset {index.dataset!r} != checkpoint data.name {cfg.data.name!r}")
    if index.content_sha256() != ckpt["index_sha256"]:
        raise ValueError(
            f"{index_path}: not the index the checkpoint was trained with (another split or dataset version); "
            f"evaluating on it could score identities seen in training"
        )
    num_cams = int(ckpt["num_cams"])
    if index.num_cams != num_cams:
        raise ValueError(f"{index_path}: num_cams {index.num_cams} != checkpoint num_cams {num_cams}")

    cfg.model.clip.random_init = True
    cfg.model.clip.weights_path = None
    cfg.model.clip.weights_sha256 = None
    model = CGCLIP(cfg, None, num_cams, inference_only=True)
    model.load_state_dict({k: v for k, v in ckpt["model"].items() if k.startswith(INFERENCE_PREFIXES)}, strict=True)
    model.to(cfg.run.device)

    metrics = evaluate(model, index, cfg, args.mode)
    metrics.update(
        {
            "checkpoint": os.path.abspath(args.ckpt),
            "epoch": ckpt["epoch"],
            "dataset": index.dataset,
            "split_id": index.split_id,
            "index_sha256": index.content_sha256(),
            "train_index_sha256": ckpt["index_sha256"],
        }
    )
    parent = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(parent, exist_ok=True)
    tmp = f"{args.out}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    os.replace(tmp, args.out)
    print("CGCLIP_EVAL_DONE " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
