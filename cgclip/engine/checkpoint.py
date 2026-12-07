"""Training checkpoints: atomic save, strict resume with RNG restore, warm-start, resume guard."""

from __future__ import annotations

import logging
import os
import random
from typing import Any, Optional

import numpy as np
import torch
from torch import nn

from cgclip.config import Config, config_to_dict

TRAIN_FORMAT = "cgclip-train/1"
INIT_PREFIXES = ("backbone.", "tfe.", "cmr.")
RESUME_ALLOWED_KEYS = ("train.log_period", "run.device", "data.num_workers", "data.root_override")
RESUME_ALLOWED_PREFIXES = ("eval.",)
_CKPT_KEYS = {
    "format",
    "epoch",
    "model",
    "optimizer",
    "scheduler",
    "best",
    "config",
    "rng",
    "index_sha256",
    "text_memory_sha256",
    "num_classes",
    "num_cams",
    "resumable",
}

log = logging.getLogger(__name__)


def capture_rng() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(rng: dict) -> None:
    """Restores python / numpy / torch RNG state; the CUDA state is restored when CUDA is available (a CPU process
    never draws from it)."""

    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])


def _atomic_save(obj: dict, path: str) -> None:
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_training_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    epoch: int,
    best: dict,
    cfg: Config,
    index_sha: str,
    textmem_sha: Optional[str],
    num_classes: int,
    num_cams: int,
) -> None:
    """Writes the training checkpoint atomically. `epoch` = last COMPLETED 0-based epoch; `best` = {"score", "epoch"};
    `num_classes` / `num_cams` = the values CGCLIP was built with. optimizer and scheduler both given -> resumable
    checkpoint (with RNG state); both None -> model-only checkpoint (`resumable: false`, best.pt style)."""

    if (optimizer is None) != (scheduler is None):
        raise ValueError(
            "save_training_checkpoint: pass both optimizer and scheduler (resumable) or neither (model-only)"
        )
    if set(best) != {"score", "epoch"}:
        raise ValueError(f"best must have keys score, epoch; got {sorted(best)}")
    resumable = optimizer is not None
    ckpt = {
        "format": TRAIN_FORMAT,
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if resumable else None,
        "scheduler": scheduler.state_dict() if resumable else None,
        "best": dict(best),
        "config": config_to_dict(cfg),
        "rng": capture_rng() if resumable else None,
        "index_sha256": index_sha,
        "text_memory_sha256": textmem_sha,
        "num_classes": num_classes,
        "num_cams": num_cams,
        "resumable": resumable,
    }
    _atomic_save(ckpt, path)


def read_training_checkpoint(path: str) -> dict:
    """torch.load(weights_only=False) onto CPU and check its format."""

    if not os.path.isfile(path):
        raise FileNotFoundError(f"training checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or set(ckpt) != _CKPT_KEYS:
        got = sorted(ckpt) if isinstance(ckpt, dict) else type(ckpt).__name__
        raise ValueError(f"{path}: not a {TRAIN_FORMAT} checkpoint (keys {got})")
    if ckpt["format"] != TRAIN_FORMAT:
        raise ValueError(f"{path}: format {ckpt['format']!r} != {TRAIN_FORMAT!r}")
    return ckpt


def strip_to_model_only(path: str) -> None:
    """Rewrites a checkpoint without optimizer / scheduler / RNG state (`resumable: false`)."""

    ckpt = read_training_checkpoint(path)
    ckpt.update(optimizer=None, scheduler=None, rng=None, resumable=False)
    _atomic_save(ckpt, path)


def restore_training_state(
    ckpt: dict, model: nn.Module, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler
) -> dict:
    """Strict model load (incl. memory buffers), optimizer, scheduler, RNG. Returns epoch / best / rng / config /
    index_sha256 / text_memory_sha256 / num_classes / num_cams."""

    if not ckpt["resumable"]:
        raise ValueError(
            "checkpoint is model-only (resumable: false); it cannot be resumed (use train.init_from to "
            "warm-start from it)"
        )
    model.load_state_dict(ckpt["model"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    restore_rng(ckpt["rng"])
    return {
        k: ckpt[k]
        for k in ("epoch", "best", "rng", "config", "index_sha256", "text_memory_sha256", "num_classes", "num_cams")
    }


def load_training_checkpoint(
    path: str, model: nn.Module, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler
) -> dict:
    """read_training_checkpoint + restore_training_state. Raises ValueError on `resumable: false`."""

    return restore_training_state(read_training_checkpoint(path), model, optimizer, scheduler)


def load_init_weights(model: nn.Module, path: str) -> dict:
    """Warm start from a training checkpoint (resumable or model-only): copies ONLY keys with prefixes backbone. /
    tfe. / cmr. present in both with equal shapes. Every `backbone.` key of the model must be present in the source
    with the same shape (ValueError otherwise). Returns {"copied": int, "skipped": list[str]} and logs both."""

    src = read_training_checkpoint(path)["model"]
    own = model.state_dict()
    bad_backbone = [
        k for k in own if k.startswith("backbone.") and (k not in src or tuple(src[k].shape) != tuple(own[k].shape))
    ]
    if bad_backbone:
        details = [
            f"{k}: model {tuple(own[k].shape)}, source {tuple(src[k].shape) if k in src else 'missing'}"
            for k in bad_backbone
        ]
        raise ValueError(f"{path}: backbone keys missing or shape-mismatched in the init checkpoint: {details}")
    copied = {
        k: src[k]
        for k in own
        if k.startswith(INIT_PREFIXES) and k in src and tuple(src[k].shape) == tuple(own[k].shape)
    }
    skipped = sorted(k for k in own if k.startswith(INIT_PREFIXES) and k not in copied)
    own.update(copied)
    model.load_state_dict(own, strict=True)
    log.info(
        "init_from %s: copied %d tensors (backbone./tfe./cmr.), skipped %d: %s",
        path,
        len(copied),
        len(skipped),
        skipped,
    )
    return {"copied": len(copied), "skipped": skipped}


def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in d.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(_flatten(value, path))
        else:
            out[path] = value
    return out


def _resume_allowed(key: str) -> bool:
    return key in RESUME_ALLOWED_KEYS or key.startswith(RESUME_ALLOWED_PREFIXES)


def config_diff_for_resume(saved: dict, current: dict) -> list[str]:
    """Dotted keys whose values differ between the checkpoint config and the current one. Resume is allowed only if
    every differing key is under eval.*, or is train.log_period / run.device / data.num_workers / data.root_override;
    otherwise ValueError listing the offending keys with both values."""

    flat_saved, flat_current = _flatten(saved), _flatten(current)
    missing = object()
    diff = sorted(
        k for k in flat_saved.keys() | flat_current.keys() if flat_saved.get(k, missing) != flat_current.get(k, missing)
    )
    bad = [k for k in diff if not _resume_allowed(k)]
    if bad:
        details = {k: (flat_saved.get(k, "<absent>"), flat_current.get(k, "<absent>")) for k in bad}
        raise ValueError(
            f"cannot resume: config differs from the checkpoint in {bad} (saved, current): {details}; "
            f"only eval.*, {', '.join(RESUME_ALLOWED_KEYS)} may change"
        )
    return diff
