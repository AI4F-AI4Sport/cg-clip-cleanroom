"""Run logging: the `cgclip` logger to stdout + train.log, metrics.jsonl records, env.json."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import socket
import sys
from typing import Optional

import numpy as np
import torch

LOGGER_NAME = "cgclip"
_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logger(log_file: str) -> logging.Logger:
    """(Re)configure the package logger `cgclip` to write to stdout and append to `log_file`. Module loggers
    (`logging.getLogger(__name__)` under `cgclip.`) propagate to it. Handlers of a previous run are closed."""

    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(_FORMAT)
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode="a", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _json_default(obj: object) -> object:
    """numpy scalars (e.g. metric counts from the evaluator) -> python scalars; anything else is an error."""

    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__} {obj!r}")


class MetricsWriter:
    """Appends one JSON object per line to `path` (metrics.jsonl), flushed per record."""

    def __init__(self, path: str) -> None:
        self.path = path

    def write(self, record: dict) -> None:
        bad = [k for k, v in record.items() if isinstance(v, float) and not math.isfinite(v)]
        if bad:
            raise ValueError(f"metrics record has non-finite values for {bad}: {record}")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, allow_nan=False, default=_json_default) + "\n")


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_info(
    device: torch.device, clip_sha256: Optional[str], index_sha256: str, text_memory_sha256: Optional[str]
) -> dict:
    """Contents of env.json."""

    return {
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "clip_sha256": clip_sha256,
        "index_sha256": index_sha256,
        "text_memory_sha256": text_memory_sha256,
    }


def write_json(path: str, obj: dict) -> None:
    """Atomic JSON write (tmp + os.replace); strict JSON (no NaN / inf)."""

    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=_json_default)
    os.replace(tmp, path)
