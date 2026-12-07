"""Export a trained model for inference, and the standalone inference module.

An exported model is a folder with `config.json` and `model.safetensors` (backbone + TFE weights). Loading it needs
no OpenAI weights file, no captions and no memories: the CLIP tower is built with random init and then overwritten
by the exported weights.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file, save_file

from cgclip.config import config_from_dict, config_to_dict
from cgclip.data.transforms import NORM
from cgclip.model.cgclip import CGCLIP

INFER_FORMAT = "cgclip-inference/2"
TRAIN_FORMAT = "cgclip-train/1"
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
INFERENCE_PREFIXES = ("backbone.", "tfe.")
RESIZE_MODE = "PIL_BILINEAR_stretch"
CHANNEL_ORDER = "RGB"


def feature_dim(model_cfg: dict, feat: str) -> int:
    """Output dim of `CGCLIP.forward_features(feat)` for a `config_to_dict(cfg)["model"]` dict."""

    embed_dim = model_cfg["clip"]["embed_dim"]
    width = model_cfg["clip"]["vision_width"]
    tfe = model_cfg["tfe"]["enabled"]
    if feat == "b":
        return embed_dim
    if feat == "cat":
        return embed_dim + width if tfe else embed_dim
    if feat in ("b_hat", "cat2048"):
        if not tfe:
            raise ValueError(f"feat {feat!r} needs the TFE, which is disabled in this model")
        return width if feat == "b_hat" else 2 * width + embed_dim
    raise ValueError(f"unknown feat {feat!r}; expected one of cat, b, b_hat, cat2048")


class CGCLIPInference(nn.Module):
    """Backbone + TFE of a trained CGCLIP, producing the configured test feature. Load one with `from_pretrained`.

    `model(x)`: x (B, T, 3, H, W) -> (B, dim), one feature per clip of T frames; x (N, 3, H, W) -> (N, dim), each
    image a one-frame clip. Output is unnormalised fp32 on the model device.

    sie_mode: "error" (the model must not have a camera embedding), "skip" (ignore the camera embedding; works for
    every model), "camid:<k>" (add camera k's embedding; the model must have one)."""

    def __init__(self, model_cfg: dict, num_cams: int, feat: str, preprocess_cfg: dict, sie_mode: str = "error"):
        super().__init__()
        for key in ("height", "width", "channel_order", "resize", "mean", "std"):
            if key not in preprocess_cfg:
                raise ValueError(f"preprocess config lacks {key!r}: {preprocess_cfg}")
        if preprocess_cfg["channel_order"] != CHANNEL_ORDER:
            raise ValueError(f"unsupported channel_order {preprocess_cfg['channel_order']!r}; expected {CHANNEL_ORDER}")
        if preprocess_cfg["resize"] != RESIZE_MODE:
            raise ValueError(f"unsupported resize {preprocess_cfg['resize']!r}; expected {RESIZE_MODE}")
        mc = copy.deepcopy(model_cfg)
        mc["clip"]["random_init"] = True
        mc["clip"]["weights_path"] = None
        mc["clip"]["weights_sha256"] = None
        cfg = config_from_dict(
            {"model": mc, "data": {"height": int(preprocess_cfg["height"]), "width": int(preprocess_cfg["width"])}}
        )
        self.has_sie = cfg.model.sie
        self.camid: Optional[int] = None
        if sie_mode == "error":
            if self.has_sie:
                raise ValueError("model has an SIE camera embedding; pass sie_mode='skip' or 'camid:<k>'")
        elif sie_mode.startswith("camid:"):
            if not self.has_sie:
                raise ValueError(f"sie_mode={sie_mode!r} but the model has no SIE camera embedding")
            k = int(sie_mode[len("camid:") :])
            if not 0 <= k < num_cams:
                raise ValueError(f"sie_mode={sie_mode!r}: camera id outside [0, {num_cams})")
            self.camid = k
        elif sie_mode != "skip":
            raise ValueError(f"sie_mode must be 'error', 'skip' or 'camid:<k>', got {sie_mode!r}")
        self.sie_mode = sie_mode
        self.feat = feat
        self.dim = feature_dim(mc, feat)
        self.num_cams = num_cams
        self.preprocess_cfg = dict(preprocess_cfg)
        self.model = CGCLIP(cfg, None, num_cams, inference_only=True)
        self.register_buffer(
            "_mean", torch.tensor(preprocess_cfg["mean"], dtype=torch.float32).view(3, 1, 1), persistent=False
        )
        self.register_buffer(
            "_std", torch.tensor(preprocess_cfg["std"], dtype=torch.float32).view(3, 1, 1), persistent=False
        )

    @classmethod
    def from_pretrained(
        cls, path: str, subfolder: str = "", device: str = "cpu", sie_mode: str = "error"
    ) -> "CGCLIPInference":
        """Load an exported model from a local folder, or from a Hugging Face model repo (`path` = repo id,
        `subfolder` = the model inside it). Returns the model on `device` in eval mode."""

        folder = os.path.join(path, subfolder)
        if not os.path.isdir(folder):
            from huggingface_hub import snapshot_download

            root = snapshot_download(path, allow_patterns=f"{subfolder}/*" if subfolder else None)
            folder = os.path.join(root, subfolder)
        with open(os.path.join(folder, CONFIG_FILE), encoding="utf-8") as f:
            config = json.load(f)
        if config.get("format") != INFER_FORMAT:
            raise ValueError(f"{folder}: format {config.get('format')!r}, expected {INFER_FORMAT!r}")
        inf = cls(config["model"], config["num_cams"], config["feat"], config["preprocess"], sie_mode=sie_mode)
        if inf.dim != config["dim"]:
            raise ValueError(f"{folder}: stored dim {config['dim']} != {inf.dim} implied by feat {config['feat']!r}")
        inf.model.load_state_dict(load_file(os.path.join(folder, WEIGHTS_FILE)), strict=True)
        return inf.to(device).eval()

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def preprocess(self, crops: list[Image.Image]) -> torch.Tensor:
        """RGB PIL crops -> (N, 3, H, W) float32 CPU: PIL BILINEAR stretch to (H, W) if the size differs, /255,
        (x - mean) / std."""

        height, width = int(self.preprocess_cfg["height"]), int(self.preprocess_cfg["width"])
        out = []
        for i, img in enumerate(crops):
            if img.mode != "RGB":
                raise ValueError(f"crop {i} has PIL mode {img.mode!r}; expected 'RGB'")
            if img.size != (width, height):
                img = img.resize((width, height), Image.BILINEAR)
            arr = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float().div(255.0)
            out.append(arr)
        if not out:
            raise ValueError("preprocess got no crops")
        x = torch.stack(out)
        return (x - self._mean.cpu()) / self._std.cpu()

    def forward(self, x: torch.Tensor, temporal: Optional[bool] = None) -> torch.Tensor:
        """x (N, 3, H, W) or (B, T, 3, H, W) -> (N | B, dim) fp32, unnormalised."""

        if x.dim() == 4:
            if temporal:
                raise ValueError("4-D input (N, 3, H, W) is per-frame; temporal=True needs (B, T, 3, H, W)")
            x = x.unsqueeze(1)
        elif x.dim() == 5:
            if temporal is False:
                raise ValueError("5-D input (B, T, 3, H, W) is a tracklet batch; temporal=False needs (N, 3, H, W)")
        else:
            raise ValueError(f"input must be (N, 3, H, W) or (B, T, 3, H, W), got shape {tuple(x.shape)}")
        device = self.device
        x = x.to(device)
        camids = None
        if self.camid is not None:
            camids = torch.full((x.shape[0],), self.camid, dtype=torch.long, device=device)
        with (
            torch.inference_mode(),
            torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            out = self.model.forward_features(x, camids, self.feat, allow_no_sie=self.sie_mode == "skip")
        return out.float()


def export_inference_model(train_ckpt: str, out_dir: str) -> dict:
    """Training checkpoint -> exported model folder `out_dir` (config.json + model.safetensors). Returns the config.

    `final_metrics` is read from `final_metrics.json` next to `train_ckpt` (the trainer writes it before exporting).
    `dim` is checked by a dummy forward of the rebuilt inference module."""

    ckpt = torch.load(train_ckpt, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("format") != TRAIN_FORMAT:
        got = ckpt.get("format") if isinstance(ckpt, dict) else type(ckpt).__name__
        raise ValueError(f"{train_ckpt}: not a training checkpoint (format {got!r}, expected {TRAIN_FORMAT!r})")
    metrics_path = os.path.join(os.path.dirname(os.path.abspath(train_ckpt)), "final_metrics.json")
    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(
            f"{metrics_path} not found; export expects the run's final_metrics.json next to {train_ckpt}"
        )
    with open(metrics_path, "r", encoding="utf-8") as f:
        final_metrics = json.load(f)
    cfg = config_from_dict(ckpt["config"])
    state_dict = {k: v.detach().cpu().clone() for k, v in ckpt["model"].items() if k.startswith(INFERENCE_PREFIXES)}
    if not any(k.startswith("backbone.") for k in state_dict):
        raise ValueError(f"{train_ckpt}: model state_dict has no 'backbone.' keys")
    if cfg.data.aug.norm not in NORM:
        raise ValueError(f"unknown data.aug.norm {cfg.data.aug.norm!r}; expected one of {sorted(NORM)}")
    mean, std = NORM[cfg.data.aug.norm]
    config = {
        "format": INFER_FORMAT,
        "model": config_to_dict(cfg)["model"],
        "num_cams": int(ckpt["num_cams"]),
        "feat": cfg.eval.feat,
        "preprocess": {
            "height": cfg.data.height,
            "width": cfg.data.width,
            "channel_order": CHANNEL_ORDER,
            "resize": RESIZE_MODE,
            "mean": [float(v) for v in mean],
            "std": [float(v) for v in std],
        },
        "final_metrics": final_metrics,
    }

    probe = CGCLIPInference(
        config["model"],
        config["num_cams"],
        config["feat"],
        config["preprocess"],
        sie_mode="skip" if cfg.model.sie else "error",
    )
    probe.model.load_state_dict(state_dict, strict=True)
    probe.eval()
    dim = int(probe(torch.zeros(1, 3, cfg.data.height, cfg.data.width)).shape[1])
    if dim != probe.dim:
        raise RuntimeError(f"dummy forward gave dim {dim}, expected {probe.dim} for feat {config['feat']!r}")
    config["dim"] = dim
    save_inference_model(state_dict, config, out_dir)
    return config


def save_inference_model(state_dict: dict[str, torch.Tensor], config: dict, out_dir: str) -> None:
    """Write `model.safetensors` and `config.json` into `out_dir`, each file atomically."""

    os.makedirs(out_dir, exist_ok=True)
    weights = os.path.join(out_dir, WEIGHTS_FILE)
    save_file({k: v.contiguous() for k, v in state_dict.items()}, weights + ".tmp")
    os.replace(weights + ".tmp", weights)
    path = os.path.join(out_dir, CONFIG_FILE)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)
