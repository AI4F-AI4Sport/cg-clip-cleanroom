"""Clip transforms. A clip is a list of PIL RGB images; the composed transforms return a float32 tensor
(T, 3, H, W). All randomness comes from the python `random` module (seeded per DataLoader worker)."""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image

from cgclip.config import Config

NORM = {
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    "clip": ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
}
ZHONG_FILL = (0.4914, 0.4822, 0.4465)

Clip = list[Image.Image]


class RectScale:
    """PIL bilinear resize of every frame to (h, w) when its size differs (no pad, no crop)."""

    def __init__(self, height: int, width: int) -> None:
        self.height = height
        self.width = width

    def __call__(self, clip: Clip) -> Clip:
        size = (self.width, self.height)
        return [img if img.size == size else img.resize(size, Image.Resampling.BILINEAR) for img in clip]


class ClipHorizontalFlip:
    """One coin per clip: either every frame is mirrored or none."""

    def __init__(self, p: float) -> None:
        self.p = p

    def __call__(self, clip: Clip) -> Clip:
        if random.random() < self.p:
            return [img.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for img in clip]
        return clip


class RandomErasingTFCLIP:
    """TF-CLIP eraser (variant `tfclip_fixed`), per frame independently with probability p: up to 100 attempts of
    area = H*W*U(sl, sh), aspect = U(r1, 1/r1), eh = round(sqrt(area*aspect)), ew = round(sqrt(area/aspect)); the
    first attempt with eh < H and ew < W fills the rectangle with top-left (x1, y1) = (randint(0, W-ew),
    randint(0, H-eh)) (y1 drawn first) with one random RGB colour. TF-CLIP pasted at a wrong position; here the
    rectangle is placed at (x1, y1)."""

    def __init__(self, p: float = 0.5, sl: float = 0.02, sh: float = 0.2, r1: float = 0.3) -> None:
        self.p = p
        self.sl = sl
        self.sh = sh
        self.r1 = r1

    def erase(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        width, height = img.size
        for _ in range(100):
            area = height * width * random.uniform(self.sl, self.sh)
            aspect = random.uniform(self.r1, 1.0 / self.r1)
            eh = round(math.sqrt(area * aspect))
            ew = round(math.sqrt(area / aspect))
            if eh < height and ew < width:
                y1 = random.randint(0, height - eh)
                x1 = random.randint(0, width - ew)
                colour = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                out = img.copy()
                out.paste(colour, (x1, y1, x1 + ew, y1 + eh))
                return out
        return img

    def __call__(self, clip: Clip) -> Clip:
        return [self.erase(img) for img in clip]


class RandomErasingZhong:
    """Zhong et al. random erasing (torchreid semantics, variant `zhong`) on the normalised tensor (T, 3, H, W),
    per frame independently with probability p: up to 100 attempts of target area H*W*U(sl, sh), aspect U(r1, 1/r1),
    h = round(sqrt(area*aspect)), w = round(sqrt(area/aspect)); the first attempt with h < H and w < W sets the
    rectangle at (row randint(0, H-h), col randint(0, W-w)) to `fill` per channel."""

    def __init__(
        self, p: float = 0.5, sl: float = 0.02, sh: float = 0.4, r1: float = 0.3, fill: Sequence[float] = ZHONG_FILL
    ) -> None:
        self.p = p
        self.sl = sl
        self.sh = sh
        self.r1 = r1
        self.fill = torch.tensor(fill, dtype=torch.float32).view(3, 1, 1)

    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """(T, 3, H, W) -> (T, 3, H, W), modified in place and returned."""

        _, _, height, width = frames.shape
        for t in range(frames.shape[0]):
            if random.random() >= self.p:
                continue
            for _ in range(100):
                area = height * width * random.uniform(self.sl, self.sh)
                aspect = random.uniform(self.r1, 1.0 / self.r1)
                h = round(math.sqrt(area * aspect))
                w = round(math.sqrt(area / aspect))
                if h < height and w < width:
                    y1 = random.randint(0, height - h)
                    x1 = random.randint(0, width - w)
                    frames[t, :, y1 : y1 + h, x1 : x1 + w] = self.fill
                    break
        return frames


class ToNormalizedTensor:
    """List of PIL RGB frames -> float32 (T, 3, H, W), scaled to [0, 1] then (x - mean) / std per channel."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)

    def __call__(self, clip: Clip) -> torch.Tensor:
        for img in clip:
            if img.mode != "RGB":
                raise ValueError(f"expected RGB frames, got mode {img.mode!r}")
        arr = np.stack([np.asarray(img, dtype=np.uint8) for img in clip])  # (T, H, W, 3)
        frames = torch.from_numpy(arr).permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
        return (frames - self.mean) / self.std


class ClipTransform:
    """PIL clip stages -> ToNormalizedTensor -> tensor stages. Picklable (DataLoader workers)."""

    def __init__(
        self,
        pil_stages: Sequence[Callable[[Clip], Clip]],
        to_tensor: ToNormalizedTensor,
        tensor_stages: Sequence[Callable[[torch.Tensor], torch.Tensor]] = (),
    ) -> None:
        self.pil_stages = list(pil_stages)
        self.to_tensor = to_tensor
        self.tensor_stages = list(tensor_stages)

    def __call__(self, clip: Clip) -> torch.Tensor:
        """list of T PIL RGB images -> (T, 3, H, W) float32."""

        for stage in self.pil_stages:
            clip = stage(clip)
        frames = self.to_tensor(clip)
        for stage in self.tensor_stages:
            frames = stage(frames)
        return frames


def _to_tensor(cfg: Config) -> ToNormalizedTensor:
    if cfg.data.aug.norm not in NORM:
        raise ValueError(f"unknown aug.norm {cfg.data.aug.norm!r}; expected one of {sorted(NORM)}")
    mean, std = NORM[cfg.data.aug.norm]
    return ToNormalizedTensor(mean, std)


def build_train_transform(cfg: Config) -> ClipTransform:
    """RectScale -> ClipHorizontalFlip -> (tfclip erasing) -> ToTensor -> Normalize -> (zhong erasing)."""

    aug = cfg.data.aug
    pil_stages: list[Callable[[Clip], Clip]] = [
        RectScale(cfg.data.height, cfg.data.width),
        ClipHorizontalFlip(aug.flip_p),
    ]
    tensor_stages: list[Callable[[torch.Tensor], torch.Tensor]] = []
    if aug.erasing_variant == "tfclip_fixed":
        pil_stages.append(RandomErasingTFCLIP(p=aug.erasing_p))
    elif aug.erasing_variant == "zhong":
        tensor_stages.append(RandomErasingZhong(p=aug.erasing_p))
    else:
        raise ValueError(f"unknown aug.erasing_variant {aug.erasing_variant!r}; expected tfclip_fixed or zhong")
    return ClipTransform(pil_stages, _to_tensor(cfg), tensor_stages)


def build_test_transform(cfg: Config) -> ClipTransform:
    """RectScale -> ToTensor -> Normalize."""

    return ClipTransform([RectScale(cfg.data.height, cfg.data.width)], _to_tensor(cfg))
