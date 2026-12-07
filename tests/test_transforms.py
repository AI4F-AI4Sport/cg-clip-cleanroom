import math
import random

import numpy as np
import pytest
import torch
from PIL import Image

from cgclip.data.transforms import (
    NORM,
    ZHONG_FILL,
    ClipHorizontalFlip,
    RandomErasingTFCLIP,
    RandomErasingZhong,
    RectScale,
    ToNormalizedTensor,
    build_test_transform,
    build_train_transform,
)

H, W = 32, 16


def _gradient_clip(t=4, h=H, w=W):
    """Frames with a left->right gradient (flip-detectable) and a per-frame offset."""

    clip = []
    for k in range(t):
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
        arr[:, :, 1] = 10 * k
        clip.append(Image.fromarray(arr))
    return clip


def _constant(h=H, w=W, value=(1, 2, 3)):
    return Image.fromarray(np.full((h, w, 3), value, dtype=np.uint8))


def test_rect_scale():
    clip = [_constant(h=50, w=20), _constant()]
    out = RectScale(H, W)(clip)
    assert [img.size for img in out] == [(W, H), (W, H)]
    assert out[1] is clip[1]


def test_flip_identical_across_frames():
    flip = ClipHorizontalFlip(0.5)
    random.seed(0)
    flipped_counts = []
    for _ in range(40):
        clip = _gradient_clip()
        out = flip(clip)
        states = [np.asarray(o)[0, 0, 0] > np.asarray(o)[0, -1, 0] for o in out]
        assert len(set(states)) == 1
        for o, c in zip(out, clip):
            ref = np.asarray(c)[:, ::-1] if states[0] else np.asarray(c)
            assert np.array_equal(np.asarray(o), ref)
        flipped_counts.append(states[0])
    assert 0 < sum(flipped_counts) < 40


def _changed_rect(before, after):
    diff = np.any(np.asarray(before) != np.asarray(after), axis=2)
    ys, xs = np.nonzero(diff)
    return diff, ys, xs


def test_tfclip_erasing_rectangle_and_area():
    eraser = RandomErasingTFCLIP(p=1.0)
    random.seed(1)
    for _ in range(200):
        img = _constant()
        out = eraser.erase(img)
        diff, ys, xs = _changed_rect(img, out)
        count = int(diff.sum())
        assert count > 0
        eh, ew = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        assert count == eh * ew  # one filled rectangle, fully inside the image
        assert eh < H and ew < W
        slack = 0.5 * (eh + ew) + 0.25  # rounding of eh / ew
        assert 0.02 * H * W - slack <= count <= 0.2 * H * W + slack
        assert np.asarray(img).sum() == np.full((H, W, 3), (1, 2, 3)).sum()  # source untouched


def test_tfclip_erasing_position_is_x1_y1():
    eraser = RandomErasingTFCLIP(p=1.0)
    for seed in range(30):
        random.seed(seed)
        state = random.getstate()
        out = eraser.erase(_constant())
        random.setstate(state)
        random.random()  # the p-coin
        while True:
            area = H * W * random.uniform(0.02, 0.2)
            aspect = random.uniform(0.3, 1 / 0.3)
            eh, ew = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
            if eh < H and ew < W:
                break
        y1, x1 = random.randint(0, H - eh), random.randint(0, W - ew)
        colour = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        arr = np.asarray(out)
        assert np.all(arr[y1 : y1 + eh, x1 : x1 + ew] == colour)
        mask = np.ones((H, W), dtype=bool)
        mask[y1 : y1 + eh, x1 : x1 + ew] = False
        assert np.all(arr[mask] == (1, 2, 3))


def test_tfclip_erasing_per_frame_and_probability():
    random.seed(3)
    eraser = RandomErasingTFCLIP(p=0.5)
    erased = []
    for _ in range(100):
        clip = [_constant() for _ in range(4)]
        out = eraser(clip)
        erased.append([bool(np.any(np.asarray(a) != np.asarray(b))) for a, b in zip(clip, out)])
    flat = [e for row in erased for e in row]
    assert 0.35 < sum(flat) / len(flat) < 0.65
    assert any(len(set(row)) == 2 for row in erased)  # frames are erased independently
    assert RandomErasingTFCLIP(p=0.0)([_constant()])[0].tobytes() == _constant().tobytes()


def test_zhong_erasing_fill():
    random.seed(4)
    frames = torch.full((3, 3, H, W), 5.0)
    out = RandomErasingZhong(p=1.0)(frames.clone())
    for t in range(3):
        mask = (out[t] != 5.0).any(dim=0)
        ys, xs = torch.nonzero(mask, as_tuple=True)
        assert mask.sum() == (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
        region = out[t][:, mask]
        assert torch.allclose(region, torch.tensor(ZHONG_FILL).view(3, 1).expand_as(region))


def test_normalisation_of_constant_image():
    out = ToNormalizedTensor(*NORM["imagenet"])([_constant(value=(128, 64, 255))])
    assert out.shape == (1, 3, H, W) and out.dtype == torch.float32
    mean, std = NORM["imagenet"]
    for c, v in enumerate((128, 64, 255)):
        assert torch.allclose(out[0, c], torch.full((H, W), (v / 255 - mean[c]) / std[c]), atol=1e-6)


def test_non_rgb_frame_raises():
    with pytest.raises(ValueError, match="mode 'L'"):
        ToNormalizedTensor(*NORM["clip"])([Image.new("L", (W, H))])


@pytest.mark.parametrize("variant", ["tfclip_fixed", "zhong"])
def test_built_transforms_shape_dtype(tiny_cfg, variant):
    cfg = tiny_cfg(overrides=[f"data.aug.erasing_variant={variant}"])
    clip = [_constant(h=60, w=30) for _ in range(5)]
    random.seed(0)
    train = build_train_transform(cfg)(clip)
    test = build_test_transform(cfg)(clip)
    for out in (train, test):
        assert out.shape == (5, 3, cfg.data.height, cfg.data.width) and out.dtype == torch.float32
    mean, std = NORM["imagenet"]
    assert torch.allclose(test[:, 0], torch.full_like(test[:, 0], (1 / 255 - mean[0]) / std[0]), atol=1e-6)


def test_clip_norm_option(tiny_cfg):
    cfg = tiny_cfg(overrides=["data.aug.norm=clip"])
    out = build_test_transform(cfg)([_constant(value=(0, 0, 0))])
    mean, std = NORM["clip"]
    assert torch.allclose(out[0, :, 0, 0], torch.tensor([-m / s for m, s in zip(mean, std)]), atol=1e-6)
