"""GPU: our CLIP towers + tokenizer vs the OpenAI TorchScript model and the vendored TF-CLIP tokenizer. Run with
`pytest -m gpu tests/gpu/test_clip_equivalence.py`."""

from __future__ import annotations

import importlib.util
import os
import random

import pytest
import torch
import torch.nn.functional as F

from cgclip.clip.load import build_text, build_visual, load_openai_state_dict
from cgclip.clip.tokenizer import get_tokenizer, tokenize
from cgclip.config import ClipConfig

pytestmark = pytest.mark.gpu

WORDS = (
    "a man woman person player dancer wearing red blue green white black yellow shirt t-shirt jersey jacket "
    "shorts jeans trousers skirt dress shoes sneakers socks hat cap bag backpack holding walking running "
    "standing number 7 10 23 long short hair glasses on the with and of in front behind left right "
    "striped dark light grey brown orange pink purple sleeve sleeveless logo"
).split()
SPECIALS = (
    "café",
    "naïve",
    "東京",
    "Müller",
    "😀",
    "&amp;",
    "it's",
    "they're",
    "I'll",
    "we've",
    "3.14",
    "#10",
    "T-shirt,",
    "(white)",
    "!!",
    "--",
    "\n",
    "\t",
    "  ",
)


def _cuda() -> torch.device:
    assert torch.cuda.is_available(), "GPU test needs CUDA"
    return torch.device("cuda")


def _strings(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    out = [
        "",
        "a photo of a cat",
        "The person's ID is 17.",
        "A man is wearing a red T-shirt, blue jeans and white sneakers.",
    ]
    while len(out) < n:
        k = rng.randint(1, 90)
        out.append(" ".join(rng.choice(SPECIALS) if rng.random() < 0.1 else rng.choice(WORDS) for _ in range(k)))
    return out


def _jit_model(cfg: ClipConfig, device: torch.device) -> torch.jit.ScriptModule:
    path = os.path.expanduser(cfg.weights_path)
    load_openai_state_dict(path, cfg.weights_sha256)  # verifies the file and its sha256 before we trust it
    return torch.jit.load(path, map_location=device).eval()


def test_visual_matches_openai_jit_at_224():
    device = _cuda()
    cfg = ClipConfig()
    visual = build_visual(cfg, 224, 224).to(device).eval()
    assert visual.positional_embedding.shape == (197, 768)
    jit = _jit_model(cfg, device)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(32, 3, 224, 224, generator=gen).to(device)
    with torch.no_grad():
        ours = visual(x).tokens_proj[:, 0].float()
        ref = jit.encode_image(x.half()).float()
    cos = F.cosine_similarity(ours, ref, dim=1)
    print(f"image cos min {cos.min().item():.6f} mean {cos.mean().item():.6f}")
    assert bool((cos > 0.999).all()), cos


def test_text_matches_openai_jit():
    device = _cuda()
    cfg = ClipConfig()
    text = build_text(cfg).to(device).eval()
    jit = _jit_model(cfg, device)
    tokens = tokenize(_strings(64, seed=1)).to(device)
    with torch.no_grad():
        _, ours = text(tokens)
        ref = jit.encode_text(tokens).float()
    cos = F.cosine_similarity(ours.float(), ref, dim=1)
    print(f"text cos min {cos.min().item():.6f} mean {cos.mean().item():.6f}")
    assert bool((cos > 0.999).all()), cos


def test_tokenizer_matches_openai_reference():
    """CGCLIP_REFERENCE_TOKENIZER = clip/simple_tokenizer.py of a github.com/openai/CLIP checkout."""

    path = os.environ.get("CGCLIP_REFERENCE_TOKENIZER", "")
    assert os.path.isfile(path), (
        f"set CGCLIP_REFERENCE_TOKENIZER to openai/CLIP's clip/simple_tokenizer.py (got {path!r})"
    )
    spec = importlib.util.spec_from_file_location("reference_simple_tokenizer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = module.SimpleTokenizer()
    ours = get_tokenizer()
    strings = _strings(200, seed=2)
    mismatches = [s for s in strings if ours.encode(s) != reference.encode(s)]
    assert not mismatches, mismatches[:5]
