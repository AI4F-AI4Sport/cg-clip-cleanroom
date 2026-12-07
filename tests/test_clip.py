"""CLIP towers, OpenAI weight loading and tokenizer."""

from __future__ import annotations

import dataclasses
import hashlib
import os

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from cgclip.clip.load import (
    OPENAI_VITB16_URL,
    build_text,
    build_visual,
    grid_size,
    load_openai_state_dict,
    resize_pos_embed,
)
from cgclip.clip.model import LayerNorm, TextTransformer, Transformer, VisionTransformer
from cgclip.clip.tokenizer import BPE_PATH, EOT, SOT, SimpleTokenizer, get_tokenizer, tokenize, tokenize_with_suffix
from cgclip.config import ClipConfig

BPE_SHA256_EXPECTED = "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
BLOCK_SUFFIXES = (
    "attn.in_proj_weight",
    "attn.in_proj_bias",
    "attn.out_proj.weight",
    "attn.out_proj.bias",
    "ln_1.weight",
    "ln_1.bias",
    "mlp.c_fc.weight",
    "mlp.c_fc.bias",
    "mlp.c_proj.weight",
    "mlp.c_proj.bias",
    "ln_2.weight",
    "ln_2.bias",
)
OPENAI_VISUAL_KEYS = {
    "visual.conv1.weight",
    "visual.class_embedding",
    "visual.positional_embedding",
    "visual.ln_pre.weight",
    "visual.ln_pre.bias",
    "visual.ln_post.weight",
    "visual.ln_post.bias",
    "visual.proj",
} | {f"visual.transformer.resblocks.{i}.{s}" for i in range(12) for s in BLOCK_SUFFIXES}
OPENAI_TEXT_KEYS = {
    "token_embedding.weight",
    "positional_embedding",
    "ln_final.weight",
    "ln_final.bias",
    "text_projection",
} | {f"transformer.resblocks.{i}.{s}" for i in range(12) for s in BLOCK_SUFFIXES}

TINY = ClipConfig(
    random_init=True,
    weights_path=None,
    weights_sha256=None,
    vision_width=32,
    vision_layers=2,
    vision_heads=2,
    patch_size=8,
    stride_size=8,
    embed_dim=16,
    text_width=16,
    text_layers=1,
    text_heads=2,
)


def test_openai_key_counts_are_the_real_ones():
    assert len(OPENAI_VISUAL_KEYS) == 152
    assert len(OPENAI_TEXT_KEYS) == 149


def test_full_size_state_dict_keys_match_openai():
    with torch.device("meta"):
        visual = VisionTransformer(14, 14, 16, 16, 768, 12, 12, 512)
        text = TextTransformer(77, 49408, 512, 12, 8, 512)
    visual_keys = {f"visual.{k}" for k in visual.state_dict()}
    assert visual_keys == OPENAI_VISUAL_KEYS
    assert set(text.state_dict()) == OPENAI_TEXT_KEYS
    assert visual.state_dict()["positional_embedding"].shape == (197, 768)
    assert text.state_dict()["positional_embedding"].shape == (77, 512)


def test_grid_size():
    assert grid_size(256, 128, 16, 16) == (16, 8)
    assert grid_size(224, 224, 16, 16) == (14, 14)
    assert grid_size(32, 16, 8, 8) == (4, 2)
    assert grid_size(256, 128, 16, 12) == (21, 10)
    with pytest.raises(ValueError, match="smaller than the patch"):
        grid_size(8, 16, 16, 16)


def test_resize_pos_embed_equals_manual_interpolate():
    gen = torch.Generator().manual_seed(0)
    posemb = torch.randn(197, 24, generator=gen)
    out = resize_pos_embed(posemb, 16, 8)
    grid = posemb[1:].reshape(14, 14, 24).permute(2, 0, 1)[None]
    manual = F.interpolate(grid, size=(16, 8), mode="bilinear", align_corners=False)[0]
    manual = manual.permute(1, 2, 0).reshape(128, 24)
    assert out.shape == (129, 24)
    assert torch.equal(out[0], posemb[0])
    torch.testing.assert_close(out[1:], manual, rtol=0, atol=0)
    assert torch.equal(resize_pos_embed(posemb, 14, 14), posemb)


def test_resize_pos_embed_rejects_non_square():
    with pytest.raises(ValueError, match="not a perfect square"):
        resize_pos_embed(torch.zeros(130, 8), 4, 4)


def test_tiny_visual_shapes():
    visual = build_visual(TINY, 32, 16)
    assert (visual.h_grid, visual.w_grid, visual.num_tokens) == (4, 2, 9)
    out = visual(torch.randn(3, 3, 32, 16))
    assert out.tokens.shape == (3, 9, 32)
    assert out.tokens_proj.shape == (3, 9, 16)
    torch.testing.assert_close(out.tokens_proj, out.tokens @ visual.proj)


def test_visual_tokens_are_ln_post_of_all_tokens():
    visual = build_visual(TINY, 32, 16).eval()
    captured = {}
    visual.ln_post.register_forward_hook(lambda m, inp, out: captured.update(inp=inp[0]))
    out = visual(torch.randn(2, 3, 32, 16))
    assert captured["inp"].shape == (2, 9, 32)
    torch.testing.assert_close(
        out.tokens, F.layer_norm(captured["inp"], (32,), visual.ln_post.weight, visual.ln_post.bias, 1e-5)
    )


def test_visual_rejects_wrong_input_size():
    visual = build_visual(TINY, 32, 16)
    with pytest.raises(ValueError, match=r"grid \(4, 4\).*built for grid \(4, 2\)"):
        visual(torch.randn(1, 3, 32, 32))


def test_visual_cls_offset_shape_checked():
    visual = build_visual(TINY, 32, 16)
    with pytest.raises(ValueError, match="cls_offset"):
        visual(torch.randn(2, 3, 32, 16), cls_offset=torch.zeros(2, 31))


def test_stride_smaller_than_patch():
    cfg = dataclasses.replace(TINY, stride_size=4)
    visual = build_visual(cfg, 32, 16)
    assert (visual.h_grid, visual.w_grid) == (7, 3)
    assert visual(torch.randn(1, 3, 32, 16)).tokens.shape == (1, 22, 32)


def test_tiny_text_shapes_and_eos_gather():
    text = build_text(TINY).eval()
    tokens = tokenize(["a photo of a cat", "a man in a red shirt walking down the street"])
    eos, eos_proj = text(tokens)
    assert eos.shape == (2, 16) and eos_proj.shape == (2, 16)
    torch.testing.assert_close(eos_proj, eos @ text.text_projection)
    captured = {}
    text.ln_final.register_forward_hook(lambda m, inp, out: captured.update(out=out))
    text(tokens)
    eot_pos = (tokens == EOT).int().argmax(dim=1)
    torch.testing.assert_close(eos, captured["out"][torch.arange(2), eot_pos])


def test_text_is_causal():
    text = build_text(TINY).eval()
    tokens = tokenize(["a photo of a cat"])
    changed = tokens.clone()
    changed[0, 10:] = 1234
    eos, _ = text(tokens)
    eos2, _ = text(changed)
    torch.testing.assert_close(eos, eos2)


def test_text_rejects_bad_tokens():
    text = build_text(TINY)
    with pytest.raises(ValueError, match=r"shape \(N, 77\)"):
        text(torch.zeros(2, 76, dtype=torch.long))
    with pytest.raises(ValueError, match="int64"):
        text(torch.zeros(2, 77, dtype=torch.int32))


def test_layernorm_casts_back_to_input_dtype():
    ln = LayerNorm(8)
    x = torch.randn(4, 8).to(torch.bfloat16)
    out = ln(x)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, F.layer_norm(x.float(), (8,)).to(torch.bfloat16))


def test_grad_checkpointing_matches_plain():
    torch.manual_seed(0)
    plain = Transformer(16, 2, 2)
    ckpt = Transformer(16, 2, 2, grad_checkpointing=True)
    ckpt.load_state_dict(plain.state_dict())
    x = torch.randn(5, 3, 16, requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    plain(x).square().sum().backward()
    ckpt(x2).square().sum().backward()
    torch.testing.assert_close(x.grad, x2.grad)
    for (n, p), (_, q) in zip(plain.named_parameters(), ckpt.named_parameters()):
        torch.testing.assert_close(p.grad, q.grad, msg=n)


def test_random_init_inconsistent_with_weights_path_raises():
    with pytest.raises(ValueError, match="random_init"):
        build_visual(dataclasses.replace(TINY, weights_path="/x.pt"), 32, 16)
    with pytest.raises(ValueError, match="random_init"):
        build_text(dataclasses.replace(TINY, random_init=False))


# ---------------------------------------------------------------- OpenAI archive loading (fake tiny TorchScript file)


class _FakeOpenAIClip(nn.Module):
    """Tiny module whose state dict has the OpenAI CLIP key layout (visual.*, top-level text keys, logit_scale,
    metadata scalars); saved as a TorchScript archive like the real ViT-B-16.pt (weights in fp16)."""

    def __init__(self, with_metadata: bool = True) -> None:
        super().__init__()
        self.visual = VisionTransformer(4, 4, 8, 8, 32, 2, 2, 16)
        text = TextTransformer(77, 49408, 16, 1, 2, 16)
        self.transformer = Transformer(16, 1, 2)
        self.token_embedding = text.token_embedding
        self.positional_embedding = text.positional_embedding
        self.ln_final = text.ln_final
        self.text_projection = text.text_projection
        self.logit_scale = nn.Parameter(torch.tensor(4.6052))
        if with_metadata:
            for key, value in (("input_resolution", 32), ("context_length", 77), ("vocab_size", 49408)):
                self.register_buffer(key, torch.tensor(value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.logit_scale


def _save_fake_archive(path: str, with_metadata: bool = True) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    fake = _FakeOpenAIClip(with_metadata)
    for name, p in fake.named_parameters():
        if name != "logit_scale":
            p.data = p.data.half()
    torch.jit.trace(fake, torch.ones(2)).save(path)
    return {k: v.clone() for k, v in fake.state_dict().items()}


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _fake_cfg(path: str, sha: str) -> ClipConfig:
    return dataclasses.replace(TINY, random_init=False, weights_path=path, weights_sha256=sha)


def test_load_openai_state_dict_missing_file_mentions_url(tmp_path):
    with pytest.raises(FileNotFoundError) as err:
        load_openai_state_dict(str(tmp_path / "ViT-B-16.pt"), None)
    assert OPENAI_VITB16_URL in str(err.value)
    assert "curl" in str(err.value)


def test_load_openai_state_dict_sha_mismatch(tmp_path):
    path = str(tmp_path / "fake.pt")
    _save_fake_archive(path)
    with pytest.raises(ValueError, match="sha256"):
        load_openai_state_dict(path, "0" * 64)


def test_load_openai_state_dict_casts_and_drops_metadata(tmp_path):
    path = str(tmp_path / "fake.pt")
    ref = _save_fake_archive(path)
    sd = load_openai_state_dict(path, _sha256(path))
    assert set(sd) == set(ref) - {"input_resolution", "context_length", "vocab_size"}
    assert all(v.dtype == torch.float32 for v in sd.values())
    torch.testing.assert_close(sd["visual.proj"], ref["visual.proj"].float())


def test_load_openai_state_dict_requires_metadata(tmp_path):
    path = str(tmp_path / "fake.pt")
    _save_fake_archive(path, with_metadata=False)
    with pytest.raises(ValueError, match="metadata keys"):
        load_openai_state_dict(path, None)


def test_build_visual_from_archive_resizes_pos_embed(tmp_path):
    path = str(tmp_path / "fake.pt")
    ref = _save_fake_archive(path)
    visual = build_visual(_fake_cfg(path, _sha256(path)), 32, 16)
    sd = visual.state_dict()
    assert sd["positional_embedding"].shape == (9, 32)
    torch.testing.assert_close(
        sd["positional_embedding"], resize_pos_embed(ref["visual.positional_embedding"].float(), 4, 2)
    )
    for key, value in sd.items():
        assert value.dtype == torch.float32
        if key != "positional_embedding":
            torch.testing.assert_close(value, ref[f"visual.{key}"].float(), rtol=0, atol=0, msg=key)


def test_build_visual_from_archive_without_resize(tmp_path):
    path = str(tmp_path / "fake.pt")
    ref = _save_fake_archive(path)
    visual = build_visual(_fake_cfg(path, None), 32, 32)
    torch.testing.assert_close(visual.positional_embedding.data, ref["visual.positional_embedding"].float())


def test_build_text_from_archive(tmp_path):
    path = str(tmp_path / "fake.pt")
    ref = _save_fake_archive(path)
    text = build_text(_fake_cfg(path, _sha256(path)))
    for key, value in text.state_dict().items():
        assert value.dtype == torch.float32
        torch.testing.assert_close(value, ref[key].float(), rtol=0, atol=0, msg=key)


def test_build_visual_rejects_mismatched_architecture(tmp_path):
    path = str(tmp_path / "fake.pt")
    _save_fake_archive(path)
    with pytest.raises(RuntimeError, match="size mismatch"):
        build_visual(dataclasses.replace(_fake_cfg(path, None), vision_width=64), 32, 16)


# ------------------------------------------------------------------------------------------------------- tokenizer


def test_vendored_bpe_file():
    assert os.path.getsize(BPE_PATH) == 1_356_917
    assert _sha256(BPE_PATH) == BPE_SHA256_EXPECTED


def test_tokenizer_rejects_wrong_vocab_file(tmp_path):
    bad = tmp_path / "bpe.txt.gz"
    bad.write_bytes(b"not the vocab")
    with pytest.raises(ValueError, match="sha256"):
        SimpleTokenizer(str(bad))


def test_special_ids():
    tok = get_tokenizer()
    assert (SOT, EOT) == (49406, 49407)
    assert tok.encoder["<|startoftext|>"] == SOT and tok.encoder["<|endoftext|>"] == EOT
    assert len(tok.encoder) == 49408


def test_encode_known_ids_and_decode():
    tok = get_tokenizer()
    # Reference ids produced by OpenAI clip/simple_tokenizer.py on the same vocab.
    assert tok.encode("a photo of a cat") == [320, 1125, 539, 320, 2368]
    assert tok.encode("The person's ID is 17.") == [518, 2533, 568, 1014, 533, 272, 278, 269]
    assert tok.decode(tok.encode("A man is wearing a red T-shirt")) == "a man is wearing a red t - shirt "


def test_tokenize_shape_and_padding():
    out = tokenize(["a photo of a cat", ""])
    assert out.shape == (2, 77) and out.dtype == torch.long
    assert out[0, :7].tolist() == [SOT, 320, 1125, 539, 320, 2368, EOT]
    assert int(out[0, 7:].abs().sum()) == 0
    assert out[1, :2].tolist() == [SOT, EOT]


def test_tokenize_truncates_long_text():
    out = tokenize(["word " * 200])
    assert out[0, 0] == SOT and out[0, 76] == EOT
    assert bool((out[0] != 0).all())
    assert int((out[0] == EOT).sum()) == 1


def test_tokenize_rejects_single_string():
    with pytest.raises(TypeError, match="list of strings"):
        tokenize("a photo of a cat")


def test_tokenize_with_suffix_keeps_full_suffix():
    tok = get_tokenizer()
    caption = " ".join(["the man wears a blue jacket"] * 34)
    assert len(caption.split()) >= 200
    suffix = "The person's ID is 117."
    suf = tok.encode(suffix)
    out = tokenize_with_suffix(caption, suffix)
    assert out.shape == (77,)
    assert out[0] == SOT and out[76] == EOT
    assert out[76 - len(suf) : 76].tolist() == suf
    assert out[1 : 76 - len(suf)].tolist() == tok.encode(caption)[: 75 - len(suf)]


def test_tokenize_with_suffix_short_caption():
    tok = get_tokenizer()
    out = tokenize_with_suffix("a photo of a cat", "The person's ID is 1.")
    ids = [SOT] + tok.encode("a photo of a cat") + tok.encode("The person's ID is 1.") + [EOT]
    assert out[: len(ids)].tolist() == ids
    assert int(out[len(ids) :].abs().sum()) == 0


def test_tokenize_with_suffix_rejects_too_long_suffix():
    with pytest.raises(ValueError, match="suffix"):
        tokenize_with_suffix("a cat", "word " * 75)
