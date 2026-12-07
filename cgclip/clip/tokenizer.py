# Adapted from OpenAI CLIP (MIT License), https://github.com/openai/CLIP
"""CLIP byte-level BPE tokenizer (port of OpenAI `simple_tokenizer.py`) and fixed-length tokenisation."""

from __future__ import annotations

import gzip
import hashlib
import html
import os
from functools import lru_cache

import ftfy
import regex as re
import torch

from cgclip.clip.load import BPE_SHA256

BPE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_simple_vocab_16e6.txt.gz")
SOT = 49406
EOT = 49407
NUM_MERGES = 49152 - 256 - 2


@lru_cache()
def bytes_to_unicode() -> dict[int, str]:
    """Reversible map from every utf-8 byte to a printable unicode character (avoids whitespace/control chars)."""

    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    """Set of adjacent symbol pairs in a word given as a tuple of symbols."""

    return set(zip(word[:-1], word[1:]))


def basic_clean(text: str) -> str:
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class SimpleTokenizer:
    """OpenAI CLIP BPE tokenizer over the vendored `bpe_simple_vocab_16e6.txt.gz` (sha256 checked on load)."""

    def __init__(self, bpe_path: str = BPE_PATH) -> None:
        with open(bpe_path, "rb") as f:
            raw = f.read()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != BPE_SHA256:
            raise ValueError(f"BPE vocab {bpe_path} has sha256 {digest}, expected {BPE_SHA256}")
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        merges = gzip.decompress(raw).decode("utf-8").split("\n")[1 : NUM_MERGES + 1]
        merges = [tuple(merge.split()) for merge in merges]
        vocab = list(self.byte_encoder.values())
        vocab = vocab + [v + "</w>" for v in vocab]
        vocab.extend("".join(merge) for merge in merges)
        vocab.extend(["<|startoftext|>", "<|endoftext|>"])
        self.encoder = dict(zip(vocab, range(len(vocab))))
        self.decoder = {v: k for k, v in self.encoder.items()}
        if self.encoder["<|startoftext|>"] != SOT or self.encoder["<|endoftext|>"] != EOT:
            raise ValueError(
                f"BPE vocab gives SOT={self.encoder['<|startoftext|>']} "
                f"EOT={self.encoder['<|endoftext|>']}, expected {SOT}/{EOT}"
            )
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = {"<|startoftext|>": "<|startoftext|>", "<|endoftext|>": "<|endoftext|>"}
        self.pat = re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""",
            re.IGNORECASE,
        )

    def bpe(self, token: str) -> str:
        """Apply BPE merges to one pre-token; returns space-separated symbols (last one carries '</w>')."""

        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = get_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = get_pairs(word)
        merged = " ".join(word)
        self.cache[token] = merged
        return merged

    def encode(self, text: str) -> list[int]:
        """Token ids of `text` (ftfy + html unescape, whitespace collapse, lowercase); no SOT/EOT."""

        bpe_tokens: list[int] = []
        text = whitespace_clean(basic_clean(text)).lower()
        for token in re.findall(self.pat, text):
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            bpe_tokens.extend(self.encoder[bpe_token] for bpe_token in self.bpe(token).split(" "))
        return bpe_tokens

    def decode(self, tokens: list[int]) -> str:
        text = "".join(self.decoder[token] for token in tokens)
        return bytearray([self.byte_decoder[c] for c in text]).decode("utf-8", errors="replace").replace("</w>", " ")


@lru_cache(maxsize=1)
def get_tokenizer() -> SimpleTokenizer:
    """Process-wide tokenizer over the vendored vocab."""

    return SimpleTokenizer()


def tokenize(texts: list[str], context_length: int = 77) -> torch.Tensor:
    """LongTensor (len(texts), context_length): [SOT] + ids[:context_length - 2] + [EOT], zero padded
    (always truncates; identical to OpenAI `clip.tokenize(..., truncate=True)`)."""

    if isinstance(texts, str):
        raise TypeError("tokenize expects a list of strings, got a single str")
    tok = get_tokenizer()
    result = torch.zeros(len(texts), context_length, dtype=torch.long)
    for i, text in enumerate(texts):
        ids = [SOT] + tok.encode(text)[: context_length - 2] + [EOT]
        result[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return result


def tokenize_with_suffix(caption: str, suffix: str, context_length: int = 77) -> torch.Tensor:
    """LongTensor (context_length,): [SOT] + caption ids (truncated to fit) + ALL suffix ids + [EOT], zero padded.
    Raises ValueError if the suffix alone leaves no room for at least one caption token."""

    tok = get_tokenizer()
    suf = tok.encode(suffix)
    if len(suf) > context_length - 3:
        raise ValueError(
            f"suffix {suffix!r} has {len(suf)} tokens; at most {context_length - 3} fit in "
            f"context_length={context_length}"
        )
    cap = tok.encode(caption)[: context_length - 2 - len(suf)]
    ids = [SOT] + cap + suf + [EOT]
    result = torch.zeros(context_length, dtype=torch.long)
    result[: len(ids)] = torch.tensor(ids, dtype=torch.long)
    return result
