"""Caption / paraphrase clean-up. Stdlib only (caption venv)."""

from __future__ import annotations

import re
from typing import Optional

MIN_WORDS = 4

_BLANK_LINE = re.compile(r"\n[ \t\r\f\v]*\n")
# One leading list marker per line: bullets (•, -, *) or numbering ("1.", "1)", "(1)").
_LIST_MARKER = re.compile(r"^[ \t]*(?:[•*\-]|\d+[.)]|\(\d+\))[ \t]*", re.MULTILINE)
_QUOTE_PAIRS = {'"': '"', "'": "'", "“": "”", "‘": "’", "«": "»"}
_OUTPUT_PREFIX = re.compile(r"^output:\s*", re.IGNORECASE)


def _strip_quotes(text: str) -> str:
    while len(text) >= 2 and _QUOTE_PAIRS.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    return text


def clean_caption(text: str) -> tuple[str, Optional[str]]:
    """-> (caption, error). Strip; cut at the first blank line; drop leading bullets / numbering (at the start of
    every remaining line); strip surrounding quote pairs; collapse whitespace. On error the caption is "" and the
    error names the reason and the offending text: fewer than 4 words, or a leftover "<|" chat token."""

    cleaned = _BLANK_LINE.split(text.strip(), maxsplit=1)[0]
    cleaned = _LIST_MARKER.sub("", cleaned)
    cleaned = _strip_quotes(" ".join(cleaned.split()))
    if "<|" in cleaned:
        return "", f"chat token '<|' in output: {cleaned!r}"
    num_words = len(cleaned.split())
    if num_words < MIN_WORDS:
        return "", f"too short ({num_words} words < {MIN_WORDS}): {cleaned!r}"
    return cleaned, None


def clean_paraphrase(text: str) -> tuple[str, Optional[str]]:
    """`clean_caption` after stripping a leading "Output:" (the paraphrase prompt ends with it) and cutting at the
    first chat-control token "<|": sampled text-only Phi-4 generations (T=0.8) often end the turn with a token other
    than the `<|end|>` stop string (`<|user|>`, `<|im_start|>`, `<|vq_…|>`) and then start an unrelated request —
    10% of our MARS paraphrases. Everything from that token on is not part of the answer."""

    answer = text.split("<|", 1)[0]
    return clean_caption(_OUTPUT_PREFIX.sub("", answer.strip(), count=1))
