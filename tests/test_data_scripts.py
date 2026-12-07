"""Static checks of the dataset download scripts and the requirement pins."""

from __future__ import annotations

import os
import shlex

import pytest
from packaging.requirements import Requirement

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "scripts", "data")
REQ_DIR = os.path.join(REPO_ROOT, "requirements")
PATTERN_FLAGS = ("--include", "--exclude")


def _logical_lines(path: str) -> list[str]:
    """Shell lines with backslash continuations joined and comment lines dropped."""

    with open(path) as f:
        text = f.read().replace("\\\n", " ")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]


def _commands(script: str, program: str) -> list[list[str]]:
    """Tokenised commands in scripts/data/<script> whose executable basename is `program`."""

    found = []
    for line in _logical_lines(os.path.join(DATA_DIR, script)):
        tokens = shlex.split(line)
        if tokens and os.path.basename(tokens[0]) == program:
            found.append(tokens)
    return found


def _pattern_values(tokens: list[str], flag: str) -> list[str]:
    """Values of every `flag` occurrence; raises if one is followed by more than one non-flag token, which the
    typer-based `hf download` CLI reads as positional filenames (and then ignores --include altogether)."""

    values = []
    for i, token in enumerate(tokens):
        if token != flag:
            continue
        if i + 1 >= len(tokens) or tokens[i + 1].startswith("--"):
            raise AssertionError(f"{flag} without a value in {tokens}")
        if i + 2 < len(tokens) and not tokens[i + 2].startswith("--"):
            raise AssertionError(f"{flag} followed by several values in {tokens}; repeat the flag per pattern")
        values.append(tokens[i + 1])
    return values


@pytest.mark.parametrize("script", sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".sh")))
def test_hf_download_one_value_per_pattern_flag(script):
    for tokens in _commands(script, "hf"):
        for flag in PATTERN_FLAGS:
            _pattern_values(tokens, flag)


def test_pattern_flag_parser_rejects_multi_value_include():
    with pytest.raises(AssertionError, match="several values"):
        _pattern_values(shlex.split("hf download r --include a.zip b.zip --local-dir x"), "--include")


@pytest.mark.parametrize(
    "script,repo,includes",
    [
        ("download_dancetrack.sh", "noahcao/dancetrack", ["train1.zip", "train2.zip", "val.zip"]),
        ("download_sportsmot.sh", "MCG-NJU/SportsMOT", ["dataset/train.tar", "dataset/val.tar", "splits_txt/*"]),
    ],
)
def test_mot_downloads_request_every_archive(script, repo, includes):
    (tokens,) = _commands(script, "hf")
    assert tokens[1:3] == ["download", repo]
    assert _pattern_values(tokens, "--include") == includes


def test_sportsmot_extraction_drops_appledouble_entries():
    # The HF tars carry a macOS `._` twin per entry (img1/._000152.jpg); list_frame_images rejects such names.
    tars = [tokens for tokens in _commands("download_sportsmot.sh", "tar") if tokens[1] == "xf"]
    assert len(tars) == 1
    assert "--exclude=._*" in tars[0]


def _requirement(path: str, name: str) -> Requirement:
    matches = []
    for line in _logical_lines(path):
        if line.startswith("-"):
            continue
        req = Requirement(line)
        if req.name.replace("_", "-").lower() == name:
            matches.append(req)
    assert len(matches) == 1, f"{path}: expected one {name} requirement, got {matches}"
    return matches[0]


def test_caption_env_caps_transformers_below_5():
    # vLLM 0.10.1.1 reads tokenizer.all_special_tokens_extended, which transformers 5.x removed.
    spec = _requirement(os.path.join(REQ_DIR, "caption.txt"), "transformers").specifier
    assert spec.contains("4.55.4") and not spec.contains("4.54.1") and not spec.contains("5.0.0")


def test_train_env_hub_has_typer_hf_cli():
    spec = _requirement(os.path.join(REQ_DIR, "train.txt"), "huggingface-hub").specifier
    assert spec.contains("1.15.0") and spec.contains("2.1.1") and not spec.contains("0.36.0")
