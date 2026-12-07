"""Caption clean-up and caption statistics."""

from __future__ import annotations

import pytest

from cgclip.captions.postprocess import clean_caption, clean_paraphrase
from cgclip.captions.stats import caption_stats, stop_reasons

GOOD = "A man is wearing a red shirt."


@pytest.mark.parametrize(
    "raw, expected",
    [
        (GOOD, GOOD),
        (f"  {GOOD}  \n", GOOD),
        (f"• {GOOD}", GOOD),
        (f"- {GOOD}", GOOD),
        (f"* {GOOD}", GOOD),
        (f"1. {GOOD}", GOOD),
        (f"2) {GOOD}", GOOD),
        (f"(1) {GOOD}", GOOD),
        (f'"{GOOD}"', GOOD),
        (f"“{GOOD}”", GOOD),
        (f'• "{GOOD}"', GOOD),
        ("A man is wearing\n  a red   shirt.", GOOD),
        ("• A man is wearing a red shirt.\n• He has short hair.", "A man is wearing a red shirt. He has short hair."),
        (f"{GOOD}\n\nHere is another description of someone else.", GOOD),
        (f"{GOOD}\n   \nTrailing text.", GOOD),
        (f"\n\n{GOOD}", GOOD),  # strip runs before the blank-line cut
        ("A man is 30-years-old - tall.", "A man is 30-years-old - tall."),
    ],
)
def test_clean_caption_ok(raw, expected):
    assert clean_caption(raw) == (expected, None)


@pytest.mark.parametrize(
    "raw, reason",
    [
        ("", "too short (0 words"),
        ("   \n  ", "too short (0 words"),
        ("A man walking.", "too short (3 words"),
        ("• Red shirt", "too short (2 words"),
        ("A man is wearing a red shirt.<|end|>", "chat token"),
        ("<|assistant|>A man is wearing a red shirt.", "chat token"),
    ],
)
def test_clean_caption_errors(raw, reason):
    caption, error = clean_caption(raw)
    assert caption == ""
    assert error is not None and reason in error


def test_clean_paraphrase_strips_output_prefix():
    assert clean_paraphrase(f"Output: {GOOD}") == (GOOD, None)
    assert clean_paraphrase(f'  output:  "{GOOD}"') == (GOOD, None)
    assert clean_paraphrase(f"{GOOD}\n\nInput: something else entirely here") == (GOOD, None)
    assert clean_paraphrase("Output: too short")[1] is not None
    # Only a leading "Output:" is removed.
    assert clean_paraphrase(f"{GOOD} Output: x") == (f"{GOOD} Output: x", None)


def _rec(pid, caption, ok=True):
    return {"image": f"{pid}/{caption}", "pid": pid, "caption": caption if ok else "", "ok": ok}


def test_caption_stats_values():
    records = [
        _rec("a", "one two three four"),
        _rec("a", "one two three four"),
        _rec("a", "five six seven eight nine"),
        _rec("b", "one two three four"),
        _rec("c", "ten eleven twelve thirteen"),
        _rec("c", "x", ok=False),
    ]
    stats = caption_stats(records, lambda text: [0] * (80 if "nine" in text else len(text.split())))
    assert stats["count"] == 6 and stats["ok"] == 5
    assert stats["ok_rate"] == pytest.approx(5 / 6)
    assert stats["words_mean"] == pytest.approx((4 + 4 + 5 + 4 + 4) / 5)
    assert stats["tokens_over_75"] == 1
    assert stats["distinct_ratio"] == pytest.approx(3 / 5)
    assert stats["identities"] == 3
    # a and b share their most frequent caption; c does not.
    assert stats["shared_top_fraction"] == pytest.approx(2 / 3)
    reasons = stop_reasons(stats)
    assert len(reasons) == 2 and reasons[0].startswith("ok_rate") and reasons[1].startswith("shared_top_fraction")


def test_caption_stats_tie_break_and_clean_verdict():
    records = [_rec("a", "b caption is here"), _rec("a", "a caption is here"), _rec("b", "c caption is here")]
    stats = caption_stats(records, lambda text: [0] * 5)
    assert stats["shared_top_fraction"] == 0.0
    assert stop_reasons(stats) == []
    with pytest.raises(ValueError, match="no ok captions"):
        caption_stats([_rec("a", "x", ok=False)], lambda text: [])


def test_clean_paraphrase_cuts_at_runaway_chat_token():
    raw = (
        "A woman with long black hair wears a white dress and black shoes.<|user|>Recreate this detailed travel "
        "itinerary for a hypothetical person"
    )
    assert clean_paraphrase(raw) == ("A woman with long black hair wears a white dress and black shoes.", None)
    text, error = clean_paraphrase("<|im_start|>Think step-by-step about something else entirely")
    assert text == "" and "too short" in error


def test_clean_caption_still_rejects_chat_tokens():
    text, error = clean_caption("A man wears a red shirt and blue jeans.<|user|>next")
    assert text == "" and "chat token" in error
