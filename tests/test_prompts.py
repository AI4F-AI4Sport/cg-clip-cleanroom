"""Captioning prompt templates."""

from __future__ import annotations

import pytest

from cgclip.captions import prompts

PAPER_INSTRUCTION = (
    "Write a description about the overall appearance of the person in the image, including the "
    "attributes: clothes, shoes, hairstyle, gender, belongings."
)
PAPER_EXAMPLES = (
    "• A man is wearing a white short-sleeved T-shirt and black long pants. His shoes are gray and he has short hair.",
    "• A woman with long black hair is dressed in a pink short-sleeved shirt and short navy blue pants. She is wearing "
    "pink sandals.",
)
FINAL_LINE = "Answer with one or two sentences in the same style about the main person only."


def test_chat_templates():
    assert prompts.PHI4_IMAGE_TEMPLATE == "<|user|><|image_1|>{prompt}<|end|><|assistant|>"
    assert prompts.PHI4_TEXT_TEMPLATE == "<|user|>{prompt}<|end|><|assistant|>"
    assert prompts.ID_TEXT_TEMPLATE == "The person's ID is {id}."


def test_prompt_ids():
    assert sorted(prompts.CAPTION_PROMPTS) == ["dance-v1", "dance-v2", "pedestrian-v1", "sports-v1", "sports-v2"]


def test_v2_prompts_carry_no_example_sentences():
    """v2 exists because Phi-4 copied v1's concrete example sentences; it must not contain any of them."""

    v1_sentences = [
        line[2:]
        for pid in ("dance-v1", "sports-v1")
        for line in prompts.CAPTION_PROMPTS[pid].split("\n")
        if line.startswith("• ")
    ]
    assert v1_sentences
    for pid in ("dance-v2", "sports-v2"):
        text = prompts.CAPTION_PROMPTS[pid]
        assert "(Output Examples)" not in text
        assert not any(sentence in text for sentence in v1_sentences)


def test_pedestrian_prompt_is_paper_text_plus_final_line():
    expected = "\n".join([PAPER_INSTRUCTION, "(Output Examples)", *PAPER_EXAMPLES, FINAL_LINE])
    assert prompts.CAPTION_PROMPTS["pedestrian-v1"] == expected


@pytest.mark.parametrize("prompt_id", ["sports-v1", "dance-v1"])
def test_other_prompts_share_structure(prompt_id):
    lines = prompts.CAPTION_PROMPTS[prompt_id].split("\n")
    assert lines[0].startswith("Write a description about the overall appearance of the ")
    assert lines[1] == "(Output Examples)"
    assert all(line.startswith("• ") for line in lines[2:-1]) and len(lines) == 5
    assert lines[-1] == FINAL_LINE
    assert "{" not in prompts.CAPTION_PROMPTS[prompt_id]


def test_sports_and_dance_examples_are_table_s2_verbatim():
    assert (
        "• A female basketball player is wearing a blue uniform with the number 3. She has a ponytail."
        in prompts.CAPTION_PROMPTS["sports-v1"]
    )
    assert (
        "• A man soccer player, in a white uniform with the number 32, also has black shoes."
        in prompts.CAPTION_PROMPTS["sports-v1"]
    )
    assert (
        "sport, gender, uniform colour, jersey number, shoes, socks, hairstyle." in prompts.CAPTION_PROMPTS["sports-v1"]
    )
    assert "gender, top, bottom, socks, shoes, hairstyle, accessories." in prompts.CAPTION_PROMPTS["dance-v1"]
    assert "her hair is styled in a half-updo." in prompts.CAPTION_PROMPTS["dance-v1"]


def test_caption_request():
    req = prompts.caption_request("pedestrian-v1")
    assert req.startswith("<|user|><|image_1|>Write a description")
    assert req.endswith(FINAL_LINE + "<|end|><|assistant|>")
    with pytest.raises(KeyError, match="pedestrian-v2"):
        prompts.caption_request("pedestrian-v2")


def test_paraphrase_prompt_and_request():
    assert prompts.PARAPHRASE_PROMPT.count("{caption}") == 1
    assert prompts.PARAPHRASE_PROMPT.endswith("Input: {caption}\nOutput:")
    req = prompts.paraphrase_request("A man in a {red} shirt.")
    assert req.startswith("<|user|>Rewrite the following description")
    assert "<|image_1|>" not in req
    assert req.endswith("Input: A man in a {red} shirt.\nOutput:<|end|><|assistant|>")


def test_id_text_is_one_based():
    assert prompts.id_text(0) == "The person's ID is 1."
    assert prompts.id_text(624) == "The person's ID is 625."
    with pytest.raises(ValueError, match="-1"):
        prompts.id_text(-1)
