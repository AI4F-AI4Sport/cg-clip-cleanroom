"""Phi-4-multimodal prompt templates and the ID-text sentence. Stdlib only (caption + training venvs)."""

from __future__ import annotations

PHI4_IMAGE_TEMPLATE = "<|user|><|image_1|>{prompt}<|end|><|assistant|>"
PHI4_TEXT_TEMPLATE = "<|user|>{prompt}<|end|><|assistant|>"
ID_TEXT_TEMPLATE = "The person's ID is {id}."  # {id} = label + 1 (1-based, Fig. S.2) (paper B.2)

_FINAL_LINE = "Answer with one or two sentences in the same style about the main person only."


def _few_shot(instruction: str, examples: tuple[str, str]) -> str:
    return "\n".join([instruction, "(Output Examples)", *(f"• {e}" for e in examples), _FINAL_LINE])


def _templated(instruction: str, attributes: str, template: str) -> str:
    return "\n".join(
        [
            f"{instruction} Cover these attributes: {attributes}.",
            f"(Output Format) {template}",
            "Describe only what is visible in this image. Leave out any attribute you cannot see clearly.",
            "Answer with one or two sentences about the main person only, without brackets.",
        ]
    )


_SPORTS_EXAMPLES = (
    "A female basketball player is wearing a blue uniform with the number 3. She has a ponytail.",
    "A man soccer player, in a white uniform with the number 32, also has black shoes.",
)

CAPTION_PROMPTS: dict[str, str] = {
    # Paper A.3 verbatim + one added final line.
    "pedestrian-v1": _few_shot(
        "Write a description about the overall appearance of the person in the image, including the attributes: "
        "clothes, shoes, hairstyle, gender, belongings.",
        (
            "A man is wearing a white short-sleeved T-shirt and black long pants. His shoes are gray and he has short "
            "hair.",
            "A woman with long black hair is dressed in a pink short-sleeved shirt and short navy blue pants. She is "
            "wearing pink sandals.",
        ),
    ),
    # Our construction from Tab S.1/S.2; examples = Tab S.2 SportsVReID captions verbatim.
    "sports-v1": _few_shot(
        "Write a description about the overall appearance of the athlete in the image, including the attributes: "
        "sport, gender, uniform colour, jersey number, shoes, socks, hairstyle.",
        _SPORTS_EXAMPLES,
    ),
    # ; examples = the first two DanceVReID captions of Tab S.2 verbatim.
    "dance-v1": _few_shot(
        "Write a description about the overall appearance of the person in the image, including the attributes: "
        "gender, top, bottom, socks, shoes, hairstyle, accessories.",
        (
            "A female is dressed in a white cropped T-shirt with a black inner layer and white track pants. She wears "
            "white sneakers and her hair is styled in a half-updo.",
            "A male is wearing a shirt with red, white, and black stripes on the upper body and red, white, and black "
            "striped pants on the lower body. He also has on white socks and white sneakers with black accents, "
            "and his hair is short.",
        ),
    ),
    # v2: the v1 prompts made Phi-4 copy the Tab S.2 example sentences verbatim onto unrelated people (2 of 10 DanceV
    # test captions were the first example word for word). v2 gives a slot template instead of concrete sentences,
    # so there is no content to copy, and forbids guessing.
    "sports-v2": _templated(
        "Describe the athlete in the image so that they can be told apart from teammates in the same uniform.",
        "sport, gender, uniform colours, jersey number (only if readable), shoes, socks, hairstyle, other visible "
        "details",
        "A [gender] [sport] player is wearing a [colour] uniform with the number [number]. [Shoes, socks, hairstyle "
        "and any other visible detail.]",
    ),
    "dance-v2": _templated(
        "Describe the dancer in the image so that they can be told apart from other dancers in similar costumes.",
        "gender, top, bottom, socks, shoes, hairstyle, accessories, other visible details",
        "A [gender] is wearing [top] and [bottom]. [Socks, shoes, hairstyle, accessories and any other visible "
        "detail.]",
    ),
}

# our own example; the paper's GPT-4o examples are not published.
PARAPHRASE_PROMPT = (
    "Rewrite the following description of a person in different words. Keep every attribute (gender, clothing, "
    "colours, numbers, shoes, hairstyle, belongings) exactly the same and do not add new details. Output only the "
    "rewritten description.\n"
    "Input: A man is wearing a white short-sleeved T-shirt and black long pants. His shoes are gray and he has short "
    "hair.\n"
    "Output: Dressed in a short-sleeved white T-shirt and black trousers, the man has short hair and wears gray "
    "shoes.\n"
    "Input: {caption}\n"
    "Output:"
)


def caption_request(prompt_id: str) -> str:
    """Full Phi-4 chat string for one image-captioning request with the prompt `prompt_id`."""

    if prompt_id not in CAPTION_PROMPTS:
        raise KeyError(f"unknown caption prompt {prompt_id!r}; available: {sorted(CAPTION_PROMPTS)}")
    return PHI4_IMAGE_TEMPLATE.format(prompt=CAPTION_PROMPTS[prompt_id])


def paraphrase_request(caption: str) -> str:
    """Full Phi-4 chat string for one text-only paraphrase request of `caption` (braces in it are kept literally)."""

    return PHI4_TEXT_TEMPLATE.format(prompt=PARAPHRASE_PROMPT.format(caption=caption))


def id_text(label: int) -> str:
    """ID sentence for 0-based train label `label` (the sentence carries label + 1)."""

    if label < 0:
        raise ValueError(f"ID text needs a train label >= 0, got {label}")
    return ID_TEXT_TEMPLATE.format(id=label + 1)
