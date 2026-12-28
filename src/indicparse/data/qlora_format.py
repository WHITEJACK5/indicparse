"""Instruction + utterance + JSON-target formatting for the QLoRA system.

Reuses Example.frame() unchanged so System 3 trains on exactly the fixed
json_target format used by the rest of the project.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

from indicparse.data.massive import Example

INSTRUCTION = (
    "Parse the utterance into an intent and its slots. "
    "Return only one JSON object with the schema "
    '{"intent": string, "slots": [{"slot": string, "value": string}]}. '
    "Use exact slot names and exact substrings from the utterance, keep slots in "
    "utterance order, and return an empty slots list when there are no slots. "
    "Do not output markdown or explanations."
)


@dataclass(frozen=True)
class EncodedExample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    prompt_length: int


def target_text(example: Example) -> str:
    """Canonical compact JSON text for the fixed json_target frame."""
    return json.dumps(example.frame(), ensure_ascii=False, separators=(",", ":"))


def build_messages(example: Example) -> list[dict[str, str]]:
    """Instruction, utterance, and JSON target as chat messages."""
    return [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": example.text},
        {"role": "assistant", "content": target_text(example)},
    ]


def prompt_messages(example: Example) -> list[dict[str, str]]:
    """Everything up to the assistant turn, for generation at evaluation time."""
    return build_messages(example)[:-1]


def _as_id_list(encoded: Any) -> list[int]:
    if hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, list) and encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    if not isinstance(encoded, list) or not all(isinstance(i, int) for i in encoded):
        raise TypeError(
            f"unexpected apply_chat_template return type: {type(encoded).__name__}"
        )
    return list(encoded)


def _template_ids(
    tokenizer: Any,
    messages: Sequence[dict[str, str]],
    *,
    add_generation_prompt: bool,
) -> list[int]:
    return _as_id_list(
        tokenizer.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )
    )


def encode_example(
    example: Example,
    tokenizer: Any,
    *,
    max_length: int | None = None,
) -> EncodedExample:
    """Tokenize chat messages and mask prompt tokens from the loss."""
    messages = build_messages(example)
    prompt_ids = _template_ids(tokenizer, messages[:-1], add_generation_prompt=True)
    full_ids = _template_ids(tokenizer, messages, add_generation_prompt=False)

    if len(full_ids) < len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "chat template completion does not start with the generation prompt; "
            "check the tokenizer chat template"
        )
    if len(full_ids) == len(prompt_ids):
        raise ValueError("chat template produced no target tokens")
    if max_length is not None and len(full_ids) > max_length:
        raise ValueError(
            f"encoded example has {len(full_ids)} tokens, exceeds max_length={max_length}"
        )

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return EncodedExample(
        input_ids=full_ids,
        attention_mask=[1] * len(full_ids),
        labels=labels,
        prompt_length=len(prompt_ids),
    )