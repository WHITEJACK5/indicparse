import json

import pytest

from indicparse.data.json_target import parse_annotation
from indicparse.data.massive import Example
from indicparse.data.qlora_format import (
    INSTRUCTION,
    build_messages,
    encode_example,
    prompt_messages,
    target_text,
)


def make_example(
    annot: str = "wake me up at [time : nine am] on [date : friday]",
) -> Example:
    text, spans = parse_annotation(annot)
    return Example(
        id="ex-1",
        locale="en-US",
        intent="alarm_set",
        text=text,
        spans=spans,
    )


class FakeTokenizer:
    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        add_generation_prompt=False,
    ):
        parts = []
        for message in messages:
            parts.append(f"<|{message['role']}|>{message['content']}<|end|>")
        if add_generation_prompt:
            parts.append("<|assistant|>")
        rendered = "".join(parts)
        if tokenize:
            return list(rendered.encode("utf-8"))
        return rendered


def test_target_text_reuses_fixed_frame_and_preserves_indic_text():
    example = make_example("కాల్ [time : పది గంటలకు]")
    parsed = json.loads(target_text(example))
    assert parsed == example.frame()
    assert "పది గంటలకు" in target_text(example)


def test_messages_are_instruction_utterance_and_json_target():
    example = make_example()
    messages = build_messages(example)
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert messages[0]["content"] == INSTRUCTION
    assert messages[1]["content"] == example.text
    assert messages[2]["content"] == target_text(example)
    assert json.loads(messages[2]["content"]) == example.frame()
    assert prompt_messages(example) == messages[:-1]


def test_encode_example_masks_prompt_and_supervises_completion():
    example = make_example()
    tokenizer = FakeTokenizer()
    encoded = encode_example(example, tokenizer)

    assert len(encoded.input_ids) == len(encoded.attention_mask) == len(encoded.labels)
    assert encoded.attention_mask == [1] * len(encoded.input_ids)
    assert encoded.prompt_length > 0
    assert encoded.labels[: encoded.prompt_length] == [-100] * encoded.prompt_length
    assert encoded.labels[encoded.prompt_length :] == encoded.input_ids[encoded.prompt_length :]
    assert encoded.labels[-1] != -100


def test_encode_example_rejects_mismatched_chat_template():
    class BadTokenizer(FakeTokenizer):
        def apply_chat_template(
            self,
            messages,
            tokenize=True,
            add_generation_prompt=False,
        ):
            ids = super().apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
            )
            if tokenize and not add_generation_prompt:
                return [999] + ids
            return ids

    with pytest.raises(ValueError, match="does not start with the generation prompt"):
        encode_example(make_example(), BadTokenizer())


def test_encode_example_enforces_max_length():
    with pytest.raises(ValueError, match="exceeds max_length"):
        encode_example(make_example(), FakeTokenizer(), max_length=8)