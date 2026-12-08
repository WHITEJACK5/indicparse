"""Alignment tests against stub tokenizers.

transformers 5 removed the slow tokenizer classes and no longer builds a fast
one from a vocab file the way 4.x did -- a fixture built that way silently
tokenizes everything as [UNK]. So these tests supply their own tokenizers, and
the real checkpoint's subword behaviour is measured by
scripts/audit_alignment.py against the gold data instead.
"""

from __future__ import annotations

import pytest

from indicparse.data.json_target import SlotSpan
from indicparse.data.massive import Example
from indicparse.models.align import (
    IGNORE_INDEX,
    align,
    label_names,
    spans_from_bio,
    to_label_ids,
)

TELUGU = "రైలు"


class StubTokenizer:
    """One token per whitespace-separated word, with [CLS]/[SEP] at the ends."""

    is_fast = True

    def __init__(self) -> None:
        self.vocab_size = 0

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
        return_special_tokens_mask: bool = False,
        truncation: bool = False,
    ) -> dict[str, list]:
        input_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        special_mask: list[bool] = []

        if add_special_tokens:
            input_ids.append(2)
            offsets.append((0, 0))
            special_mask.append(True)

        position = 0
        for index, word in enumerate(text.split(), start=1):
            start = text.index(word, position)
            end = start + len(word)
            position = end
            input_ids.append(index)
            offsets.append((start, end))
            special_mask.append(False)

        if add_special_tokens:
            input_ids.append(3)
            offsets.append((0, 0))
            special_mask.append(True)

        return {
            "input_ids": input_ids,
            "offset_mapping": offsets,
            "special_tokens_mask": special_mask,
        }


class ZwnjStrippingStubTokenizer(StubTokenizer):
    """Mimics MuRIL: reports a token end before a trailing zero-width joiner."""

    def __call__(self, text: str, **kwargs) -> dict[str, list]:
        encoding = super().__call__(text, **kwargs)
        encoding["offset_mapping"] = [
            (start, end - 1 if end > start and text[end - 1] == "\u200c" else end)
            for start, end in encoding["offset_mapping"]
        ]
        return encoding


class SlowStubTokenizer(StubTokenizer):
    """A tokenizer that cannot produce offsets, to exercise the guard."""

    is_fast = False


def make(text: str, spans: tuple[SlotSpan, ...] = ()) -> Example:
    return Example(id="0", locale="en-US", intent="test", text=text, spans=spans)


def test_specials_are_masked_and_lengths_agree() -> None:
    alignment = align(make("at nine am", (SlotSpan("time", "nine", 3, 7),)), StubTokenizer())
    assert len(alignment.input_ids) == len(alignment.tags) == len(alignment.offsets)
    assert len(alignment.special_mask) == len(alignment.input_ids)
    assert sum(alignment.special_mask) == 2
    assert alignment.special_mask[0] and alignment.special_mask[-1]
    assert alignment.misaligned_spans == 0
    assert alignment.lost_spans == 0
    assert alignment.split_tokens == 0
    assert alignment.overlaps == 0


def test_aligned_span_roundtrips_exactly() -> None:
    example = make("at nine am", (SlotSpan("time", "nine", 3, 7),))
    alignment = align(example, StubTokenizer())
    recovered = spans_from_bio(
        example.text, alignment.offsets, alignment.tags, alignment.special_mask
    )
    assert recovered == example.spans


def test_span_covering_two_words_roundtrips() -> None:
    example = make("at nine am", (SlotSpan("time", "nine am", 3, 10),))
    alignment = align(example, StubTokenizer())
    assert alignment.misaligned_spans == 0
    recovered = spans_from_bio(
        example.text, alignment.offsets, alignment.tags, alignment.special_mask
    )
    assert recovered == example.spans


def test_span_inside_a_token_is_misaligned() -> None:
    # "in" starts and ends inside the single token "nine": no token boundary
    # exists at either edge, so the slot type is learnable but the boundary is
    # not. That is misaligned, not lost.
    alignment = align(make("at nine am", (SlotSpan("digit", "in", 4, 6),)), StubTokenizer())
    assert alignment.misaligned_spans == 1
    assert alignment.lost_spans == 0


def test_token_covering_two_spans_is_counted() -> None:
    example = make("nine", (SlotSpan("a", "ni", 0, 2), SlotSpan("b", "ne", 2, 4)))
    alignment = align(example, StubTokenizer())
    assert alignment.split_tokens == 1
    assert alignment.misaligned_spans == 2


def test_telugu_slot_roundtrips() -> None:
    text = f"{TELUGU} at nine"
    example = make(text, (SlotSpan("transport", TELUGU, 0, len(TELUGU)),))
    alignment = align(example, StubTokenizer())
    assert alignment.misaligned_spans == 0
    recovered = spans_from_bio(text, alignment.offsets, alignment.tags, alignment.special_mask)
    assert recovered == example.spans


def test_trailing_zero_width_joiner_is_absorbed() -> None:
    # MuRIL reports the token ending before U+200C; the gold span includes it.
    text = "హైదరాబాద్\u200c లో"
    example = make(text, (SlotSpan("place_name", "హైదరాబాద్\u200c", 0, 10),))
    alignment = align(example, ZwnjStrippingStubTokenizer())
    assert alignment.misaligned_spans == 0
    recovered = spans_from_bio(text, alignment.offsets, alignment.tags, alignment.special_mask)
    assert recovered == example.spans


def test_ignore_index_marks_only_specials() -> None:
    example = make("at nine am", (SlotSpan("time", "nine", 3, 7),))
    alignment = align(example, StubTokenizer())
    names = label_names(["time", "place"])
    ids = to_label_ids(alignment, {name: index for index, name in enumerate(names)})
    assert len(ids) == len(alignment.input_ids)
    assert [index for index, value in enumerate(ids) if value == IGNORE_INDEX] == [
        0,
        len(ids) - 1,
    ]
    assert "B-time" in {names[value] for value in ids if value != IGNORE_INDEX}


def test_truncation_is_flagged() -> None:
    alignment = align(make(" ".join(("at", "nine", "am") * 10)), StubTokenizer(), max_length=8)
    assert alignment.truncated
    assert len(alignment.input_ids) == 8


def test_slow_tokenizer_is_rejected() -> None:
    with pytest.raises(ValueError, match="slow tokenizer"):
        align(make("ab"), SlowStubTokenizer())