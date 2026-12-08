"""Gold character spans <-> token-level BIO tags.

The encoder predicts one tag per subword token; the gold data is character
spans in the original string. This module is the only place that converts
between the two, and it counts every conversion it cannot do exactly instead of
silently rounding.

Two different failures are counted separately, because they cost different
things. A token that spans two gold spans cannot carry both labels
(split_tokens). A span whose start or end falls inside a subword token can have
its slot type predicted but never its boundary (misaligned_spans) -- decoding
returns the whole token, which is more text than the annotator marked.

One tokenizer defect is repaired rather than counted: MuRIL's normaliser strips
zero-width joiners before computing offsets, so a token ending at U+200C reports
an end one character short. Telugu gold annotations include the joiner, which
made 89 spans unreachable. Zero-width characters are invisible and non-spacing,
so widening the adjacent token's range over them restores a faithful map without
changing what the model reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from indicparse.data.json_target import SlotSpan
from indicparse.data.massive import Example

OUTSIDE = "O"
IGNORE_INDEX = -100
ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff"


@dataclass(frozen=True)
class Alignment:
    """One example tokenized, with BIO tags and a record of what was lost."""

    input_ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]
    tags: tuple[str, ...]
    special_mask: tuple[bool, ...]
    span_count: int
    misaligned_spans: int
    lost_spans: int
    split_tokens: int
    overlaps: int
    truncated: bool


def char_owners(text: str, spans: Sequence[SlotSpan]) -> tuple[list[int], int]:
    """Map each character to the index of the span covering it, or -1."""
    owners = [-1] * len(text)
    overlaps = 0
    for index, span in enumerate(spans):
        if span.start < 0 or span.end > len(text) or span.start >= span.end:
            raise ValueError(f"span {span!r} does not fit text of length {len(text)}")
        for position in range(span.start, span.end):
            if owners[position] != -1:
                overlaps += 1
            owners[position] = index
    return owners, overlaps


def absorb_zero_width(
    text: str,
    offsets: Sequence[tuple[int, int]],
    special_mask: Sequence[bool],
) -> list[tuple[int, int]]:
    """Widen token ranges to cover zero-width characters at their edges.

    A token and the joiner that follows it are one orthographic unit; reporting
    them as two disjoint ranges is what made the gold spans unreachable.
    """
    adjusted: list[tuple[int, int]] = []
    for (start, end), is_special in zip(offsets, special_mask):
        if is_special or end <= start:
            adjusted.append((start, end))
            continue
        while start > 0 and text[start - 1] in ZERO_WIDTH:
            start -= 1
        while end < len(text) and text[end] in ZERO_WIDTH:
            end += 1
        adjusted.append((start, end))
    return adjusted


def align(example: Example, tokenizer, max_length: int = 64) -> Alignment:
    """Tokenize one example and derive one BIO tag per token."""
    if not tokenizer.is_fast:
        raise ValueError(
            f"{type(tokenizer).__name__} is a slow tokenizer; character offsets "
            "require a fast one"
        )

    encoding = tokenizer(
        example.text,
        add_special_tokens=True,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        truncation=False,
    )
    offsets = [(int(start), int(end)) for start, end in encoding["offset_mapping"]]
    specials = [bool(flag) for flag in encoding["special_tokens_mask"]]
    truncated = len(offsets) > max_length
    offsets = offsets[:max_length]
    specials = specials[:max_length]
    input_ids = tuple(int(token) for token in encoding["input_ids"][:max_length])

    offsets = absorb_zero_width(example.text, offsets, specials)

    real = [
        (start, end)
        for (start, end), is_special in zip(offsets, specials)
        if not is_special and end > start
    ]
    token_starts = {start for start, _ in real}
    token_ends = {end for _, end in real}
    misaligned = sum(
        1
        for span in example.spans
        if span.start not in token_starts or span.end not in token_ends
    )

    owners, overlaps = char_owners(example.text, example.spans)

    tags: list[str] = []
    begun: set[int] = set()
    split_tokens = 0
    for (start, end), is_special in zip(offsets, specials):
        if is_special or end <= start:
            tags.append(OUTSIDE)
            continue
        inside = [owners[p] for p in range(start, end) if not example.text[p].isspace()]
        if len({owner for owner in inside if owner != -1}) > 1:
            split_tokens += 1
        first = next((owner for owner in inside if owner != -1), -1)
        if first == -1:
            tags.append(OUTSIDE)
            continue
        span = example.spans[first]
        if start <= span.start < end:
            tags.append(f"B-{span.slot}")
            begun.add(first)
        else:
            tags.append(f"I-{span.slot}")

    return Alignment(
        input_ids=input_ids,
        offsets=tuple(offsets),
        tags=tuple(tags),
        special_mask=tuple(specials),
        span_count=len(example.spans),
        misaligned_spans=misaligned,
        lost_spans=len(example.spans) - len(begun),
        split_tokens=split_tokens,
        overlaps=overlaps,
        truncated=truncated,
    )


def spans_from_bio(
    text: str,
    offsets: Sequence[tuple[int, int]],
    tags: Sequence[str],
    special_mask: Sequence[bool] | None = None,
) -> tuple[SlotSpan, ...]:
    """Rebuild spans by slicing the original string, not by joining token text.

    Token text carries '##' and sentencepiece markers; slicing character offsets
    keeps the reconstructed value identical to what a human wrote.
    """
    if special_mask is None:
        special_mask = [False] * len(offsets)

    spans: list[SlotSpan] = []
    slot: str | None = None
    start = end = 0

    def close() -> None:
        nonlocal slot
        if slot is None:
            return
        raw = text[start:end]
        left = len(raw) - len(raw.lstrip())
        right = len(raw.rstrip())
        if right > left:
            spans.append(
                SlotSpan(
                    slot=slot,
                    value=text[start + left : start + right],
                    start=start + left,
                    end=start + right,
                )
            )
        slot = None

    for (token_start, token_end), tag, is_special in zip(offsets, tags, special_mask):
        if is_special or token_end <= token_start:
            continue
        if tag == OUTSIDE:
            close()
            continue
        prefix, name = tag.split("-", 1)
        if prefix == "B" or name != slot:
            close()
            slot, start = name, token_start
        end = token_end
    close()
    return tuple(spans)


def label_names(slot_types: Iterable[str]) -> tuple[str, ...]:
    """Stable BIO label order: O first, then B/I pairs in sorted slot order."""
    names = [OUTSIDE]
    for slot in sorted(set(slot_types)):
        names.append(f"B-{slot}")
        names.append(f"I-{slot}")
    return tuple(names)


def to_label_ids(alignment: Alignment, label2id: dict[str, int]) -> tuple[int, ...]:
    """Special tokens get IGNORE_INDEX so they never contribute to the loss."""
    return tuple(
        IGNORE_INDEX if is_special else label2id[tag]
        for tag, is_special in zip(alignment.tags, alignment.special_mask)
    )