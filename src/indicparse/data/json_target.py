"""Convert MASSIVE inline slot annotation to and from the JSON target.

MASSIVE stores slots inside the utterance text:
    "wake me up at [time : nine am] on [date : friday]"
The de-annotated text is the raw utterance; each bracket becomes one (slot, value)
span carrying character offsets, which the encoder needs for token-level labels.

Verified on all 34,542 training utterances: removing brackets reproduces the
utterance exactly and every span uses the " : " separator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

SLOT_SEP = " : "
SPAN_RE = re.compile(r"\[([^\[\]]+?)\]")


@dataclass(frozen=True)
class SlotSpan:
    """One (slot, value) pair located at [start, end) in the de-annotated text."""

    slot: str
    value: str
    start: int
    end: int

    def as_pair(self) -> tuple[str, str]:
        return (self.slot, self.value)


def parse_annotation(annot_utt: str) -> tuple[str, tuple[SlotSpan, ...]]:
    """Split an annotated utterance into (text, spans). Raises on a malformed span."""
    literal: list[str] = []
    spans: list[SlotSpan] = []
    cursor = 0
    offset = 0
    for match in SPAN_RE.finditer(annot_utt):
        chunk = annot_utt[cursor : match.start()]
        literal.append(chunk)
        offset += len(chunk)
        slot, sep, value = match.group(1).partition(SLOT_SEP)
        if not sep:
            raise ValueError(f"slot span without {SLOT_SEP!r}: {match.group(1)!r}")
        spans.append(SlotSpan(slot=slot, value=value, start=offset, end=offset + len(value)))
        literal.append(value)
        offset += len(value)
        cursor = match.end()
    literal.append(annot_utt[cursor:])
    return "".join(literal), tuple(spans)


def render_annotation(text: str, spans: Iterable[SlotSpan]) -> str:
    """Inverse of parse_annotation. Spans must be ordered and non-overlapping."""
    pieces: list[str] = []
    cursor = 0
    for span in spans:
        if span.start < cursor:
            raise ValueError("spans must be ordered and non-overlapping")
        pieces.append(text[cursor : span.start])
        pieces.append(f"[{span.slot}{SLOT_SEP}{span.value}]")
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def to_frame(intent: str, spans: Sequence[SlotSpan]) -> dict:
    """The JSON target: intent plus slots, in text order."""
    return {
        "intent": intent,
        "slots": [{"slot": span.slot, "value": span.value} for span in spans],
    }


def to_pairs(spans: Iterable[SlotSpan]) -> frozenset[tuple[str, str]]:
    """Gold slot set. Slot F1 is defined over a set of (slot, value) pairs."""
    return frozenset(span.as_pair() for span in spans)


def frame_to_pairs(frame: dict) -> frozenset[tuple[str, str]]:
    """Same, but from a model's JSON output rather than from gold spans."""
    return frozenset((slot["slot"], slot["value"]) for slot in frame.get("slots", []))