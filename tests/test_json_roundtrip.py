"""Round-trip tests for the MASSIVE <-> JSON target conversion (spec D2)."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from indicparse.data.json_target import parse_annotation, render_annotation, to_pairs

RAW = Path("data/raw/massive")
CONFIGS = ("en-US", "hi-IN", "te-IN")

HANDCRAFTED = [
    "",
    "no slots here",
    "wake me up at [time : nine am] on [date : friday]",
    (
        "[date : \u0936\u0941\u0915\u094d\u0930\u0935\u093e\u0930] \u0915\u094b "
        "\u0938\u0941\u092c\u0939 [time : \u0928\u094c \u092c\u091c\u0947] "
        "\u092e\u0941\u091d\u0947 \u091c\u0917\u093e \u0926\u094b"
    ),
    "meet at [time : 10:30] sharp",
    "[place_name : New Delhi] again",
    "one [slot : a] two [slot : b] three",
]


@pytest.mark.parametrize("annot", HANDCRAFTED)
def test_parse_render_is_identity(annot: str) -> None:
    text, spans = parse_annotation(annot)
    assert render_annotation(text, spans) == annot


def test_text_drops_brackets_keeps_values() -> None:
    text, _ = parse_annotation("wake me up at [time : nine am] on [date : friday]")
    assert text == "wake me up at nine am on friday"


def test_offsets_select_the_value() -> None:
    text, spans = parse_annotation("set [time : two hours from now] ok")
    assert text[spans[0].start : spans[0].end] == "two hours from now"


def test_value_keeps_embedded_colon() -> None:
    _, spans = parse_annotation("at [time : 10:30] please")
    assert spans[0].value == "10:30"


def test_missing_separator_raises() -> None:
    with pytest.raises(ValueError):
        parse_annotation("bad [time nine am]")


def test_render_rejects_overlapping_spans() -> None:
    _, spans = parse_annotation("[time : nine] tail")
    bad = (spans[0], spans[0])
    with pytest.raises(ValueError):
        render_annotation("nine tail", bad)


def test_pairs_are_a_set_not_a_multiset() -> None:
    _, spans = parse_annotation("[time : nine] and [time : nine]")
    assert to_pairs(spans) == frozenset({("time", "nine")})


@pytest.mark.skipif(
    not (RAW / "en-US" / "train" / "0000.parquet").exists(),
    reason="run scripts/download_data.py first",
)
def test_full_corpus_roundtrip_and_matches_utt() -> None:
    duplicates = 0
    rows = 0
    for cfg in CONFIGS:
        table = pq.read_table(
            RAW / cfg / "train" / "0000.parquet", columns=["utt", "annot_utt"]
        )
        utts = table.column("utt").to_pylist()
        annots = table.column("annot_utt").to_pylist()
        for utt, annot in zip(utts, annots):
            rows += 1
            text, spans = parse_annotation(annot)
            assert text == utt, f"{cfg}: de-annotated text differs from utt"
            assert render_annotation(text, spans) == annot
            pairs = [span.as_pair() for span in spans]
            if len(set(pairs)) == len(pairs):
                continue
            duplicates += 1
            # A repeated pair must come from two distinct text positions. If it
            # did not, the parser would be duplicating one span rather than
            # reporting a repetition that exists in the utterance.
            positioned = [(span.slot, span.value, span.start) for span in spans]
            assert len(set(positioned)) == len(positioned), f"{cfg}: duplicated span offsets"
    print(f"\nround-tripped {rows} utterances, duplicate-pair rows: {duplicates}")
    assert rows == 34542
    # Pinned property of the dataset (revision ed58ac4): 12 training utterances
    # repeat a (slot, value) pair because the utterance repeats the phrase, e.g.
    # "a train ticket in any train". Slot F1 is set-based per spec section 8, so
    # the repeats collapse; upper bound on impact is 12/34542 rows.
    assert duplicates == 12
