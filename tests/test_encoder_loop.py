"""Loop-level contracts: gold ids decode to gold spans, dump counts match the scorer."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from indicparse.data.json_target import SlotSpan  # noqa: E402
from indicparse.data.massive import Example  # noqa: E402
from indicparse.eval.metrics import score_frames  # noqa: E402
from indicparse.models.align import align, label_names  # noqa: E402
from indicparse.train.encoder import (  # noqa: E402
    frame_of,
    gold_round_trip,
    scoring_record,
)
from test_dataset import StubTokenizer  # noqa: E402


def example() -> Example:
    return Example(
        id="utt-1",
        locale="en-US",
        intent="alarm_set",
        text="wake me at nine am",
        spans=(SlotSpan(slot="time", value="nine am", start=11, end=18),),
    )


def time_labels() -> dict[str, int]:
    return {name: index for index, name in enumerate(label_names(["time"]))}


def test_gold_ids_decode_back_to_gold_spans() -> None:
    assert gold_round_trip([example()], StubTokenizer(), time_labels()) == 1.0


def test_gold_round_trip_handles_zero_slot_examples() -> None:
    row = Example(
        id="utt-2",
        locale="en-US",
        intent="greeting",
        text="hello there",
        spans=(),
    )
    assert gold_round_trip([row], StubTokenizer(), time_labels()) == 1.0


def test_record_counts_match_the_shared_scorer() -> None:
    row = example()
    alignment = align(row, StubTokenizer(), 64)
    # Deliberately wrong split: two B- spans where gold has one B- plus I-.
    tags = ["O", "O", "O", "O", "B-time", "B-time", "O"]
    record = scoring_record(row, alignment, tags, "alarm_set")

    scores = score_frames([frame_of(record, "gold")], [frame_of(record, "pred")])
    assert record["slot_tp"] == scores.true_positives
    assert record["slot_fp"] == scores.false_positives
    assert record["slot_fn"] == scores.false_negatives
    assert record["frame_correct"] is False