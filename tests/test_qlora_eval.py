from __future__ import annotations

import pytest

from indicparse.data.json_target import parse_annotation
from indicparse.data.massive import Example
from indicparse.eval.qlora import (
    prediction_record,
    select_best,
    summarise_predictions,
    value_appears,
)


def example(
    annot: str = "set an alarm for [time : seven]",
    intent: str = "alarm_set",
    locale: str = "en-US",
    ident: str = "ex-1",
) -> Example:
    text, spans = parse_annotation(annot)
    return Example(id=ident, locale=locale, intent=intent, text=text, spans=spans)


def test_value_appears_requires_non_empty_exact_substring() -> None:
    assert value_appears("seven", "set an alarm for seven")
    assert not value_appears("Seven", "set an alarm for seven")
    assert not value_appears("", "set an alarm for seven")
    assert not value_appears("nine", "set an alarm for seven")


def test_prediction_record_valid_exact_frame() -> None:
    ex = example("set an alarm for [time : seven]")
    record = prediction_record(
        ex, '{"intent":"alarm_set","slots":[{"slot":"time","value":"seven"}]}'
    )
    assert record["json_valid"] is True
    assert record["intent_correct"] is True
    assert record["frame_correct"] is True
    assert record["slot_tp"] == 1
    assert record["slot_fp"] == 0
    assert record["slot_fn"] == 0
    assert record["hallucinated_values"] == []


def test_prediction_record_flags_hallucinated_and_empty_values() -> None:
    ex = example("set an alarm for [time : seven]")
    record = prediction_record(
        ex,
        '{"intent":"alarm_set","slots":['
        '{"slot":"time","value":"nine"},{"slot":"date","value":""}]}',
    )
    assert record["json_valid"] is True
    assert record["frame_correct"] is False
    assert record["hallucinated_values"] == ["nine", ""]
    assert record["slot_tp"] == 0
    assert record["slot_fp"] == 2
    assert record["slot_fn"] == 1


def test_prediction_record_invalid_json_counts_every_gold_slot_as_missed() -> None:
    ex = example("set an alarm for [time : seven]")
    record = prediction_record(ex, '{"intent":')
    assert record["json_valid"] is False
    assert record["intent_pred"] is None
    assert record["slot_pred"] == []
    assert record["intent_correct"] is False
    assert record["frame_correct"] is False
    assert record["slot_tp"] == 0
    assert record["slot_fp"] == 0
    assert record["slot_fn"] == 1
    assert record["hallucinated_values"] == []


def test_summarise_predictions_reports_per_language_and_hallucinations() -> None:
    rows = [
        prediction_record(
            example("set an alarm for [time : seven]", ident="a"),
            '{"intent":"alarm_set","slots":[{"slot":"time","value":"seven"}]}',
        ),
        prediction_record(
            example("set an alarm for [time : seven]", ident="b"),
            '{"intent":"alarm_set","slots":[{"slot":"time","value":"nine"}]}',
        ),
        prediction_record(
            example("remind me tomorrow", "reminder", "hi-IN", "c"),
            "not json",
        ),
    ]
    overall, per_language = summarise_predictions(rows)

    assert overall["n"] == 3
    assert overall["json_validity"] == pytest.approx(2 / 3)
    assert overall["intent_accuracy"] == pytest.approx(2 / 3)
    assert overall["frame_em"] == pytest.approx(1 / 3)
    assert overall["true_positives"] == 1
    assert overall["false_positives"] == 1
    assert overall["false_negatives"] == 1
    assert overall["predicted_slots"] == 2
    assert overall["hallucinated_slots"] == 1
    assert overall["examples_with_hallucinated_slot"] == 1
    assert overall["hallucinated_slot_rate"] == pytest.approx(0.5)
    assert overall["hallucinated_example_rate"] == pytest.approx(1 / 3)

    assert set(per_language) == {"en-US", "hi-IN"}
    assert per_language["en-US"]["hallucinated_slot_rate"] == pytest.approx(0.5)
    assert per_language["hi-IN"]["json_validity"] == 0.0
    assert per_language["hi-IN"]["n"] == 1


def test_summarise_predictions_rejects_tampered_flags() -> None:
    ex = example("set an alarm for [time : seven]")
    record = prediction_record(
        ex, '{"intent":"alarm_set","slots":[{"slot":"time","value":"nine"}]}'
    )
    tampered = dict(record)
    tampered["hallucinated_values"] = []
    with pytest.raises(RuntimeError, match="hallucinated_values disagree"):
        summarise_predictions([tampered])

    tampered = dict(record)
    tampered["json_valid"] = False
    with pytest.raises(RuntimeError, match="json_valid disagrees"):
        summarise_predictions([tampered])


def test_select_best_uses_metric_then_tie_breakers_then_rank() -> None:
    summaries = {
        "r8": {"frame_em": 0.60, "slot_f1": 0.70, "intent_accuracy": 0.85},
        "r16": {"frame_em": 0.62, "slot_f1": 0.68, "intent_accuracy": 0.85},
        "r32": {"frame_em": 0.62, "slot_f1": 0.71, "intent_accuracy": 0.84},
    }
    ranks = {"r8": 8, "r16": 16, "r32": 32}
    rule = {"metric": "frame_em", "tie_breakers": ("slot_f1", "intent_accuracy")}

    assert select_best(summaries, ranks, **rule) == "r32"

    tied_f1 = {name: dict(values) for name, values in summaries.items()}
    tied_f1["r32"]["slot_f1"] = tied_f1["r16"]["slot_f1"]
    assert select_best(tied_f1, ranks, **rule) == "r16"

    tied_all = {name: dict(values) for name, values in tied_f1.items()}
    tied_all["r16"] = dict(tied_all["r32"])
    assert select_best(tied_all, ranks, **rule) == "r16"