
"""Tests for the spec section 8 metric definitions."""

from __future__ import annotations

import pytest

from indicparse.eval.metrics import parse_frame, score_frames, score_texts


def frame(intent: str, *pairs: tuple[str, str]) -> dict:
    return {"intent": intent, "slots": [{"slot": s, "value": v} for s, v in pairs]}


def test_perfect_predictions_score_one() -> None:
    golds = [frame("alarm_set", ("time", "nine"), ("date", "friday"))]
    scores = score_frames(golds, golds)
    assert scores.intent_accuracy == 1.0
    assert scores.slot_f1 == 1.0
    assert scores.frame_em == 1.0
    assert scores.json_validity is None


def test_slot_f1_is_micro_averaged_over_pairs() -> None:
    golds = [frame("a", ("x", "1"), ("y", "2"), ("z", "3")), frame("b", ("x", "9"))]
    preds = [frame("a"), frame("b", ("x", "9"))]
    scores = score_frames(golds, preds)
    assert (scores.true_positives, scores.false_positives, scores.false_negatives) == (1, 0, 3)
    assert scores.slot_precision == 1.0
    assert scores.slot_recall == 0.25
    assert scores.slot_f1 == pytest.approx(0.4)
    # A per-utterance average would say 0.5 here; the spec says micro.
    assert scores.slot_f1 != pytest.approx(0.5)


def test_correct_intent_with_wrong_slots_is_not_a_frame_match() -> None:
    golds = [frame("alarm_set", ("time", "nine"))]
    preds = [frame("alarm_set", ("time", "ten"))]
    scores = score_frames(golds, preds)
    assert scores.intent_accuracy == 1.0
    assert scores.frame_em == 0.0


def test_missing_prediction_counts_against_every_metric() -> None:
    golds = [frame("alarm_set", ("time", "nine"), ("date", "friday"))]
    scores = score_frames(golds, [None])
    assert scores.intent_accuracy == 0.0
    assert scores.slot_f1 == 0.0
    assert scores.frame_em == 0.0
    assert scores.false_negatives == 2


def test_empty_slot_sets_with_correct_intent_are_frame_matches() -> None:
    golds = [frame("general_greet")]
    preds = [frame("general_greet")]
    scores = score_frames(golds, preds)
    assert scores.frame_em == 1.0
    # No pairs exist anywhere, so F1 is defined as 0.0 rather than NaN.
    assert scores.slot_f1 == 0.0


def test_nothing_predicted_gives_zero_precision_and_recall() -> None:
    golds = [frame("a", ("x", "1"))]
    preds = [frame("a")]
    scores = score_frames(golds, preds)
    assert scores.slot_precision == 0.0
    assert scores.slot_recall == 0.0
    assert scores.slot_f1 == 0.0
    assert scores.intent_accuracy == 1.0
    assert scores.frame_em == 0.0


def test_repeated_predicted_pairs_do_not_inflate_false_positives() -> None:
    golds = [frame("a", ("x", "1"))]
    preds = [frame("a", ("x", "1"), ("x", "1"))]
    scores = score_frames(golds, preds)
    assert (scores.true_positives, scores.false_positives) == (1, 0)


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        score_frames([frame("a")], [frame("a"), frame("b")])


def test_score_texts_reports_validity_and_punishes_garbage() -> None:
    golds = [frame("alarm_set", ("time", "nine")), frame("alarm_query")]
    texts = ['{"intent": "alarm_set", "slots": [{"slot": "time", "value": "nine"}]}', "not json"]
    scores = score_texts(golds, texts)
    assert scores.json_validity == 0.5
    assert scores.intent_accuracy == 0.5
    assert scores.frame_em == 0.5


def test_parse_frame_accepts_the_canonical_shape() -> None:
    text = '{"intent": "alarm_set", "slots": [{"slot": "time", "value": "nine"}]}'
    assert parse_frame(text) == frame("alarm_set", ("time", "nine"))


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[1, 2]",
        '{"intent": "alarm_set"}',
        '{"intent": 48, "slots": []}',
        '{"intent": "alarm_set", "slots": {}}',
        '{"intent": "alarm_set", "slots": [{"slot": "time"}]}',
        '{"intent": "alarm_set", "slots": [{"slot": "time", "value": 9}]}',
        '{"intent": "alarm_set", "slots": [], "confidence": 0.9}',
    ],
)
def test_parse_frame_rejects_malformed_output(text: str) -> None:
    assert parse_frame(text) is None