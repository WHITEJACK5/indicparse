"""Validation scoring for System 3, including the hallucinated slot-value check.

Schema-valid predictions are scored with the shared metrics in
`indicparse.eval.metrics`; this module adds the spec section 10 post-hoc check
that every predicted slot value appears in the utterance text.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Mapping, Sequence

from indicparse.data.json_target import frame_to_pairs, to_pairs
from indicparse.data.massive import Example
from indicparse.eval.metrics import parse_frame, score_texts


def value_appears(value: str, utterance: str) -> bool:
    """True only for a non-empty exact substring of the utterance."""
    return bool(value) and value in utterance


def hallucinated_values(frame: dict, utterance: str) -> list[str]:
    """Predicted slot values that do not appear verbatim in the utterance."""
    return [
        slot["value"]
        for slot in frame["slots"]
        if not value_appears(slot["value"], utterance)
    ]


def prediction_record(example: Example, generated: str) -> dict:
    """One dump record: generated text, parsed frame, flags, and slot counts."""
    frame = parse_frame(generated)
    gold_pairs = to_pairs(example.spans)
    if frame is None:
        intent_pred = None
        slot_pred: list[list[str]] = []
        pred_pairs: frozenset[tuple[str, str]] = frozenset()
        intent_correct = False
        frame_correct = False
        hallucinated: list[str] = []
    else:
        intent_pred = frame["intent"]
        slot_pred = [[slot["slot"], slot["value"]] for slot in frame["slots"]]
        pred_pairs = frame_to_pairs(frame)
        intent_correct = intent_pred == example.intent
        frame_correct = intent_correct and pred_pairs == gold_pairs
        hallucinated = hallucinated_values(frame, example.text)

    return {
        "example_id": example.id,
        "locale": example.locale,
        "text": example.text,
        "intent_gold": example.intent,
        "slot_gold": [[span.slot, span.value] for span in example.spans],
        "generated": generated,
        "json_valid": frame is not None,
        "intent_pred": intent_pred,
        "intent_correct": intent_correct,
        "slot_pred": slot_pred,
        "slot_tp": len(gold_pairs & pred_pairs),
        "slot_fp": len(pred_pairs - gold_pairs),
        "slot_fn": len(gold_pairs - pred_pairs),
        "frame_correct": frame_correct,
        "hallucinated_values": hallucinated,
    }


def _gold_frame(record: dict) -> dict:
    return {
        "intent": record["intent_gold"],
        "slots": [
            {"slot": slot, "value": value} for slot, value in record["slot_gold"]
        ],
    }


def _check_record(record: dict) -> None:
    """Recompute parsed fields, flags, and hallucination from the stored text."""
    frame = parse_frame(record["generated"])
    is_valid = frame is not None
    if record["json_valid"] is not is_valid:
        raise RuntimeError(
            f"record {record.get('example_id')}: json_valid disagrees with generated text"
        )

    expected_intent = frame["intent"] if frame is not None else None
    expected_slots = (
        [[slot["slot"], slot["value"]] for slot in frame["slots"]]
        if frame is not None
        else []
    )
    if record["intent_pred"] != expected_intent or record["slot_pred"] != expected_slots:
        raise RuntimeError(
            f"record {record.get('example_id')}: parsed fields disagree with generated text"
        )

    gold_pairs = frozenset((slot, value) for slot, value in record["slot_gold"])
    pred_pairs = frame_to_pairs(frame) if frame is not None else frozenset()
    expected_tp = len(gold_pairs & pred_pairs)
    expected_fp = len(pred_pairs - gold_pairs)
    expected_fn = len(gold_pairs - pred_pairs)
    if (
        record["slot_tp"] != expected_tp
        or record["slot_fp"] != expected_fp
        or record["slot_fn"] != expected_fn
    ):
        raise RuntimeError(
            f"record {record.get('example_id')}: slot counts disagree with generated text"
        )

    expected_intent_correct = bool(
        frame is not None and frame["intent"] == record["intent_gold"]
    )
    if record["intent_correct"] is not expected_intent_correct:
        raise RuntimeError(
            f"record {record.get('example_id')}: intent_correct disagrees with generated text"
        )
    expected_frame_correct = bool(expected_intent_correct and pred_pairs == gold_pairs)
    if record["frame_correct"] is not expected_frame_correct:
        raise RuntimeError(
            f"record {record.get('example_id')}: frame_correct disagrees with generated text"
        )

    expected_hallucinated = [
        value
        for _, value in expected_slots
        if not value_appears(value, record["text"])
    ]
    if record["hallucinated_values"] != expected_hallucinated:
        raise RuntimeError(
            f"record {record.get('example_id')}: hallucinated_values disagree with text"
        )


def summarise_group(records: Sequence[dict]) -> dict:
    """Score one group and reconcile the dump counts with the shared scorer."""
    if not records:
        raise ValueError("cannot summarise an empty group")
    for record in records:
        _check_record(record)

    golds = [_gold_frame(record) for record in records]
    scores = score_texts(golds, [record["generated"] for record in records])
    if scores.json_validity is None:
        raise RuntimeError("score_texts did not return json_validity")

    n = len(records)
    slot_totals = (
        sum(record["slot_tp"] for record in records),
        sum(record["slot_fp"] for record in records),
        sum(record["slot_fn"] for record in records),
    )
    expected_totals = (
        scores.true_positives,
        scores.false_positives,
        scores.false_negatives,
    )
    if slot_totals != expected_totals:
        raise RuntimeError(
            f"dump slot counts {slot_totals} disagree with {expected_totals}"
        )

    valid = sum(1 for record in records if record["json_valid"])
    if abs(scores.json_validity - valid / n) > 1e-9:
        raise RuntimeError("dump json_valid flags disagree with the scorer")
    intent_correct = sum(1 for record in records if record["intent_correct"])
    if abs(scores.intent_accuracy - intent_correct / n) > 1e-9:
        raise RuntimeError("dump intent_correct flags disagree with the scorer")
    frame_correct = sum(1 for record in records if record["frame_correct"])
    if abs(scores.frame_em - frame_correct / n) > 1e-9:
        raise RuntimeError("dump frame_correct flags disagree with the scorer")

    predicted_slots = sum(len(record["slot_pred"]) for record in records)
    hallucinated_slots = sum(len(record["hallucinated_values"]) for record in records)
    examples_with = sum(1 for record in records if record["hallucinated_values"])

    summary = asdict(scores)
    summary.update(
        {
            "predicted_slots": predicted_slots,
            "hallucinated_slots": hallucinated_slots,
            "examples_with_hallucinated_slot": examples_with,
            "hallucinated_slot_rate": (
                hallucinated_slots / predicted_slots if predicted_slots else 0.0
            ),
            "hallucinated_example_rate": examples_with / n,
        }
    )
    return summary


def summarise_predictions(records: Sequence[dict]) -> tuple[dict, dict[str, dict]]:
    """Overall and per-language validation summaries for the QLoRA dump."""
    if not records:
        raise ValueError("cannot summarise an empty dump")
    overall = summarise_group(records)
    by_locale: dict[str, list[dict]] = {}
    for record in records:
        by_locale.setdefault(record["locale"], []).append(record)
    per_language = {
        locale: summarise_group(rows) for locale, rows in sorted(by_locale.items())
    }
    return overall, per_language


def select_best(
    summaries: Mapping[str, Mapping[str, float]],
    ranks: Mapping[str, int],
    *,
    metric: str,
    tie_breakers: Sequence[str],
) -> str:
    """Pick the best variant on validation by the pre-registered rule.

    Highest `metric`, then highest tie breakers, then lower LoRA rank, then name.
    """
    if not summaries:
        raise ValueError("no variants to select from")
    missing = set(summaries) - set(ranks)
    if missing:
        raise ValueError(f"missing LoRA rank for variants: {sorted(missing)}")

    def sort_key(name: str) -> tuple:
        values = summaries[name]
        scores = (-float(values[key]) for key in (metric, *tie_breakers))
        return (*scores, int(ranks[name]), name)

    return min(summaries, key=sort_key)