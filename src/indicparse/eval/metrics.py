"""Spec section 8 metrics: intent accuracy, slot F1, frame EM, JSON validity.

Definitions are fixed here so that every system is scored by the same code, and so
that the choices are testable rather than remembered.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Sequence

from indicparse.data.json_target import frame_to_pairs

INTENT_KEY = "intent"
SLOTS_KEY = "slots"
SLOT_KEY = "slot"
VALUE_KEY = "value"
FRAME_KEYS = {INTENT_KEY, SLOTS_KEY}
SLOT_KEYS = {SLOT_KEY, VALUE_KEY}


def parse_frame(text: str) -> dict | None:
    """Return a schema-valid frame, or None if the text is not one.

    Strict: extra keys are rejected, because JSON validity measures conformance
    with the schema rather than how much of a malformed output can be salvaged.
    """
    try:
        frame = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(frame, dict) or set(frame) != FRAME_KEYS:
        return None
    if not isinstance(frame[INTENT_KEY], str) or not isinstance(frame[SLOTS_KEY], list):
        return None
    slots = []
    for slot in frame[SLOTS_KEY]:
        if not isinstance(slot, dict) or set(slot) != SLOT_KEYS:
            return None
        if not isinstance(slot[SLOT_KEY], str) or not isinstance(slot[VALUE_KEY], str):
            return None
        slots.append({SLOT_KEY: slot[SLOT_KEY], VALUE_KEY: slot[VALUE_KEY]})
    return {INTENT_KEY: frame[INTENT_KEY], SLOTS_KEY: slots}


@dataclass(frozen=True)
class Scores:
    n: int
    intent_accuracy: float
    slot_precision: float
    slot_recall: float
    slot_f1: float
    frame_em: float
    json_validity: float | None = None
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0


def score_frames(golds: Sequence[dict], preds: Sequence[dict | None]) -> Scores:
    """Score frames in hand. A None prediction counts as wrong on every metric."""
    if len(golds) != len(preds):
        raise ValueError(f"{len(golds)} gold frames but {len(preds)} predictions")

    tp = fp = fn = 0
    intent_ok = 0
    frame_ok = 0

    for gold, pred in zip(golds, preds):
        gold_pairs = frame_to_pairs(gold)
        if pred is None:
            fn += len(gold_pairs)
            continue
        pred_pairs = frame_to_pairs(pred)
        tp += len(gold_pairs & pred_pairs)
        fp += len(pred_pairs - gold_pairs)
        fn += len(gold_pairs - pred_pairs)
        if pred[INTENT_KEY] == gold[INTENT_KEY]:
            intent_ok += 1
            if pred_pairs == gold_pairs:
                frame_ok += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    total = len(golds)
    denom = total or 1

    return Scores(
        n=total,
        intent_accuracy=intent_ok / denom,
        slot_precision=precision,
        slot_recall=recall,
        slot_f1=f1,
        frame_em=frame_ok / denom,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
    )


def score_texts(golds: Sequence[dict], texts: Sequence[str]) -> Scores:
    """Score raw model output. Validity is the fraction that parse as frames."""
    if len(golds) != len(texts):
        raise ValueError(f"{len(golds)} gold frames but {len(texts)} outputs")
    parsed = [parse_frame(text) for text in texts]
    validity = sum(pred is not None for pred in parsed) / (len(parsed) or 1)
    return replace(score_frames(golds, parsed), json_validity=validity)