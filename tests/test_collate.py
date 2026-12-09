"""Batching tests. Needs torch, so the suite skips without the train extra."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from indicparse.models.align import IGNORE_INDEX  # noqa: E402
from indicparse.train.collate import collate  # noqa: E402


def items() -> list[dict]:
    return [
        {
            "example_id": "a",
            "input_ids": [2, 5, 6, 3],
            "attention_mask": [1, 1, 1, 1],
            "label_ids": [IGNORE_INDEX, 1, 2, IGNORE_INDEX],
            "intent_id": 0,
        },
        {
            "example_id": "b",
            "input_ids": [2, 7, 3],
            "attention_mask": [1, 1, 1],
            "label_ids": [IGNORE_INDEX, 3, IGNORE_INDEX],
            "intent_id": 1,
        },
    ]


def test_short_item_is_padded_with_mask_and_ignore() -> None:
    batch = collate(items(), pad_token_id=0)
    assert batch["input_ids"].shape == (2, 4)
    assert batch["input_ids"].tolist() == [[2, 5, 6, 3], [2, 7, 3, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 1, 0]]
    assert batch["label_ids"].tolist() == [
        [IGNORE_INDEX, 1, 2, IGNORE_INDEX],
        [IGNORE_INDEX, 3, IGNORE_INDEX, IGNORE_INDEX],
    ]


def test_ids_and_dtypes_survive_batching() -> None:
    batch = collate(items(), pad_token_id=0)
    assert batch["example_id"] == ["a", "b"]
    assert batch["intent_id"].tolist() == [0, 1]
    for key in ("input_ids", "attention_mask", "label_ids", "intent_id"):
        assert batch[key].dtype.is_floating_point is False


def test_single_item_batch_has_no_padding() -> None:
    batch = collate(items()[:1], pad_token_id=0)
    assert batch["input_ids"].shape == (1, 4)
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1]]