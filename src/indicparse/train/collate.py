"""Pad variable-length items into a batch.

Kept out of train/dataset.py so the dataset stays torch-free and testable
without the GPU stack installed.
"""

from __future__ import annotations

from typing import Sequence

import torch

from indicparse.models.align import IGNORE_INDEX


def collate(items: Sequence[dict], pad_token_id: int) -> dict:
    width = max(len(item["input_ids"]) for item in items)
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    label_ids: list[list[int]] = []

    for item in items:
        pad = width - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * pad)
        attention_mask.append(item["attention_mask"] + [0] * pad)
        label_ids.append(item["label_ids"] + [IGNORE_INDEX] * pad)

    return {
        "example_id": [item["example_id"] for item in items],
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "label_ids": torch.tensor(label_ids, dtype=torch.long),
        "intent_id": torch.tensor(
            [item["intent_id"] for item in items], dtype=torch.long
        ),
    }