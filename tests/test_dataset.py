"""Label-map and dataset tests. Stub tokenizer, real gold examples, no torch."""

from __future__ import annotations

from indicparse.data.massive import load_split
from indicparse.models.align import IGNORE_INDEX, align, to_label_ids
from indicparse.train.dataset import (
    MassiveDataset,
    build_label_maps,
    load_label_maps,
    save_label_maps,
)


class StubTokenizer:
    """One token per whitespace-separated word, with [CLS]/[SEP] at the ends."""

    is_fast = True

    def __init__(self) -> None:
        self.vocab_size = 0

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
        return_special_tokens_mask: bool = False,
        truncation: bool = False,
    ) -> dict[str, list]:
        input_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        special_mask: list[bool] = []

        if add_special_tokens:
            input_ids.append(2)
            offsets.append((0, 0))
            special_mask.append(True)

        position = 0
        for index, word in enumerate(text.split(), start=1):
            start = text.index(word, position)
            end = start + len(word)
            position = end
            input_ids.append(index)
            offsets.append((start, end))
            special_mask.append(False)

        if add_special_tokens:
            input_ids.append(3)
            offsets.append((0, 0))
            special_mask.append(True)

        return {
            "input_ids": input_ids,
            "offset_mapping": offsets,
            "special_tokens_mask": special_mask,
        }


def test_label_maps_are_sorted_and_complete() -> None:
    examples = load_split("en-US", "train")[:500]
    intent2id, label2id = build_label_maps(examples)
    slots = sorted({span.slot for example in examples for span in example.spans})
    assert list(intent2id) == sorted(intent2id)
    assert list(label2id)[0] == "O"
    assert len(label2id) == 1 + 2 * len(slots)


def test_label_maps_survive_a_round_trip(tmp_path) -> None:
    examples = load_split("en-US", "train")[:200]
    intent2id, label2id = build_label_maps(examples)
    path = tmp_path / "maps.json"
    save_label_maps(intent2id, label2id, path)
    assert load_label_maps(path) == (intent2id, label2id)


def test_dataset_item_matches_align() -> None:
    examples = load_split("en-US", "train")[:50]
    intent2id, label2id = build_label_maps(examples)
    tokenizer = StubTokenizer()
    dataset = MassiveDataset(examples, tokenizer, intent2id, label2id, max_length=64)

    item = dataset[0]
    alignment = align(examples[0], tokenizer, 64)

    assert item["label_ids"] == list(to_label_ids(alignment, label2id))
    assert len(item["input_ids"]) == len(item["label_ids"])
    assert len(item["attention_mask"]) == len(item["input_ids"])
    assert item["label_ids"][0] == IGNORE_INDEX
    assert item["label_ids"][-1] == IGNORE_INDEX
    assert item["intent_id"] == intent2id[examples[0].intent]
    assert item["truncated"] is False