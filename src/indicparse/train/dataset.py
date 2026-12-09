"""Training examples as token ids, BIO label ids and an intent id.

Torch-free on purpose: this returns plain lists, and padding plus tensor
conversion belong to the training loop. The label maps and the alignment wiring
can then be tested without the GPU stack installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from indicparse.data.massive import Example
from indicparse.models.align import Alignment, align, label_names, to_label_ids


def build_label_maps(
    examples: Sequence[Example],
) -> tuple[dict[str, int], dict[str, int]]:
    """Sorted maps, so a run is reproducible from the data alone."""
    intents = sorted({example.intent for example in examples})
    slots = sorted({span.slot for example in examples for span in example.spans})
    names = label_names(slots)
    return (
        {name: index for index, name in enumerate(intents)},
        {name: index for index, name in enumerate(names)},
    )


def save_label_maps(
    intent2id: dict[str, int],
    label2id: dict[str, int],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"intents": intent2id, "labels": label2id},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def load_label_maps(path: Path) -> tuple[dict[str, int], dict[str, int]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw["intents"], raw["labels"]


class MassiveDataset:
    """One item per utterance: token ids, BIO ids, intent id.

    `cache=True` keeps each alignment after the first visit. Evaluation needs the
    offsets again to decode predictions, and re-tokenising would risk training and
    evaluation disagreeing about the same example. Training leaves it off so a
    full split does not hold every alignment in memory at once.
    """

    def __init__(
        self,
        examples: Sequence[Example],
        tokenizer,
        intent2id: dict[str, int],
        label2id: dict[str, int],
        max_length: int = 64,
        cache: bool = False,
    ) -> None:
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.intent2id = intent2id
        self.label2id = label2id
        self.max_length = max_length
        self._cache: list[Alignment | None] | None = (
            [None] * len(self.examples) if cache else None
        )

    def __len__(self) -> int:
        return len(self.examples)

    def alignment(self, index: int) -> Alignment:
        """The one alignment for this example; computed once when caching."""
        if self._cache is None:
            return align(self.examples[index], self.tokenizer, self.max_length)
        cached = self._cache[index]
        if cached is None:
            cached = align(self.examples[index], self.tokenizer, self.max_length)
            self._cache[index] = cached
        return cached

    def __getitem__(self, index: int) -> dict:
        example = self.examples[index]
        alignment = self.alignment(index)
        return {
            "example_id": example.id,
            "input_ids": list(alignment.input_ids),
            "attention_mask": [1] * len(alignment.input_ids),
            "label_ids": list(to_label_ids(alignment, self.label2id)),
            "intent_id": self.intent2id[example.intent],
            "truncated": alignment.truncated,
        }