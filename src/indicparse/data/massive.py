"""Load MASSIVE splits, decoding integer labels back to names.

The parquet stores `intent` as an integer index; the names live in the file's
Hugging Face metadata. Reading the column without decoding yields 48, not
alarm_set, and every downstream claim becomes meaningless.

The test split is guarded: spec section 7 requires it be read once per final
system, after choices are frozen on validation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from indicparse.data.json_target import SlotSpan, parse_annotation, to_frame

RAW = Path("data/raw/massive")
CONFIGS = ("en-US", "hi-IN", "te-IN")
SPLITS = ("train", "validation", "test")
TEST_SPLIT = "test"


class HeldOutSplitLocked(RuntimeError):
    """Raised when code reaches for the held-out split without permission."""


@dataclass(frozen=True)
class Example:
    id: str
    locale: str
    intent: str
    text: str
    spans: tuple[SlotSpan, ...]

    def frame(self) -> dict:
        """The gold JSON target for this utterance."""
        return to_frame(self.intent, self.spans)


def _find_names(node: object) -> list[str] | None:
    """Pull a label-name list out of a feature spec, whatever its nesting."""
    if isinstance(node, dict):
        names = node.get("names")
        if isinstance(names, list) and names and isinstance(names[0], str):
            return names
        for value in node.values():
            found = _find_names(value)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_names(value)
            if found:
                return found
    return None


def label_names(parquet_path: Path) -> dict[str, list[str]]:
    """Decode the ClassLabel name lists stored alongside the data."""
    metadata = pq.ParquetFile(parquet_path).metadata.metadata or {}
    raw = metadata.get(b"huggingface")
    if not raw:
        raise RuntimeError(f"no huggingface metadata block in {parquet_path}")
    features = json.loads(raw)["info"]["features"]
    decoded = {}
    for name, spec in features.items():
        names = _find_names(spec)
        if names:
            decoded[name] = names
    return decoded


def split_path(config: str, split: str) -> Path:
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}; expected one of {CONFIGS}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return RAW / config / split / "0000.parquet"


def load_split(config: str, split: str, *, allow_test: bool = False) -> list[Example]:
    """Load one config/split as Examples with decoded intent names."""
    if split == TEST_SPLIT and not allow_test:
        raise HeldOutSplitLocked(
            "The held-out test split is read once per final system, after all "
            "choices are frozen on validation (spec section 7). Call with "
            "allow_test=True only from the logged final-test entry point."
        )

    path = split_path(config, split)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing - run scripts/download_data.py")

    intents = label_names(path)["intent"]
    table = pq.read_table(path, columns=["id", "locale", "intent", "annot_utt"])

    examples = []
    for row in table.to_pylist():
        text, spans = parse_annotation(row["annot_utt"])
        examples.append(
            Example(
                id=row["id"],
                locale=row["locale"],
                intent=intents[row["intent"]],
                text=text,
                spans=spans,
            )
        )
    return examples