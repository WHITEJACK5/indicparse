"""Code-mixed (D6) dataset validation and inter-annotator agreement.

The code-mixed set is hand-authored, not downloaded. It uses the same 60-intent,
55-slot ontology as MASSIVE so every system is scored with the shared metrics in
`indicparse.eval.metrics`. Labels are frozen before any system is run on the set.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import AbstractSet, Mapping, Sequence

from indicparse.data.massive import CONFIGS, load_split

LANGUAGES = ("hinglish", "telugu-english")
TOTAL_RECORDS = 100
PER_LANGUAGE = 50
INDEPENDENT_RECORDS = 30
BLIND_PER_LANGUAGE = 15
RECORD_KEYS = {"id", "language", "text", "intent", "slots"}
LABEL_KEYS = {"id", "intent", "slots"}
SLOT_KEYS = {"slot", "value"}
ID_RE = re.compile(r"^cm_\d{3}$")


def massive_ontology() -> tuple[frozenset[str], frozenset[str]]:
    """Intent and slot-type names observed in the MASSIVE training split."""
    intents: set[str] = set()
    slots: set[str] = set()
    for config in CONFIGS:
        for example in load_split(config, "train"):
            intents.add(example.intent)
            for span in example.spans:
                slots.add(span.slot)
    return frozenset(intents), frozenset(slots)


def read_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    """Read a JSONL file, collecting syntax problems instead of raising."""
    if not path.exists():
        return [], [f"{path}: file does not exist"]
    records: list[dict] = []
    errors: list[str] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}:{line_no}: invalid JSON ({exc.msg})")
            continue
        if not isinstance(value, dict):
            errors.append(f"{path.name}:{line_no}: each line must be a JSON object")
            continue
        records.append(value)
    return records, errors


def _validate_slots(
    where: str,
    raw_slots: object,
    text: str | None,
    ontology: AbstractSet[str],
) -> list[str]:
    errors: list[str] = []
    if not isinstance(raw_slots, list):
        return [f"{where}: slots must be a list"]
    seen: set[tuple[str, str]] = set()
    for index, item in enumerate(raw_slots):
        spot = f"{where}.slots[{index}]"
        if not isinstance(item, dict) or set(item) != SLOT_KEYS:
            errors.append(f"{spot}: must have exactly 'slot' and 'value'")
            continue
        slot, value = item["slot"], item["value"]
        if not isinstance(slot, str) or slot not in ontology:
            errors.append(f"{spot}: unknown slot {slot!r}")
            continue
        if not isinstance(value, str) or not value or value != value.strip():
            errors.append(f"{spot}: value must be a non-empty trimmed string")
            continue
        if text is not None and value not in text:
            errors.append(f"{spot}: value {value!r} does not appear verbatim in text")
            continue
        pair = (slot, value)
        if pair in seen:
            errors.append(f"{spot}: duplicate (slot, value) pair {pair!r}")
            continue
        seen.add(pair)
    return errors


def _validate_frame(
    where: str,
    record: Mapping[str, object],
    intents: AbstractSet[str],
    slots: AbstractSet[str],
    *,
    text: str | None,
) -> list[str]:
    errors: list[str] = []
    intent = record.get("intent")
    if not isinstance(intent, str) or intent not in intents:
        errors.append(f"{where}: unknown intent {intent!r}")
    errors.extend(_validate_slots(f"{where}", record.get("slots"), text, slots))
    return errors


def validate_records(
    records: Sequence[object],
    intents: AbstractSet[str],
    slot_types: AbstractSet[str],
) -> list[str]:
    """Schema, ontology, content and duplicate checks for the 100-record file."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_texts: dict[str, str] = {}
    for index, record in enumerate(records):
        where = f"record[{index}]"
        if not isinstance(record, dict):
            errors.append(f"{where}: must be a JSON object")
            continue
        if set(record) != RECORD_KEYS:
            errors.append(
                f"{where}: keys must be exactly {sorted(RECORD_KEYS)}; got {sorted(record)}"
            )
            continue
        rid = record["id"]
        if not isinstance(rid, str) or not ID_RE.match(rid):
            errors.append(f"{where}: id must match cm_NNN")
            rid = where
        where = str(rid)
        if rid in seen_ids:
            errors.append(f"{where}: duplicate id")
        seen_ids.add(str(rid))

        if record["language"] not in LANGUAGES:
            errors.append(f"{where}: language must be one of {LANGUAGES}")

        text = record["text"]
        if not isinstance(text, str) or not text or text != text.strip():
            errors.append(f"{where}: text must be a non-empty trimmed string")
            text = None
        elif "\n" in text or "\r" in text:
            errors.append(f"{where}: text must be a single line")
        else:
            key = " ".join(text.split()).casefold()
            if key in seen_texts:
                errors.append(f"{where}: duplicate text (also {seen_texts[key]})")
            else:
                seen_texts[key] = str(rid)

        errors.extend(_validate_frame(where, record, intents, slot_types, text=text))
    return errors


def check_composition(records: Sequence[Mapping[str, object]]) -> list[str]:
    """Final-gate checks: exactly 100 records, 50 per language."""
    errors: list[str] = []
    if len(records) != TOTAL_RECORDS:
        errors.append(f"expected {TOTAL_RECORDS} records, got {len(records)}")
    counts = Counter(record.get("language") for record in records)
    for language in LANGUAGES:
        if counts[language] != PER_LANGUAGE:
            errors.append(
                f"expected {PER_LANGUAGE} {language} records, got {counts[language]}"
            )
    extra = sorted(str(key) for key in counts if key not in LANGUAGES)
    if extra:
        errors.append(f"unexpected languages: {extra}")
    return errors


def validate_labels(
    labels: Sequence[object],
    records: Sequence[Mapping[str, object]],
    intents: AbstractSet[str],
    slot_types: AbstractSet[str],
) -> list[str]:
    """Validate the friend's independent labels against the owner's dataset."""
    by_id = {record["id"]: record for record in records if "id" in record}
    errors: list[str] = []
    seen: set[str] = set()
    for index, label in enumerate(labels):
        where = f"label[{index}]"
        if not isinstance(label, dict):
            errors.append(f"{where}: must be a JSON object")
            continue
        if set(label) != LABEL_KEYS:
            errors.append(
                f"{where}: keys must be exactly {sorted(LABEL_KEYS)}; got {sorted(label)}"
            )
            continue
        rid = label["id"]
        if not isinstance(rid, str) or rid not in by_id:
            errors.append(f"{where}: unknown id {rid!r}")
            continue
        where = rid
        if rid in seen:
            errors.append(f"{where}: duplicate label id")
        seen.add(rid)
        owner = by_id[rid]
        text = owner.get("text")
        errors.extend(
            _validate_frame(
                where,
                label,
                intents,
                slot_types,
                text=text if isinstance(text, str) else None,
            )
        )
    return errors


def _pairs(record: Mapping[str, object] | None) -> frozenset[tuple[str, str]]:
    if record is None:
        return frozenset()
    slots = record.get("slots")
    if not isinstance(slots, list):
        return frozenset()
    return frozenset(
        (item["slot"], item["value"])
        for item in slots
        if isinstance(item, dict) and "slot" in item and "value" in item
    )


def cohen_kappa(owner: Sequence[str], other: Sequence[str]) -> float:
    """Cohen's kappa for two label sequences (chance-corrected agreement)."""
    if len(owner) != len(other) or not owner:
        raise ValueError("kappa needs two non-empty, equal-length label sequences")
    n = len(owner)
    observed = sum(a == b for a, b in zip(owner, other)) / n
    left, right = Counter(owner), Counter(other)
    expected = (
        sum(left[label] * right[label] for label in left.keys() | right.keys())
        / (n * n)
    )
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def agreement(
    records: Sequence[Mapping[str, object]],
    labels: Sequence[Mapping[str, object]],
) -> dict:
    """Agreement between owner labels and the friend's independent labels."""
    label_ids = {label["id"] for label in labels}
    owner = [record for record in records if record["id"] in label_ids]
    friend_by_id = {label["id"]: label for label in labels}
    if not owner:
        raise ValueError("no labelled records to compare")
    friend = [friend_by_id[record["id"]] for record in owner]

    n = len(owner)
    intent_matches = sum(a["intent"] == b["intent"] for a, b in zip(owner, friend))
    frame_matches = 0
    slot_matches = 0
    tp = fp = fn = 0
    for a, b in zip(owner, friend):
        a_pairs, b_pairs = _pairs(a), _pairs(b)
        tp += len(a_pairs & b_pairs)
        fp += len(b_pairs - a_pairs)
        fn += len(a_pairs - b_pairs)
        slot_matches += int(a_pairs == b_pairs)
        frame_matches += int(a["intent"] == b["intent"] and a_pairs == b_pairs)
    slot_denom = 2 * tp + fp + fn
    slot_f1 = 1.0 if slot_denom == 0 else 2 * tp / slot_denom
    return {
        "n": n,
        "intent_agreement": intent_matches / n,
        "intent_cohen_kappa": cohen_kappa(
            [str(item["intent"]) for item in owner],
            [str(item["intent"]) for item in friend],
        ),
        "frame_exact_agreement": frame_matches / n,
        "slot_set_exact_agreement": slot_matches / n,
        "slot_pair_micro_f1": slot_f1,
        "slot_tp": tp,
        "slot_fp": fp,
        "slot_fn": fn,
    }


def agreement_report(
    records: Sequence[Mapping[str, object]],
    labels: Sequence[Mapping[str, object]],
) -> dict:
    """Overall agreement plus a per-language breakdown."""
    overall = agreement(records, labels)
    by_language = {}
    label_ids = {label["id"] for label in labels}
    for language in LANGUAGES:
        subset = [
            record
            for record in records
            if record.get("language") == language and record["id"] in label_ids
        ]
        if subset:
            by_language[language] = agreement(subset, labels)
    return {"overall": overall, "by_language": by_language}


def blind_subset(records: Sequence[Mapping[str, object]]) -> list[dict]:
    """Deterministically pick 15 per language for independent labelling.

    The sheet carries only id, language and text; the friend must not see the
    owner's labels.
    """
    rng = random.Random(13)
    chosen: list[Mapping[str, object]] = []
    for language in LANGUAGES:
        pool = sorted(
            (record for record in records if record.get("language") == language),
            key=lambda record: str(record.get("id")),
        )
        if len(pool) < BLIND_PER_LANGUAGE:
            raise ValueError(
                f"need {BLIND_PER_LANGUAGE} {language} records, got {len(pool)}"
            )
        chosen.extend(rng.sample(pool, BLIND_PER_LANGUAGE))
    chosen.sort(key=lambda record: str(record.get("id")))
    return [
        {"id": record["id"], "language": record["language"], "text": record["text"]}
        for record in chosen
    ]