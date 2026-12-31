"""Tests for the D6 code-mixed validator and agreement calculations."""

from __future__ import annotations

from pathlib import Path

import pytest

from indicparse.data.codemixed import (
    agreement,
    agreement_report,
    blind_subset,
    check_composition,
    cohen_kappa,
    read_jsonl,
    validate_labels,
    validate_records,
)

INTENTS = frozenset({"alarm_set", "calendar_set", "general_greet"})
SLOTS = frozenset({"date", "time", "person"})


def record(
    rid: str = "cm_001",
    language: str = "hinglish",
    text: str = "please set an alarm for six",
    intent: str = "alarm_set",
    slots: list | None = None,
) -> dict:
    if slots is None:
        slots = [{"slot": "time", "value": "six"}]
    return {
        "id": rid,
        "language": language,
        "text": text,
        "intent": intent,
        "slots": slots,
    }


def test_valid_record_passes() -> None:
    assert validate_records([record()], INTENTS, SLOTS) == []


def test_unknown_ontology_and_missing_value_are_rejected() -> None:
    errors = validate_records(
        [
            record(
                intent="launch_rocket",
                slots=[{"slot": "time", "value": "seven"}],
            )
        ],
        INTENTS,
        SLOTS,
    )
    joined = "\n".join(errors)
    assert "unknown intent" in joined
    assert "does not appear verbatim" in joined


def test_schema_duplicate_and_value_rules() -> None:
    assert any(
        "text must be" in error
        for error in validate_records([record(rid="cm_002", text="")], INTENTS, SLOTS)
    )
    extra = {**record(), "extra": 1}
    assert any(
        "keys must be exactly" in error
        for error in validate_records([extra], INTENTS, SLOTS)
    )
    duplicate_text = [record(), record(rid="cm_002")]
    assert any(
        "duplicate text" in error
        for error in validate_records(duplicate_text, INTENTS, SLOTS)
    )
    unknown_slot = record(slots=[{"slot": "galaxy", "value": "six"}])
    assert any(
        "unknown slot" in error
        for error in validate_records([unknown_slot], INTENTS, SLOTS)
    )
    duplicate_pair = record(
        slots=[{"slot": "time", "value": "six"}, {"slot": "time", "value": "six"}]
    )
    assert any(
        "duplicate (slot, value)" in error
        for error in validate_records([duplicate_pair], INTENTS, SLOTS)
    )
    assert any(
        "id must match" in error
        for error in validate_records([record(rid="x1")], INTENTS, SLOTS)
    )


def test_duplicate_id_rejected() -> None:
    errors = validate_records(
        [
            record(),
            record(
                text="set an alarm for nine",
                slots=[{"slot": "time", "value": "nine"}],
            ),
        ],
        INTENTS,
        SLOTS,
    )
    assert any("duplicate id" in error for error in errors)


def test_composition_requires_100_and_50_each() -> None:
    errors = check_composition([record()])
    assert any("expected 100" in error for error in errors)
    assert any("expected 50 hinglish" in error for error in errors)
    records = [
        record(
            rid=f"cm_{i:03d}",
            language="hinglish" if i <= 50 else "telugu-english",
            text=f"utterance {i}",
            slots=[],
        )
        for i in range(1, 101)
    ]
    assert check_composition(records) == []


def test_labels_unknown_id_duplicate_and_value() -> None:
    owner = [record()]
    labels = [
        {
            "id": "cm_001",
            "intent": "alarm_set",
            "slots": [{"slot": "time", "value": "six"}],
        }
    ]
    assert validate_labels(labels, owner, INTENTS, SLOTS) == []
    assert any(
        "unknown id" in error
        for error in validate_labels(
            [{**labels[0], "id": "cm_999"}], owner, INTENTS, SLOTS
        )
    )
    assert any(
        "duplicate label id" in error
        for error in validate_labels([labels[0], labels[0]], owner, INTENTS, SLOTS)
    )
    wrong_value = [
        {
            "id": "cm_001",
            "intent": "alarm_set",
            "slots": [{"slot": "time", "value": "seven"}],
        }
    ]
    assert any(
        "does not appear verbatim" in error
        for error in validate_labels(wrong_value, owner, INTENTS, SLOTS)
    )


def test_cohen_kappa_examples() -> None:
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1.0
    assert cohen_kappa(["a", "a"], ["a", "a"]) == 1.0
    assert cohen_kappa(["a", "b"], ["a", "a"]) == pytest.approx(0.0)


def test_agreement_and_language_breakdown() -> None:
    owner = [
        {
            "id": "cm_001",
            "language": "hinglish",
            "text": "remind me tomorrow",
            "intent": "calendar_set",
            "slots": [{"slot": "date", "value": "tomorrow"}],
        },
        {
            "id": "cm_002",
            "language": "telugu-english",
            "text": "play six song",
            "intent": "alarm_set",
            "slots": [{"slot": "time", "value": "six"}],
        },
    ]
    friend = [
        {
            "id": "cm_001",
            "intent": "calendar_set",
            "slots": [{"slot": "date", "value": "tomorrow"}],
        },
        {
            "id": "cm_002",
            "intent": "calendar_set",
            "slots": [
                {"slot": "time", "value": "six"},
                {"slot": "person", "value": "play"},
            ],
        },
    ]
    result = agreement(owner, friend)
    assert result["n"] == 2
    assert result["intent_agreement"] == pytest.approx(0.5)
    assert result["intent_cohen_kappa"] == pytest.approx(0.0)
    assert result["frame_exact_agreement"] == pytest.approx(0.5)
    assert result["slot_set_exact_agreement"] == pytest.approx(0.5)
    assert result["slot_tp"] == 2
    assert result["slot_fp"] == 1
    assert result["slot_fn"] == 0
    assert result["slot_pair_micro_f1"] == pytest.approx(0.8)

    report = agreement_report(owner, friend)
    assert report["overall"] == result
    assert report["by_language"]["hinglish"]["intent_agreement"] == 1.0
    assert report["by_language"]["telugu-english"]["intent_agreement"] == 0.0


def test_read_jsonl_reports_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text('{"id":"cm_001"}\nnot json\n[1]\n', encoding="utf-8")
    records, errors = read_jsonl(path)
    assert len(records) == 1
    assert len(errors) == 2


def test_blind_subset_is_15_per_language_and_hides_labels() -> None:
    records = [
        {
            "id": f"cm_{i:03d}",
            "language": "hinglish" if i <= 50 else "telugu-english",
            "text": f"text {i}",
            "intent": "alarm_set",
            "slots": [],
        }
        for i in range(1, 101)
    ]
    sheet = blind_subset(records)
    assert len(sheet) == 30
    assert sum(row["language"] == "hinglish" for row in sheet) == 15
    assert sum(row["language"] == "telugu-english" for row in sheet) == 15
    assert all(set(row) == {"id", "language", "text"} for row in sheet)
    assert len({row["id"] for row in sheet}) == 30