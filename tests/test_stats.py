from __future__ import annotations

import math

import numpy as np
import pytest

from indicparse.eval.stats import (
    bootstrap_difference,
    compare_intent_systems,
    mcnemar_exact,
    paired_intent_correctness,
    summarise_bootstrap,
    summarise_by_language,
)


def record(
    ident: int,
    locale: str = "en-US",
    *,
    intent: bool = True,
    tp: int = 1,
    fp: int = 0,
    fn: int = 0,
    frame: bool | None = None,
    json_valid: bool | None = True,
) -> dict:
    row = {
        "example_id": f"id-{ident}",
        "locale": locale,
        "intent_correct": intent,
        "slot_tp": tp,
        "slot_fp": fp,
        "slot_fn": fn,
        "frame_correct": intent if frame is None else frame,
    }
    if json_valid is not None:
        row["json_valid"] = json_valid
    return row


def records_from_flags(flags: list[bool]) -> list[dict]:
    return [record(index, intent=flag) for index, flag in enumerate(flags)]


def test_bootstrap_is_deterministic_includes_point_and_bounds() -> None:
    rows = records_from_flags([True] * 40 + [False] * 10)
    first = summarise_bootstrap(rows, seed=13)
    second = summarise_bootstrap(rows, seed=13)
    metric = first["metrics"]["intent_accuracy"]
    assert metric["value"] == pytest.approx(0.8)
    assert 0.0 <= metric["ci_low"] <= metric["value"] <= metric["ci_high"] <= 1.0
    assert metric["ci_low"] < metric["ci_high"]
    assert first == second
    assert first["n_resamples"] == 2000
    assert first["seed"] == 13

    other = summarise_bootstrap(rows, seed=14)["metrics"]["intent_accuracy"]
    assert other["value"] == metric["value"]
    assert 0.0 <= other["ci_low"] <= other["ci_high"] <= 1.0


def test_bootstrap_requires_at_least_1000_resamples() -> None:
    rows = records_from_flags([True, False])
    with pytest.raises(ValueError, match="at least 1000"):
        summarise_bootstrap(rows, n_resamples=999)
    assert summarise_bootstrap(rows, n_resamples=1000)["n_resamples"] == 1000


def test_bootstrap_empty_group_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        summarise_bootstrap([])
    with pytest.raises(ValueError, match="empty"):
        summarise_by_language([])


def test_slot_f1_is_micro_averaged_not_mean_of_per_example_f1() -> None:
    rows = [
        record(0, intent=True, tp=1, fp=3, fn=0, frame=False),
        record(1, intent=True, tp=0, fp=0, fn=1, frame=False),
    ]
    summary = summarise_bootstrap(rows, seed=13)
    slot = summary["metrics"]["slot_f1"]
    # Per-example F1s are 0.4 and 0.0 (macro 0.2); the micro ratio is 1/3.
    assert slot["value"] == pytest.approx(1 / 3)
    assert 0.0 <= slot["ci_low"] <= slot["value"] <= slot["ci_high"] <= 1.0
    assert summary["metrics"]["frame_em"]["value"] == 0.0


def test_tfidf_style_records_return_none_for_slot_and_frame() -> None:
    rows = [
        {"example_id": "a", "locale": "en-US", "intent_correct": True},
        {"example_id": "b", "locale": "en-US", "intent_correct": False},
    ]
    summary = summarise_bootstrap(rows, seed=13)
    assert summary["metrics"]["intent_accuracy"]["value"] == pytest.approx(0.5)
    assert summary["metrics"]["slot_f1"] is None
    assert summary["metrics"]["frame_em"] is None
    assert summary["metrics"]["json_validity"] is None


def test_json_validity_bootstrapped_only_when_flag_is_present() -> None:
    rows = [
        record(0, json_valid=True),
        record(1, json_valid=True),
        record(2, json_valid=True),
        record(3, json_valid=False),
    ]
    summary = summarise_bootstrap(rows, seed=13)
    assert summary["metrics"]["json_validity"]["value"] == pytest.approx(0.75)

    missing = record(0, json_valid=None)
    assert summarise_bootstrap([missing])["metrics"]["json_validity"] is None


def test_summarise_by_language_groups_sorted() -> None:
    rows = [
        record(0, "te-IN", intent=True),
        record(1, "en-US", intent=True),
        record(2, "hi-IN", intent=False),
        record(3, "en-US", intent=False),
    ]
    summary = summarise_by_language(rows, n_resamples=1000, seed=13)
    assert set(summary["per_language"]) == {"en-US", "hi-IN", "te-IN"}
    assert list(summary["per_language"]) == ["en-US", "hi-IN", "te-IN"]
    assert summary["per_language"]["en-US"]["n"] == 2
    assert summary["per_language"]["en-US"]["metrics"]["intent_accuracy"][
        "value"
    ] == pytest.approx(0.5)
    assert summary["overall"]["n"] == 4
    assert summary["overall"]["metrics"]["intent_accuracy"]["value"] == pytest.approx(
        0.5
    )


def test_paired_alignment_reorders_and_validates_keys() -> None:
    a = [
        {"example_id": "2", "locale": "hi-IN", "intent_correct": False},
        {"example_id": "1", "locale": "en-US", "intent_correct": True},
    ]
    b = [
        {"example_id": "1", "locale": "en-US", "intent_correct": True},
        {"example_id": "2", "locale": "hi-IN", "intent_correct": True},
    ]
    keys, a_flags, b_flags = paired_intent_correctness(a, b)
    assert keys == [("en-US", "1"), ("hi-IN", "2")]
    assert a_flags.tolist() == [True, False]
    assert b_flags.tolist() == [True, True]

    with pytest.raises(ValueError, match="same examples"):
        paired_intent_correctness(a, b[:1])
    duplicate = b + [b[0]]
    with pytest.raises(ValueError, match="duplicate"):
        paired_intent_correctness(a, duplicate)


def test_mcnemar_known_example_b10_c2() -> None:
    correct_a = np.array([True] * 10 + [False] * 2 + [True, False, True, False])
    correct_b = np.array([False] * 10 + [True] * 2 + [True, False, True, False])
    result = mcnemar_exact(correct_a, correct_b)
    assert result["n_pairs"] == 16
    assert result["a_only_correct"] == 10
    assert result["b_only_correct"] == 2
    assert result["discordant"] == 12
    expected_p = 2 * sum(math.comb(12, k) for k in range(3)) / (2**12)
    assert result["p_value"] == pytest.approx(expected_p)
    assert result["p_value"] == pytest.approx(158 / 4096)
    assert result["chi_square_continuity_corrected"] == pytest.approx(49 / 12)


def test_mcnemar_no_discordant_is_p_one() -> None:
    correct = np.array([True, False, True, False])
    result = mcnemar_exact(correct, correct)
    assert result["a_only_correct"] == 0
    assert result["b_only_correct"] == 0
    assert result["discordant"] == 0
    assert result["p_value"] == 1.0
    assert result["chi_square_continuity_corrected"] == 0.0


def test_mcnemar_balanced_discordant_clamps_p_at_one() -> None:
    a = np.array([True] * 5 + [False] * 5)
    b = np.array([False] * 5 + [True] * 5)
    result = mcnemar_exact(a, b)
    assert result["a_only_correct"] == 5
    assert result["b_only_correct"] == 5
    assert result["p_value"] == 1.0


def test_mcnemar_rejects_bad_shapes_and_empty_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        mcnemar_exact([True], [True, False])
    with pytest.raises(ValueError, match="zero pairs"):
        mcnemar_exact([], [])


def test_compare_intent_systems_aligns_by_key() -> None:
    a = [
        {"example_id": "2", "locale": "te-IN", "intent_correct": True},
        {"example_id": "1", "locale": "en-US", "intent_correct": True},
    ]
    b = [
        {"example_id": "1", "locale": "en-US", "intent_correct": False},
        {"example_id": "2", "locale": "te-IN", "intent_correct": True},
    ]
    result = compare_intent_systems(a, b)
    assert result["a_only_correct"] == 1
    assert result["b_only_correct"] == 0
    assert result["n_pairs"] == 2


def test_bootstrap_difference_zero_for_identical_systems() -> None:
    rows = [record(index, intent=index % 2 == 0) for index in range(20)]
    result = bootstrap_difference(rows, list(reversed(rows)), seed=13)
    assert result["difference"] == pytest.approx(0.0)
    assert result["ci_low"] == pytest.approx(0.0)
    assert result["ci_high"] == pytest.approx(0.0)


def test_bootstrap_difference_supports_frame_and_json_metrics() -> None:
    a = [record(index, frame=index < 8, json_valid=index < 9) for index in range(10)]
    b = [record(index, frame=index < 5, json_valid=index < 5) for index in range(10)]
    frame = bootstrap_difference(a, b, metric="frame_em", n_resamples=1000)
    validity = bootstrap_difference(a, b, metric="json_validity", n_resamples=1000)
    assert frame["a"] == pytest.approx(0.8)
    assert frame["b"] == pytest.approx(0.5)
    assert frame["difference"] == pytest.approx(0.3)
    assert validity["difference"] == pytest.approx(0.4)
    assert validity["n"] == 10

    with pytest.raises(ValueError, match="metric must be"):
        bootstrap_difference(a, b, metric="slot_f1")
    with pytest.raises(ValueError, match="at least 1000"):
        bootstrap_difference(a, b, n_resamples=999)
