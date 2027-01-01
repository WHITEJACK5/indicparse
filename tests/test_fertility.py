from __future__ import annotations

import pytest

from indicparse.eval.fertility import (
    add_locale_ratios,
    measure_fertility,
    summarise_counts,
)


def whitespace_plus_one_encoder(text: str) -> list[int]:
    # One token per character class proxy: useful deterministic pseudo-counts.
    return list(range(len(text.split()) + 1))


def test_summarise_counts_reports_fertility_and_per_utterance_cost() -> None:
    texts = ["one two", "one two three", "four"]  # 6 words, 3 utterances
    summary = summarise_counts(texts, [2, 3, 1])  # 2 tokens per word; 2/utt
    assert summary["n_utterances"] == 3
    assert summary["words"] == 6
    assert summary["tokens"] == 6
    assert summary["tokens_per_word"] == pytest.approx(1.0)
    assert summary["tokens_per_utterance"] == pytest.approx(2.0)
    assert summary["utterance_tokens_p50"] == 2
    assert summary["utterance_tokens_p95"] == 3
    assert summary["utterance_tokens_max"] == 3


def test_fertility_and_utterance_ratios_can_diverge() -> None:
    # Telugu: fewer whitespace words but more tokens per word.
    texts = {
        "en-US": ["set an alarm", "call mom"],  # 5 words, 2 utts
        "te-IN": ["alarm pettu"],  # 2 words, 1 utt
    }
    counts = {
        "en-US": [3, 2],  # 5 tokens total
        "te-IN": [8],  # 8 tokens total
    }

    def encode(text: str) -> list[int]:
        raise AssertionError("not used")

    report = {"tokenizer_includes_special_tokens": False, "locales": {}}
    for locale, locale_texts in texts.items():
        report["locales"][locale] = summarise_counts(locale_texts, counts[locale])

    # Directly exercise measure_fertility via a closure-like table.
    by_text = {text: n for locale in texts for text, n in zip(texts[locale], counts[locale])}
    measured = measure_fertility(texts, lambda text: [0] * by_text[text])
    assert measured == report

    compared = add_locale_ratios(measured, baseline="en-US", target="te-IN")
    # Fertility ratio = (8/2) / (5/5) = 4.0; token-cost ratio = 8 / 2.5 = 3.2.
    assert compared["comparison"]["tokens_per_word_ratio"] == pytest.approx(4.0)
    assert compared["comparison"]["tokens_per_utterance_ratio"] == pytest.approx(3.2)


def test_measure_fertility_uses_encoder_and_validates() -> None:
    report = measure_fertility({"en-US": ["a b", "c"]}, whitespace_plus_one_encoder)
    # encoder returns len(split) + 1: "a b" -> 3, "c" -> 2; total 5.
    assert report["locales"]["en-US"]["tokens"] == 5
    assert report["locales"]["en-US"]["tokens_per_word"] == pytest.approx(5 / 3)

    with pytest.raises(ValueError, match="no locales"):
        measure_fertility({}, lambda text: [])
    with pytest.raises(ValueError, match="no texts"):
        measure_fertility({"en-US": []}, lambda text: [])
    with pytest.raises(ValueError, match="empty locale"):
        summarise_counts([], [])
    with pytest.raises(ValueError, match="same length"):
        summarise_counts(["a"], [1, 2])
    with pytest.raises(ValueError, match="integers"):
        summarise_counts(["a"], [1.5])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="non-negative"):
        summarise_counts(["a"], [-1])
    with pytest.raises(ValueError, match="whitespace"):
        summarise_counts(["   "], [1])


def test_add_locale_ratios_requires_both_locales() -> None:
    report = measure_fertility({"en-US": ["a"]}, lambda text: [1])
    with pytest.raises(ValueError, match="both"):
        add_locale_ratios(report, baseline="en-US", target="te-IN")
