"""Tokenizer fertility: tokens per whitespace word and per utterance by locale.

Spec sections 8-9 ask for tokens per word for English, Hindi and Telugu and for
the tokenization cost analysis to state assumptions. Fertility (tokens / word)
and cost in tokens per utterance answer different questions: Telugu is
agglutinative and has fewer whitespace words per utterance, so fertility alone
overstates its per-request cost. Both are reported here.
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence

Encoder = Callable[[str], Sequence[int]]


def _nearest_rank(sorted_values: Sequence[int], percentile: float) -> int:
    if not sorted_values:
        raise ValueError("cannot take a percentile of an empty list")
    rank = max(1, math.ceil(percentile / 100.0 * len(sorted_values)))
    return int(sorted_values[rank - 1])


def summarise_counts(
    texts: Sequence[str],
    token_counts: Sequence[int],
) -> dict:
    """Summarise token counts for one locale's utterances."""
    if len(texts) != len(token_counts):
        raise ValueError("texts and token_counts must have the same length")
    if not texts:
        raise ValueError("cannot summarise an empty locale")
    checked: list[int] = []
    for count in token_counts:
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError("token counts must be integers")
        if count < 0:
            raise ValueError("token counts must be non-negative")
        checked.append(count)
    words = sum(len(text.split()) for text in texts)
    if words == 0:
        raise ValueError("locale has no whitespace-delimited words")
    total_tokens = sum(checked)
    ordered = sorted(checked)
    return {
        "n_utterances": len(texts),
        "words": words,
        "tokens": total_tokens,
        "tokens_per_word": total_tokens / words,
        "tokens_per_utterance": total_tokens / len(texts),
        "utterance_tokens_p50": _nearest_rank(ordered, 50.0),
        "utterance_tokens_p95": _nearest_rank(ordered, 95.0),
        "utterance_tokens_max": ordered[-1],
    }


def measure_fertility(
    texts_by_locale: Mapping[str, Sequence[str]],
    encode: Encoder,
) -> dict:
    """Measure raw-utterance token counts (no special tokens) per locale."""
    if not texts_by_locale:
        raise ValueError("no locales supplied")
    report: dict = {"tokenizer_includes_special_tokens": False, "locales": {}}
    for locale, texts in sorted(texts_by_locale.items()):
        if not texts:
            raise ValueError(f"{locale}: no texts")
        counts = []
        for text in texts:
            encoded = encode(text)
            count = len(encoded)
            if count < 0:
                raise ValueError("token count must be non-negative")
            counts.append(count)
        report["locales"][locale] = summarise_counts(texts, counts)
    return report


def add_locale_ratios(
    report: dict,
    *,
    baseline: str = "en-US",
    target: str = "te-IN",
) -> dict:
    """Return a copy with target/baseline fertility and token-cost ratios."""
    locales = report.get("locales", {})
    if baseline not in locales or target not in locales:
        raise ValueError(
            f"ratios need both {baseline!r} and {target!r} in the report"
        )
    result = dict(report)
    result["locales"] = dict(locales)
    base = locales[baseline]
    targ = locales[target]
    result["comparison"] = {
        "baseline": baseline,
        "target": target,
        "tokens_per_word_ratio": (
            targ["tokens_per_word"] / base["tokens_per_word"]
            if base["tokens_per_word"]
            else None
        ),
        "tokens_per_utterance_ratio": (
            targ["tokens_per_utterance"] / base["tokens_per_utterance"]
            if base["tokens_per_utterance"]
            else None
        ),
    }
    return result
