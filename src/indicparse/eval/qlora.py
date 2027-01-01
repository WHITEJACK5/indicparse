"""System 3 (QLoRA) validation selection rule.

The generative scoring helpers live in `indicparse.eval.generative` so that
Systems 3 and 4 are scored by exactly the same code. They are re-exported here
for the existing QLoRA callers and tests.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from indicparse.eval.generative import (
    hallucinated_values,
    prediction_record,
    summarise_group,
    summarise_predictions,
    value_appears,
)

__all__ = [
    "hallucinated_values",
    "prediction_record",
    "select_best",
    "summarise_group",
    "summarise_predictions",
    "value_appears",
]


def select_best(
    summaries: Mapping[str, Mapping[str, float]],
    ranks: Mapping[str, int],
    *,
    metric: str,
    tie_breakers: Sequence[str],
) -> str:
    """Pick the best variant on validation by the pre-registered rule.

    Highest `metric`, then highest tie breakers, then lower LoRA rank, then name.
    """
    if not summaries:
        raise ValueError("no variants to select from")
    missing = set(summaries) - set(ranks)
    if missing:
        raise ValueError(f"missing LoRA rank for variants: {sorted(missing)}")

    def sort_key(name: str) -> tuple:
        values = summaries[name]
        scores = (-float(values[key]) for key in (metric, *tie_breakers))
        return (*scores, int(ranks[name]), name)

    return min(summaries, key=sort_key)
