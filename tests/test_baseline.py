"""Smoke tests for System 1: it must be able to learn at all before it is a floor."""

from __future__ import annotations

from collections import Counter

from indicparse.baselines.tfidf import TfidfConfig, intent_accuracy, train
from indicparse.data.massive import load_split


def test_baseline_learns_far_above_the_majority_class() -> None:
    """300 rows over 60 intents is ~5 examples per class, so L2-regularised
    logistic regression will not memorise it. What must hold is that it learns a
    great deal more than the trivial majority-class predictor."""
    examples = load_split("en-US", "train")[:300]
    pipeline = train(TfidfConfig(min_df=1), examples)
    majority = max(Counter(example.intent for example in examples).values()) / len(examples)
    accuracy = intent_accuracy(pipeline, examples)
    assert accuracy > majority + 0.5, f"accuracy {accuracy:.3f} vs majority {majority:.3f}"


def test_predictions_stay_inside_the_training_label_space() -> None:
    examples = load_split("en-US", "train")[:200]
    pipeline = train(TfidfConfig(min_df=1), examples)
    labels = set(pipeline.predict([example.text for example in examples]))
    assert labels <= {example.intent for example in examples}