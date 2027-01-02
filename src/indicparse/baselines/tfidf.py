"""System 1: TF-IDF character n-grams plus logistic regression, intent only.

Spec section 8 reports slot F1 and frame EM as n/a for this system. That is
enforced structurally: this module has no slot head and never imports the frame
scorer, so it cannot produce those numbers even by accident.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from indicparse.data.massive import Example


@dataclass(frozen=True)
class TfidfConfig:
    ngram_min: int = 2
    ngram_max: int = 5
    min_df: int = 2
    sublinear_tf: bool = True
    C: float = 1.0
    max_iter: int = 2000
    seed: int = 0


def build_pipeline(config: TfidfConfig) -> Pipeline:
    """Character n-grams: no tokenizer to be wrong about three writing systems."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(config.ngram_min, config.ngram_max),
                    min_df=config.min_df,
                    sublinear_tf=config.sublinear_tf,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=config.C,
                    max_iter=config.max_iter,
                    random_state=config.seed,
                ),
            ),
        ]
    )


def train(config: TfidfConfig, examples: Sequence[Example]) -> Pipeline:
    pipeline = build_pipeline(config)
    pipeline.fit(
        [example.text for example in examples],
        [example.intent for example in examples],
    )
    return pipeline


def intent_accuracy(pipeline: Pipeline, examples: Sequence[Example]) -> float:
    if not examples:
        return 0.0
    predicted = pipeline.predict([example.text for example in examples])
    correct = sum(pred == example.intent for pred, example in zip(predicted, examples))
    return correct / len(examples)


def predict_records(pipeline: Pipeline, examples: Sequence[Example]) -> list[dict]:
    """Per-example intent records for the shared statistics layer.

    Slot and frame fields are deliberately absent: System 1 has no slot head and
    reports n/a for slot F1 and frame EM (spec section 8).
    """
    predicted = pipeline.predict([example.text for example in examples])
    return [
        {
            "example_id": example.id,
            "locale": example.locale,
            "intent_gold": example.intent,
            "intent_pred": str(pred),
            "intent_correct": bool(str(pred) == example.intent),
        }
        for example, pred in zip(examples, predicted)
    ]