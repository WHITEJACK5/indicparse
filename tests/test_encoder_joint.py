"""Model shape tests against a tiny random BERT, so no weights are downloaded."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from transformers import BertConfig, BertModel  # noqa: E402

from indicparse.models.encoder_joint import JointEncoder  # noqa: E402


def tiny_backbone() -> BertModel:
    config = BertConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=37,
        max_position_embeddings=64,
    )
    return BertModel(config)


def build(num_intents: int = 5, num_labels: int = 7) -> JointEncoder:
    return JointEncoder(
        "unused",
        num_intents=num_intents,
        num_labels=num_labels,
        backbone=tiny_backbone(),
    )


def test_forward_shapes() -> None:
    model = build()
    input_ids = torch.randint(0, 100, (3, 11))
    attention_mask = torch.ones_like(input_ids)
    intent_logits, slot_logits = model(input_ids, attention_mask)
    assert intent_logits.shape == (3, 5)
    assert slot_logits.shape == (3, 11, 7)


def test_heads_are_differently_sized() -> None:
    model = build(num_intents=60, num_labels=111)
    assert model.intent_head.out_features == 60
    assert model.slot_head.out_features == 111


def test_loss_reaches_both_heads() -> None:
    model = build()
    input_ids = torch.randint(0, 100, (2, 9))
    attention_mask = torch.ones_like(input_ids)
    intent_logits, slot_logits = model(input_ids, attention_mask)
    (intent_logits.sum() + slot_logits.sum()).backward()
    assert model.intent_head.weight.grad is not None
    assert model.slot_head.weight.grad is not None