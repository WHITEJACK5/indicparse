"""D4 smoke test: plumbing, not quality.

Runs the real MuRIL tokenizer against a two-layer random backbone with the same
vocabulary, so offsets, zero-width absorption, BIO targets, both losses, BIO
decoding and the prediction dump are exercised end to end on CPU.

Nothing here measures model quality. The claim that must hold regardless of
weights is that gold label ids decode back to the gold spans exactly; if that is
below 1.0, the loss is being computed against the wrong tokens.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer, BertConfig, BertModel

from indicparse.data.massive import load_split
from indicparse.models.encoder_joint import JointEncoder
from indicparse.train.dataset import build_label_maps
from indicparse.train.encoder import RunConfig, gold_round_trip, run_seed

OUT = Path("runs/smoke")


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU smoke run of the encoder loop.")
    parser.add_argument("--train", type=int, default=512)
    parser.add_argument("--eval", dest="eval_size", type=int, default=256)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("google/muril-base-cased")
    full_train = load_split("en-US", "train")
    eval_examples = load_split("en-US", "validation")[: args.eval_size]
    intent2id, label2id = build_label_maps(full_train)
    print(
        f"intents {len(intent2id)} labels {len(label2id)} "
        f"train {args.train} eval {len(eval_examples)}"
    )

    exact = gold_round_trip(eval_examples, tokenizer, label2id)
    print(f"gold ids -> spans: {exact:.4f} exact on {len(eval_examples)} examples")
    if exact != 1.0:
        raise SystemExit("gold ids do not decode to gold spans; fix align/to_label_ids")

    config = RunConfig(
        model_name="tiny-random-muril-vocab",
        max_length=64,
        batch_size=16,
        learning_rate=1e-3,
        head_learning_rate=1e-3,
        epochs=3,
        warmup_ratio=0.1,
        weight_decay=0.01,
        seeds=(13,),
        train_configs=("en-US",),
        eval_split="validation",
    )

    backbone = BertModel(
        BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=128,
            max_position_embeddings=128,
        )
    )
    model = JointEncoder(
        "unused",
        num_intents=len(intent2id),
        num_labels=len(label2id),
        backbone=backbone,
    )

    metrics = run_seed(
        config,
        13,
        full_train[: args.train],
        eval_examples,
        tokenizer,
        intent2id,
        label2id,
        OUT,
        model=model,
    )

    lines = (OUT / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    if len(records) != len(eval_examples):
        raise SystemExit(f"{len(records)} dump lines for {len(eval_examples)} examples")

    required = {
        "example_id",
        "locale",
        "intent_gold",
        "intent_pred",
        "intent_correct",
        "slot_gold",
        "slot_pred",
        "slot_tp",
        "slot_fp",
        "slot_fn",
        "frame_correct",
    }
    missing = required - set(records[0])
    if missing:
        raise SystemExit(f"dump is missing keys: {sorted(missing)}")

    overall = metrics["overall"]
    print(f"dump lines {len(records)}")
    print(
        f"random-backbone validation: intent {overall['intent_accuracy']:.4f} "
        f"slot_f1 {overall['slot_f1']:.4f} frame_em {overall['frame_em']:.4f}"
    )
    print("quality is not asserted here; the GPU run is the quality test.")


if __name__ == "__main__":
    main()