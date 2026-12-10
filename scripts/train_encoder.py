"""Train System 2 (joint encoder) for one or more seeds and write prediction dumps.

    uv run python scripts/train_encoder.py
    uv run python scripts/train_encoder.py --seeds 13 --train-limit 2000
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from transformers import AutoTokenizer

from indicparse.data.massive import load_split
from indicparse.train.dataset import build_label_maps
from indicparse.train.encoder import RUNS, RunConfig, run_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train System 2 on MASSIVE.")
    parser.add_argument("--config", type=Path, default=Path("configs/encoder.yaml"))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--eval-split", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--run-dir", type=Path, default=RUNS)
    args = parser.parse_args()

    config = RunConfig.from_yaml(args.config)
    if args.epochs is not None:
        config = replace(config, epochs=args.epochs)
    if args.learning_rate is not None:
        config = replace(config, learning_rate=args.learning_rate)
    if args.eval_split is not None:
        config = replace(config, eval_split=args.eval_split)
    seeds = tuple(args.seeds) if args.seeds else config.seeds
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    full_train = [
        example
        for locale in config.train_configs
        for example in load_split(locale, "train")
    ]
    eval_examples = [
        example
        for locale in config.train_configs
        for example in load_split(locale, config.eval_split)
    ]
    # The label space comes from the whole training split, not from the subset a
    # --train-limit run happens to touch, or a short run would reject valid labels.
    intent2id, label2id = build_label_maps(full_train)
    train_examples = (
        full_train if args.train_limit is None else full_train[: args.train_limit]
    )
    if args.eval_limit is not None:
        eval_examples = eval_examples[: args.eval_limit]

    print(
        f"model {config.model_name} train {len(train_examples)} "
        f"eval {len(eval_examples)} intents {len(intent2id)} labels {len(label2id)} "
        f"epochs {config.epochs} lr {config.learning_rate} "
        f"head_lr {config.head_learning_rate}"
    )

    for seed in seeds:
        metrics = run_seed(
            config,
            seed,
            train_examples,
            eval_examples,
            tokenizer,
            intent2id,
            label2id,
            args.run_dir / f"seed{seed}",
        )
        overall = metrics["overall"]
        print(
            f"seed {seed} intent {overall['intent_accuracy']:.4f} "
            f"slot_f1 {overall['slot_f1']:.4f} frame_em {overall['frame_em']:.4f}"
        )


if __name__ == "__main__":
    main()