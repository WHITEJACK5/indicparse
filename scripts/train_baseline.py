"""Train and validate System 1 (intent only). The test split is never read."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from indicparse.baselines.tfidf import TfidfConfig, intent_accuracy, train
from indicparse.data.massive import CONFIGS, load_split

CONFIG_PATH = Path("configs/baseline.yaml")


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    tfidf = raw["tfidf"]
    logreg = raw["logreg"]
    config = TfidfConfig(
        ngram_min=tfidf["ngram_range"][0],
        ngram_max=tfidf["ngram_range"][1],
        min_df=tfidf["min_df"],
        sublinear_tf=tfidf["sublinear_tf"],
        C=logreg["C"],
        max_iter=logreg["max_iter"],
        seed=logreg["random_state"],
    )

    train_examples = [ex for cfg in CONFIGS for ex in load_split(cfg, "train")]
    print(f"train utterances: {len(train_examples)}")

    pipeline = train(config, train_examples)
    print(f"train intent acc: {intent_accuracy(pipeline, train_examples):.4f}")

    header = f"\n{'language':8s} {'n':>6s} {'intent_acc':>10s} {'slot_f1':>8s} {'frame_em':>9s}"
    print(header)
    print("-" * len(header))

    overall = []
    for cfg in CONFIGS:
        validation = load_split(cfg, "validation")
        overall.extend(validation)
        print(
            f"{cfg:8s} {len(validation):6d} "
            f"{intent_accuracy(pipeline, validation):10.4f} {'n/a':>8s} {'n/a':>9s}"
        )
    print(
        f"{'all':8s} {len(overall):6d} "
        f"{intent_accuracy(pipeline, overall):10.4f} {'n/a':>8s} {'n/a':>9s}"
    )
    print("\nslot F1 and frame EM are n/a: this system predicts intent only.")
    print("Validation only. The test split is read once, at D11.")


if __name__ == "__main__":
    main()