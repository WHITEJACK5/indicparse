"""Tokenizer fertility per language, plus model licence from the Hub.

Spec section 9: measure Telugu tokens per word before committing to a model.
"""

from __future__ import annotations

import sys

from huggingface_hub import HfApi
from transformers import AutoTokenizer

from indicparse.data.massive import CONFIGS, load_split

CANDIDATES = ("FacebookAI/xlm-roberta-base", "google/muril-base-cased")


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    api = HfApi()

    data = {cfg: load_split(cfg, "validation") for cfg in CONFIGS}
    words = {cfg: sum(len(ex.text.split()) for ex in data[cfg]) for cfg in CONFIGS}

    for repo in CANDIDATES:
        print(f"\n=== {repo} ===")
        try:
            info = api.model_info(repo)
            card = info.cardData or {}
            print(f"license: {card.get('license')!r}")
            print(f"pipeline_tag: {info.pipeline_tag}")
        except Exception as exc:
            print(f"hub metadata failed: {type(exc).__name__}: {exc}")

        try:
            tokenizer = AutoTokenizer.from_pretrained(repo)
        except Exception as exc:
            print(f"tokenizer failed: {type(exc).__name__}: {exc}")
            continue

        print(f"vocab_size: {tokenizer.vocab_size}")
        fertility = {}
        for cfg in CONFIGS:
            tokens = sum(
                len(tokenizer(ex.text, add_special_tokens=False)["input_ids"])
                for ex in data[cfg]
            )
            fertility[cfg] = tokens / words[cfg]
            print(f"  {cfg}: {fertility[cfg]:.3f} tokens/word   ({tokens} tokens)")

        ratio = fertility["te-IN"] / fertility["en-US"]
        print(f"  te/en fertility ratio: {ratio:.2f}x")


if __name__ == "__main__":
    main()