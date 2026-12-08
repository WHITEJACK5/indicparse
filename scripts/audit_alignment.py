"""How much of the gold data survives character-span -> token-tag conversion.

Run before any GPU time. Every number printed here is a constraint on what a
BIO head can learn from this tokenizer.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import yaml
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from indicparse.data.massive import CONFIGS, load_split
from indicparse.models.align import align, spans_from_bio

CONFIG_PATH = Path("configs/encoder.yaml")


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    repo = raw["model"]
    max_length = int(raw["max_length"])

    card = HfApi().model_info(repo).cardData or {}
    print(f"model: {repo}")
    print(f"license: {card.get('license')!r}")
    print(f"languages: {card.get('language')}")

    tokenizer = AutoTokenizer.from_pretrained(repo)
    print(
        f"tokenizer: {type(tokenizer).__name__}  "
        f"fast={tokenizer.is_fast}  vocab={tokenizer.vocab_size}"
    )
    if not tokenizer.is_fast:
        raise SystemExit("slow tokenizer: no offset mapping, so no slot labels.")

    header = (
        f"\n{'language':8s} {'n':>5s} {'max_tok':>7s} {'p99':>4s} {'trunc':>5s} "
        f"{'spans':>6s} {'misal':>5s} {'lost':>5s} {'split':>5s} {'ovlp':>4s} {'exact':>6s}"
    )
    print(header)
    print("-" * len(header))

    totals: Counter[str] = Counter()
    for cfg in CONFIGS:
        examples = load_split(cfg, "train")
        lengths: list[int] = []
        misaligned = lost = split = overlaps = span_count = truncated = exact = 0
        with_spans = 0
        for example in examples:
            alignment = align(example, tokenizer, max_length=max_length)
            lengths.append(len(alignment.input_ids))
            span_count += alignment.span_count
            misaligned += alignment.misaligned_spans
            lost += alignment.lost_spans
            split += alignment.split_tokens
            overlaps += alignment.overlaps
            truncated += int(alignment.truncated)
            if example.spans:
                with_spans += 1
                recovered = spans_from_bio(
                    example.text, alignment.offsets, alignment.tags, alignment.special_mask
                )
                exact += int(recovered == example.spans)
        lengths.sort()
        p99 = lengths[int(0.99 * (len(lengths) - 1))]
        print(
            f"{cfg:8s} {len(examples):5d} {lengths[-1]:7d} {p99:4d} {truncated:5d} "
            f"{span_count:6d} {misaligned:5d} {lost:5d} {split:5d} {overlaps:4d} "
            f"{exact / with_spans:6.3f}"
        )
        for key, value in (
            ("spans", span_count),
            ("misaligned", misaligned),
            ("lost", lost),
            ("split", split),
            ("overlaps", overlaps),
            ("truncated", truncated),
            ("exact", exact),
            ("with_spans", with_spans),
        ):
            totals[key] += value

    print(
        f"{'all':8s} {'':5s} {'':7s} {'':4s} {totals['truncated']:5d} "
        f"{totals['spans']:6d} {totals['misaligned']:5d} {totals['lost']:5d} "
        f"{totals['split']:5d} {totals['overlaps']:4d} "
        f"{totals['exact'] / totals['with_spans']:6.3f}"
    )
    print("\nexact = utterances whose gold spans are reproduced exactly after conversion.")
    print("misal = spans whose start or end is not a token boundary; the value cannot be exact.")
    print("lost = spans with no B- token at all, so not even the slot type is learnable.")
    print("split = tokens whose characters belong to more than one gold span.")
    print("ovlp = characters covered by more than one gold span (should be 0).")


if __name__ == "__main__":
    main()