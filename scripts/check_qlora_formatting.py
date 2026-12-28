from __future__ import annotations

import json
from collections import defaultdict

from transformers import AutoTokenizer

from indicparse.data.massive import CONFIGS, load_split
from indicparse.data.qlora_format import (
    build_messages,
    encode_example,
    target_text,
)

MODEL_ID = "zenteiq-ai/Dhir-2B"
REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
SPLITS = ("train", "validation")


def pctl(values: list[int], q: float) -> int:
    ordered = sorted(values)
    idx = int(q * len(ordered)) - 1
    return ordered[max(0, min(len(ordered) - 1, idx))]


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    print("model:", MODEL_ID, "@", REVISION)
    print(
        "tokenizer:",
        tokenizer.__class__.__name__,
        "| vocab_size:",
        tokenizer.vocab_size,
        "| chat_template:",
        bool(tokenizer.chat_template),
    )

    first_val = load_split("en-US", "validation")[0]
    rendered = tokenizer.apply_chat_template(
        build_messages(first_val),
        tokenize=False,
        add_generation_prompt=False,
    )
    print("\nfirst validation rendered chat (first 900 chars):")
    print(rendered[:900])
    print("first validation target:", target_text(first_val))

    overall: dict[str, list[int]] = defaultdict(list)

    header = (
        f"{'split':10s} {'locale':6s} {'n':>6s} "
        f"{'prompt_p95':>10s} {'target_p95':>10s} "
        f"{'full_mean':>9s} {'full_p95':>8s} {'full_max':>8s}"
    )
    print("\n" + header)
    print("-" * len(header))

    for split in SPLITS:
        for config in CONFIGS:
            examples = load_split(config, split)
            prompt_lens: list[int] = []
            target_lens: list[int] = []
            full_lens: list[int] = []

            for example in examples:
                frame = json.loads(target_text(example))
                if frame != example.frame():
                    raise AssertionError(f"target roundtrip failed for {example.id}")

                encoded = encode_example(example, tokenizer)
                prompt_lens.append(encoded.prompt_length)
                target_lens.append(len(encoded.input_ids) - encoded.prompt_length)
                full_lens.append(len(encoded.input_ids))

            overall[split].extend(full_lens)
            print(
                f"{split:10s} {config:6s} {len(examples):6d} "
                f"{pctl(prompt_lens, 0.95):10d} {pctl(target_lens, 0.95):10d} "
                f"{sum(full_lens) / len(full_lens):9.2f} "
                f"{pctl(full_lens, 0.95):8d} {max(full_lens):8d}"
            )

    print("-" * len(header))
    for split in SPLITS:
        lens = overall[split]
        print(
            f"OVERALL {split:10s} n={len(lens)} "
            f"mean={sum(lens) / len(lens):.2f} "
            f"p95={pctl(lens, 0.95)} p99={pctl(lens, 0.99)} max={max(lens)} "
            f"over_256={sum(x > 256 for x in lens)} "
            f"over_512={sum(x > 512 for x in lens)}"
        )

    print(
        "\nformatting checks passed for train and validation only; "
        "test split untouched."
    )


if __name__ == "__main__":
    main()