"""Show the gold spans a BIO head cannot reproduce exactly.

Prints the misaligned Telugu spans with their surrounding tokens, so the cause
is read off the data instead of guessed from linguistics.
"""

from __future__ import annotations

import sys

from transformers import AutoTokenizer

from indicparse.data.massive import load_split
from indicparse.models.align import align

MODEL = "google/muril-base-cased"
LIMIT = 12


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    shown = 0
    total = 0
    for example in load_split("te-IN", "train"):
        if not example.spans:
            continue
        alignment = align(example, tokenizer, max_length=64)
        if alignment.misaligned_spans == 0:
            continue

        real = [
            (start, end)
            for (start, end), special in zip(alignment.offsets, alignment.special_mask)
            if not special and end > start
        ]
        starts = {start for start, _ in real}
        ends = {end for _, end in real}
        pieces = [f"{example.text[start:end]}[{start}:{end}]" for start, end in real]

        total += alignment.misaligned_spans
        if shown >= LIMIT:
            continue

        print(f"\n--- {example.id}  {example.intent}")
        print(f"text:   {example.text}")
        print(f"tokens: {' | '.join(pieces)}")
        for span in example.spans:
            flag = "" if (span.start in starts and span.end in ends) else "   <-- misaligned"
            print(f"  {span.slot:12s} {span.value!r} [{span.start}:{span.end}]{flag}")
        shown += 1

    print(f"\nmisaligned spans on te-IN train: {total}")
    print("A span is misaligned when its start or end is not a token boundary.")


if __name__ == "__main__":
    main()