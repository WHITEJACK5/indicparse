"""D13 tokenizer fertility table for English, Hindi and Telugu.

Measures raw-utterance tokens per whitespace word and tokens per utterance on
the validation split (2,033 utterances per locale, no truncation) for the
tokenizers that matter to this project:

* `FacebookAI/xlm-roberta-base` (D4 candidate, not chosen)
* `google/muril-base-cased` (System 2 encoder)
* `zenteiq-ai/Dhir-2B` at the pinned revision (System 3 QLoRA base)

System 1 uses character n-grams with no learned tokenizer, so it is n/a.
System 4's API token counts include the fixed system prompt and cannot be
compared as raw-utterance fertility; its measured per-request usage is reported
separately in the cost table.

    uv run python scripts/tokenizer_fertility.py
    uv run python scripts/tokenizer_fertility.py --output docs/fertility.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from indicparse.data.massive import CONFIGS, load_split
from indicparse.eval.fertility import add_locale_ratios, measure_fertility

# Tokenizer revisions are pinned where the model is pinned for an experiment.
TOKENIZERS = (
    {
        "label": "xlm-roberta-base",
        "model_id": "FacebookAI/xlm-roberta-base",
        "revision": None,
        "trust_remote_code": False,
        "licence": "mit",
    },
    {
        "label": "muril-base-cased",
        "model_id": "google/muril-base-cased",
        "revision": None,
        "trust_remote_code": False,
        "licence": "apache-2.0",
    },
    {
        "label": "Dhir-2B",
        "model_id": "zenteiq-ai/Dhir-2B",
        "revision": "7cbe444cd1e45e25197cfa0f683b2cb575858169",
        "trust_remote_code": True,
        "licence": "apache-2.0",
    },
)


def load_validation_texts() -> dict[str, list[str]]:
    return {
        locale: [example.text for example in load_split(locale, "validation")]
        for locale in CONFIGS
    }


def measure_all(texts: dict[str, list[str]]) -> list[dict]:
    rows: list[dict] = []
    for spec in TOKENIZERS:
        kwargs: dict = {}
        if spec["revision"]:
            kwargs["revision"] = spec["revision"]
        if spec["trust_remote_code"]:
            kwargs["trust_remote_code"] = True
        tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], **kwargs)
        report = measure_fertility(
            texts,
            lambda text: tokenizer.encode(text, add_special_tokens=False),
        )
        row = {
            "label": spec["label"],
            "model_id": spec["model_id"],
            "revision": spec["revision"],
            "licence": spec["licence"],
            **add_locale_ratios(report),
        }
        rows.append(row)
    return rows


def format_table(rows: list[dict]) -> str:
    lines = [
        f"{'tokenizer':20s} {'locale':6s} {'tok/word':>9s} {'tok/utt':>8s} "
        f"{'p95':>5s} {'max':>5s} {'te/en fert':>10s} {'te/en tok':>10s}"
    ]
    for row in rows:
        comparison = row["comparison"]
        for locale, item in row["locales"].items():
            fert = (
                f"{comparison['tokens_per_word_ratio']:.2f}x"
                if locale == comparison["target"]
                else ""
            )
            utt = (
                f"{comparison['tokens_per_utterance_ratio']:.2f}x"
                if locale == comparison["target"]
                else ""
            )
            lines.append(
                f"{row['label']:20s} {locale:6s} "
                f"{item['tokens_per_word']:9.4f} "
                f"{item['tokens_per_utterance']:8.2f} "
                f"{item['utterance_tokens_p95']:5d} "
                f"{item['utterance_tokens_max']:5d} "
                f"{fert:>10s} {utt:>10s}"
            )
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    args = parser.parse_args()

    rows = measure_all(load_validation_texts())
    print(format_table(rows))
    payload = {
        "split": "validation",
        "per_locale": 2033,
        "measurement": "raw utterance token count, no special tokens, no truncation",
        "system1_char_ngrams": "n/a (no learned subword tokenizer)",
        "tokenizers": rows,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
