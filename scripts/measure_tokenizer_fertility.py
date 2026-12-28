from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi
from transformers import AutoConfig, AutoTokenizer

DATA_ROOT = Path("data/raw/massive")
LOCALES = ("en-US", "hi-IN", "te-IN")
EXPECTED_VAL = 2033

MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3.5-2B",
    "zenteiq-ai/Dhir-2B",
    "Telugu-LLM-Labs/Indic-gemma-2b-finetuned-sft-Navarasa-2.0",
]


def detect_locale(path: Path) -> str | None:
    parts_low = {p.lower() for p in path.parts}
    name_low = path.name.lower()
    for loc in LOCALES:
        loc_low = loc.lower()
        if loc_low in parts_low or loc_low in name_low:
            return loc
        short = loc_low.split("-")[0]
        if short in parts_low:
            return loc
    return None


def load_validation_utterances() -> dict[str, list[str]]:
    paths = sorted(DATA_ROOT.rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No parquet files under {DATA_ROOT.resolve()}")

    utts: dict[str, list[str]] = {loc: [] for loc in LOCALES}
    sources: dict[str, list[str]] = {loc: [] for loc in LOCALES}

    for path in paths:
        posix_low = path.as_posix().lower()
        if (
            "validation" not in posix_low
            and "valid" not in posix_low
            and "dev" not in posix_low
        ):
            continue
        loc = detect_locale(path)
        if loc is None:
            continue

        pf = pq.ParquetFile(path)
        names = set(pf.schema_arrow.names)
        if "utt" not in names:
            print("SKIP (no utt column):", path)
            continue
        cols = ["utt"] + [c for c in ("locale", "partition") if c in names]
        data = pf.read(columns=cols).to_pydict()

        n = len(data["utt"])
        keep = [True] * n
        if "locale" in data:
            keep = [keep[i] and data["locale"][i] == loc for i in range(n)]
        if "partition" in data:
            keep = [
                keep[i]
                and str(data["partition"][i]).lower()
                in {"validation", "valid", "dev"}
                for i in range(n)
            ]

        chosen = [data["utt"][i] for i in range(n) if keep[i]]
        if chosen:
            utts[loc].extend(chosen)
            sources[loc].append(f"{path} -> {len(chosen)}")

    for loc in LOCALES:
        print(f"data {loc}: {len(utts[loc])} validation utterances")
        for src in sources[loc]:
            print("  ", src)
        if len(utts[loc]) != EXPECTED_VAL:
            print(f"  WARNING: expected {EXPECTED_VAL}")
    return utts


def p95(lengths: list[int]) -> int:
    ordered = sorted(lengths)
    idx = int(0.95 * len(ordered)) - 1
    idx = max(0, min(len(ordered) - 1, idx))
    return ordered[idx]


def main() -> None:
    utts = load_validation_utterances()
    missing = [loc for loc in LOCALES if not utts[loc]]
    if missing:
        raise SystemExit(f"Missing validation utterances for: {missing}")

    api = HfApi()
    for rid in MODELS:
        print("=" * 96)
        print(rid)

        try:
            info = api.model_info(rid)
            names = [s.rfilename for s in (info.siblings or [])]
            print("  py files:", [n for n in names if n.endswith(".py")])
            tok_files = [
                n
                for n in names
                if any(
                    k in Path(n).name.lower()
                    for k in ("tokenizer", "vocab", "merges", "special_tokens")
                )
            ]
            print("  tokenizer files:", tok_files[:12])
        except Exception as exc:
            print("  model_info error:", type(exc).__name__, exc)

        try:
            cfg = AutoConfig.from_pretrained(rid)
            print(
                "  config:",
                cfg.__class__.__name__,
                "| architectures:",
                getattr(cfg, "architectures", None),
                "| auto_map:",
                getattr(cfg, "auto_map", None),
            )
        except Exception as exc:
            print(
                "  AutoConfig (no remote code) error:",
                type(exc).__name__,
                str(exc)[:240],
            )

        try:
            tok = AutoTokenizer.from_pretrained(rid, use_fast=True)
        except Exception as exc:
            print(
                "  tokenizer load failed (no remote code):",
                type(exc).__name__,
                str(exc)[:300],
            )
            continue

        print(
            "  tokenizer:",
            tok.__class__.__name__,
            "| vocab_size:",
            tok.vocab_size,
            "| model_max_length:",
            tok.model_max_length,
            "| chat_template:",
            bool(getattr(tok, "chat_template", None)),
        )
        print(
            f"  {'locale':6s} {'n':>5s} {'tok/word':>8s} "
            f"{'tok/utt':>8s} {'p95':>4s} {'max':>4s} {'char/tok':>8s}"
        )

        for loc in LOCALES:
            tok_lens: list[int] = []
            words: list[int] = []
            chars: list[int] = []
            for text in utts[loc]:
                tok_lens.append(len(tok.encode(text, add_special_tokens=False)))
                words.append(len(text.split()))
                chars.append(len(text))
            total_tok = sum(tok_lens)
            total_words = sum(words)
            total_chars = sum(chars)
            print(
                f"  {loc:6s} {len(tok_lens):5d} "
                f"{total_tok / total_words:8.4f} "
                f"{total_tok / len(tok_lens):8.2f} "
                f"{p95(tok_lens):4d} {max(tok_lens):4d} "
                f"{total_chars / total_tok:8.3f}"
            )


if __name__ == "__main__":
    main()