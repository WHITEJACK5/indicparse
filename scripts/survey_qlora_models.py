from __future__ import annotations

import json
import re
from importlib.metadata import version
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

CANDIDATES = [
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "CohereLabs/tiny-aya-global",
    "zenteiq-ai/Dhir-2B",
    "Telugu-LLM-Labs/Indic-gemma-2b-finetuned-sft-Navarasa-2.0",
    "google/gemma-3-1b-it",
    "google/gemma-4-E2B-it",
]

LANG_WORDS = ("telugu", "hindi", "languages", "language support", "multilingual")
SIZE_WORDS = ("parameters", "parameter", "context length", "context window", "quantiz")
MODE_WORDS = ("thinking", "instruct", "chat template", "json")


def show_lines(lines: list[str], words: tuple[str, ...], limit: int) -> None:
    shown = 0
    for i, line in enumerate(lines):
        low = line.lower()
        if any(w in low for w in words):
            print(f"   {i:4d}: {line[:260]}")
            shown += 1
            if shown >= limit:
                return


def show_license_section(lines: list[str]) -> None:
    for i, line in enumerate(lines):
        if re.match(r"^#{1,4}\s*(license|licence)\b", line.strip(), re.IGNORECASE):
            print("   [licence section]")
            for x in lines[i : i + 12]:
                print("    ", x[:260])
            return
    print("   [no licence heading found]")


api = HfApi()

for rid in CANDIDATES:
    print("=" * 96)
    print(rid)
    try:
        info = api.model_info(rid, files_metadata=True)
    except Exception as exc:
        print("  model_info error:", type(exc).__name__, exc)
        continue

    lic = [t for t in (info.tags or []) if t.startswith("license:")]
    print(
        "  pipeline:", info.pipeline_tag,
        "| gated:", info.gated,
        "| created:", str(info.created_at)[:10],
        "| downloads:", info.downloads,
    )
    print("  licence tags:", lic)
    sf = getattr(info, "safetensors", None)
    print("  safetensors:", sf)
    files = [s.rfilename for s in (info.siblings or [])]
    print(
        "  files: config.json=", "config.json" in files,
        "| safetensors=", sum(f.endswith(".safetensors") for f in files),
        "| gguf=", sum(f.endswith(".gguf") for f in files),
    )

    try:
        cfg_path = hf_hub_download(rid, "config.json")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        print("  architectures:", cfg.get("architectures"))
        print(
            "  model_type:", cfg.get("model_type"),
            "| cfg transformers_version:", cfg.get("transformers_version"),
        )
        tc = cfg.get("text_config")
        if not isinstance(tc, dict):
            tc = cfg
        wanted = (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "vocab_size",
            "max_position_embeddings",
            "tie_word_embeddings",
            "torch_dtype",
            "dtype",
        )
        print("  config subset:", {k: tc[k] for k in wanted if k in tc})
        print("  nested text_config:", isinstance(cfg.get("text_config"), dict))
    except Exception as exc:
        print("  config error:", type(exc).__name__, exc)

    try:
        readme_path = hf_hub_download(rid, "README.md")
        lines = Path(readme_path).read_text(encoding="utf-8").splitlines()
        print("  README lines:", len(lines))
        print("  [language matches]")
        show_lines(lines, LANG_WORDS, 10)
        print("  [size/mode matches]")
        show_lines(lines, SIZE_WORDS + MODE_WORDS, 10)
        show_license_section(lines)
    except Exception as exc:
        print("  README error:", type(exc).__name__, exc)

print("=" * 96)
print("installed transformers:", version("transformers"))