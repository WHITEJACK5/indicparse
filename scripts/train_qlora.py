"""Train one QLoRA variant and choose the best variant on validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from indicparse.train.qlora import load_config, run_variant, summarize_and_select


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "qlora.yaml",
        help="path to the QLoRA experiment YAML",
    )
    parser.add_argument(
        "--variant",
        help="LoRA variant name from the config (r8, r16, or r32)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue the variant from its newest complete checkpoint",
    )
    parser.add_argument(
        "--select",
        action="store_true",
        help="score completed variants and write selection.json",
    )
    args = parser.parse_args(argv)
    if not args.variant and not args.select:
        parser.error("pass --variant, --select, or both")
    if args.resume and not args.variant:
        parser.error("--resume requires --variant")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.variant:
        metrics = run_variant(config, args.variant, resume=args.resume)
        print(
            json.dumps(
                {
                    "variant": metrics["variant"],
                    "overall": metrics["overall"],
                    "metrics": str(config.runs_dir / args.variant / "metrics.json"),
                    "mlflow_run_id": metrics["mlflow_run_id"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if args.select:
        result = summarize_and_select(config)
        print(
            json.dumps(
                {
                    "chosen": result["chosen"],
                    "chosen_lora_r": result["chosen_lora_r"],
                    "selection": str(config.runs_dir / "selection.json"),
                    "variants": result["variants"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())