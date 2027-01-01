"""D10: run System 4 on the fixed validation sample and write the freeze manifest.

The held-out split is not read here; the D11 entry point reuses the same prompt
builder, client, cache and spend ledger. Every request is checked against the
cache first, and the hard request ledger is written before each network attempt.

    uv run python scripts/run_prompt.py --dry-run
    uv run python scripts/run_prompt.py --smoke
    uv run python scripts/run_prompt.py
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from indicparse.baselines.prompted import (
    FRAME_SCHEMA,
    Decoding,
    PromptClient,
    ResponseCache,
    SpendGuard,
    build_chat_request,
    build_messages,
    build_system_prompt,
    collect_ontology,
    examples_hash,
    http_transport_from_env,
    request_key,
    sample_locale_examples,
    select_few_shot,
    sha256_bytes,
    sha256_text,
)
from indicparse.data.massive import CONFIGS, load_split
from indicparse.eval.generative import prediction_record, summarise_predictions


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_state() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
        return {"commit": commit, "working_tree_clean": status.strip() == ""}
    except Exception:
        return {"commit": None, "working_tree_clean": None}


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100.0 * len(ordered)))
    return ordered[rank - 1]


def _sum_optional(values: list[object]) -> int:
    return sum(value for value in values if isinstance(value, int))


def _operational_summary(records: list[dict], guard: SpendGuard) -> dict:
    latencies = [float(record["latency_seconds"]) for record in records]
    input_values = [record["usage"].get("input_tokens") for record in records]
    output_values = [record["usage"].get("output_tokens") for record in records]
    live = sum(1 for record in records if not record["cached"])
    missing = sum(1 for value in input_values if not isinstance(value, int)) + sum(
        1 for value in output_values if not isinstance(value, int)
    )
    return {
        "n": len(records),
        "live_calls": live,
        "cache_hits": len(records) - live,
        "attempts_this_run": sum(
            int(record["attempts"]) for record in records if not record["cached"]
        ),
        "input_tokens": _sum_optional(input_values),
        "output_tokens": _sum_optional(output_values),
        "reasoning_tokens": _sum_optional(
            [record["usage"].get("reasoning_tokens") for record in records]
        ),
        "billed_input_tokens": _sum_optional(
            [record["usage"].get("billed_input_tokens") for record in records]
        ),
        "billed_output_tokens": _sum_optional(
            [record["usage"].get("billed_output_tokens") for record in records]
        ),
        "usage_missing_examples": missing,
        "actual_cost_usd": 0.0,
        "billing_note": "free Cohere trial key: $0; list price not charged on trial",
        "latency_seconds": {
            "mean": sum(latencies) / len(latencies) if latencies else None,
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
            "max": max(latencies) if latencies else None,
        },
        "ledger_requests_total": guard.total_requests,
        "ledger_remaining_under_cap": guard.remaining,
    }


def _parse_settings(cfg: dict, config_bytes: bytes) -> dict:
    prompt_cfg = cfg["prompt"]
    billing = cfg["billing"]
    sample_cfg = cfg["sample"]

    if cfg["provider"] != "cohere":
        raise SystemExit("System 4 config must use the free Cohere trial API")
    if sample_cfg["split"] != "validation":
        raise SystemExit("D10 runner only evaluates the validation split")
    if billing.get("free_trial") is not True or float(billing.get("budget_usd", -1)) != 0.0:
        raise SystemExit("System 4 requires free_trial: true and budget_usd: 0.0")
    per_language = int(prompt_cfg["few_shot_per_language"])
    if not 5 <= per_language <= 10:
        raise SystemExit("few-shot examples per language must be in 5..10 (spec section 8)")
    if prompt_cfg["system_role"] != "system":
        raise SystemExit("prompt.system_role must be 'system' for the native v2 Chat API")
    if int(sample_cfg["per_locale"]) <= 0:
        raise SystemExit("sample.per_locale must be positive")
    thinking = prompt_cfg.get("thinking")
    if not isinstance(thinking, dict) or thinking.get("type") != "enabled":
        raise SystemExit(
            "prompt.thinking.type must be 'enabled': command-a-plus-05-2026 "
            "rejects disabled thinking with HTTP 400"
        )
    if int(thinking.get("token_budget", 0)) <= 0:
        raise SystemExit("prompt.thinking.token_budget must be positive")

    decoding = Decoding(
        temperature=float(prompt_cfg["temperature"]),
        max_tokens=int(prompt_cfg["max_tokens"]),
        seed=int(prompt_cfg["seed"]),
        thinking_token_budget=int(thinking["token_budget"]),
        top_p=prompt_cfg.get("top_p"),
    )
    return {
        "prompt_cfg": prompt_cfg,
        "billing": billing,
        "sample_cfg": sample_cfg,
        "decoding": decoding,
        "config_sha256": sha256_bytes(config_bytes),
    }


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Run System 4 prompted baseline (validation).")
    parser.add_argument("--config", type=Path, default=Path("configs/prompt.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="render requests and check the cache without network calls or ledger writes",
    )
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="run one sampled validation example per language into runs/prompt/smoke",
    )
    args = parser.parse_args()

    config_bytes = args.config.read_bytes()
    cfg = yaml.safe_load(config_bytes.decode("utf-8"))
    settings = _parse_settings(cfg, config_bytes)
    prompt_cfg = settings["prompt_cfg"]
    billing = settings["billing"]
    sample_cfg = settings["sample_cfg"]
    decoding: Decoding = settings["decoding"]

    train = [ex for name in CONFIGS for ex in load_split(name, "train")]
    validation = [ex for name in CONFIGS for ex in load_split(name, "validation")]
    intents, slots = collect_ontology(train)
    expected_intents = int(cfg["ontology"]["expected_intents"])
    expected_slots = int(cfg["ontology"]["expected_slots"])
    if (len(intents), len(slots)) != (expected_intents, expected_slots):
        raise SystemExit(
            f"ontology mismatch: found {len(intents)} intents and {len(slots)} slots, "
            f"config expects {expected_intents} and {expected_slots}"
        )

    per_language = int(prompt_cfg["few_shot_per_language"])
    few_shot = select_few_shot(
        train,
        per_language=per_language,
        seed=int(prompt_cfg["few_shot_seed"]),
    )
    system_prompt = build_system_prompt(intents, slots, few_shot)
    sample = sample_locale_examples(
        validation,
        per_locale=int(sample_cfg["per_locale"]),
        seed=int(sample_cfg["seed"]),
    )

    if args.smoke:
        records_sample = [
            next(example for example in sample if example.locale == locale)
            for locale in CONFIGS
        ]
    else:
        records_sample = sample

    requests: list[tuple[object, dict]] = []
    for example in records_sample:
        messages = build_messages(system_prompt, example)
        request = build_chat_request(str(cfg["model"]), messages, decoding)
        requests.append((example, request))

    paths = cfg["paths"]
    cache = ResponseCache(Path(paths["cache"]))

    if args.dry_run:
        keys = [request_key(str(cfg["endpoint"]), request) for _, request in requests]
        preview = {
            "mode": "dry_run",
            "provider": cfg["provider"],
            "model": cfg["model"],
            "endpoint": cfg["endpoint"],
            "n_requests": len(requests),
            "unique_requests": len(set(keys)),
            "cache_records": len(cache),
            "cache_hits": sum(1 for key in keys if cache.get(key) is not None),
            "system_prompt_chars": len(system_prompt),
            "system_prompt_sha256": sha256_text(system_prompt),
            "ontology": {
                "n_intents": len(intents),
                "n_slots": len(slots),
                "sha256": sha256_text(
                    "\n".join(intents) + "\n--\n" + "\n".join(slots)
                ),
            },
            "few_shot": {
                "per_language": per_language,
                "seed": int(prompt_cfg["few_shot_seed"]),
                "n": len(few_shot),
                "sha256": examples_hash(few_shot),
            },
            "sample": {
                "per_locale": int(sample_cfg["per_locale"]),
                "seed": int(sample_cfg["seed"]),
                "n": len(sample),
                "sha256": examples_hash(sample),
            },
            "decoding": decoding.as_dict(),
            "config_sha256": settings["config_sha256"],
        }
        print(json.dumps(preview, indent=2))
        return

    guard = SpendGuard(
        Path(paths["spend_ledger"]),
        max_requests=int(billing["max_requests"]),
        free_trial=bool(billing["free_trial"]),
        budget_usd=float(billing["budget_usd"]),
    )
    client = PromptClient(
        endpoint=str(cfg["endpoint"]),
        model=str(cfg["model"]),
        cache=cache,
        guard=guard,
        transport=http_transport_from_env(
            str(cfg["endpoint"]),
            str(cfg["api_key_env"]),
            timeout=float(billing["timeout_seconds"]),
        ),
        min_interval_seconds=float(billing["min_interval_seconds"]),
        max_attempts=int(billing["max_attempts"]),
        max_backoff_seconds=float(billing["max_backoff_seconds"]),
    )

    out_dir = Path(paths["out_dir"])
    if args.smoke:
        out_dir = out_dir / "smoke"
    records: list[dict] = []
    live = 0
    for index, (example, request) in enumerate(requests, start=1):
        completion = client.complete(request)
        record = prediction_record(example, completion.text)
        record.update(
            {
                "cached": completion.cached,
                "attempts": completion.attempts,
                "latency_seconds": completion.latency_seconds,
                "usage": completion.usage,
                "finish_reason": completion.finish_reason,
                "response_id": completion.response_id,
                "response_model": completion.response_model,
                "refusal": completion.refusal,
            }
        )
        records.append(record)
        if not completion.cached:
            live += 1
        if index % 10 == 0 or index == len(requests):
            valid = sum(1 for row in records if row["json_valid"])
            print(
                f"[{index}/{len(requests)}] live={live} "
                f"cache_hits={index - live} json_valid={valid}",
                flush=True,
            )

    overall, per_language_summary = summarise_predictions(records)
    operational = _operational_summary(records, guard)
    metrics = {
        "split": sample_cfg["split"],
        "prompt_version": prompt_cfg["version"],
        "model": cfg["model"],
        "n": len(records),
        "overall": overall,
        "per_language": per_language_summary,
        "operational": operational,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    prompt_path = out_dir / "system_prompt.txt"
    prompt_path.write_text(system_prompt, encoding="utf-8")

    manifest = {
        "system": "prompted_frontier",
        "stage": "smoke" if args.smoke else "D10_validation_frozen",
        "created_at_utc": _utc_now(),
        "provider": cfg["provider"],
        "model": cfg["model"],
        "endpoint": cfg["endpoint"],
        "prompt_version": prompt_cfg["version"],
        "split": sample_cfg["split"],
        "config_sha256": settings["config_sha256"],
        "system_prompt_sha256": sha256_text(system_prompt),
        "system_role": prompt_cfg["system_role"],
        "ontology": {
            "n_intents": len(intents),
            "n_slots": len(slots),
            "sha256": sha256_text("\n".join(intents) + "\n--\n" + "\n".join(slots)),
        },
        "few_shot": {
            "per_language": per_language,
            "seed": int(prompt_cfg["few_shot_seed"]),
            "n": len(few_shot),
            "sha256": examples_hash(few_shot),
            "items": [{"locale": ex.locale, "id": ex.id} for ex in few_shot],
        },
        "sample": {
            "per_locale": int(sample_cfg["per_locale"]),
            "seed": int(sample_cfg["seed"]),
            "n": len(records_sample),
            "sha256": examples_hash(records_sample),
            "items": [
                {"locale": ex.locale, "id": ex.id} for ex in records_sample
            ],
        },
        "decoding": decoding.as_dict(),
        "response_format": {"type": "json_object", "schema": FRAME_SCHEMA},
        "expected_frame_schema": FRAME_SCHEMA,
        "artifacts": {
            "predictions_sha256": sha256_bytes(predictions_path.read_bytes()),
            "metrics_sha256": sha256_bytes(metrics_path.read_bytes()),
            "system_prompt": str(prompt_path),
        },
        "git": _git_state(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "api_usage": operational,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "overall": overall,
                "per_language": per_language_summary,
                "operational": operational,
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
