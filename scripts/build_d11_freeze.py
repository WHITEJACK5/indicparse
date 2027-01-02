"""Build the D11 freeze manifest from measured validation artifacts.

The freeze must exist before `scripts/run_eval.py` can read the held-out split.
This builder refuses to invent missing artifacts: System 2 checkpoints and the
System 3 adapter must already be present under ``runs/final/models`` (see
``docs/results.md`` for where the Kaggle artifacts were stored).

    uv run python scripts/build_d11_freeze.py
    uv run python scripts/build_d11_freeze.py --write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for entry in (str(SRC), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import yaml  # noqa: E402

import run_eval  # noqa: E402

DEFAULT_SYSTEM2_DIR = Path("runs/final/models/system2")
DEFAULT_SYSTEM3_DIR = Path("runs/final/models/system3_r32")
DEFAULT_OUT = Path("docs/d11_freeze.json")
EXPECTED_SEEDS = (13, 14, 15)
EXPECTED_VARIANT = "r32"
CONFIG_FILES = (
    "configs/baseline.yaml",
    "configs/encoder.yaml",
    "configs/qlora.yaml",
    "configs/prompt.yaml",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_json(payload: Any) -> str:
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest().upper()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select_primary_seed(metrics_by_seed: dict[int, dict]) -> int:
    """Highest validation frame_em; tie-break slot_f1, intent_accuracy, lower seed."""
    if not metrics_by_seed:
        raise ValueError("cannot select a primary seed from an empty mapping")

    def key(seed: int) -> tuple[float, float, float, int]:
        overall = metrics_by_seed[seed]["overall"]
        return (
            float(overall["frame_em"]),
            float(overall["slot_f1"]),
            float(overall["intent_accuracy"]),
            -int(seed),
        )

    return max(sorted(metrics_by_seed), key=key)


def system2_artifact_spec(
    models_dir: Path,
    seeds: tuple[int, ...] = EXPECTED_SEEDS,
) -> tuple[dict, list[str]]:
    errors: list[str] = []
    artifact_hashes: dict[str, dict[str, str]] = {}
    validation: dict[str, dict] = {}
    metrics_by_seed: dict[int, dict] = {}
    for seed in seeds:
        seed_dir = Path(models_dir) / f"seed{seed}"
        hashes: dict[str, str] = {}
        for name in ("model.pt", "label_maps.json", "metrics.json"):
            path = seed_dir / name
            if not path.exists():
                errors.append(f"System 2 seed {seed}: missing {path}")
                continue
            hashes[name] = sha256_file(path)
        if len(hashes) != 3:
            continue
        try:
            metrics = read_json(seed_dir / "metrics.json")
        except Exception as exc:
            errors.append(
                f"System 2 seed {seed}: unreadable metrics.json: {type(exc).__name__}: {exc}"
            )
            continue
        if metrics.get("split") != "validation":
            errors.append(
                f"System 2 seed {seed}: metrics split is {metrics.get('split')!r}, "
                "expected validation"
            )
            continue
        if int(metrics.get("seed", -1)) != int(seed):
            errors.append(f"System 2 seed {seed}: metrics seed mismatch")
            continue
        artifact_hashes[f"seed{seed}"] = hashes
        metrics_by_seed[int(seed)] = metrics
        validation[str(seed)] = {
            key: metrics["overall"][key]
            for key in ("intent_accuracy", "slot_f1", "frame_em")
        }

    if errors:
        return {}, errors
    primary_seed = select_primary_seed(metrics_by_seed)
    spec = {
        "models_dir": Path(models_dir).as_posix(),
        "seeds": [int(seed) for seed in seeds],
        "primary_seed": primary_seed,
        "primary_selection_rule": (
            "highest validation frame_em; tie-breakers slot_f1, intent_accuracy, lower seed"
        ),
        "validation_overall": validation,
        "artifact_sha256": artifact_hashes,
    }
    return spec, []


def system3_artifact_spec(
    adapter_dir: Path,
    *,
    selected_variant: str = EXPECTED_VARIANT,
) -> tuple[dict, list[str]]:
    errors: list[str] = []
    adapter_dir = Path(adapter_dir)
    raw = yaml.safe_load((ROOT / "configs/qlora.yaml").read_text(encoding="utf-8"))
    variants = {
        item["name"]: (int(item["r"]), int(item["lora_alpha"]))
        for item in raw["lora"]["variants"]
    }
    if selected_variant not in variants:
        return {}, [f"System 3: variant {selected_variant!r} not in configs/qlora.yaml"]
    expected_r, expected_alpha = variants[selected_variant]

    adapter_config_path = adapter_dir / "adapter_config.json"
    adapter_weights = sorted(adapter_dir.glob("adapter_model.*"))
    metrics_path = adapter_dir / "metrics.json"
    if not adapter_config_path.exists():
        errors.append(f"System 3: missing {adapter_config_path}")
    if not adapter_weights:
        errors.append(f"System 3: no adapter_model.* under {adapter_dir}")
    if not metrics_path.exists():
        errors.append(f"System 3: missing validation metrics {metrics_path}")

    artifact_hashes: dict[str, str] = {}
    if adapter_config_path.exists():
        try:
            adapter = read_json(adapter_config_path)
            if int(adapter.get("r", -1)) != expected_r:
                errors.append(
                    f"System 3 adapter r={adapter.get('r')} != variant {selected_variant} r={expected_r}"
                )
            if int(adapter.get("lora_alpha", -1)) != expected_alpha:
                errors.append(
                    f"System 3 adapter lora_alpha={adapter.get('lora_alpha')} "
                    f"!= {expected_alpha}"
                )
        except Exception as exc:
            errors.append(f"System 3: unreadable adapter_config.json: {exc}")
        artifact_hashes["adapter_config.json"] = sha256_file(adapter_config_path)
    for path in adapter_weights:
        artifact_hashes[path.name] = sha256_file(path)

    validation_overall: dict[str, float] = {}
    if metrics_path.exists():
        try:
            metrics = read_json(metrics_path)
            if metrics.get("split") != "validation":
                errors.append(
                    f"System 3 metrics split is {metrics.get('split')!r}, expected validation"
                )
            if metrics.get("variant") != selected_variant:
                errors.append(
                    f"System 3 metrics variant is {metrics.get('variant')!r}, "
                    f"expected {selected_variant!r}"
                )
            for key in ("json_validity", "intent_accuracy", "slot_f1", "frame_em"):
                validation_overall[key] = float(metrics["overall"][key])
        except Exception as exc:
            errors.append(f"System 3: unreadable metrics.json: {type(exc).__name__}: {exc}")
        artifact_hashes["metrics.json"] = sha256_file(metrics_path)

    if errors:
        return {}, errors
    spec = {
        "adapter_dir": adapter_dir.as_posix(),
        "selected_variant": selected_variant,
        "selection_source": (
            "configs/qlora.yaml variants trained on validation; r32 chosen by highest "
            "frame_em in D8-D9 and recorded in docs/results.md"
        ),
        "validation_overall": validation_overall,
        "artifact_sha256": artifact_hashes,
    }
    return spec, []


def build_freeze_payload(
    *,
    system2_dir: Path = DEFAULT_SYSTEM2_DIR,
    system3_dir: Path = DEFAULT_SYSTEM3_DIR,
    system3_variant: str = EXPECTED_VARIANT,
) -> tuple[dict | None, list[str]]:
    errors: list[str] = []
    os.chdir(ROOT)

    config_hashes: dict[str, str] = {}
    for rel in CONFIG_FILES:
        path = ROOT / rel
        if not path.exists():
            errors.append(f"config missing: {rel}")
        else:
            config_hashes[rel] = sha256_file(path)

    data_manifest = ROOT / "docs/data_manifest.json"
    d10_manifest_path = ROOT / "docs/d10_manifest.json"
    if not data_manifest.exists():
        errors.append("docs/data_manifest.json is missing")
    if not d10_manifest_path.exists():
        errors.append("docs/d10_manifest.json is missing")

    cfg = yaml.safe_load((ROOT / "configs/prompt.yaml").read_text(encoding="utf-8"))
    try:
        assets = run_eval._build_prompt_assets(cfg, {})
    except Exception as exc:
        return None, errors + [f"could not rebuild D10 prompt assets: {exc}"]

    d10 = read_json(d10_manifest_path) if d10_manifest_path.exists() else {}
    if d10:
        checks = {
            "system prompt": (
                run_eval.sha256_text(assets["system_prompt"]),
                d10.get("system_prompt_sha256"),
            ),
            "ontology": (
                assets["ontology_sha256"],
                d10.get("ontology", {}).get("sha256"),
            ),
            "few-shot": (
                run_eval.examples_hash(assets["few_shot"]),
                d10.get("few_shot", {}).get("sha256"),
            ),
            "decoding": (assets["decoding"].as_dict(), d10.get("decoding")),
            "provider": (cfg.get("provider"), d10.get("provider")),
            "model": (cfg.get("model"), d10.get("model")),
            "endpoint": (cfg.get("endpoint"), d10.get("endpoint")),
            "prompt version": (cfg["prompt"]["version"], d10.get("prompt_version")),
        }
        for name, (actual, expected) in checks.items():
            if actual != expected:
                errors.append(
                    f"D10 frozen {name} disagrees with configs/prompt.yaml: "
                    f"expected {expected!r}, got {actual!r}"
                )

    system2_spec, system2_errors = system2_artifact_spec(Path(system2_dir))
    errors.extend(system2_errors)
    system3_spec, system3_errors = system3_artifact_spec(
        Path(system3_dir), selected_variant=system3_variant
    )
    errors.extend(system3_errors)

    try:
        billing = cfg["billing"]
        prompt_cfg = cfg["prompt"]
        sample_cfg = cfg["sample"]
        expected_n = int(sample_cfg["per_locale"]) * len(run_eval.CONFIGS)
        guard = run_eval.SpendGuard(
            Path(cfg["paths"]["spend_ledger"]),
            max_requests=int(billing["max_requests"]),
            free_trial=bool(billing["free_trial"]),
            budget_usd=float(billing["budget_usd"]),
        )
        min_ledger_remaining = expected_n + 100  # D11 sample + D6 code-mixed calls
        if guard.remaining < min_ledger_remaining:
            errors.append(
                f"System 4 ledger has {guard.remaining} requests remaining under cap "
                f"{guard.max_requests}; need at least {min_ledger_remaining}"
            )
        system4_spec = {
            "expected_n": expected_n,
            "provider": cfg["provider"],
            "model": cfg["model"],
            "endpoint": cfg["endpoint"],
            "prompt_version": prompt_cfg["version"],
            "min_ledger_cap": int(billing["max_requests"]),
            "min_ledger_remaining": min_ledger_remaining,
            "reserved_for_codemixed_calls": 100,
            "ledger_entries_at_freeze": guard.total_requests,
            "ledger_remaining_at_freeze": guard.remaining,
        }
    except Exception as exc:
        errors.append(f"System 4 freeze checks failed: {type(exc).__name__}: {exc}")
        system4_spec = {}

    if errors:
        return None, errors

    payload = {
        "version": 1,
        "stage": "D11_freeze",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": (
            "All D11 choices frozen before the single held-out test pass. Changes to "
            "configs, D10 prompt assets, D10 manifest, or model artifacts invalidate "
            "the freeze and are refused by scripts/run_eval.py."
        ),
        "git": run_eval._git_state(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "config_sha256": config_hashes,
        "data_manifest_sha256": sha256_file(data_manifest),
        "d10": {
            "manifest_sha256": sha256_file(d10_manifest_path),
            "predictions_sha256": d10["artifacts"]["predictions_sha256"],
            "metrics_sha256": d10["artifacts"]["metrics_sha256"],
            "system_prompt_sha256": d10["system_prompt_sha256"],
            "ontology_sha256": d10["ontology"]["sha256"],
            "few_shot_sha256": d10["few_shot"]["sha256"],
            "validation_sample_sha256": d10["sample"]["sha256"],
            "config_sha256": d10["config_sha256"],
        },
        "sample": {
            "per_locale": int(sample_cfg["per_locale"]),
            "seed": int(sample_cfg["seed"]),
            "n": expected_n,
        },
        "systems": {
            "system1": {
                "model": "tfidf_char_ngram_logreg",
                "config": "configs/baseline.yaml",
                "checkpoint": None,
                "note": (
                    "Intent-only baseline refit deterministically on the train split "
                    "at D11; no saved checkpoint exists."
                ),
            },
            "system2": system2_spec,
            "system3": system3_spec,
            "system4": system4_spec,
        },
    }
    return payload, []


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build docs/d11_freeze.json from measured artifacts.")
    parser.add_argument("--system2-dir", type=Path, default=DEFAULT_SYSTEM2_DIR)
    parser.add_argument("--system3-dir", type=Path, default=DEFAULT_SYSTEM3_DIR)
    parser.add_argument("--system3-variant", default=EXPECTED_VARIANT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--write", action="store_true", help="write the freeze JSON")
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing freeze file (normally D11 freeze is created once)",
    )
    args = parser.parse_args(argv)

    payload, errors = build_freeze_payload(
        system2_dir=args.system2_dir,
        system3_dir=args.system3_dir,
        system3_variant=args.system3_variant,
    )
    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        raise SystemExit(1)
    assert payload is not None

    out_path = ROOT / args.out
    if out_path.exists() and not args.force and args.write:
        print(
            json.dumps(
                {
                    "ok": False,
                    "errors": [
                        f"{out_path} already exists; the D11 freeze is created once "
                        "(pass --force only if you intentionally invalidate it)"
                    ],
                },
                indent=2,
            )
        )
        raise SystemExit(1)

    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if not args.write:
        print(rendered, end="")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "ok": True,
                "path": out_path.relative_to(ROOT).as_posix(),
                "sha256": sha256_file(out_path),
                "system2_primary_seed": payload["systems"]["system2"]["primary_seed"],
                "system3_variant": payload["systems"]["system3"]["selected_variant"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
