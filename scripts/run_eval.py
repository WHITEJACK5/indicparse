"""D11: single held-out test pass for each frozen system, plus audit manifests.

The only test-split access in the project lives in this audited entry point.
Every choice is checked against `docs/d11_freeze.json` and the D10 validation
manifest before the held-out split is read.

    uv run python scripts/run_eval.py --preflight
    uv run python scripts/run_eval.py --systems all
    uv run python scripts/run_eval.py --systems system4

Each system has a one-time lock under ``runs/final/locks/``. The lock is created
before loading the held-out split and is never removed automatically: a second
attempt refuses instead of silently spending another test pass. For a clean
reproduction from a fresh clone there is no lock and the command runs once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import yaml  # noqa: E402

from indicparse.baselines.prompted import (  # noqa: E402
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
    resolve_api_key,
    sample_locale_examples,
    select_few_shot,
    sha256_bytes,
    sha256_file,
    sha256_text,
)
from indicparse.baselines.tfidf import (  # noqa: E402
    TfidfConfig,
    predict_records,
    train as train_tfidf,
)
from indicparse.data.massive import CONFIGS, Example, load_split  # noqa: E402
from indicparse.eval.generative import (  # noqa: E402
    prediction_record,
    summarise_predictions,
)
from indicparse.eval.latency_cost import latency_summary  # noqa: E402

SYSTEMS = ("system1", "system2", "system3", "system4")
FINAL_DIR = Path("runs/final")
FREEZE_PATH = Path("docs/d11_freeze.json")
D10_MANIFEST_PATH = Path("docs/d10_manifest.json")
DATA_MANIFEST_PATH = Path("docs/data_manifest.json")
MODEL_DIR = Path("runs/final/models")
SYSTEM2_MODELS_DIR = MODEL_DIR / "system2"
SYSTEM3_ADAPTER_DIR = MODEL_DIR / "system3_r32"
LATENCY_SAMPLE_NOTE = (
    "batch size 1 on the fixed 300-example held-out sample (100 per locale, seed 13)"
)


# ---------------------------------------------------------------------------
# Generic helpers


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def write_latency_artifact(
    path: Path,
    *,
    system: str,
    records: list[dict],
    context: dict,
) -> dict:
    """Save per-example batch-1 timings with the shared nearest-rank summary."""
    if not records:
        raise ValueError("cannot write an empty latency artifact")
    rows: list[dict] = []
    for record in records:
        row = {
            "example_id": str(record["example_id"]),
            "locale": str(record["locale"]),
            "latency_seconds": float(record["latency_seconds"]),
        }
        if "cached" in record:
            row["cached"] = bool(record["cached"])
        rows.append(row)
    payload = {
        "system": system,
        **latency_summary([row["latency_seconds"] for row in rows]),
        "context": context,
        "records": rows,
    }
    _write_json(path, payload)
    return payload


def latency_manifest_view(payload: dict) -> dict:
    """Latency summary for a manifest; per-example rows stay in the hashed file."""
    return {key: value for key, value in payload.items() if key != "records"}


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
        paths = [line[3:] for line in status.splitlines() if line.strip()]
        return {
            "commit": commit,
            "working_tree_clean": not paths,
            "dirty_paths": paths,
        }
    except Exception:
        return {"commit": None, "working_tree_clean": None, "dirty_paths": []}


def _environment() -> dict:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            env["cuda_device"] = torch.cuda.get_device_name(0)
            env["cuda_total_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
            )
    except Exception as exc:
        env["torch_error"] = f"{type(exc).__name__}: {exc}"
    return env


def dataset_fingerprint(examples: list[Example]) -> str:
    """Hash full held-out content, including spans, to detect any drift."""
    digest = hashlib.sha256()
    for example in examples:
        row = {
            "id": example.id,
            "locale": example.locale,
            "intent": example.intent,
            "text": example.text,
            "spans": [
                [span.slot, span.value, span.start, span.end]
                for span in example.spans
            ],
        }
        digest.update(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
            + b"\n"
        )
    return digest.hexdigest().upper()


def _mean_sd(values: list[float]) -> dict:
    if not values:
        raise ValueError("cannot summarise an empty metric list")
    return {
        "mean": sum(values) / len(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "values": list(values),
    }


# ---------------------------------------------------------------------------
# Freeze verification and preflight


def load_freeze() -> dict:
    if not FREEZE_PATH.exists():
        raise RuntimeError(
            f"{FREEZE_PATH} is missing; freeze all D11 choices before reading held-out data"
        )
    freeze = _read_json(FREEZE_PATH)
    if freeze.get("version") != 1:
        raise RuntimeError(f"unsupported freeze version in {FREEZE_PATH}")
    return freeze


def _prompt_config(freeze: dict) -> dict:
    raw = yaml.safe_load(Path("configs/prompt.yaml").read_text(encoding="utf-8"))
    return raw


def _build_prompt_assets(cfg: dict, freeze: dict) -> dict:
    train = [ex for locale in CONFIGS for ex in load_split(locale, "train")]
    intents, slots = collect_ontology(train)
    expected = (
        int(cfg["ontology"]["expected_intents"]),
        int(cfg["ontology"]["expected_slots"]),
    )
    if (len(intents), len(slots)) != expected:
        raise RuntimeError(
            f"ontology mismatch: found {len(intents)} intents and {len(slots)} slots, "
            f"config expects {expected}"
        )
    prompt_cfg = cfg["prompt"]
    few_shot = select_few_shot(
        train,
        per_language=int(prompt_cfg["few_shot_per_language"]),
        seed=int(prompt_cfg["few_shot_seed"]),
    )
    system_prompt = build_system_prompt(intents, slots, few_shot)
    thinking = prompt_cfg["thinking"]
    decoding = Decoding(
        temperature=float(prompt_cfg["temperature"]),
        max_tokens=int(prompt_cfg["max_tokens"]),
        seed=int(prompt_cfg["seed"]),
        thinking_token_budget=int(thinking["token_budget"]),
        top_p=prompt_cfg.get("top_p"),
    )
    return {
        "train": train,
        "intents": intents,
        "slots": slots,
        "few_shot": few_shot,
        "system_prompt": system_prompt,
        "decoding": decoding,
        "ontology_sha256": sha256_text(
            "\n".join(intents) + "\n--\n" + "\n".join(slots)
        ),
    }


def _check_common_freeze(freeze: dict) -> tuple[list[str], dict]:
    errors: list[str] = []
    details: dict = {}
    required_configs = {
        "configs/baseline.yaml",
        "configs/encoder.yaml",
        "configs/qlora.yaml",
        "configs/prompt.yaml",
    }
    config_hashes = freeze.get("config_sha256", {})
    if not isinstance(config_hashes, dict):
        errors.append("freeze.config_sha256 must be an object")
        config_hashes = {}
    missing_configs = sorted(required_configs - set(config_hashes))
    for rel in missing_configs:
        errors.append(f"freeze.config_sha256 is missing {rel}")
    for rel, expected in config_hashes.items():
        path = Path(rel)
        if not path.exists():
            errors.append(f"config missing: {rel}")
            continue
        actual = sha256_file(path)
        details[f"config_{rel}_sha256"] = actual
        if actual != expected:
            errors.append(
                f"config hash changed since freeze: {rel} expected {expected} got {actual}"
            )

    if DATA_MANIFEST_PATH.exists():
        data_sha = sha256_file(DATA_MANIFEST_PATH)
        if data_sha != freeze.get("data_manifest_sha256"):
            errors.append(
                "docs/data_manifest.json does not match freeze.data_manifest_sha256"
            )
        details["data_manifest_sha256"] = data_sha
    else:
        errors.append("docs/data_manifest.json is missing")

    if not D10_MANIFEST_PATH.exists():
        errors.append("docs/d10_manifest.json is missing (copy the D10 validation manifest)")
        d10 = None
    else:
        d10_sha = sha256_file(D10_MANIFEST_PATH)
        if d10_sha != freeze.get("d10", {}).get("manifest_sha256"):
            errors.append("docs/d10_manifest.json does not match freeze.d10.manifest_sha256")
        details["d10_manifest_sha256"] = d10_sha
        try:
            d10 = _read_json(D10_MANIFEST_PATH)
            frozen_d10 = freeze.get("d10", {})
            expected_d10 = {
                "predictions_sha256": d10.get("artifacts", {}).get("predictions_sha256"),
                "metrics_sha256": d10.get("artifacts", {}).get("metrics_sha256"),
                "system_prompt_sha256": d10.get("system_prompt_sha256"),
                "ontology_sha256": d10.get("ontology", {}).get("sha256"),
                "few_shot_sha256": d10.get("few_shot", {}).get("sha256"),
            }
            for key, actual in expected_d10.items():
                expected = frozen_d10.get(key)
                if not expected:
                    errors.append(f"freeze.d10.{key} is missing")
                elif actual != expected:
                    errors.append(
                        f"freeze.d10.{key} disagrees with docs/d10_manifest.json"
                    )
        except Exception as exc:
            errors.append(f"could not read D10 manifest fields: {type(exc).__name__}: {exc}")
            d10 = None

    # Prompt construction is verified independently of the billing-cap config hash:
    # the D10 prompt, ontology and few-shot hashes must be unchanged.
    if d10 is not None:
        try:
            cfg = _prompt_config(freeze)
            assets = _build_prompt_assets(cfg, freeze)
            checks = {
                "system_prompt": (
                    sha256_text(assets["system_prompt"]),
                    d10.get("system_prompt_sha256"),
                ),
                "ontology": (
                    assets["ontology_sha256"],
                    d10.get("ontology", {}).get("sha256"),
                ),
                "few_shot": (
                    examples_hash(assets["few_shot"]),
                    d10.get("few_shot", {}).get("sha256"),
                ),
            }
            for name, (actual, expected) in checks.items():
                if actual != expected:
                    errors.append(
                        f"D10 frozen {name} hash changed: expected {expected}, got {actual}"
                    )
            if cfg.get("model") != d10.get("model"):
                errors.append("prompt model changed since D10")
            if cfg.get("endpoint") != d10.get("endpoint"):
                errors.append("prompt endpoint changed since D10")
            if cfg.get("provider") != d10.get("provider"):
                errors.append("prompt provider changed since D10")
            if cfg["prompt"]["version"] != d10.get("prompt_version"):
                errors.append("prompt version changed since D10")
            if assets["decoding"].as_dict() != d10.get("decoding"):
                errors.append("decoding settings changed since D10")
            if examples_hash(assets["few_shot"]) != d10.get("few_shot", {}).get("sha256"):
                errors.append("few-shot examples changed since D10")
            frozen_sample = freeze.get("sample", {})
            cfg_sample = cfg.get("sample", {})
            for key in ("per_locale", "seed"):
                if int(frozen_sample.get(key, -1)) != int(cfg_sample.get(key, -2)):
                    errors.append(
                        f"freeze.sample.{key} disagrees with configs/prompt.yaml sample.{key}"
                    )
            expected_sample_n = int(cfg_sample.get("per_locale", 0)) * len(CONFIGS)
            if int(frozen_sample.get("n", 0)) != expected_sample_n:
                errors.append(
                    f"freeze.sample.n must be {expected_sample_n} "
                    f"(per_locale * {len(CONFIGS)} locales)"
                )
            details["sample"] = {
                "per_locale": int(cfg_sample["per_locale"]),
                "seed": int(cfg_sample["seed"]),
                "n": expected_sample_n,
            }
            details["d10_prompt_checks"] = {
                "system_prompt_sha256": checks["system_prompt"][0],
                "ontology_sha256": checks["ontology"][0],
                "few_shot_sha256": checks["few_shot"][0],
            }
        except Exception as exc:
            errors.append(f"could not rebuild D10 prompt assets: {type(exc).__name__}: {exc}")
    return errors, details


def _check_system1(freeze: dict) -> tuple[list[str], dict]:
    errors: list[str] = []
    details: dict = {}
    try:
        raw = yaml.safe_load(Path("configs/baseline.yaml").read_text(encoding="utf-8"))
        TfidfConfig(
            ngram_min=int(raw["tfidf"]["ngram_range"][0]),
            ngram_max=int(raw["tfidf"]["ngram_range"][1]),
            min_df=int(raw["tfidf"]["min_df"]),
            sublinear_tf=bool(raw["tfidf"]["sublinear_tf"]),
            C=float(raw["logreg"]["C"]),
            max_iter=int(raw["logreg"]["max_iter"]),
            seed=int(raw["logreg"]["random_state"]),
        )
        details["config"] = str(Path("configs/baseline.yaml"))
    except Exception as exc:
        errors.append(f"System 1 config invalid: {type(exc).__name__}: {exc}")
    return errors, details


def _check_system2(freeze: dict) -> tuple[list[str], dict]:
    errors: list[str] = []
    details: dict = {}
    spec = freeze.get("systems", {}).get("system2", {})
    seeds = spec.get("seeds", [])
    models_dir = Path(spec.get("models_dir", ""))
    expected_hashes = spec.get("artifact_sha256", {})
    if not seeds:
        errors.append("freeze.systems.system2.seeds is empty")
    for seed in seeds:
        run_dir = models_dir / f"seed{seed}"
        for name in ("model.pt", "label_maps.json", "metrics.json"):
            path = run_dir / name
            if not path.exists():
                errors.append(f"System 2 seed {seed}: missing {path}")
                continue
            actual = sha256_file(path)
            details[f"seed{seed}_{name}_sha256"] = actual
            seed_hashes = (
                expected_hashes.get(f"seed{seed}")
                if isinstance(expected_hashes, dict)
                else None
            )
            expected = seed_hashes.get(name) if isinstance(seed_hashes, dict) else None
            if not expected:
                errors.append(
                    f"freeze.systems.system2.artifact_sha256.seed{seed}.{name} is missing"
                )
            elif actual != expected:
                errors.append(
                    f"System 2 seed {seed} {name} changed since freeze: "
                    f"expected {expected}, got {actual}"
                )
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            try:
                metrics = _read_json(metrics_path)
                if metrics.get("split") != "validation":
                    errors.append(
                        f"System 2 seed {seed}: metrics split is {metrics.get('split')!r}, "
                        "expected validation"
                    )
                if int(metrics.get("seed", -1)) != int(seed):
                    errors.append(f"System 2 seed {seed}: metrics seed mismatch")
            except Exception as exc:
                errors.append(
                    f"System 2 seed {seed}: unreadable metrics.json: {type(exc).__name__}: {exc}"
                )
    primary = spec.get("primary_seed")
    if primary not in seeds:
        errors.append("freeze.systems.system2.primary_seed must be one of the seeds")
    details["primary_seed"] = primary
    details["models_dir"] = str(models_dir)
    return errors, details


def _check_system3(freeze: dict) -> tuple[list[str], dict]:
    errors: list[str] = []
    details: dict = {}
    spec = freeze.get("systems", {}).get("system3", {})
    adapter_dir = Path(spec.get("adapter_dir", ""))
    adapter_config = adapter_dir / "adapter_config.json"
    adapter_weights = sorted(adapter_dir.glob("adapter_model.*"))
    if not adapter_config.exists():
        errors.append(f"System 3: missing {adapter_config}")
    if not adapter_weights:
        errors.append(f"System 3: no adapter_model.* under {adapter_dir}")
    selected = spec.get("selected_variant")
    details["selected_variant"] = selected
    details["adapter_dir"] = str(adapter_dir)
    expected_hashes = spec.get("artifact_sha256", {})
    if not isinstance(expected_hashes, dict) or not expected_hashes:
        errors.append("freeze.systems.system3.artifact_sha256 is missing or empty")
        expected_hashes = {}
    if adapter_config.exists() and "adapter_config.json" not in expected_hashes:
        errors.append("freeze.systems.system3.artifact_sha256 does not cover adapter_config.json")
    for path in adapter_weights:
        if path.name not in expected_hashes:
            errors.append(
                f"freeze.systems.system3.artifact_sha256 does not cover {path.name}"
            )
    for name, expected in sorted(expected_hashes.items()):
        path = adapter_dir / name
        if not path.exists():
            errors.append(f"System 3: frozen artifact missing: {path}")
            continue
        actual = sha256_file(path)
        details[f"artifact_{name}_sha256"] = actual
        if actual != expected:
            errors.append(
                f"System 3 artifact changed since freeze: {name} "
                f"expected {expected}, got {actual}"
            )
    try:
        raw = yaml.safe_load(Path("configs/qlora.yaml").read_text(encoding="utf-8"))
        variants = {
            item["name"]: (int(item["r"]), int(item["lora_alpha"]))
            for item in raw["lora"]["variants"]
        }
        if selected not in variants:
            errors.append(f"System 3: selected variant {selected!r} not in config")
        elif adapter_config.exists():
            expected_r, expected_alpha = variants[selected]
            adapter = _read_json(adapter_config)
            if int(adapter.get("r", -1)) != expected_r:
                errors.append(
                    f"System 3 adapter r={adapter.get('r')} != frozen {selected} r={expected_r}"
                )
            if int(adapter.get("lora_alpha", -1)) != expected_alpha:
                errors.append(
                    f"System 3 adapter lora_alpha={adapter.get('lora_alpha')} "
                    f"!= frozen {expected_alpha}"
                )
            details.update(
                {
                    f"adapter_weights_{index}_sha256": sha256_file(path)
                    for index, path in enumerate(adapter_weights)
                }
            )
            details["adapter_weights"] = [str(path) for path in adapter_weights]
    except Exception as exc:
        errors.append(f"System 3 config check failed: {type(exc).__name__}: {exc}")
    return errors, details


def _check_system4(freeze: dict) -> tuple[list[str], dict]:
    errors: list[str] = []
    details: dict = {}
    try:
        cfg = _prompt_config(freeze)
        prompt_cfg = cfg["prompt"]
        billing = cfg["billing"]
        if cfg.get("provider") != "cohere":
            errors.append("System 4 provider must be cohere")
        if prompt_cfg.get("system_role") != "system":
            errors.append("System 4 system_role must be system")
        if int(prompt_cfg.get("few_shot_per_language", 0)) not in range(5, 11):
            errors.append("System 4 few_shot_per_language must be in 5..10")
        if billing.get("free_trial") is not True or float(billing.get("budget_usd", -1)) != 0.0:
            errors.append("System 4 must use free_trial: true and budget_usd: 0.0")
        thinking = prompt_cfg.get("thinking", {})
        if thinking.get("type") != "enabled" or int(thinking.get("token_budget", 0)) <= 0:
            errors.append("System 4 thinking must be enabled with positive token_budget")
        spec = freeze.get("systems", {}).get("system4", {})
        expected_n = int(spec.get("expected_n", 0))
        if expected_n != int(cfg["sample"]["per_locale"]) * len(CONFIGS):
            errors.append(
                f"System 4 expected_n={expected_n} does not equal sample.per_locale*locales"
            )
        for key, config_key in (
            ("provider", "provider"),
            ("model", "model"),
            ("endpoint", "endpoint"),
            ("prompt_version", "prompt_version"),
        ):
            frozen_value = spec.get(key)
            if frozen_value is None:
                errors.append(f"freeze.systems.system4.{key} is missing")
            else:
                actual_value = (
                    prompt_cfg["version"] if key == "prompt_version" else cfg.get(config_key)
                )
                if frozen_value != actual_value:
                    errors.append(
                        f"freeze.systems.system4.{key}={frozen_value!r} disagrees with config {actual_value!r}"
                    )
        env_name = str(cfg["api_key_env"])
        try:
            key = resolve_api_key(env_name)
            details["api_key_present"] = bool(key)
        except Exception as exc:
            errors.append(f"System 4 API key: {exc}")
        guard = SpendGuard(
            Path(cfg["paths"]["spend_ledger"]),
            max_requests=int(billing["max_requests"]),
            free_trial=bool(billing["free_trial"]),
            budget_usd=float(billing["budget_usd"]),
        )
        details["ledger_requests_total"] = guard.total_requests
        details["ledger_remaining"] = guard.remaining
        details["max_requests"] = guard.max_requests
        min_remaining = int(spec.get("min_ledger_remaining", 0))
        if min_remaining < expected_n:
            errors.append(
                "freeze.systems.system4.min_ledger_remaining must cover expected_n "
                f"({expected_n})"
            )
        if guard.remaining < max(expected_n, min_remaining):
            errors.append(
                f"System 4 hard cap has only {guard.remaining} requests remaining, "
                f"need at least {max(expected_n, min_remaining)} "
                f"(expected_n={expected_n}, min_ledger_remaining={min_remaining})"
            )
        min_cap = int(spec.get("min_ledger_cap", 0))
        if guard.max_requests < min_cap:
            errors.append(
                f"System 4 hard cap {guard.max_requests} below frozen minimum {min_cap}"
            )
        details["sample_rule"] = {
            "per_locale": int(cfg["sample"]["per_locale"]),
            "seed": int(cfg["sample"]["seed"]),
        }
    except Exception as exc:
        errors.append(f"System 4 preflight failed: {type(exc).__name__}: {exc}")
    return errors, details


def preflight(freeze: dict, systems: list[str]) -> dict:
    errors, details = _check_common_freeze(freeze)
    per_system: dict[str, dict] = {}
    checks = {
        "system1": _check_system1,
        "system2": _check_system2,
        "system3": _check_system3,
        "system4": _check_system4,
    }
    for system in systems:
        sys_errors, sys_details = checks[system](freeze)
        errors.extend(f"{system}: {error}" for error in sys_errors)
        per_system[system] = {"ok": not sys_errors, "errors": sys_errors, "details": sys_details}
    return {"ok": not errors, "errors": errors, "common": details, "systems": per_system}


# ---------------------------------------------------------------------------
# One-time test locks and sample manifest


def _lock_path(system: str) -> Path:
    return FINAL_DIR / "locks" / f"{system}.started.json"


def begin_locks(systems: list[str], command: list[str], freeze_sha: str) -> list[Path]:
    paths = {system: _lock_path(system) for system in systems}
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise RuntimeError(
            "single-test lock already exists (a second held-out pass is refused): "
            + ", ".join(existing)
        )
    paths_dir = FINAL_DIR / "locks"
    paths_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for system in systems:
        path = paths[system]
        payload = {
            "system": system,
            "status": "started",
            "started_at_utc": _utc_now(),
            "git": _git_state(),
            "command": command,
            "freeze_sha256": freeze_sha,
            "note": (
                "This lock is created before the held-out split is read and is not "
                "removed automatically; one final test pass per system."
            ),
        }
        with path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        created.append(path)
    return created


def ensure_test_sample(sample: list[Example], dataset_sha: str) -> dict:
    path = FINAL_DIR / "test_sample.json"
    sample_hash = examples_hash(sample)
    items = [{"locale": ex.locale, "id": ex.id} for ex in sample]
    payload = {
        "split": "test",
        "n": len(sample),
        "sha256": sample_hash,
        "dataset_sha256": dataset_sha,
        "items": items,
    }
    if path.exists():
        existing = _read_json(path)
        for key in ("n", "sha256", "dataset_sha256", "items"):
            if existing.get(key) != payload[key]:
                raise RuntimeError(
                    f"{path} disagrees with the current held-out sample on {key}; "
                    "the frozen sample rule or data changed"
                )
        return existing
    payload["created_at_utc"] = _utc_now()
    _write_json(path, payload)
    return payload


def _test_sample_payload(sample: list[Example], dataset_sha: str) -> dict:
    return {
        "n": len(sample),
        "per_locale": len(sample) // len(CONFIGS),
        "seed": 13,
        "sha256": examples_hash(sample),
        "dataset_sha256": dataset_sha,
        "items": [{"locale": ex.locale, "id": ex.id} for ex in sample],
    }


# ---------------------------------------------------------------------------
# Base manifest


def _base_manifest(
    *,
    system: str,
    system_name: str,
    test_n: int,
    dataset_sha: str,
    sample: list[Example],
    freeze_sha: str,
    artifacts: dict,
    extra: dict,
) -> dict:
    return {
        "system": system,
        "system_name": system_name,
        "stage": "D11_final_test",
        "created_at_utc": _utc_now(),
        "git": _git_state(),
        "environment": _environment(),
        "freeze_sha256": freeze_sha,
        "dataset": {
            "name": "AmazonScience/massive",
            "revision": "ed58ac423a2f4121720918bf5301577edce4ffd3",
            "split": "test",
            "n_full": test_n,
            "dataset_sha256": dataset_sha,
        },
        "test_sample": _test_sample_payload(sample, dataset_sha),
        "artifacts": artifacts,
        **extra,
    }


# ---------------------------------------------------------------------------
# System 1


def _intent_only_metrics(records: list[dict]) -> tuple[dict, dict[str, dict]]:
    def group(rows: list[dict]) -> dict:
        n = len(rows)
        accuracy = sum(1 for row in rows if row["intent_correct"]) / n if n else 0.0
        return {
            "n": n,
            "intent_accuracy": accuracy,
            "slot_f1": None,
            "frame_em": None,
            "json_validity": None,
        }

    by_locale: dict[str, list[dict]] = {}
    for record in records:
        by_locale.setdefault(record["locale"], []).append(record)
    return (
        group(records),
        {locale: group(rows) for locale, rows in sorted(by_locale.items())},
    )


def run_system1(
    test: list[Example],
    sample: list[Example],
    freeze: dict,
    freeze_sha: str,
) -> dict:
    out_dir = FINAL_DIR / "system1"
    raw = yaml.safe_load(Path("configs/baseline.yaml").read_text(encoding="utf-8"))
    config = TfidfConfig(
        ngram_min=int(raw["tfidf"]["ngram_range"][0]),
        ngram_max=int(raw["tfidf"]["ngram_range"][1]),
        min_df=int(raw["tfidf"]["min_df"]),
        sublinear_tf=bool(raw["tfidf"]["sublinear_tf"]),
        C=float(raw["logreg"]["C"]),
        max_iter=int(raw["logreg"]["max_iter"]),
        seed=int(raw["logreg"]["random_state"]),
    )
    train_examples = [ex for locale in CONFIGS for ex in load_split(locale, "train")]
    started = time.perf_counter()
    pipeline = train_tfidf(config, train_examples)
    train_seconds = time.perf_counter() - started
    started_pred = time.perf_counter()
    records = predict_records(pipeline, test)
    predict_seconds = time.perf_counter() - started_pred
    if not sample:
        raise RuntimeError("System 1 latency benchmark needs a non-empty fixed sample")
    pipeline.predict([sample[0].text])  # warm-up, excluded from latency records
    latency_records: list[dict] = []
    for example in sample:
        started_latency = time.perf_counter()
        pipeline.predict([example.text])
        latency_records.append(
            {
                "example_id": example.id,
                "locale": example.locale,
                "latency_seconds": time.perf_counter() - started_latency,
            }
        )
    latency_path = out_dir / "latency.json"
    latency_payload = write_latency_artifact(
        latency_path,
        system="system1",
        records=latency_records,
        context={
            "note": (
                "Per-example pipeline.predict on one utterance (batch size 1) after "
                "fitting; one warm-up call excluded; wall-clock includes TF-IDF "
                "transform and logistic-regression prediction."
            ),
            "train_examples": len(train_examples),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
    )
    overall, per_language = _intent_only_metrics(records)
    metrics = {
        "system": "tfidf_logreg",
        "split": "test",
        "config": asdict(config),
        "n": len(records),
        "overall": overall,
        "per_language": per_language,
        "operational": {
            "train_examples": len(train_examples),
            "train_seconds": train_seconds,
            "test_predict_seconds": predict_seconds,
            "latency_seconds": {
                key: latency_payload[key] for key in ("mean", "p50", "p95", "max")
            },
            "latency_artifact": str(latency_path),
            "slot_f1": "n/a: intent-only system has no slot head",
            "frame_em": "n/a: intent-only system has no slot head",
        },
    }
    predictions_path = out_dir / "predictions.jsonl"
    metrics_path = out_dir / "metrics.json"
    _write_jsonl(predictions_path, records)
    _write_json(metrics_path, metrics)
    manifest = _base_manifest(
        system="system1",
        system_name="TF-IDF char n-grams + logistic regression (intent only)",
        test_n=len(test),
        dataset_sha=dataset_fingerprint(test),
        sample=sample,
        freeze_sha=freeze_sha,
        artifacts={
            "predictions_sha256": sha256_file(predictions_path),
            "metrics_sha256": sha256_file(metrics_path),
            "latency_sha256": sha256_file(latency_path),
        },
        extra={
            "config_sha256": {"configs/baseline.yaml": sha256_file(Path("configs/baseline.yaml"))},
            "latency": latency_manifest_view(latency_payload),
        },
    )
    _write_json(out_dir / "manifest.json", manifest)
    return {"metrics": metrics, "manifest": manifest}


# ---------------------------------------------------------------------------
# System 2


def _aggregate_encoder_metrics(per_seed: dict[str, dict], primary_seed: int) -> dict:
    keys = ("intent_accuracy", "slot_precision", "slot_recall", "slot_f1", "frame_em")
    overall = {
        key: _mean_sd([seed_metrics["overall"][key] for seed_metrics in per_seed.values()])
        for key in keys
    }
    # raw counts are additive; spread across seeds is reported on the rates above
    for key in ("true_positives", "false_positives", "false_negatives"):
        overall[key] = {
            "mean": sum(
                seed_metrics["overall"][key] for seed_metrics in per_seed.values()
            )
            / len(per_seed)
        }
    per_language: dict[str, dict] = {}
    locales = sorted(next(iter(per_seed.values()))["per_language"])
    for locale in locales:
        per_language[locale] = {
            key: _mean_sd(
                [
                    seed_metrics["per_language"][locale][key]
                    for seed_metrics in per_seed.values()
                ]
            )
            for key in keys
        }
        per_language[locale]["n"] = next(
            iter(per_seed.values())
        )["per_language"][locale]["n"]
    return {
        "system": "joint_encoder",
        "split": "test",
        "seeds": [int(seed) for seed in per_seed],
        "primary_seed": int(primary_seed),
        "n": next(iter(per_seed.values()))["overall"]["n"],
        "overall": overall,
        "per_language": per_language,
        "note": (
            f"Primary seed {primary_seed} was chosen on validation (highest frame_em, "
            "then slot_f1, intent_accuracy, lower seed); all seeds are reported so seed "
            "spread is visible. Per-seed predictions are saved separately."
        ),
    }


def run_system2(
    test: list[Example],
    sample: list[Example],
    freeze: dict,
    freeze_sha: str,
) -> dict:
    from transformers import AutoTokenizer

    from indicparse.train.encoder import (
        RunConfig,
        benchmark_latency,
        evaluate,
        load_trained_encoder,
        summarise,
    )

    try:
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(f"PyTorch is required for System 2: {exc}") from None

    spec = freeze["systems"]["system2"]
    seeds = [int(seed) for seed in spec["seeds"]]
    primary_seed = int(spec["primary_seed"])
    models_dir = Path(spec["models_dir"])
    run_config = RunConfig.from_yaml(Path("configs/encoder.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(run_config.model_name)

    out_root = FINAL_DIR / "system2"
    per_seed: dict[str, dict] = {}
    artifacts: dict = {}
    latency_payload: dict | None = None
    latency_path = out_root / "latency.json"
    for seed in seeds:
        run_dir = models_dir / f"seed{seed}"
        model, intent2id, label2id = load_trained_encoder(run_dir, run_config, device)
        records = evaluate(
            model,
            test,
            tokenizer,
            intent2id,
            label2id,
            run_config.max_length,
            run_config.batch_size,
            device,
        )
        scores, per_language = summarise(records)
        metrics = {
            "system": "joint_encoder",
            "seed": seed,
            "split": "test",
            "config": asdict(run_config),
            "overall": asdict(scores),
            "per_language": per_language,
        }
        seed_dir = out_root / f"seed{seed}"
        predictions_path = seed_dir / "predictions.jsonl"
        metrics_path = seed_dir / "metrics.json"
        _write_jsonl(predictions_path, records)
        _write_json(metrics_path, metrics)
        per_seed[str(seed)] = metrics
        artifacts[f"seed{seed}"] = {
            "predictions_sha256": sha256_file(predictions_path),
            "metrics_sha256": sha256_file(metrics_path),
            "model_sha256": sha256_file(run_dir / "model.pt"),
            "label_maps_sha256": sha256_file(run_dir / "label_maps.json"),
        }
        if seed == primary_seed:
            if not sample:
                raise RuntimeError("System 2 latency benchmark needs a non-empty sample")
            benchmark_latency(
                model,
                [sample[0]],
                tokenizer,
                intent2id,
                label2id,
                run_config.max_length,
                device,
            )
            latency_records = benchmark_latency(
                model,
                sample,
                tokenizer,
                intent2id,
                label2id,
                run_config.max_length,
                device,
            )
            latency_payload = write_latency_artifact(
                latency_path,
                system="system2",
                records=latency_records,
                context={
                    "note": (
                        "Primary-seed batch-1 wall-clock per request including "
                        "tokenization, forward pass and BIO decoding; model loading "
                        "and one-example warm-up excluded."
                    ),
                    "model_name": run_config.model_name,
                    "seed": seed,
                    "max_length": run_config.max_length,
                    "device": str(device),
                    "cuda_device": (
                        torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
                    ),
                    "torch": torch.__version__,
                    "platform": platform.platform(),
                },
            )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if latency_payload is None:
        raise RuntimeError("primary seed was not among the evaluated System 2 seeds")
    artifacts["latency_sha256"] = sha256_file(latency_path)
    summary = _aggregate_encoder_metrics(per_seed, primary_seed)
    _write_json(out_root / "summary.json", summary)
    artifacts["summary_sha256"] = sha256_file(out_root / "summary.json")
    manifest = _base_manifest(
        system="system2",
        system_name=f"joint MuRIL encoder ({len(seeds)} seeds, primary seed {primary_seed})",
        test_n=len(test),
        dataset_sha=dataset_fingerprint(test),
        sample=sample,
        freeze_sha=freeze_sha,
        artifacts=artifacts,
        extra={
            "config_sha256": {"configs/encoder.yaml": sha256_file(Path("configs/encoder.yaml"))},
            "seeds": seeds,
            "primary_seed": primary_seed,
            "models_dir": str(models_dir),
            "summary": summary,
            "latency": latency_manifest_view(latency_payload),
        },
    )
    _write_json(out_root / "manifest.json", manifest)
    return {"summary": summary, "manifest": manifest}


# ---------------------------------------------------------------------------
# System 3


def run_system3(
    test: list[Example],
    sample: list[Example],
    freeze: dict,
    freeze_sha: str,
) -> dict:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(f"PyTorch is required for System 3: {exc}") from None

    from indicparse.train.qlora import (
        benchmark_generation_latency,
        generate_predictions,
        load_config,
        load_qlora_for_inference,
        load_qlora_tokenizer,
    )

    spec = freeze["systems"]["system3"]
    selected = str(spec["selected_variant"])
    adapter_dir = Path(spec["adapter_dir"])
    qlora_config = load_config(Path("configs/qlora.yaml"))
    variant = qlora_config.variant(selected)
    if not torch.cuda.is_available():
        raise RuntimeError("System 3 final generation requires a CUDA GPU for 4-bit QLoRA")
    device = torch.device("cuda:0")
    tokenizer = load_qlora_tokenizer(qlora_config)
    pad_id = int(tokenizer.pad_token_id)
    model = load_qlora_for_inference(qlora_config, adapter_dir)

    out_dir = FINAL_DIR / "system3"
    partial_path = out_dir / "predictions.partial.jsonl"
    if partial_path.exists():
        raise RuntimeError(
            f"{partial_path} already exists; refusing to append to a previous attempt"
        )
    started = time.perf_counter()
    records = generate_predictions(
        model,
        tokenizer,
        test,
        max_new_tokens=qlora_config.max_new_tokens,
        batch_size=qlora_config.generation_batch_size,
        pad_token_id=pad_id,
        device="cuda:0",
        partial_path=partial_path,
    )
    generation_seconds = time.perf_counter() - started
    if not sample:
        raise RuntimeError("System 3 latency benchmark needs a non-empty sample")
    benchmark_generation_latency(
        model,
        tokenizer,
        [sample[0]],
        max_new_tokens=qlora_config.max_new_tokens,
        pad_token_id=pad_id,
        device="cuda:0",
    )
    latency_records = benchmark_generation_latency(
        model,
        tokenizer,
        sample,
        max_new_tokens=qlora_config.max_new_tokens,
        pad_token_id=pad_id,
        device="cuda:0",
    )
    latency_path = out_dir / "latency.json"
    latency_payload = write_latency_artifact(
        latency_path,
        system="system3",
        records=latency_records,
        context={
            "note": (
                "Batch-1 wall-clock per request from chat-template tokenization "
                "through generation, decode and JSON parsing; model loading and "
                "one-example warm-up excluded. Final-test generation used the "
                "configured generation_batch_size; latency is always batch size 1."
            ),
            "model_id": qlora_config.model_id,
            "model_revision": qlora_config.revision,
            "variant": selected,
            "max_new_tokens": qlora_config.max_new_tokens,
            "generation_batch_size_test": qlora_config.generation_batch_size,
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
        },
    )
    overall, per_language = summarise_predictions(records)
    metrics = {
        "system": "qlora_small_llm",
        "split": "test",
        "model": qlora_config.model_id,
        "revision": qlora_config.revision,
        "variant": selected,
        "n": len(records),
        "overall": overall,
        "per_language": per_language,
        "operational": {
            "generation_batch_size": qlora_config.generation_batch_size,
            "max_new_tokens": qlora_config.max_new_tokens,
            "generation_seconds": generation_seconds,
            "generation_seconds_per_example": generation_seconds / max(1, len(records)),
            "latency_seconds": {
                key: latency_payload[key] for key in ("mean", "p50", "p95", "max")
            },
            "latency_artifact": str(latency_path),
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
        },
    }
    predictions_path = out_dir / "predictions.jsonl"
    metrics_path = out_dir / "metrics.json"
    _write_jsonl(predictions_path, records)
    _write_json(metrics_path, metrics)
    # Output is complete; remove the resumable partial copy.
    if partial_path.exists():
        partial_path.unlink()
    adapter_artifacts = {
        path.name: sha256_file(path)
        for path in sorted(adapter_dir.iterdir())
        if path.is_file() and path.name.startswith("adapter_")
    }
    manifest = _base_manifest(
        system="system3",
        system_name=f"QLoRA-tuned {qlora_config.model_id} ({variant.name})",
        test_n=len(test),
        dataset_sha=dataset_fingerprint(test),
        sample=sample,
        freeze_sha=freeze_sha,
        artifacts={
            "predictions_sha256": sha256_file(predictions_path),
            "metrics_sha256": sha256_file(metrics_path),
            "latency_sha256": sha256_file(latency_path),
            **{f"adapter_{name}": digest for name, digest in adapter_artifacts.items()},
        },
        extra={
            "config_sha256": {"configs/qlora.yaml": sha256_file(Path("configs/qlora.yaml"))},
            "model_id": qlora_config.model_id,
            "model_revision": qlora_config.revision,
            "variant": {
                "name": variant.name,
                "r": variant.r,
                "lora_alpha": variant.lora_alpha,
            },
            "adapter_dir": str(adapter_dir),
            "latency": latency_manifest_view(latency_payload),
        },
    )
    _write_json(out_dir / "manifest.json", manifest)
    return {"metrics": metrics, "manifest": manifest}


# ---------------------------------------------------------------------------
# System 4


def _sum_optional(values: list[object]) -> int:
    return sum(value for value in values if isinstance(value, int))


def _operational_summary(records: list[dict], guard: SpendGuard) -> dict:
    latencies = [float(record["latency_seconds"]) for record in records]
    summary = latency_summary(latencies)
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
            key: summary[key] for key in ("mean", "p50", "p95", "max")
        },
        "ledger_requests_total": guard.total_requests,
        "ledger_remaining_under_cap": guard.remaining,
    }


def run_system4(
    full_test_n: int,
    dataset_sha: str,
    sample: list[Example],
    freeze: dict,
    freeze_sha: str,
) -> dict:
    cfg = _prompt_config(freeze)
    billing = cfg["billing"]
    prompt_cfg = cfg["prompt"]
    assets = _build_prompt_assets(cfg, freeze)
    system_prompt = assets["system_prompt"]
    decoding = assets["decoding"]
    requests: list[tuple[Example, dict]] = []
    for example in sample:
        messages = build_messages(system_prompt, example)
        request = build_chat_request(str(cfg["model"]), messages, decoding)
        requests.append((example, request))

    paths = cfg["paths"]
    cache = ResponseCache(Path(paths["cache"]))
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

    out_dir = FINAL_DIR / "system4"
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
                f"[system4 {index}/{len(requests)}] live={live} "
                f"cache_hits={index - live} json_valid={valid}",
                flush=True,
            )

    latency_path = out_dir / "latency.json"
    latency_payload = write_latency_artifact(
        latency_path,
        system="system4",
        records=records,
        context={
            "note": (
                "PromptClient wall-clock latency per request at batch size 1, "
                "including network time and any retry; cached rows reuse the "
                "latency recorded when the response was first fetched."
            ),
            "provider": cfg["provider"],
            "model": cfg["model"],
            "endpoint": cfg["endpoint"],
            "prompt_version": prompt_cfg["version"],
            "live_calls": sum(1 for record in records if not record["cached"]),
            "cache_hits": sum(1 for record in records if record["cached"]),
        },
    )
    overall, per_language_summary = summarise_predictions(records)
    operational = _operational_summary(records, guard)
    metrics = {
        "system": "prompted_frontier",
        "split": "test",
        "prompt_version": prompt_cfg["version"],
        "model": cfg["model"],
        "n": len(records),
        "overall": overall,
        "per_language": per_language_summary,
        "operational": operational,
        "comparison_note": (
            f"System 4 is evaluated on the fixed {len(sample)}-example held-out sample "
            f"({int(freeze['sample']['per_locale'])} per language, "
            f"seed {int(freeze['sample']['seed'])}). Paired comparisons with Systems 1-3 "
            "use this same sample; their full-test metrics are reported separately."
        ),
    }
    predictions_path = out_dir / "predictions.jsonl"
    metrics_path = out_dir / "metrics.json"
    prompt_path = out_dir / "system_prompt.txt"
    _write_jsonl(predictions_path, records)
    _write_json(metrics_path, metrics)
    prompt_path.write_text(system_prompt, encoding="utf-8")
    manifest = _base_manifest(
        system="system4",
        system_name=f"prompted Cohere {cfg['model']} ({len(records)}-example sample)",
        test_n=full_test_n,
        dataset_sha=dataset_sha,
        sample=sample,
        freeze_sha=freeze_sha,
        artifacts={
            "predictions_sha256": sha256_file(predictions_path),
            "metrics_sha256": sha256_file(metrics_path),
            "latency_sha256": sha256_file(latency_path),
            "system_prompt_sha256": sha256_text(system_prompt),
        },
        extra={
            "config_sha256": {"configs/prompt.yaml": sha256_file(Path("configs/prompt.yaml"))},
            "sample_dataset_sha256": dataset_fingerprint(sample),
            "provider": cfg["provider"],
            "model": cfg["model"],
            "endpoint": cfg["endpoint"],
            "prompt_version": prompt_cfg["version"],
            "system_prompt_sha256": sha256_text(system_prompt),
            "ontology": {
                "n_intents": len(assets["intents"]),
                "n_slots": len(assets["slots"]),
                "sha256": assets["ontology_sha256"],
            },
            "few_shot": {
                "per_language": int(prompt_cfg["few_shot_per_language"]),
                "seed": int(prompt_cfg["few_shot_seed"]),
                "n": len(assets["few_shot"]),
                "sha256": examples_hash(assets["few_shot"]),
            },
            "decoding": decoding.as_dict(),
            "response_format": {"type": "json_object", "schema": FRAME_SCHEMA},
            "api_usage": operational,
            "latency": latency_manifest_view(latency_payload),
        },
    )
    _write_json(out_dir / "manifest.json", manifest)
    return {"metrics": metrics, "manifest": manifest}


# ---------------------------------------------------------------------------
# Entry point


def load_heldout_examples() -> list[Example]:
    """The single audited held-out loader; called only after preflight + locks."""
    return [
        example
        for locale in CONFIGS
        for example in load_split(locale, "test", allow_test=True)
    ]


def _resolve_systems(raw: list[str]) -> list[str]:
    selected: list[str] = []
    for item in raw:
        if item == "all":
            for system in SYSTEMS:
                if system not in selected:
                    selected.append(system)
        elif item in SYSTEMS:
            if item not in selected:
                selected.append(item)
        else:
            raise SystemExit(f"unknown system {item!r}; choose from {SYSTEMS} or 'all'")
    return selected


def main() -> None:
    os.chdir(ROOT)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="D11 single held-out test evaluator.")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["all"],
        help="subset of system1..system4 or 'all' (default: all)",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="verify freeze, configs and artifacts without reading held-out data",
    )
    args = parser.parse_args()
    systems = _resolve_systems(args.systems)

    try:
        freeze = load_freeze()
    except Exception as exc:
        print(json.dumps({"ok": False, "errors": [str(exc)]}, indent=2))
        raise SystemExit(1)

    freeze_sha = sha256_file(FREEZE_PATH)
    report = preflight(freeze, systems)
    if args.preflight:
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["ok"] else 1)

    if not report["ok"]:
        print(
            json.dumps(
                {
                    "ok": False,
                    "stage": "preflight_failed_test_not_touched",
                    "errors": report["errors"],
                },
                indent=2,
            )
        )
        raise SystemExit(1)

    locks = begin_locks(systems, [sys.executable, *sys.argv], freeze_sha)
    print(f"locks created: {[str(path) for path in locks]}", flush=True)
    test = load_heldout_examples()
    dataset_sha = dataset_fingerprint(test)
    sample_cfg = freeze["sample"]
    sample = sample_locale_examples(
        test,
        per_locale=int(sample_cfg["per_locale"]),
        seed=int(sample_cfg["seed"]),
    )
    expected_sample_n = int(sample_cfg["per_locale"]) * len(CONFIGS)
    if len(sample) != expected_sample_n:
        raise RuntimeError(
            f"held-out sample has {len(sample)} examples, expected {expected_sample_n}"
        )
    ensure_test_sample(sample, dataset_sha)
    print(
        f"held-out split loaded once: {len(test)} examples, "
        f"dataset_sha256={dataset_sha}, sample={len(sample)}",
        flush=True,
    )

    for system in systems:
        print(f"=== {system} ===", flush=True)
        started = time.perf_counter()
        if system == "system1":
            result = run_system1(test, sample, freeze, freeze_sha)
            print(json.dumps(result["metrics"]["overall"], indent=2), flush=True)
        elif system == "system2":
            result = run_system2(test, sample, freeze, freeze_sha)
            print(
                json.dumps(result["summary"]["overall"], indent=2),
                flush=True,
            )
        elif system == "system3":
            result = run_system3(test, sample, freeze, freeze_sha)
            print(json.dumps(result["metrics"]["overall"], indent=2), flush=True)
        elif system == "system4":
            result = run_system4(len(test), dataset_sha, sample, freeze, freeze_sha)
            print(json.dumps(result["metrics"]["overall"], indent=2), flush=True)
        else:  # pragma: no cover
            raise AssertionError(system)
        print(
            f"{system} completed in {time.perf_counter() - started:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
