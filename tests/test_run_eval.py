"""Contracts for the D11 audited held-out evaluator: freeze, preflight, locks."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_run_eval():
    path = ROOT / "scripts" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("indicparse_run_eval_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_eval = _load_run_eval()


def test_begin_locks_creates_one_lock_per_system_and_refuses_second_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "FINAL_DIR", tmp_path / "final")
    created = run_eval.begin_locks(
        ["system1", "system4"], ["python", "scripts/run_eval.py"], "FREEZE_SHA"
    )
    assert [path.name for path in created] == [
        "system1.started.json",
        "system4.started.json",
    ]
    payload = json.loads(created[0].read_text(encoding="utf-8"))
    assert payload["system"] == "system1"
    assert payload["status"] == "started"
    assert payload["freeze_sha256"] == "FREEZE_SHA"
    assert payload["command"] == ["python", "scripts/run_eval.py"]
    assert "started_at_utc" in payload

    with pytest.raises(RuntimeError, match="lock already exists"):
        run_eval.begin_locks(["system1", "system2"], ["python"], "FREEZE_SHA")
    # Refusal happens before creating any new lock for the same command.
    assert not (tmp_path / "final" / "locks" / "system2.started.json").exists()


def test_main_refuses_existing_lock_before_reading_held_out_data(
    tmp_path, monkeypatch
):
    final_dir = tmp_path / "final"
    monkeypatch.setattr(run_eval, "FINAL_DIR", final_dir)
    freeze_path = tmp_path / "d11_freeze.json"
    freeze_path.write_text(json.dumps({"version": 1}), encoding="utf-8")
    monkeypatch.setattr(run_eval, "FREEZE_PATH", freeze_path)
    monkeypatch.setattr(run_eval, "load_freeze", lambda: {"version": 1})
    monkeypatch.setattr(
        run_eval, "preflight", lambda freeze, systems: {"ok": True, "errors": []}
    )

    lock_path = final_dir / "locks" / "system1.started.json"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text("{}", encoding="utf-8")

    called = []
    monkeypatch.setattr(
        run_eval, "load_heldout_examples", lambda: called.append("heldout") or []
    )
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--systems", "system1"])
    old_cwd = Path.cwd()
    try:
        with pytest.raises(RuntimeError, match="lock already exists"):
            run_eval.main()
    finally:
        os.chdir(old_cwd)
    assert called == []


def test_main_preflight_failure_exits_before_locks_or_held_out_data(
    tmp_path, monkeypatch
):
    final_dir = tmp_path / "final"
    monkeypatch.setattr(run_eval, "FINAL_DIR", final_dir)
    freeze_path = tmp_path / "d11_freeze.json"
    freeze_path.write_text(json.dumps({"version": 1}), encoding="utf-8")
    monkeypatch.setattr(run_eval, "FREEZE_PATH", freeze_path)
    monkeypatch.setattr(run_eval, "load_freeze", lambda: {"version": 1})
    monkeypatch.setattr(
        run_eval,
        "preflight",
        lambda freeze, systems: {"ok": False, "errors": ["missing artifact"]},
    )
    called = []
    monkeypatch.setattr(
        run_eval, "load_heldout_examples", lambda: called.append("heldout") or []
    )
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--systems", "system1"])
    old_cwd = Path.cwd()
    try:
        with pytest.raises(SystemExit) as excinfo:
            run_eval.main()
    finally:
        os.chdir(old_cwd)
    assert excinfo.value.code == 1
    assert called == []
    assert not final_dir.exists()


def test_write_latency_artifact_uses_nearest_rank_and_keeps_manifest_view_compact(
    tmp_path,
):
    records = [
        {"example_id": str(index), "locale": "en-US", "latency_seconds": value}
        for index, value in enumerate([0.1, 0.2, 0.3, 0.4])
    ]
    path = tmp_path / "latency.json"
    payload = run_eval.write_latency_artifact(
        path,
        system="system1",
        records=records,
        context={"note": "unit test"},
    )
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["n"] == 4
    assert on_disk["p50"] == pytest.approx(0.2)
    assert on_disk["p95"] == pytest.approx(0.4)
    assert on_disk["mean"] == pytest.approx(0.25)
    assert on_disk["records"] == [
        {"example_id": "0", "locale": "en-US", "latency_seconds": 0.1},
        {"example_id": "1", "locale": "en-US", "latency_seconds": 0.2},
        {"example_id": "2", "locale": "en-US", "latency_seconds": 0.3},
        {"example_id": "3", "locale": "en-US", "latency_seconds": 0.4},
    ]
    view = run_eval.latency_manifest_view(payload)
    assert "records" not in view
    assert view["context"] == {"note": "unit test"}


def test_ensure_test_sample_refuses_a_changed_sample(tmp_path, monkeypatch):
    from indicparse.data.massive import Example

    monkeypatch.setattr(run_eval, "FINAL_DIR", tmp_path / "final")
    sample_a = [
        Example(id="1", locale="en-US", intent="greeting", text="hi", spans=()),
    ]
    sample_b = [
        Example(id="2", locale="en-US", intent="greeting", text="hello", spans=()),
    ]
    first = run_eval.ensure_test_sample(sample_a, "DATASET_SHA")
    assert first["n"] == 1
    assert run_eval.ensure_test_sample(sample_a, "DATASET_SHA") == first
    with pytest.raises(RuntimeError, match="disagrees"):
        run_eval.ensure_test_sample(sample_b, "DATASET_SHA")


def test_check_system2_requires_matching_artifact_hashes(tmp_path):
    models_dir = tmp_path / "system2"
    for seed in (13, 14, 15):
        seed_dir = models_dir / f"seed{seed}"
        seed_dir.mkdir(parents=True)
        (seed_dir / "model.pt").write_bytes(b"weights-" + str(seed).encode())
        (seed_dir / "label_maps.json").write_text("{}", encoding="utf-8")
        (seed_dir / "metrics.json").write_text(
            json.dumps({"split": "validation", "seed": seed}), encoding="utf-8"
        )
    artifact_sha256 = {}
    for seed in (13, 14, 15):
        seed_dir = models_dir / f"seed{seed}"
        artifact_sha256[f"seed{seed}"] = {
            name: run_eval.sha256_file(seed_dir / name)
            for name in ("model.pt", "label_maps.json", "metrics.json")
        }
    freeze = {
        "systems": {
            "system2": {
                "models_dir": str(models_dir),
                "seeds": [13, 14, 15],
                "primary_seed": 13,
                "artifact_sha256": artifact_sha256,
            }
        }
    }
    errors, details = run_eval._check_system2(freeze)
    assert errors == []
    assert details["primary_seed"] == 13

    (models_dir / "seed14" / "model.pt").write_bytes(b"tampered")
    errors, _ = run_eval._check_system2(freeze)
    assert any("seed 14 model.pt changed since freeze" in item for item in errors)

    freeze["systems"]["system2"]["primary_seed"] = 99
    errors, _ = run_eval._check_system2(freeze)
    assert any("primary_seed must be one of the seeds" in item for item in errors)


def test_check_system3_requires_adapter_hashes_and_matching_rank(tmp_path):
    import yaml

    raw = yaml.safe_load((ROOT / "configs" / "qlora.yaml").read_text(encoding="utf-8"))
    variant = next(item for item in raw["lora"]["variants"] if item["name"] == "r32")
    adapter_dir = tmp_path / "system3_r32"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": variant["r"], "lora_alpha": variant["lora_alpha"]}),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"adapter-bytes")
    artifact_sha256 = {
        name: run_eval.sha256_file(adapter_dir / name)
        for name in ("adapter_config.json", "adapter_model.safetensors")
    }
    freeze = {
        "systems": {
            "system3": {
                "adapter_dir": str(adapter_dir),
                "selected_variant": "r32",
                "artifact_sha256": artifact_sha256,
            }
        }
    }
    errors, _ = run_eval._check_system3(freeze)
    assert errors == []

    incomplete = {
        "systems": {
            "system3": {
                "adapter_dir": str(adapter_dir),
                "selected_variant": "r32",
                "artifact_sha256": {
                    "adapter_config.json": artifact_sha256["adapter_config.json"]
                },
            }
        }
    }
    errors, _ = run_eval._check_system3(incomplete)
    assert any("does not cover adapter_model.safetensors" in item for item in errors)

    (adapter_dir / "adapter_model.safetensors").write_bytes(b"changed")
    errors, _ = run_eval._check_system3(freeze)
    assert any(
        "artifact changed since freeze: adapter_model.safetensors" in item
        for item in errors
    )


def _prompt_cfg(tmp_path: Path, ledger_entries: int = 2, max_requests: int = 900) -> dict:
    ledger = tmp_path / "spend_ledger.jsonl"
    ledger.write_text(
        "".join(
            json.dumps({"utc": "2027-01-01T00:00:00+00:00"}) + "\n"
            for _ in range(ledger_entries)
        ),
        encoding="utf-8",
    )
    return {
        "provider": "cohere",
        "model": "command-a-plus-05-2026",
        "endpoint": "https://api.cohere.ai/v2/chat",
        "api_key_env": "COHERE_API_KEY",
        "billing": {
            "free_trial": True,
            "budget_usd": 0.0,
            "max_requests": max_requests,
        },
        "prompt": {
            "version": "prompted-v1",
            "system_role": "system",
            "few_shot_per_language": 5,
            "thinking": {"type": "enabled", "token_budget": 128},
        },
        "sample": {"per_locale": 100, "seed": 13},
        "paths": {"spend_ledger": str(ledger)},
    }


def _freeze_system4() -> dict:
    return {
        "systems": {
            "system4": {
                "expected_n": 300,
                "provider": "cohere",
                "model": "command-a-plus-05-2026",
                "endpoint": "https://api.cohere.ai/v2/chat",
                "prompt_version": "prompted-v1",
                "min_ledger_cap": 900,
                "min_ledger_remaining": 400,
            }
        }
    }


def test_check_system4_enforces_frozen_cap_and_remaining_budget(tmp_path, monkeypatch):
    cfg = _prompt_cfg(tmp_path)
    monkeypatch.setattr(run_eval, "_prompt_config", lambda freeze: cfg)
    monkeypatch.setattr(run_eval, "resolve_api_key", lambda env_name: "test-key")
    errors, details = run_eval._check_system4(_freeze_system4())
    assert errors == []
    assert details["ledger_requests_total"] == 2
    assert details["ledger_remaining"] == 898

    too_used = _prompt_cfg(tmp_path, ledger_entries=600)
    monkeypatch.setattr(run_eval, "_prompt_config", lambda freeze: too_used)
    errors, _ = run_eval._check_system4(_freeze_system4())
    assert any("need at least 400" in item for item in errors)

    low_cap = _prompt_cfg(tmp_path, max_requests=800)
    monkeypatch.setattr(run_eval, "_prompt_config", lambda freeze: low_cap)
    errors, _ = run_eval._check_system4(_freeze_system4())
    assert any("below frozen minimum 900" in item for item in errors)


def test_common_freeze_reports_missing_configs_and_hash_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "DATA_MANIFEST_PATH", tmp_path / "missing_data.json")
    monkeypatch.setattr(run_eval, "D10_MANIFEST_PATH", tmp_path / "missing_d10.json")
    freeze = {"config_sha256": {"configs/baseline.yaml": "NOT_THE_HASH"}}
    errors, _ = run_eval._check_common_freeze(freeze)
    assert any("freeze.config_sha256 is missing configs/prompt.yaml" in item for item in errors)
    assert any("config hash changed since freeze: configs/baseline.yaml" in item for item in errors)
    assert any("docs/data_manifest.json is missing" in item for item in errors)
    assert any("docs/d10_manifest.json is missing" in item for item in errors)
