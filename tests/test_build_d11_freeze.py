"""Unit tests for D11 freeze artifact hashing and validation selection."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_builder():
    path = ROOT / "scripts" / "build_d11_freeze.py"
    spec = importlib.util.spec_from_file_location("indicparse_build_freeze_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = _load_builder()


def _metrics(seed: int, *, frame_em: float, slot_f1: float, intent: float) -> dict:
    return {
        "split": "validation",
        "seed": seed,
        "overall": {
            "intent_accuracy": intent,
            "slot_f1": slot_f1,
            "frame_em": frame_em,
        },
    }


def test_select_primary_seed_uses_frame_em_then_tie_breakers():
    metrics = {
        13: _metrics(13, frame_em=0.60, slot_f1=0.70, intent=0.86),
        14: _metrics(14, frame_em=0.59, slot_f1=0.71, intent=0.87),
        15: _metrics(15, frame_em=0.60, slot_f1=0.69, intent=0.88),
    }
    assert builder.select_primary_seed(metrics) == 13

    metrics[13]["overall"]["frame_em"] = 0.58
    metrics[14]["overall"]["frame_em"] = 0.60
    metrics[15]["overall"]["frame_em"] = 0.60
    assert builder.select_primary_seed(metrics) == 14

    metrics[15]["overall"]["slot_f1"] = 0.72
    assert builder.select_primary_seed(metrics) == 15


def test_system2_artifact_spec_hashes_validation_checkpoints(tmp_path):
    models_dir = tmp_path / "system2"
    for seed in (13, 14, 15):
        seed_dir = models_dir / f"seed{seed}"
        seed_dir.mkdir(parents=True)
        (seed_dir / "model.pt").write_bytes(f"model-{seed}".encode())
        (seed_dir / "label_maps.json").write_text("{}", encoding="utf-8")
        (seed_dir / "metrics.json").write_text(
            json.dumps(
                _metrics(
                    seed,
                    frame_em=0.60 if seed == 13 else 0.59,
                    slot_f1=0.68 if seed == 13 else 0.65,
                    intent=0.86,
                )
            ),
            encoding="utf-8",
        )

    spec, errors = builder.system2_artifact_spec(models_dir)
    assert errors == []
    assert spec["primary_seed"] == 13
    assert spec["seeds"] == [13, 14, 15]
    assert spec["models_dir"] == models_dir.as_posix()
    assert set(spec["artifact_sha256"]["seed13"]) == {
        "model.pt",
        "label_maps.json",
        "metrics.json",
    }
    assert spec["validation_overall"]["13"]["frame_em"] == 0.60

    (models_dir / "seed14" / "metrics.json").write_text(
        json.dumps(_metrics(14, frame_em=0.59, slot_f1=0.65, intent=0.86) | {"split": "test"}),
        encoding="utf-8",
    )
    spec, errors = builder.system2_artifact_spec(models_dir)
    assert spec == {}
    assert any("seed 14: metrics split is 'test'" in item for item in errors)

    (models_dir / "seed15" / "model.pt").unlink()
    spec, errors = builder.system2_artifact_spec(models_dir)
    assert spec == {}
    assert any("System 2 seed 15: missing" in item for item in errors)


def test_system3_artifact_spec_checks_rank_and_validation_metrics(tmp_path):
    import yaml

    raw = yaml.safe_load((ROOT / "configs" / "qlora.yaml").read_text(encoding="utf-8"))
    variant = next(item for item in raw["lora"]["variants"] if item["name"] == "r32")
    adapter_dir = tmp_path / "system3_r32"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": variant["r"], "lora_alpha": variant["lora_alpha"]}),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"adapter")
    (adapter_dir / "metrics.json").write_text(
        json.dumps(
            {
                "split": "validation",
                "variant": "r32",
                "overall": {
                    "json_validity": 0.9997,
                    "intent_accuracy": 0.8756,
                    "slot_f1": 0.7540,
                    "frame_em": 0.6532,
                },
            }
        ),
        encoding="utf-8",
    )

    spec, errors = builder.system3_artifact_spec(adapter_dir)
    assert errors == []
    assert spec["selected_variant"] == "r32"
    assert spec["adapter_dir"] == adapter_dir.as_posix()
    assert set(spec["artifact_sha256"]) == {
        "adapter_config.json",
        "adapter_model.safetensors",
        "metrics.json",
    }

    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": 8, "lora_alpha": 16}), encoding="utf-8"
    )
    spec, errors = builder.system3_artifact_spec(adapter_dir)
    assert spec == {}
    assert any("adapter r=8" in item for item in errors)


def test_build_freeze_payload_reports_missing_artifacts(tmp_path):
    payload, errors = builder.build_freeze_payload(
        system2_dir=tmp_path / "missing_system2",
        system3_dir=tmp_path / "missing_system3",
    )
    assert payload is None
    assert any("System 2 seed 13: missing" in item for item in errors)
    assert any("System 3: missing" in item for item in errors)
