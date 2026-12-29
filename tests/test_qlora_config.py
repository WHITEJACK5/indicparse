from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("yaml")

from indicparse.train.qlora import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_production_qlora_config_locks_three_rank_experiment():
    config = load_config(ROOT / "configs" / "qlora.yaml")
    assert config.model_id == "zenteiq-ai/Dhir-2B"
    assert config.revision == "7cbe444cd1e45e25197cfa0f683b2cb575858169"
    assert config.trust_remote_code is True
    assert config.compute_dtype == "float16"
    assert config.attn_implementation == "sdpa"
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_use_double_quant is True
    assert config.lora_dropout == pytest.approx(0.05)
    assert config.bias == "none"
    assert config.task_type == "CAUSAL_LM"
    assert config.target_modules == ("q_proj", "k_proj", "v_proj", "o_proj")
    assert [(item.name, item.r, item.lora_alpha) for item in config.variants] == [
        ("r8", 8, 16),
        ("r16", 16, 32),
        ("r32", 32, 64),
    ]
    assert config.epochs == 1
    assert config.micro_batch_size == 2
    assert config.gradient_accumulation_steps == 4
    assert config.learning_rate == pytest.approx(1.0e-4)
    assert config.weight_decay == pytest.approx(0.01)
    assert config.max_grad_norm == pytest.approx(1.0)
    assert config.warmup_ratio == pytest.approx(0.03)
    assert config.lr_schedule == "linear"
    assert config.max_length == 256
    assert config.gradient_checkpointing is False
    assert config.seed == 13
    assert config.save_steps == 500
    assert config.save_total_limit == 2
    assert config.max_new_tokens == 160
    assert config.generation_batch_size == 8
    assert config.eval_split == "validation"
    assert config.selection_metric == "frame_em"
    assert config.tie_breakers == ("slot_f1", "intent_accuracy")
    assert config.tracking_uri == "file:/kaggle/working/mlruns"
    assert config.experiment_name == "indicparse-qlora"
    assert config.log_every_steps == 50
    assert str(config.runs_dir).replace("\\", "/") == "/kaggle/working/runs/qlora"