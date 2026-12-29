from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from indicparse.train import qlora
from indicparse.train.qlora import (
    BatchSchedule,
    accumulate,
    collate_encoded,
    decode_completion,
    generate_predictions,
    learning_rate_at,
    left_pad_batch,
    load_config,
    save_checkpoint,
    summarize_and_select,
    verify_resume_state,
)


def _raw_config(tmp_path: Path) -> dict:
    return {
        "model": {
            "id": "dummy/model",
            "revision": "0123456789abcdef",
            "trust_remote_code": True,
            "attn_implementation": "sdpa",
            "compute_dtype": "float16",
        },
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
        },
        "lora": {
            "lora_dropout": 0.05,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "variants": [
                {"name": "r8", "r": 8, "lora_alpha": 16},
                {"name": "r16", "r": 16, "lora_alpha": 32},
                {"name": "r32", "r": 32, "lora_alpha": 64},
            ],
        },
        "training": {
            "epochs": 1,
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "learning_rate": 1.0e-4,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "warmup_ratio": 0.03,
            "lr_schedule": "linear",
            "max_length": 256,
            "gradient_checkpointing": False,
            "seed": 13,
            "save_steps": 500,
            "save_total_limit": 2,
            "max_new_tokens": 160,
            "generation_batch_size": 8,
        },
        "evaluation": {
            "split": "validation",
            "selection_metric": "frame_em",
            "tie_breakers": ["slot_f1", "intent_accuracy"],
        },
        "logging": {
            "tracking_uri": "file:./mlruns",
            "experiment_name": "indicparse-qlora",
            "log_every_steps": 50,
        },
        "paths": {"runs_dir": str(tmp_path / "runs")},
    }


def _write_config(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "qlora.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def config(tmp_path):
    return load_config(_write_config(tmp_path, _raw_config(tmp_path)))


def test_load_config_and_recipe(config):
    assert config.eval_split == "validation"
    assert [item.name for item in config.variants] == ["r8", "r16", "r32"]
    r8 = config.variant("r8")
    assert (r8.r, r8.lora_alpha) == (8, 16)
    recipe = config.recipe(r8)
    assert recipe["variant"] == {"name": "r8", "r": 8, "lora_alpha": 16}
    assert recipe["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert json.loads(json.dumps(recipe)) == recipe
    with pytest.raises(ValueError, match="unknown variant"):
        config.variant("r64")


def test_load_config_rejects_invalid_recipe(tmp_path):
    raw = _raw_config(tmp_path)
    raw["training"]["epochs"] = 4
    with pytest.raises(ValueError, match="epochs"):
        load_config(_write_config(tmp_path, raw))

    raw = _raw_config(tmp_path)
    raw["lora"]["variants"].append({"name": "r64", "r": 64, "lora_alpha": 128})
    with pytest.raises(ValueError, match="three"):
        load_config(_write_config(tmp_path, raw))


def test_resume_state_requires_same_recipe_and_schedule(config):
    r8 = config.variant("r8")
    state = {"recipe": config.recipe(r8), "total_steps": 12}
    verify_resume_state(state, config, r8, 12)
    with pytest.raises(RuntimeError, match="recipe"):
        verify_resume_state(state, config, config.variant("r16"), 12)
    with pytest.raises(RuntimeError, match="total_steps"):
        verify_resume_state(state, config, r8, 13)


def test_learning_rate_warmup_and_linear_decay():
    assert learning_rate_at(0, 10, 0.01, 0.2) == pytest.approx(0.005)
    assert learning_rate_at(1, 10, 0.01, 0.2) == pytest.approx(0.01)
    assert learning_rate_at(2, 10, 0.01, 0.2) == pytest.approx(0.01)
    assert learning_rate_at(9, 10, 0.01, 0.2) == pytest.approx(0.00125)
    assert learning_rate_at(0, 4, 1.0, 0.0) == pytest.approx(1.0)
    assert learning_rate_at(3, 4, 1.0, 0.0) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        learning_rate_at(10, 10, 0.01, 0.2)


def test_batch_schedule_is_deterministic_and_drops_remainder():
    schedule = BatchSchedule(14, 2, 2, seed=13)
    assert schedule.steps_per_epoch == 3
    assert schedule.dropped_per_epoch == 2
    batches = [schedule.step_indices(step) for step in range(6)]
    for groups in batches:
        assert len(groups) == 2
        flat = [index for group in groups for index in group]
        assert len(flat) == 4
        assert len(set(flat)) == 4
        assert all(0 <= index < 14 for index in flat)
    for epoch in (0, 1):
        indices = [
            index
            for groups in batches[epoch * 3 : (epoch + 1) * 3]
            for group in groups
            for index in group
        ]
        assert len(set(indices)) == 12
    fresh = BatchSchedule(14, 2, 2, seed=13)
    assert fresh.step_indices(4) == batches[4]
    with pytest.raises(ValueError):
        BatchSchedule(3, 2, 2, seed=13)
    with pytest.raises(ValueError):
        schedule.step_indices(-1)


def test_collate_and_left_pad_batches():
    items = [
        SimpleNamespace(input_ids=[1, 2, 3], attention_mask=[1, 1, 1], labels=[-100, 2, 3]),
        SimpleNamespace(input_ids=[4, 5], attention_mask=[1, 1], labels=[-100, 5]),
    ]
    batch = collate_encoded(items, 0)
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 5, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch["labels"].tolist() == [[-100, 2, 3], [-100, 5, -100]]
    assert qlora.supervised_tokens(batch) == 3

    input_ids, mask = left_pad_batch([[1, 2, 3], [4, 5]], 0)
    assert input_ids.tolist() == [[1, 2, 3], [0, 4, 5]]
    assert mask.tolist() == [[1, 1, 1], [0, 1, 1]]


def test_decode_completion_stops_at_eos_ids():
    class Tokenizer:
        eos_token_id = 7

        def __init__(self):
            self.seen = None

        def decode(self, ids, skip_special_tokens=True):
            self.seen = list(ids)
            return "  " + " ".join(str(item) for item in ids) + " "

    tokenizer = Tokenizer()
    assert decode_completion(torch.tensor([3, 4, 7, 9]), tokenizer, eos_token_ids=[8]) == "3 4"
    assert tokenizer.seen == [3, 4]
    assert decode_completion([1, 8, 2], tokenizer, eos_token_ids=[8]) == "1"
    assert tokenizer.seen == [1]


def test_accumulate_splits_oom_batch_with_token_weighting():
    class OomModel:
        def __init__(self):
            self.scale = torch.tensor(1.0, requires_grad=True)

        def __call__(self, input_ids=None, attention_mask=None, labels=None):
            if input_ids.shape[0] > 1:
                raise RuntimeError("CUDA out of memory")
            selected = input_ids[labels != qlora.IGNORE_INDEX].float()
            loss = self.scale * selected.mean()
            return SimpleNamespace(loss=loss)

    model = OomModel()
    batch = {
        "input_ids": torch.tensor([[1, 3, 9], [5, 9, 9]], dtype=torch.float32),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long),
        "labels": torch.tensor([[1, 3, -100], [5, -100, -100]], dtype=torch.long),
    }
    value, splits = accumulate(model, batch, 1.0)
    assert splits == 1
    assert value == pytest.approx(3.0)
    assert float(model.scale.grad) == pytest.approx(3.0)


def test_install_dhir_cache_alias_is_idempotent():
    class Base:
        def forward(self, input_ids=None, past_key_values=None, **kwargs):
            return past_key_values, kwargs

    class Model(Base):
        pass

    model = Model()
    qlora.install_dhir_cache_alias(model)
    wrapped = Model.forward
    qlora.install_dhir_cache_alias(model)
    assert Model.forward is wrapped
    assert model.forward(cache={"k": 1}) == ({"k": 1}, {})
    assert model.forward(cache={"k": 1}, past_key_values={"old": 2}) == ({"old": 2}, {})


def test_checkpoint_written_last_and_incomplete_skipped(tmp_path):
    class Model:
        def save_pretrained(self, path):
            Path(path, "adapter_config.json").write_text("{}", encoding="utf-8")

    class Optimizer:
        def state_dict(self):
            return {"state": {}, "param_groups": [{"lr": 0.0001}]}

    run_dir = tmp_path / "r8"
    run_dir.mkdir()
    c50 = save_checkpoint(
        Model(), Optimizer(), run_dir, 50, {"mlflow_run_id": "run-1"}, keep_last=2
    )
    state = json.loads((c50 / "trainer_state.json").read_text(encoding="utf-8"))
    assert state["step"] == 50
    assert state["mlflow_run_id"] == "run-1"

    incomplete = run_dir / "checkpoint-100"
    incomplete.mkdir()
    (incomplete / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert qlora.latest_checkpoint(run_dir) == c50

    c150 = save_checkpoint(
        Model(), Optimizer(), run_dir, 150, {"mlflow_run_id": "run-1"}, keep_last=2
    )
    assert qlora.latest_checkpoint(run_dir) == c150
    assert not c50.exists()


def test_generate_predictions_batches_and_resumes(monkeypatch, tmp_path):
    examples = [SimpleNamespace(id=f"ex-{index}", locale="en-US") for index in range(5)]

    def fake_tokenize(tokenizer, example):
        index = int(example.id.split("-")[1])
        return [50] * (1 + index % 2) + [index]

    def fake_record(example, text):
        return {
            "example_id": example.id,
            "locale": example.locale,
            "prediction": text,
        }

    monkeypatch.setattr(qlora, "tokenize_prompt", fake_tokenize)
    monkeypatch.setattr(qlora, "prediction_record", fake_record)

    class Tokenizer:
        eos_token_id = 1
        pad_token_id = 0

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(int(item)) for item in ids)

    class Model:
        def __init__(self):
            self.config = SimpleNamespace(use_cache=False, eos_token_id=1)
            self.batch_sizes = []
            self.eval_called = False

        def eval(self):
            self.eval_called = True
            return self

        def generate(
            self,
            input_ids,
            attention_mask,
            max_new_tokens,
            do_sample,
            pad_token_id,
        ):
            self.batch_sizes.append(int(input_ids.shape[0]))
            rows = [[int(row[-1]) + 100, 1, 999] for row in input_ids]
            completions = torch.tensor(rows, dtype=torch.long)
            return torch.cat([input_ids, completions], dim=1)

    tokenizer = Tokenizer()
    partial = tmp_path / "predictions.partial.jsonl"
    model = Model()
    records = generate_predictions(
        model,
        tokenizer,
        examples,
        max_new_tokens=6,
        batch_size=2,
        pad_token_id=0,
        device="cpu",
        partial_path=partial,
    )
    assert model.eval_called
    assert model.batch_sizes == [2, 2, 1]
    assert model.config.use_cache is False
    assert [record["prediction"] for record in records] == [
        "100",
        "101",
        "102",
        "103",
        "104",
    ]
    assert len(partial.read_text(encoding="utf-8").splitlines()) == 5

    partial.write_text(
        json.dumps({"example_id": "ex-0", "locale": "en-US", "prediction": "kept"})
        + "\n"
        + json.dumps({"example_id": "ex-1", "locale": "en-US", "prediction": "kept"})
        + "\n"
        + '{"example_id": "ex-2", "locale": "en-US", "prediction": "trunc',
        encoding="utf-8",
    )
    resumed = Model()
    records = generate_predictions(
        resumed,
        tokenizer,
        examples,
        max_new_tokens=6,
        batch_size=2,
        pad_token_id=0,
        device="cpu",
        partial_path=partial,
    )
    assert resumed.batch_sizes == [2, 1]
    assert [record["prediction"] for record in records] == [
        "kept",
        "kept",
        "102",
        "103",
        "104",
    ]
    assert len(partial.read_text(encoding="utf-8").splitlines()) == 5


def test_generate_predictions_rejects_mismatched_partial(monkeypatch, tmp_path):
    examples = [SimpleNamespace(id="ex-0", locale="en-US")]
    monkeypatch.setattr(qlora, "tokenize_prompt", lambda tokenizer, example: [1])
    monkeypatch.setattr(
        qlora,
        "prediction_record",
        lambda example, text: {"example_id": example.id, "locale": example.locale},
    )
    partial = tmp_path / "predictions.partial.jsonl"
    partial.write_text(
        json.dumps({"example_id": "wrong", "locale": "en-US"}) + "\n",
        encoding="utf-8",
    )

    class Model:
        config = SimpleNamespace(use_cache=False, eos_token_id=1)

    class Tokenizer:
        eos_token_id = 1

    with pytest.raises(RuntimeError, match="mismatch"):
        generate_predictions(
            Model(),
            Tokenizer(),
            examples,
            max_new_tokens=4,
            batch_size=2,
            pad_token_id=0,
            device="cpu",
            partial_path=partial,
        )


def _write_metrics(config, name, *, frame_em, slot_f1, intent_accuracy=0.9):
    overall = {
        "n": 100,
        "json_validity": 1.0,
        "intent_accuracy": intent_accuracy,
        "slot_f1": slot_f1,
        "frame_em": frame_em,
        "hallucinated_slot_rate": 0.0,
        "hallucinated_example_rate": 0.0,
    }
    path = config.runs_dir / name / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"overall": overall, "mlflow_run_id": f"run-{name}"}),
        encoding="utf-8",
    )


def test_summarize_and_select_uses_metric_and_tie_breakers(config):
    _write_metrics(config, "r8", frame_em=0.80, slot_f1=0.60)
    _write_metrics(config, "r16", frame_em=0.80, slot_f1=0.70)
    _write_metrics(config, "r32", frame_em=0.79, slot_f1=0.99)
    result = summarize_and_select(config)
    assert result["chosen"] == "r16"
    assert result["chosen_lora_r"] == 16
    saved = json.loads((config.runs_dir / "selection.json").read_text(encoding="utf-8"))
    assert saved == result

    for name in ("r8", "r16", "r32"):
        _write_metrics(config, name, frame_em=0.80, slot_f1=0.70, intent_accuracy=0.90)
    result = summarize_and_select(config)
    assert result["chosen"] == "r8"

    (config.runs_dir / "r32" / "metrics.json").unlink()
    with pytest.raises(FileNotFoundError, match="r32"):
        summarize_and_select(config)