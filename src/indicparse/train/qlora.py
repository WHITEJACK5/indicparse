"""Resumable QLoRA training and validation evaluation for System 3."""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import yaml

from indicparse.data.massive import CONFIGS, Example, load_split
from indicparse.data.qlora_format import EncodedExample, encode_example, prompt_messages
from indicparse.eval.qlora import (
    prediction_record,
    select_best,
    summarise_predictions,
)

IGNORE_INDEX = -100
DEVICE = "cuda:0"
GB = 1024 ** 3
METRIC_KEYS = ("intent_accuracy", "slot_f1", "frame_em", "json_validity")


@dataclass(frozen=True)
class LoraVariant:
    name: str
    r: int
    lora_alpha: int


@dataclass(frozen=True)
class QLoRAConfig:
    """Mirror of configs/qlora.yaml. Missing keys raise instead of defaulting."""

    model_id: str
    revision: str
    trust_remote_code: bool
    attn_implementation: str
    compute_dtype: str
    load_in_4bit: bool
    bnb_4bit_quant_type: str
    bnb_4bit_use_double_quant: bool
    lora_dropout: float
    bias: str
    task_type: str
    target_modules: tuple[str, ...]
    variants: tuple[LoraVariant, ...]
    epochs: int
    micro_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    weight_decay: float
    max_grad_norm: float
    warmup_ratio: float
    lr_schedule: str
    max_length: int
    gradient_checkpointing: bool
    seed: int
    save_steps: int
    save_total_limit: int
    max_new_tokens: int
    generation_batch_size: int
    eval_split: str
    selection_metric: str
    tie_breakers: tuple[str, ...]
    tracking_uri: str
    experiment_name: str
    log_every_steps: int
    runs_dir: Path

    def variant(self, name: str) -> LoraVariant:
        for item in self.variants:
            if item.name == name:
                return item
        names = ", ".join(item.name for item in self.variants)
        raise ValueError(f"unknown variant {name!r}; expected one of: {names}")

    def recipe(self, variant: LoraVariant) -> dict[str, Any]:
        """Everything that must match when resuming from a checkpoint."""
        raw = {
            "model_id": self.model_id,
            "revision": self.revision,
            "trust_remote_code": self.trust_remote_code,
            "attn_implementation": self.attn_implementation,
            "compute_dtype": self.compute_dtype,
            "load_in_4bit": self.load_in_4bit,
            "bnb_4bit_quant_type": self.bnb_4bit_quant_type,
            "bnb_4bit_use_double_quant": self.bnb_4bit_use_double_quant,
            "lora_dropout": self.lora_dropout,
            "bias": self.bias,
            "task_type": self.task_type,
            "target_modules": list(self.target_modules),
            "variant": {
                "name": variant.name,
                "r": variant.r,
                "lora_alpha": variant.lora_alpha,
            },
            "epochs": self.epochs,
            "micro_batch_size": self.micro_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "max_grad_norm": self.max_grad_norm,
            "warmup_ratio": self.warmup_ratio,
            "lr_schedule": self.lr_schedule,
            "max_length": self.max_length,
            "gradient_checkpointing": self.gradient_checkpointing,
            "seed": self.seed,
            "eval_split": self.eval_split,
            "max_new_tokens": self.max_new_tokens,
            "generation_batch_size": self.generation_batch_size,
        }
        return json.loads(json.dumps(raw))


def _validate(config: QLoRAConfig) -> None:
    if not 1 <= config.epochs <= 3:
        raise ValueError("epochs must be between 1 and 3 (spec section 8)")
    if not 1 <= len(config.variants) <= 3:
        raise ValueError("at most three QLoRA configurations are allowed")
    names = [item.name for item in config.variants]
    if len(set(names)) != len(names):
        raise ValueError("variant names must be unique")
    for item in config.variants:
        if item.r <= 0 or item.lora_alpha <= 0:
            raise ValueError(f"variant {item.name}: r and lora_alpha must be positive")
    if not config.load_in_4bit:
        raise ValueError("load_in_4bit must be true for QLoRA")
    if config.lr_schedule != "linear":
        raise ValueError("only the linear lr_schedule is implemented")
    if not 0.0 <= config.warmup_ratio <= 1.0:
        raise ValueError("warmup_ratio must be in [0, 1]")
    if config.micro_batch_size < 1 or config.gradient_accumulation_steps < 1:
        raise ValueError("micro_batch_size and gradient_accumulation_steps must be positive")
    if config.save_steps < 1 or config.save_total_limit < 1:
        raise ValueError("save_steps and save_total_limit must be positive")
    if config.generation_batch_size < 1 or config.max_new_tokens < 1:
        raise ValueError("generation_batch_size and max_new_tokens must be positive")
    if config.eval_split != "validation":
        raise ValueError("QLoRA selection must use the validation split")
    allowed = set(METRIC_KEYS) | {"slot_precision", "slot_recall"}
    if config.selection_metric not in allowed:
        raise ValueError(f"unknown selection_metric {config.selection_metric!r}")
    for key in config.tie_breakers:
        if key not in allowed:
            raise ValueError(f"unknown tie breaker {key!r}")


def load_config(path: Path) -> QLoRAConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    model = raw["model"]
    quant = raw["quantization"]
    lora = raw["lora"]
    training = raw["training"]
    evaluation = raw["evaluation"]
    logging_cfg = raw["logging"]
    paths = raw["paths"]
    variants = tuple(
        LoraVariant(
            name=str(item["name"]),
            r=int(item["r"]),
            lora_alpha=int(item["lora_alpha"]),
        )
        for item in lora["variants"]
    )
    config = QLoRAConfig(
        model_id=str(model["id"]),
        revision=str(model["revision"]),
        trust_remote_code=bool(model["trust_remote_code"]),
        attn_implementation=str(model["attn_implementation"]),
        compute_dtype=str(model["compute_dtype"]),
        load_in_4bit=bool(quant["load_in_4bit"]),
        bnb_4bit_quant_type=str(quant["bnb_4bit_quant_type"]),
        bnb_4bit_use_double_quant=bool(quant["bnb_4bit_use_double_quant"]),
        lora_dropout=float(lora["lora_dropout"]),
        bias=str(lora["bias"]),
        task_type=str(lora["task_type"]),
        target_modules=tuple(str(name) for name in lora["target_modules"]),
        variants=variants,
        epochs=int(training["epochs"]),
        micro_batch_size=int(training["micro_batch_size"]),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        max_grad_norm=float(training["max_grad_norm"]),
        warmup_ratio=float(training["warmup_ratio"]),
        lr_schedule=str(training["lr_schedule"]),
        max_length=int(training["max_length"]),
        gradient_checkpointing=bool(training["gradient_checkpointing"]),
        seed=int(training["seed"]),
        save_steps=int(training["save_steps"]),
        save_total_limit=int(training["save_total_limit"]),
        max_new_tokens=int(training["max_new_tokens"]),
        generation_batch_size=int(training["generation_batch_size"]),
        eval_split=str(evaluation["split"]),
        selection_metric=str(evaluation["selection_metric"]),
        tie_breakers=tuple(str(name) for name in evaluation["tie_breakers"]),
        tracking_uri=str(logging_cfg["tracking_uri"]),
        experiment_name=str(logging_cfg["experiment_name"]),
        log_every_steps=int(logging_cfg["log_every_steps"]),
        runs_dir=Path(paths["runs_dir"]),
    )
    _validate(config)
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BatchSchedule:
    """Deterministic index batches per optimizer step, independent of resume.

    Each epoch uses a fresh shuffled order seeded with seed + epoch. The final
    partial effective batch is dropped so every step has exactly
    micro_batch_size * gradient_accumulation_steps examples.
    """

    def __init__(
        self,
        n_examples: int,
        micro_batch_size: int,
        gradient_accumulation_steps: int,
        seed: int,
    ) -> None:
        self.n_examples = int(n_examples)
        self.micro_batch_size = int(micro_batch_size)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.seed = int(seed)
        effective = self.micro_batch_size * self.gradient_accumulation_steps
        self.steps_per_epoch = self.n_examples // effective
        if self.steps_per_epoch < 1:
            raise ValueError("training set is smaller than one effective batch")
        self.usable_examples = self.steps_per_epoch * effective
        self.dropped_per_epoch = self.n_examples - self.usable_examples
        self._orders: dict[int, list[int]] = {}

    def _order(self, epoch: int) -> list[int]:
        if epoch not in self._orders:
            order = list(range(self.n_examples))
            random.Random(self.seed + epoch).shuffle(order)
            self._orders[epoch] = order[: self.usable_examples]
        return self._orders[epoch]

    def step_indices(self, step: int) -> list[list[int]]:
        if step < 0:
            raise ValueError("step must be non-negative")
        epoch, within = divmod(step, self.steps_per_epoch)
        order = self._order(epoch)
        first = within * self.gradient_accumulation_steps
        groups: list[list[int]] = []
        for offset in range(self.gradient_accumulation_steps):
            micro = first + offset
            start = micro * self.micro_batch_size
            groups.append(order[start : start + self.micro_batch_size])
        return groups


def learning_rate_at(
    step: int, total_steps: int, base_lr: float, warmup_ratio: float
) -> float:
    """Linear warmup then linear decay over `total_steps`; step is 0-based."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if step < 0 or step >= total_steps:
        raise ValueError(f"step {step} outside [0, {total_steps})")
    warmup_steps = int(total_steps * warmup_ratio)
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    return base_lr * max(0.0, (total_steps - step) / decay_steps)


def collate_encoded(
    batch: Sequence[EncodedExample], pad_token_id: int
) -> dict[str, torch.Tensor]:
    max_len = max(len(item.input_ids) for item in batch)
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    labels: list[list[int]] = []
    for item in batch:
        pad = max_len - len(item.input_ids)
        input_ids.append(item.input_ids + [pad_token_id] * pad)
        attention_mask.append(item.attention_mask + [0] * pad)
        labels.append(item.labels + [IGNORE_INDEX] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def supervised_tokens(batch: dict[str, torch.Tensor]) -> int:
    return int((batch["labels"] != IGNORE_INDEX).sum().item())


def accumulate(model, batch, scale):
    """Backward one micro-batch, splitting it on CUDA OOM.

    `scale` includes 1/gradient_accumulation_steps, so summing the returned
    values over the micro-batches of a step gives that step's mean loss.
    """
    try:
        loss = model(**batch).loss
        (loss * scale).backward()
        return float(loss.detach().item()) * scale, 0
    except Exception as exc:
        if not is_oom(exc):
            raise
        torch.cuda.empty_cache()
        n = int(batch["input_ids"].shape[0])
        if n <= 1:
            raise
        left_n = n // 2
        left = {key: value[:left_n] for key, value in batch.items()}
        right = {key: value[left_n:] for key, value in batch.items()}
        left_tokens = supervised_tokens(left)
        right_tokens = supervised_tokens(right)
        total = max(1, left_tokens + right_tokens)
        l1, s1 = accumulate(model, left, scale * left_tokens / total)
        l2, s2 = accumulate(model, right, scale * right_tokens / total)
        return l1 + l2, 1 + s1 + s2


def list_checkpoints(run_dir: Path) -> list[Path]:
    if not run_dir.exists():
        return []
    found: list[tuple[int, Path]] = []
    for path in run_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        suffix = path.name.split("-")[-1]
        if suffix.isdigit():
            found.append((int(suffix), path))
    return [path for _, path in sorted(found)]


def latest_checkpoint(run_dir: Path) -> Path | None:
    for checkpoint in reversed(list_checkpoints(run_dir)):
        if (checkpoint / "trainer_state.json").exists():
            return checkpoint
    return None


def save_checkpoint(model, optimizer, run_dir: Path, step: int, state: Mapping, *, keep_last: int) -> Path:
    checkpoint = run_dir / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint)
    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    payload = dict(state)
    payload["step"] = step
    tmp = checkpoint / "trainer_state.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(checkpoint / "trainer_state.json")
    for old in list_checkpoints(run_dir)[: -keep_last]:
        if old != checkpoint:
            shutil.rmtree(old)
    return checkpoint


def verify_resume_state(
    state: Mapping[str, Any], config: QLoRAConfig, variant: LoraVariant, total_steps: int
) -> None:
    if state.get("recipe") != config.recipe(variant):
        raise RuntimeError(
            "checkpoint recipe does not match the config; resume with the config that produced it"
        )
    if int(state.get("total_steps", -1)) != total_steps:
        raise RuntimeError(
            f"checkpoint has total_steps={state.get('total_steps')}, schedule has {total_steps}"
        )


def flatten_params(prefix: str, value: Any, out: dict[str, str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            flatten_params(name, item, out)
    elif isinstance(value, (list, tuple)):
        out[prefix] = json.dumps(value, ensure_ascii=False)
    else:
        out[prefix] = str(value)


def install_dhir_cache_alias(base_model) -> None:
    """Map transformers 5.27's `cache` kwarg to Dhir's `past_key_values`."""
    cls = type(base_model)
    if getattr(cls, "_indicparse_cache_alias", False):
        return
    original_forward = cls.forward

    def forward_with_cache_alias(self, *args, cache=None, **kwargs):
        if cache is not None and kwargs.get("past_key_values") is None:
            kwargs["past_key_values"] = cache
        return original_forward(self, *args, **kwargs)

    forward_with_cache_alias.__name__ = original_forward.__name__
    forward_with_cache_alias.__doc__ = original_forward.__doc__
    cls.forward = forward_with_cache_alias
    cls._indicparse_cache_alias = True


def build_qlora_model(config: QLoRAConfig, variant: LoraVariant, resume_from: Path | None):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    compute_dtype = getattr(torch, config.compute_dtype)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.load_in_4bit,
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=compute_dtype,
        attn_implementation=config.attn_implementation,
    )
    install_dhir_cache_alias(model)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=config.gradient_checkpointing
    )
    if resume_from is not None:
        return PeftModel.from_pretrained(model, str(resume_from), is_trainable=True)
    return get_peft_model(
        model,
        LoraConfig(
            r=variant.r,
            lora_alpha=variant.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias=config.bias,
            task_type=config.task_type,
            target_modules=list(config.target_modules),
        ),
    )


def load_qlora_tokenizer(config: QLoRAConfig):
    """Tokenizer used for training and generation, with a pad token set."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_qlora_for_inference(config: QLoRAConfig, adapter_dir: Path):
    """Load the 4-bit base plus a saved LoRA adapter for frozen evaluation."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    adapter_dir = Path(adapter_dir)
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"missing adapter_config.json under {adapter_dir}"
        )
    if not any(adapter_dir.glob("adapter_model.*")):
        raise FileNotFoundError(f"missing adapter weights under {adapter_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for 4-bit QLoRA inference")
    compute_dtype = getattr(torch, config.compute_dtype)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.load_in_4bit,
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    base = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=compute_dtype,
        attn_implementation=config.attn_implementation,
    )
    install_dhir_cache_alias(base)
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    model.eval()
    model.config.use_cache = True
    return model


def tokenize_prompt(tokenizer, example: Example) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        prompt_messages(example), tokenize=True, add_generation_prompt=True
    )
    if hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    elif isinstance(encoded, dict):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, list) and encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    if not isinstance(encoded, list) or not all(isinstance(i, int) for i in encoded):
        raise TypeError(f"unexpected apply_chat_template return type: {type(encoded).__name__}")
    return list(encoded)


def left_pad_batch(
    prompts: Sequence[Sequence[int]], pad_token_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids in prompts)
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    for ids in prompts:
        pad = max_len - len(ids)
        input_ids.append([pad_token_id] * pad + list(ids))
        attention_mask.append([0] * pad + [1] * len(ids))
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attention_mask, dtype=torch.long),
    )


def decode_completion(token_ids, tokenizer, *, eos_token_ids=None) -> str:
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
    eos_ids: set[int] = set()
    for source in (getattr(tokenizer, "eos_token_id", None), eos_token_ids):
        if source is None:
            continue
        if isinstance(source, (list, tuple)):
            eos_ids.update(int(item) for item in source)
        else:
            eos_ids.add(int(source))
    kept: list[int] = []
    for token_id in ids:
        token = int(token_id)
        if token in eos_ids:
            break
        kept.append(token)
    return tokenizer.decode(kept, skip_special_tokens=True).strip()


def _load_partial_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    kept_lines: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            break
        records.append(record)
        kept_lines.append(line)
    path.write_text("".join(line + "\n" for line in kept_lines), encoding="utf-8")
    return records


@torch.no_grad()
def benchmark_generation_latency(
    model,
    tokenizer,
    examples: Sequence[Example],
    *,
    max_new_tokens: int,
    pad_token_id: int,
    device: str = DEVICE,
) -> list[dict]:
    """Time batch-size-1 generation end to end: prompt tokens to parsed frame.

    Model loading and warm-up are excluded by the caller. Each record is the
    standard prediction record plus ``latency_seconds``.
    """
    was_caching = bool(getattr(model.config, "use_cache", False))
    model.config.use_cache = True
    model.eval()
    records: list[dict] = []
    eos_ids = getattr(model.config, "eos_token_id", None)
    cuda = torch.cuda.is_available()
    sync_device = torch.device(device)
    try:
        for example in examples:
            if cuda:
                torch.cuda.synchronize(sync_device)
            started = time.perf_counter()
            prompt_ids = tokenize_prompt(tokenizer, example)
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_token_id,
            )
            completion = outputs[0][input_ids.shape[1] :]
            text = decode_completion(completion, tokenizer, eos_token_ids=eos_ids)
            record = prediction_record(example, text)
            if cuda:
                torch.cuda.synchronize(sync_device)
            record["latency_seconds"] = time.perf_counter() - started
            records.append(record)
    finally:
        model.config.use_cache = was_caching
    return records


@torch.no_grad()
def generate_predictions(
    model,
    tokenizer,
    examples: Sequence[Example],
    *,
    max_new_tokens: int,
    batch_size: int,
    pad_token_id: int,
    device: str = DEVICE,
    partial_path: Path | None = None,
) -> list[dict]:
    records = _load_partial_records(partial_path) if partial_path is not None else []
    if len(records) > len(examples):
        raise RuntimeError("partial predictions are longer than the evaluation set")
    for index, record in enumerate(records):
        if (
            record.get("example_id") != examples[index].id
            or record.get("locale") != examples[index].locale
        ):
            raise RuntimeError(
                f"partial predictions mismatch at {index}; remove {partial_path} to restart"
            )
    start_index = len(records)
    was_caching = bool(getattr(model.config, "use_cache", False))
    model.config.use_cache = True
    model.eval()
    try:
        for start in range(start_index, len(examples), batch_size):
            batch_examples = examples[start : start + batch_size]
            prompts = [tokenize_prompt(tokenizer, example) for example in batch_examples]
            input_ids, attention_mask = left_pad_batch(prompts, pad_token_id)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_token_id,
            )
            completions = outputs[:, input_ids.shape[1] :]
            eos_ids = getattr(model.config, "eos_token_id", None)
            new_records = []
            for example, completion in zip(batch_examples, completions):
                text = decode_completion(
                    completion, tokenizer, eos_token_ids=eos_ids
                )
                new_records.append(prediction_record(example, text))
            records.extend(new_records)
            if partial_path is not None:
                with partial_path.open("a", encoding="utf-8") as handle:
                    for record in new_records:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
    finally:
        model.config.use_cache = was_caching
    if len(records) != len(examples):
        raise RuntimeError(f"{len(records)} records for {len(examples)} examples")
    return records


def run_variant(
    config: QLoRAConfig, variant_name: str, *, resume: bool = False
) -> dict[str, Any]:
    variant = config.variant(variant_name)
    run_dir = config.runs_dir / variant.name
    run_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        leftovers = [
            path
            for path in (
                run_dir / "metrics.json",
                run_dir / "predictions.jsonl",
                run_dir / "predictions.partial.jsonl",
            )
            if path.exists()
        ]
        if list_checkpoints(run_dir) or leftovers:
            raise RuntimeError(
                f"{run_dir} already has run artifacts; pass --resume or remove them"
            )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for QLoRA training")
    seed_everything(config.seed)
    print(
        f"torch={torch.__version__} device={torch.cuda.get_device_name(0)} "
        f"total_mem_gb={torch.cuda.get_device_properties(0).total_memory / GB:.2f}",
        flush=True,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    print(f"pad_token_id={pad_id} eos_token_id={tokenizer.eos_token_id}", flush=True)

    checkpoint = latest_checkpoint(run_dir) if resume else None
    state: dict[str, Any] = {}
    if checkpoint is not None:
        state = json.loads(
            (checkpoint / "trainer_state.json").read_text(encoding="utf-8")
        )
        print(f"resuming from {checkpoint} at step {state.get('step', 0)}", flush=True)
    elif resume:
        if (run_dir / "predictions.partial.jsonl").exists():
            raise RuntimeError("partial predictions exist without a checkpoint")
        print("no checkpoint found; starting from scratch", flush=True)

    dataset_start = time.perf_counter()
    train_examples = [
        example for locale in CONFIGS for example in load_split(locale, "train")
    ]
    encoded = [
        encode_example(example, tokenizer, max_length=config.max_length)
        for example in train_examples
    ]
    schedule = BatchSchedule(
        len(encoded),
        config.micro_batch_size,
        config.gradient_accumulation_steps,
        config.seed,
    )
    total_steps = schedule.steps_per_epoch * config.epochs
    if checkpoint is not None:
        verify_resume_state(state, config, variant, total_steps)
    start_step = int(state.get("step", 0))
    if start_step > total_steps:
        raise RuntimeError(f"checkpoint step {start_step} exceeds total_steps {total_steps}")
    print(
        f"encoded {len(encoded)} train examples in "
        f"{time.perf_counter() - dataset_start:.2f}s (held-out split locked) | "
        f"steps_per_epoch={schedule.steps_per_epoch} total_steps={total_steps} "
        f"dropped_per_epoch={schedule.dropped_per_epoch}",
        flush=True,
    )

    load_start = time.perf_counter()
    model = build_qlora_model(config, variant, checkpoint)
    load_seconds = time.perf_counter() - load_start
    model.train()
    load_allocated_gb = torch.cuda.memory_allocated() / GB
    device_total_gb = torch.cuda.get_device_properties(0).total_memory / GB
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"model loaded in {load_seconds:.2f}s | trainable={trainable:,} "
        f"total={total:,} ({100 * trainable / total:.4f}%) | "
        f"allocated={load_allocated_gb:.2f}GB",
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    if checkpoint is not None and (checkpoint / "optimizer.pt").exists():
        optimizer.load_state_dict(
            torch.load(checkpoint / "optimizer.pt", map_location=DEVICE, weights_only=True)
        )
        print("optimizer state restored", flush=True)

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_experiment(config.experiment_name)
    saved_run_id = state.get("mlflow_run_id")
    run_context = (
        mlflow.start_run(run_id=saved_run_id)
        if saved_run_id
        else mlflow.start_run(
            run_name=f"{config.model_id.split('/')[-1].lower()}-qlora-{variant.name}-e{config.epochs}"
        )
    )

    with run_context as run:
        run_id = run.info.run_id
        prior_alloc = float(state.get("peak_allocated_gb", 0.0))
        prior_reserved = float(state.get("peak_reserved_gb", 0.0))
        if saved_run_id is None:
            flat: dict[str, str] = {}
            flatten_params("", asdict(config), flat)
            flat["variant.name"] = variant.name
            flat["variant.r"] = str(variant.r)
            flat["variant.lora_alpha"] = str(variant.lora_alpha)
            flat["schedule.steps_per_epoch"] = str(schedule.steps_per_epoch)
            flat["schedule.total_steps"] = str(total_steps)
            flat["schedule.dropped_per_epoch"] = str(schedule.dropped_per_epoch)
            mlflow.log_params(flat)
            mlflow.log_metrics(
                {
                    "time/model_load_seconds": load_seconds,
                    "mem/load_allocated_gb": load_allocated_gb,
                    "mem/device_total_gb": device_total_gb,
                    "params/trainable": float(trainable),
                    "params/total": float(total),
                    "params/trainable_pct": 100.0 * trainable / total,
                }
            )
        else:
            mlflow.log_metrics({"time/resume_load_seconds": load_seconds}, step=start_step)

        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        step = start_step
        elapsed = float(state.get("elapsed_train_seconds", 0.0))
        seen_examples = int(state.get("seen_examples", 0))
        seen_tokens = int(state.get("seen_tokens", 0))
        oom_skips = int(state.get("oom_skips", 0))
        oom_splits = int(state.get("oom_splits", 0))
        peak_allocated_gb = prior_alloc
        peak_reserved_gb = prior_reserved
        consecutive_oom = 0

        while step < total_steps:
            try:
                step_start = time.perf_counter()
                loss_sum = 0.0
                step_examples = 0
                step_tokens = 0
                step_splits = 0
                for indices in schedule.step_indices(step):
                    batch = collate_encoded([encoded[i] for i in indices], pad_id)
                    batch = {
                        key: value.to(DEVICE, non_blocking=True)
                        for key, value in batch.items()
                    }
                    loss_contrib, splits = accumulate(
                        model, batch, 1.0 / config.gradient_accumulation_steps
                    )
                    loss_sum += loss_contrib
                    step_splits += splits
                    step_examples += int(batch["input_ids"].shape[0])
                    step_tokens += int(batch["attention_mask"].sum().item())
            except Exception as exc:
                if not is_oom(exc):
                    raise
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                oom_skips += 1
                consecutive_oom += 1
                print(
                    f"OOM at step {step + 1}; cleared grads/cache (oom_skips={oom_skips})",
                    flush=True,
                )
                if consecutive_oom >= 3:
                    raise RuntimeError(
                        "OOM persisted for 3 consecutive steps; "
                        "reduce micro_batch_size or max_length"
                    )
                continue
            consecutive_oom = 0
            lr = learning_rate_at(
                step, total_steps, config.learning_rate, config.warmup_ratio
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                config.max_grad_norm,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            step_time = time.perf_counter() - step_start
            elapsed += step_time
            seen_examples += step_examples
            seen_tokens += step_tokens
            oom_splits += step_splits
            peak_allocated_gb = max(
                prior_alloc, torch.cuda.max_memory_allocated() / GB
            )
            peak_reserved_gb = max(
                prior_reserved, torch.cuda.max_memory_reserved() / GB
            )
            metrics = {
                "train/loss": loss_sum,
                "train/lr": lr,
                "train/grad_norm": float(grad_norm),
                "speed/step_seconds": step_time,
                "speed/examples_per_second": step_examples / max(step_time, 1e-9),
                "speed/tokens_per_second": step_tokens / max(step_time, 1e-9),
                "mem/peak_allocated_gb": peak_allocated_gb,
                "mem/peak_reserved_gb": peak_reserved_gb,
                "train/oom_skips": oom_skips,
                "train/oom_splits": oom_splits,
            }
            if (
                step % config.log_every_steps == 0
                or step == total_steps
                or step - start_step == 1
            ):
                mlflow.log_metrics(metrics, step=step)
                rounded = {key: round(value, 4) for key, value in metrics.items()}
                print(json.dumps({"step": step, **rounded}), flush=True)
            if step % config.save_steps == 0 or step == total_steps:
                trainer_state = {
                    "mlflow_run_id": run_id,
                    "step": step,
                    "recipe": config.recipe(variant),
                    "total_steps": total_steps,
                    "elapsed_train_seconds": elapsed,
                    "seen_examples": seen_examples,
                    "seen_tokens": seen_tokens,
                    "oom_skips": oom_skips,
                    "oom_splits": oom_splits,
                    "peak_allocated_gb": peak_allocated_gb,
                    "peak_reserved_gb": peak_reserved_gb,
                }
                save_checkpoint(
                    model,
                    optimizer,
                    run_dir,
                    step,
                    trainer_state,
                    keep_last=config.save_total_limit,
                )
                print(f"saved checkpoint-{step}", flush=True)

        train_seconds = elapsed
        mean_step_seconds = elapsed / max(1, step)
        print(
            f"training finished at step {step}/{total_steps} | "
            f"peak allocated {peak_allocated_gb:.2f}GB reserved {peak_reserved_gb:.2f}GB | "
            f"oom skips {oom_skips} splits {oom_splits}",
            flush=True,
        )

        eval_examples = [
            example
            for locale in CONFIGS
            for example in load_split(locale, config.eval_split)
        ]
        partial_path = run_dir / "predictions.partial.jsonl"
        print(
            f"evaluating {len(eval_examples)} {config.eval_split} examples ...",
            flush=True,
        )
        torch.cuda.reset_peak_memory_stats()
        eval_start = time.perf_counter()
        records = generate_predictions(
            model,
            tokenizer,
            eval_examples,
            max_new_tokens=config.max_new_tokens,
            batch_size=config.generation_batch_size,
            pad_token_id=pad_id,
            device=DEVICE,
            partial_path=partial_path,
        )
        eval_seconds = time.perf_counter() - eval_start
        eval_peak_allocated_gb = torch.cuda.max_memory_allocated() / GB
        overall, per_language = summarise_predictions(records)

        predictions_path = run_dir / "predictions.jsonl"
        predictions_path.write_text(
            "".join(
                json.dumps(record, ensure_ascii=False) + "\n" for record in records
            ),
            encoding="utf-8",
        )
        metrics = {
            "system": "qlora_llm",
            "variant": variant.name,
            "lora_r": variant.r,
            "lora_alpha": variant.lora_alpha,
            "model_id": config.model_id,
            "model_revision": config.revision,
            "split": config.eval_split,
            "training": {
                "epochs": config.epochs,
                "steps_per_epoch": schedule.steps_per_epoch,
                "total_steps": total_steps,
                "steps_completed": step,
                "train_examples": len(encoded),
                "train_seconds": train_seconds,
                "mean_step_seconds": mean_step_seconds,
                "seen_examples": seen_examples,
                "seen_tokens": seen_tokens,
                "oom_skips": oom_skips,
                "oom_splits": oom_splits,
                "trainable_params": trainable,
                "total_params": total,
                "train_peak_allocated_gb": peak_allocated_gb,
                "train_peak_reserved_gb": peak_reserved_gb,
                "load_seconds": load_seconds,
                "load_allocated_gb": load_allocated_gb,
            },
            "evaluation": {
                "n": len(records),
                "seconds": eval_seconds,
                "seconds_per_example": eval_seconds / max(1, len(records)),
                "peak_allocated_gb": eval_peak_allocated_gb,
                "max_new_tokens": config.max_new_tokens,
                "generation_batch_size": config.generation_batch_size,
            },
            "overall": overall,
            "per_language": per_language,
            "mlflow_run_id": run_id,
            "predictions": str(predictions_path),
            "recipe": config.recipe(variant),
        }
        metrics_path = run_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if partial_path.exists():
            partial_path.unlink()

        final_metrics: dict[str, float] = {
            "eval/json_validity": float(overall["json_validity"]),
            "eval/intent_accuracy": float(overall["intent_accuracy"]),
            "eval/slot_f1": float(overall["slot_f1"]),
            "eval/frame_em": float(overall["frame_em"]),
            "eval/hallucinated_slot_rate": float(overall["hallucinated_slot_rate"]),
            "eval/hallucinated_example_rate": float(
                overall["hallucinated_example_rate"]
            ),
            "eval/n": float(overall["n"]),
            "eval/predicted_slots": float(overall["predicted_slots"]),
            "eval/hallucinated_slots": float(overall["hallucinated_slots"]),
            "eval/examples_with_hallucinated_slot": float(
                overall["examples_with_hallucinated_slot"]
            ),
            "eval/seconds": float(eval_seconds),
            "eval/seconds_per_example": float(eval_seconds / max(1, len(records))),
            "eval/peak_allocated_gb": float(eval_peak_allocated_gb),
            "speed/mean_step_seconds": mean_step_seconds,
            "speed/overall_examples_per_second": seen_examples / max(elapsed, 1e-9),
            "speed/overall_tokens_per_second": seen_tokens / max(elapsed, 1e-9),
            "time/train_elapsed_seconds": elapsed,
        }
        for locale, values in per_language.items():
            tag = locale.replace("-", "_")
            for key in (
                "intent_accuracy",
                "slot_f1",
                "frame_em",
                "json_validity",
                "hallucinated_slot_rate",
                "hallucinated_example_rate",
            ):
                final_metrics[f"eval/{tag}/{key}"] = float(values[key])
        mlflow.log_metrics(final_metrics, step=step)
        mlflow.log_artifact(str(predictions_path))
        mlflow.log_artifact(str(metrics_path))
        return metrics


def summarize_and_select(config: QLoRAConfig) -> dict[str, Any]:
    summaries: dict[str, dict[str, float]] = {}
    ranks: dict[str, int] = {}
    details: dict[str, dict[str, Any]] = {}
    wanted = (
        "intent_accuracy",
        "slot_f1",
        "frame_em",
        "json_validity",
        "hallucinated_slot_rate",
        "hallucinated_example_rate",
    )
    for item in config.variants:
        path = config.runs_dir / item.name / "metrics.json"
        if not path.exists():
            raise FileNotFoundError(f"missing {path}; run --variant {item.name} first")
        data = json.loads(path.read_text(encoding="utf-8"))
        overall = data["overall"]
        summaries[item.name] = overall
        ranks[item.name] = item.r
        details[item.name] = {
            "r": item.r,
            "lora_alpha": item.lora_alpha,
            "overall": {key: overall[key] for key in wanted},
            "mlflow_run_id": data.get("mlflow_run_id"),
        }
    chosen = select_best(
        summaries,
        ranks,
        metric=config.selection_metric,
        tie_breakers=config.tie_breakers,
    )
    result = {
        "selection_metric": config.selection_metric,
        "tie_breakers": list(config.tie_breakers),
        "chosen": chosen,
        "chosen_lora_r": ranks[chosen],
        "variants": details,
    }
    out = config.runs_dir / "selection.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result