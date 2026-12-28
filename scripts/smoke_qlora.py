from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import numpy as np
import torch
import yaml
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from indicparse.data.massive import CONFIGS, load_split
from indicparse.data.qlora_format import (
    EncodedExample,
    encode_example,
    prompt_messages,
)
from indicparse.eval.metrics import parse_frame

IGNORE_INDEX = -100
GB = 1024 ** 3
DEVICE = "cuda:0"


def is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_encoded(
    batch: list[EncodedExample], pad_token_id: int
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


def build_dataset(cfg: dict[str, Any], tokenizer: Any) -> list[EncodedExample]:
    seed = int(cfg["training"]["seed"])
    per_locale = int(cfg["training"]["per_locale_examples"])
    max_length = int(cfg["training"]["max_length"])
    rng = random.Random(seed)
    encoded: list[EncodedExample] = []
    for config in CONFIGS:
        examples = load_split(config, "train")
        chosen = rng.sample(examples, k=min(per_locale, len(examples)))
        for example in chosen:
            encoded.append(encode_example(example, tokenizer, max_length=max_length))
    return encoded


def batch_stream(encoded, micro_batch_size, pad_token_id, seed):
    epoch = 0
    while True:
        order = list(range(len(encoded)))
        random.Random(seed + epoch).shuffle(order)
        batch = []
        for index in order:
            batch.append(encoded[index])
            if len(batch) == micro_batch_size:
                yield collate_encoded(batch, pad_token_id)
                batch = []
        if batch:
            yield collate_encoded(batch, pad_token_id)
        epoch += 1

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


def build_model(cfg, resume_from):
    model_cfg = cfg["model"]
    quant_cfg = cfg["quantization"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]
    compute_dtype = getattr(torch, str(model_cfg["compute_dtype"]))
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=str(quant_cfg["bnb_4bit_quant_type"]),
        bnb_4bit_use_double_quant=bool(quant_cfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_cfg["id"]),
        revision=str(model_cfg["revision"]),
        trust_remote_code=bool(model_cfg["trust_remote_code"]),
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=compute_dtype,
        attn_implementation=str(model_cfg["attn_implementation"]),
    )
    install_dhir_cache_alias(model)
    model.config.use_cache = False
    use_gc = bool(train_cfg["gradient_checkpointing"])
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=use_gc,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if resume_from is not None:
        model = PeftModel.from_pretrained(model, str(resume_from), is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=int(lora_cfg["r"]),
                lora_alpha=int(lora_cfg["lora_alpha"]),
                lora_dropout=float(lora_cfg["lora_dropout"]),
                bias=str(lora_cfg["bias"]),
                task_type=str(lora_cfg["task_type"]),
                target_modules=list(lora_cfg["target_modules"]),
            ),
        )
    return model


def supervised_tokens(batch: dict[str, torch.Tensor]) -> int:
    return int((batch["labels"] != IGNORE_INDEX).sum().item())


def accumulate(model, batch, scale):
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
        left = {k: v[:left_n] for k, v in batch.items()}
        right = {k: v[left_n:] for k, v in batch.items()}
        left_tokens = supervised_tokens(left)
        right_tokens = supervised_tokens(right)
        total = max(1, left_tokens + right_tokens)
        l1, s1 = accumulate(model, left, scale * left_tokens / total)
        l2, s2 = accumulate(model, right, scale * right_tokens / total)
        return l1 + l2, 1 + s1 + s2


def latest_checkpoint(run_dir: Path) -> Path | None:
    checkpoints = sorted(
        run_dir.glob("checkpoint-*"),
        key=lambda path: int(path.name.split("-")[-1]),
    )
    for checkpoint in reversed(checkpoints):
        if (checkpoint / "trainer_state.json").exists():
            return checkpoint
    return None


def save_checkpoint(model, optimizer, run_dir, step, state):
    checkpoint = run_dir / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint)
    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    state = dict(state)
    state["step"] = step
    (checkpoint / "trainer_state.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8"
    )


@torch.no_grad()
def run_generation_check(model, tokenizer, cfg, run_dir):
    model.eval()
    model.config.use_cache = True
    max_new = int(cfg["training"]["max_new_tokens"])
    per_locale = int(cfg["training"]["eval_examples_per_locale"])
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    rows = []
    start = time.perf_counter()
    for config in CONFIGS:
        for example in load_split(config, "validation")[:per_locale]:
            encoded = tokenizer.apply_chat_template(
                prompt_messages(example),
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if hasattr(encoded, "input_ids"):
                input_ids = encoded.input_ids
            elif isinstance(encoded, dict):
                input_ids = encoded["input_ids"]
            else:
                input_ids = encoded
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            input_ids = input_ids.to(DEVICE)
            attention_mask = torch.ones_like(input_ids)
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=pad_id,
            )
            completion = output[0][input_ids.shape[1] :]
            text = tokenizer.decode(completion, skip_special_tokens=True).strip()
            frame = parse_frame(text)
            rows.append(
                {
                    "locale": config,
                    "id": example.id,
                    "text": example.text,
                    "gold_intent": example.intent,
                    "generated": text,
                    "json_valid": frame is not None,
                }
            )
    elapsed = time.perf_counter() - start
    valid = sum(1 for row in rows if row["json_valid"])
    summary = {
        "n": len(rows),
        "json_valid": valid,
        "json_validity": valid / max(1, len(rows)),
        "seconds_total": elapsed,
        "seconds_per_example": elapsed / max(1, len(rows)),
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / GB,
        "rows": rows,
    }
    (run_dir / "smoke_generation.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    model.train()
    model.config.use_cache = False
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/qlora_smoke.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train_cfg = cfg["training"]
    seed = int(train_cfg["seed"])
    max_steps = int(
        args.max_steps if args.max_steps is not None else train_cfg["max_steps"]
    )
    run_dir = Path(cfg["paths"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the QLoRA smoke test")
    print(
        f"torch={torch.__version__} device={torch.cuda.get_device_name(0)} "
        f"total_mem_gb={torch.cuda.get_device_properties(0).total_memory / GB:.2f}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(cfg["model"]["id"]), revision=str(cfg["model"]["revision"])
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    print(f"pad_token_id={pad_id} eos_token_id={tokenizer.eos_token_id}", flush=True)

    dataset_start = time.perf_counter()
    encoded = build_dataset(cfg, tokenizer)
    print(
        f"encoded {len(encoded)} train examples in "
        f"{time.perf_counter() - dataset_start:.2f}s (test split locked)",
        flush=True,
    )

    checkpoint = latest_checkpoint(run_dir) if args.resume else None
    state: dict[str, Any] = {}
    if checkpoint is not None:
        state = json.loads(
            (checkpoint / "trainer_state.json").read_text(encoding="utf-8")
        )
        print(f"resuming from {checkpoint} at step {state.get('step', 0)}", flush=True)
    elif args.resume:
        print("no checkpoint found; starting from scratch", flush=True)
    start_step = int(state.get("step", 0))

    load_start = time.perf_counter()
    model = build_model(cfg, checkpoint)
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
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    if checkpoint is not None and (checkpoint / "optimizer.pt").exists():
        optimizer.load_state_dict(
            torch.load(checkpoint / "optimizer.pt", map_location=DEVICE, weights_only=True)
        )
        print("optimizer state restored", flush=True)

    mlflow.set_tracking_uri(str(cfg["logging"]["tracking_uri"]))
    mlflow.set_experiment(str(cfg["logging"]["experiment_name"]))
    saved_run_id = state.get("mlflow_run_id")
    run_context = (
        mlflow.start_run(run_id=saved_run_id)
        if saved_run_id
        else mlflow.start_run(run_name=str(cfg["logging"]["run_name"]))
    )

    micro_batch_size = int(train_cfg["micro_batch_size"])
    grad_accum = int(train_cfg["gradient_accumulation_steps"])
    base_lr = float(train_cfg["learning_rate"])
    warmup_steps = int(train_cfg["warmup_steps"])
    max_grad_norm = float(train_cfg["max_grad_norm"])
    save_steps = int(train_cfg["save_steps"])
    log_every = int(cfg["logging"]["log_every_steps"])

    with run_context as run:
        run_id = run.info.run_id
        if saved_run_id is None:
            flat: dict[str, str] = {}
            flatten_params("", cfg, flat)
            flat["cli.max_steps"] = str(max_steps)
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
            mlflow.log_metrics(
                {"time/resume_load_seconds": load_seconds},
                step=start_step,
            )

        torch.cuda.reset_peak_memory_stats()
        stream = batch_stream(encoded, micro_batch_size, pad_id, seed)
        optimizer.zero_grad(set_to_none=True)

        step = start_step
        elapsed = float(state.get("elapsed_train_seconds", 0.0))
        seen_examples = int(state.get("seen_examples", 0))
        seen_tokens = int(state.get("seen_tokens", 0))
        oom_skips = int(state.get("oom_skips", 0))
        consecutive_oom = 0
        step_start: float | None = None
        loss_sum = 0.0
        step_examples = 0
        step_tokens = 0
        split_count = 0

        while step < max_steps:
            if step_start is None:
                step_start = time.perf_counter()
            try:
                for _ in range(grad_accum):
                    batch = next(stream)
                    batch = {
                        k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()
                    }
                    loss_contrib, splits = accumulate(
                        model, batch, 1.0 / grad_accum
                    )
                    loss_sum += loss_contrib
                    split_count += splits
                    step_examples += int(batch["input_ids"].shape[0])
                    step_tokens += int(batch["attention_mask"].sum().item())
            except Exception as exc:
                if not is_oom(exc):
                    raise
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                oom_skips += 1
                consecutive_oom += 1
                loss_sum = 0.0
                step_examples = 0
                step_tokens = 0
                split_count = 0
                step_start = None
                print(
                    f"OOM at step {step + 1}; cleared grads/cache "
                    f"(oom_skips={oom_skips})",
                    flush=True,
                )
                if consecutive_oom >= 3:
                    raise RuntimeError(
                        "OOM persisted for 3 consecutive steps; "
                        "reduce micro_batch_size or max_length"
                    )
                continue

            consecutive_oom = 0
            lr = (
                base_lr * min(1.0, (step + 1) / warmup_steps)
                if warmup_steps > 0
                else base_lr
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_grad_norm
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            step += 1
            step_time = time.perf_counter() - step_start
            elapsed += step_time
            seen_examples += step_examples
            seen_tokens += step_tokens
            metrics = {
                "train/loss": loss_sum / grad_accum,
                "train/lr": lr,
                "train/grad_norm": float(grad_norm),
                "speed/step_seconds": step_time,
                "speed/examples_per_second": step_examples / max(step_time, 1e-9),
                "speed/tokens_per_second": step_tokens / max(step_time, 1e-9),
                "mem/peak_allocated_gb": torch.cuda.max_memory_allocated() / GB,
                "mem/peak_reserved_gb": torch.cuda.max_memory_reserved() / GB,
                "train/oom_skips": oom_skips,
                "train/oom_splits": split_count,
            }
            if step % log_every == 0 or step == max_steps or step - start_step == 1:
                mlflow.log_metrics(metrics, step=step)
                rounded = {key: round(value, 4) for key, value in metrics.items()}
                print(json.dumps({"step": step, **rounded}), flush=True)
            if step % save_steps == 0 or step == max_steps:
                trainer_state = {
                    "mlflow_run_id": run_id,
                    "elapsed_train_seconds": elapsed,
                    "seen_examples": seen_examples,
                    "seen_tokens": seen_tokens,
                    "oom_skips": oom_skips,
                }
                save_checkpoint(model, optimizer, run_dir, step, trainer_state)
                print(f"saved checkpoint-{step}", flush=True)

            loss_sum = 0.0
            step_examples = 0
            step_tokens = 0
            split_count = 0
            step_start = None

        train_peak_allocated_gb = torch.cuda.max_memory_allocated() / GB
        train_peak_reserved_gb = torch.cuda.max_memory_reserved() / GB
        mean_step_seconds = elapsed / max(1, step)

        generation = run_generation_check(model, tokenizer, cfg, run_dir)
        mlflow.log_metrics(
            {
                "eval/json_validity": generation["json_validity"],
                "eval/gen_seconds_per_example": generation["seconds_per_example"],
                "mem/peak_allocated_gb_after_generation": generation[
                    "peak_allocated_gb"
                ],
                "speed/mean_step_seconds": mean_step_seconds,
                "speed/overall_examples_per_second": seen_examples
                / max(elapsed, 1e-9),
                "speed/overall_tokens_per_second": seen_tokens / max(elapsed, 1e-9),
                "time/train_elapsed_seconds": elapsed,
            },
            step=step,
        )
        mlflow.log_artifact(str(run_dir / "smoke_generation.json"))

        summary = {
            "mlflow_run_id": run_id,
            "steps_completed": step,
            "resumed_from": str(checkpoint) if checkpoint is not None else None,
            "model_load_seconds": load_seconds,
            "train_elapsed_seconds": elapsed,
            "mean_step_seconds": mean_step_seconds,
            "seen_examples": seen_examples,
            "seen_tokens": seen_tokens,
            "oom_skips": oom_skips,
            "trainable_params": trainable,
            "total_params": total,
            "load_allocated_gb": load_allocated_gb,
            "train_peak_allocated_gb": train_peak_allocated_gb,
            "train_peak_reserved_gb": train_peak_reserved_gb,
            "generation": {k: v for k, v in generation.items() if k != "rows"},
        }
        (run_dir / "smoke_metrics.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        mlflow.log_artifact(str(run_dir / "smoke_metrics.json"))
        print("\nGENERATION CHECK:", flush=True)
        for row in generation["rows"]:
            print(json.dumps(row, ensure_ascii=False), flush=True)
        print("\nSUMMARY:", flush=True)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()