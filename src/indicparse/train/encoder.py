"""System 2: fine-tune the joint encoder and write a per-example prediction dump.

Every run writes one JSONL record per evaluated example. Section 8 asks for
bootstrap confidence intervals and a McNemar test, and both compare paired
per-example outcomes; a run that stores one accuracy float cannot produce either,
so the dump is part of the training loop from the first run rather than a later
addition.

The epoch count is fixed and there is no early stopping. Choosing the best epoch
on the validation split would turn the reported validation number into a maximum
over several draws, and the test split is meant to be the only held-out estimate.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from indicparse.data.json_target import to_pairs
from indicparse.data.massive import Example
from indicparse.eval.metrics import Scores, score_frames
from indicparse.models.align import (
    IGNORE_INDEX,
    Alignment,
    align,
    spans_from_bio,
    to_label_ids,
)
from indicparse.models.encoder_joint import JointEncoder
from indicparse.train.collate import collate
from indicparse.train.dataset import MassiveDataset, load_label_maps, save_label_maps

RUNS = Path("runs/system2")
OUTSIDE = "O"


@dataclass(frozen=True)
class RunConfig:
    """Mirror of configs/encoder.yaml. Missing keys raise instead of defaulting."""

    model_name: str
    max_length: int
    batch_size: int
    learning_rate: float
    head_learning_rate: float
    epochs: int
    warmup_ratio: float
    weight_decay: float
    seeds: tuple[int, ...]
    train_configs: tuple[str, ...]
    eval_split: str

    @classmethod
    def from_yaml(cls, path: Path) -> "RunConfig":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            model_name=str(raw["model"]),
            max_length=int(raw["max_length"]),
            batch_size=int(raw["batch_size"]),
            learning_rate=float(raw["learning_rate"]),
            head_learning_rate=float(raw["head_learning_rate"]),
            epochs=int(raw["epochs"]),
            warmup_ratio=float(raw["warmup_ratio"]),
            weight_decay=float(raw["weight_decay"]),
            seeds=tuple(int(seed) for seed in raw["seeds"]),
            train_configs=tuple(str(name) for name in raw["train_configs"]),
            eval_split=str(raw["eval_split"]),
        )


def set_seed(seed: int) -> None:
    """Seed initialisation and batch order. GPU kernels stay non-deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(
    dataset: MassiveDataset,
    batch_size: int,
    shuffle: bool,
    pad_token_id: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=lambda items: collate(items, pad_token_id),
    )


def train_epoch(model, loader, optimizer, scheduler, device, outside_id: int = 0) -> dict:
    model.train()
    intent_loss_fn = nn.CrossEntropyLoss()
    slot_loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    total_loss = 0.0
    intent_total = 0.0
    slot_total = 0.0
    intent_correct = 0
    slot_correct = 0
    slot_seen = 0
    slot_correct_inside = 0
    slot_seen_inside = 0
    seen = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        label_ids = batch["label_ids"].to(device)
        intent_id = batch["intent_id"].to(device)

        intent_logits, slot_logits = model(input_ids, attention_mask)
        intent_loss = intent_loss_fn(intent_logits, intent_id)
        slot_loss = slot_loss_fn(
            slot_logits.reshape(-1, slot_logits.size(-1)),
            label_ids.reshape(-1),
        )
        loss = intent_loss + slot_loss

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            intent_correct += int((intent_logits.argmax(-1) == intent_id).sum())
            valid = label_ids != IGNORE_INDEX
            slot_pred = slot_logits.argmax(-1)
            slot_correct += int(((slot_pred == label_ids) & valid).sum())
            slot_seen += int(valid.sum())
            inside = valid & (label_ids != outside_id)
            slot_correct_inside += int(((slot_pred == label_ids) & inside).sum())
            slot_seen_inside += int(inside.sum())

        batch_size = input_ids.size(0)
        total_loss += float(loss.item()) * batch_size
        intent_total += float(intent_loss.item()) * batch_size
        slot_total += float(slot_loss.item()) * batch_size
        seen += batch_size

    return {
        "loss": total_loss / seen,
        "intent_loss": intent_total / seen,
        "slot_loss": slot_total / seen,
        "intent_accuracy": intent_correct / seen,
        "slot_accuracy": slot_correct / max(slot_seen, 1),
        "slot_accuracy_non_o": slot_correct_inside / max(slot_seen_inside, 1),
    }

def frame_of(record: dict, side: str) -> dict:
    """Rebuild one frame from a dump record, so a dump can be rescored later."""
    return {
        "intent": record[f"intent_{side}"],
        "slots": [
            {"slot": slot, "value": value}
            for slot, value in record[f"slot_{side}"]
        ],
    }


def scoring_record(
    example: Example,
    alignment: Alignment,
    tags: Sequence[str],
    intent_pred: str,
) -> dict:
    """Decode one prediction into the unit the dump and the CIs both need."""
    pred_spans = spans_from_bio(
        example.text, alignment.offsets, tags, alignment.special_mask
    )
    gold_pairs = to_pairs(example.spans)
    pred_pairs = to_pairs(pred_spans)
    intent_correct = intent_pred == example.intent
    return {
        "example_id": example.id,
        "locale": example.locale,
        "intent_gold": example.intent,
        "intent_pred": intent_pred,
        "intent_correct": intent_correct,
        "slot_gold": [[span.slot, span.value] for span in example.spans],
        "slot_pred": [[span.slot, span.value] for span in pred_spans],
        "slot_tp": len(gold_pairs & pred_pairs),
        "slot_fp": len(pred_pairs - gold_pairs),
        "slot_fn": len(gold_pairs - pred_pairs),
        "frame_correct": intent_correct and pred_pairs == gold_pairs,
    }


def summarise(records: Sequence[dict]) -> tuple[Scores, dict[str, dict]]:
    """Score the dump with the shared scorer, and check the dump agrees.

    The check is the point: if a number in metrics.json cannot be rebuilt from
    predictions.jsonl, the dump is incomplete and the CIs will be wrong.
    """
    if not records:
        raise ValueError("cannot summarise an empty dump")

    scores = score_frames(
        [frame_of(record, "gold") for record in records],
        [frame_of(record, "pred") for record in records],
    )

    slot_totals = (
        sum(record["slot_tp"] for record in records),
        sum(record["slot_fp"] for record in records),
        sum(record["slot_fn"] for record in records),
    )
    expected = (scores.true_positives, scores.false_positives, scores.false_negatives)
    if slot_totals != expected:
        raise RuntimeError(f"dump slot counts {slot_totals} disagree with {expected}")

    intent_correct = sum(1 for record in records if record["intent_correct"])
    frame_correct = sum(1 for record in records if record["frame_correct"])
    if abs(scores.intent_accuracy - intent_correct / scores.n) > 1e-9:
        raise RuntimeError("dump intent flags disagree with the scorer")
    if abs(scores.frame_em - frame_correct / scores.n) > 1e-9:
        raise RuntimeError("dump frame flags disagree with the scorer")

    by_locale: dict[str, list[dict]] = {}
    for record in records:
        by_locale.setdefault(record["locale"], []).append(record)
    per_language = {
        locale: asdict(
            score_frames(
                [frame_of(record, "gold") for record in rows],
                [frame_of(record, "pred") for record in rows],
            )
        )
        for locale, rows in sorted(by_locale.items())
    }
    return scores, per_language


@torch.no_grad()
def evaluate(
    model,
    examples: Sequence[Example],
    tokenizer,
    intent2id: dict[str, int],
    label2id: dict[str, int],
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> list[dict]:
    model.eval()
    dataset = MassiveDataset(
        examples, tokenizer, intent2id, label2id, max_length, cache=True
    )
    pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
    id2label = {index: name for name, index in label2id.items()}
    id2intent = {index: name for name, index in intent2id.items()}

    records: list[dict] = []
    for start in range(0, len(dataset), batch_size):
        stop = min(start + batch_size, len(dataset))
        batch = collate([dataset[index] for index in range(start, stop)], pad_token_id)
        intent_logits, slot_logits = model(
            batch["input_ids"].to(device), batch["attention_mask"].to(device)
        )
        intent_ids = intent_logits.argmax(-1).tolist()
        slot_ids = slot_logits.argmax(-1).tolist()

        for offset, index in enumerate(range(start, stop)):
            example = examples[index]
            alignment = dataset.alignment(index)
            tags = [
                id2label[token_id]
                for token_id in slot_ids[offset][: len(alignment.offsets)]
            ]
            records.append(
                scoring_record(example, alignment, tags, id2intent[intent_ids[offset]])
            )

    if len(records) != len(examples):
        raise RuntimeError(f"{len(records)} records for {len(examples)} examples")
    return records


def save_model_state(model: nn.Module, out_dir: Path) -> Path:
    """Persist the full joint-encoder state dict beside its label maps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.pt"
    torch.save(model.state_dict(), path)
    return path


def load_trained_encoder(
    model_dir: Path,
    config: RunConfig,
    device: torch.device,
) -> tuple[JointEncoder, dict[str, int], dict[str, int]]:
    """Load a saved final encoder checkpoint, label maps and evaluation mode."""
    state_path = Path(model_dir) / "model.pt"
    maps_path = Path(model_dir) / "label_maps.json"
    if not state_path.exists():
        raise FileNotFoundError(f"missing saved encoder weights: {state_path}")
    if not maps_path.exists():
        raise FileNotFoundError(f"missing encoder label maps: {maps_path}")
    intent2id, label2id = load_label_maps(maps_path)
    model = JointEncoder(
        config.model_name,
        num_intents=len(intent2id),
        num_labels=len(label2id),
    )
    state_dict = torch.load(state_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, intent2id, label2id


@torch.no_grad()
def benchmark_latency(
    model,
    examples: Sequence[Example],
    tokenizer,
    intent2id: dict[str, int],
    label2id: dict[str, int],
    max_length: int,
    device: torch.device,
) -> list[dict]:
    """Time batch-size-1 requests end to end: tokenize, forward, BIO decode.

    Model loading and warm-up are excluded by the caller. Each record is the
    normal scoring record plus ``latency_seconds`` for that single request.
    """
    model.eval()
    pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
    id2label = {index: name for name, index in label2id.items()}
    id2intent = {index: name for name, index in intent2id.items()}
    records: list[dict] = []
    cuda = torch.cuda.is_available()
    sync_device = torch.device(device)
    for example in examples:
        if cuda:
            torch.cuda.synchronize(sync_device)
        started = time.perf_counter()
        alignment = align(example, tokenizer, max_length)
        item = {
            "example_id": example.id,
            "input_ids": list(alignment.input_ids),
            "attention_mask": [1] * len(alignment.input_ids),
            "label_ids": list(to_label_ids(alignment, label2id)),
            "intent_id": intent2id[example.intent],
        }
        batch = collate([item], pad_token_id)
        intent_logits, slot_logits = model(
            batch["input_ids"].to(device), batch["attention_mask"].to(device)
        )
        intent_id = int(intent_logits.argmax(-1).item())
        slot_ids = slot_logits.argmax(-1).tolist()[0]
        tags = [
            id2label[token_id]
            for token_id in slot_ids[: len(alignment.offsets)]
        ]
        record = scoring_record(example, alignment, tags, id2intent[intent_id])
        if cuda:
            torch.cuda.synchronize(sync_device)
        record["latency_seconds"] = time.perf_counter() - started
        records.append(record)
    return records


def gold_round_trip(
    examples: Sequence[Example],
    tokenizer,
    label2id: dict[str, int],
    max_length: int = 64,
) -> float:
    """Fraction of examples whose gold label ids decode back to the gold spans.

    Independent of model weights, so it is the one thing a smoke test can assert:
    if this is below 1.0, the loss is being computed against the wrong tokens.
    """
    id2label = {index: name for name, index in label2id.items()}
    exact = 0
    for example in examples:
        alignment = align(example, tokenizer, max_length)
        tags = [
            OUTSIDE if token_id == IGNORE_INDEX else id2label[token_id]
            for token_id in to_label_ids(alignment, label2id)
        ]
        decoded = spans_from_bio(
            example.text, alignment.offsets, tags, alignment.special_mask
        )
        exact += to_pairs(decoded) == to_pairs(example.spans)
    return exact / (len(examples) or 1)


def run_seed(
    config: RunConfig,
    seed: int,
    train_examples: Sequence[Example],
    eval_examples: Sequence[Example],
    tokenizer,
    intent2id: dict[str, int],
    label2id: dict[str, int],
    out_dir: Path,
    model: nn.Module | None = None,
    device: torch.device | None = None,
) -> dict:
    """Train one seed, then write predictions.jsonl and metrics.json.

    `model` exists so the smoke test can inject a random two-layer backbone with
    the real vocabulary instead of downloading MuRIL. One seed per call: an
    injected model would otherwise be trained three times in a row.
    """
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model is None:
        model = JointEncoder(
            config.model_name,
            num_intents=len(intent2id),
            num_labels=len(label2id),
        )
    model.to(device)

    pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
    dataset = MassiveDataset(
        train_examples, tokenizer, intent2id, label2id, config.max_length
    )
    loader = make_loader(dataset, config.batch_size, True, pad_token_id, seed)

    total_steps = len(loader) * config.epochs
    if total_steps == 0:
        raise ValueError("empty training set")
    # One rate for a pretrained backbone and two freshly initialised heads means
    # the heads crawl. At 3e-5 the slot head spent three epochs tagging every
    # gold slot token as O, and only started moving once the schedule was nearly
    # over.
    head_parameters = [
        *model.intent_head.parameters(),
        *model.slot_head.parameters(),
    ]
    head_ids = {id(parameter) for parameter in head_parameters}
    backbone_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in head_ids
    ]
    optimizer = AdamW(
        [
            {"params": backbone_parameters, "lr": config.learning_rate},
            {"params": head_parameters, "lr": config.head_learning_rate},
        ],
        weight_decay=config.weight_decay,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * config.warmup_ratio),
        num_training_steps=total_steps,
    )

    history: list[dict] = []
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        stats = train_epoch(
            model, loader, optimizer, scheduler, device, label2id[OUTSIDE]
        )
        stats["epoch"] = epoch
        stats["seconds"] = round(time.perf_counter() - started, 1)
        history.append(stats)
        print(
            f"seed {seed} epoch {epoch}/{config.epochs} "
            f"loss {stats['loss']:.4f} intent_loss {stats['intent_loss']:.4f} "
            f"slot_loss {stats['slot_loss']:.4f} "
            f"train_intent {stats['intent_accuracy']:.4f} "
            f"slot_acc {stats['slot_accuracy']:.4f} "
            f"slot_acc_non_o {stats['slot_accuracy_non_o']:.4f} "
            f"{stats['seconds']}s"
        )

    records = evaluate(
        model,
        eval_examples,
        tokenizer,
        intent2id,
        label2id,
        config.max_length,
        config.batch_size,
        device,
    )
    scores, per_language = summarise(records)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    save_label_maps(intent2id, label2id, out_dir / "label_maps.json")
    save_model_state(model, out_dir)

    metrics = {
        "system": "joint_encoder",
        "seed": seed,
        "split": config.eval_split,
        "config": asdict(config),
        "history": history,
        "overall": asdict(scores),
        "per_language": per_language,
        "dump": str(out_dir / "predictions.jsonl"),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics