"""Spec D2: fail if training or tuning code touches the held-out test split."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from indicparse.data.massive import CONFIGS, HeldOutSplitLocked, load_split

SRC = Path("src/indicparse")
CONFIGS_DIR = Path("configs")
SCRIPTS_DIR = Path("scripts")

# Data-provisioning scripts may touch every split. Nothing else may.
PROVISIONING = {"download_data.py", "dataset_card.py"}
# D11 has exactly one audited held-out entry point. It must verify the freeze,
# pass preflight, and create one-time locks before loading the test split.
AUDITED_HELD_OUT_ENTRYPOINTS = {"run_eval.py"}
# Names that betray an intention to reach the held-out split, even without a literal.
SUSPECT_NAMES = {"TEST_SPLIT", "allow_test"}
YAML_TEST = re.compile(r"\btest\b")


def mentions_test_split(path: Path) -> bool:
    """True if the file *code* references the held-out split, not its prose."""
    source = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Constant) and node.value == "test":
                return True
            if isinstance(node, ast.Name) and node.id in SUSPECT_NAMES:
                return True
            if isinstance(node, ast.keyword) and node.arg in SUSPECT_NAMES:
                return True
        return False
    code = "\n".join(line.split("#", 1)[0] for line in source.splitlines())
    return YAML_TEST.search(code) is not None


def test_test_split_is_refused_without_permission() -> None:
    with pytest.raises(HeldOutSplitLocked):
        load_split("en-US", "test")


def test_test_split_loads_when_explicitly_permitted() -> None:
    assert len(load_split("en-US", "test", allow_test=True)) == 2974


def test_validation_split_needs_no_permission() -> None:
    assert len(load_split("en-US", "validation")) == 2033


@pytest.mark.parametrize("config", CONFIGS)
def test_intent_decodes_to_a_name_not_an_index(config: str) -> None:
    examples = load_split(config, "validation")
    assert all(isinstance(example.intent, str) for example in examples)
    assert "alarm_set" in {example.intent for example in examples}


def test_validation_frames_round_trip_through_the_converter() -> None:
    example = load_split("en-US", "validation")[0]
    frame = example.frame()
    assert frame["intent"] == example.intent
    assert len(frame["slots"]) == len(example.spans)


def test_docstrings_may_mention_test_without_offending(tmp_path: Path) -> None:
    docstring_only = tmp_path / "prose.py"
    docstring_only.write_text('"""This module never touches the test split."""\n', encoding="utf-8")
    assert mentions_test_split(docstring_only) is False

    real = tmp_path / "leak.py"
    real.write_text('SPLIT = "test"\n', encoding="utf-8")
    assert mentions_test_split(real) is True


def test_training_and_tuning_code_never_names_the_test_split() -> None:
    offenders = []
    for directory in (SRC / "train", SRC / "models", CONFIGS_DIR, SCRIPTS_DIR):
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if path.suffix not in {".py", ".yaml", ".yml"}:
                continue
            if path.parent == SCRIPTS_DIR and (
                path.name in PROVISIONING or path.name in AUDITED_HELD_OUT_ENTRYPOINTS
            ):
                continue
            if mentions_test_split(path):
                offenders.append(str(path))
    assert offenders == [], f"training or tuning code references the held-out split: {offenders}"


def test_held_out_exception_is_limited_to_the_audited_evaluator() -> None:
    assert AUDITED_HELD_OUT_ENTRYPOINTS == {"run_eval.py"}
    entrypoint = SCRIPTS_DIR / "run_eval.py"
    assert entrypoint.exists()
    assert mentions_test_split(entrypoint) is True