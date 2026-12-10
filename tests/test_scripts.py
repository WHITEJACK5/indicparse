from __future__ import annotations

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_train_encoder_has_no_module_level_side_effects() -> None:
    runpy.run_path(str(ROOT / "scripts" / "train_encoder.py"), run_name="check")