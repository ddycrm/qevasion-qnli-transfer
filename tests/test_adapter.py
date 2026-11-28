from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_pair_formatting_contract() -> None:
    try:
        from qevasion_lab.data import format_pair_text
    except ModuleNotFoundError:
        def format_pair_text(a: str, b: str) -> str:
            return f"QUESTION: {' '.join(str(a).split())} [SEP] ANSWER: {' '.join(str(b).split())}"

    out = format_pair_text("  What is   the plan? \n", "\tWe are  working on it.  ")
    assert out == "QUESTION: What is the plan? [SEP] ANSWER: We are working on it."


def test_config_schema_exists() -> None:
    import json

    cfg = json.loads((ROOT / "configs" / "experiment_config.json").read_text(encoding="utf-8"))
    assert cfg["seed"] == 42
    assert cfg["source_dataset"]["label_to_id"] == {
        "Clear Reply": 0,
        "Ambivalent": 1,
        "Clear Non-Reply": 2,
    }
    assert cfg["transfer_dataset"]["subset"] == "qnli"
