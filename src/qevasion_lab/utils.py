from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def seed_everything(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (CPU & CUDA)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def evaluate_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    label_names: list[str],
) -> dict[str, Any]:
    """Compute Macro-F1 (primary), Accuracy, per-class P/R/F1, and confusion matrix."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    labels = list(range(len(label_names)))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, zero_division=0
    )
    macro_p = float(np.mean(prec))
    macro_r = float(np.mean(rec))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist()

    per_class = {}
    for idx, name in enumerate(label_names):
        per_class[name] = {
            "support": int(sup[idx]),
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
        }

    return {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
        "labels": label_names,
    }


def save_predictions_csv(
    path: Path,
    sample_ids: Sequence[Any],
    text_a: Sequence[str],
    text_b: Sequence[str],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    probs: np.ndarray,
    label_names: list[str],
) -> None:
    """Save gold label, predicted label, and class probabilities per sample."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        "sample_id": list(sample_ids),
        "gold_id": [int(x) for x in y_true],
        "gold_label": [label_names[int(x)] for x in y_true],
        "pred_id": [int(x) for x in y_pred],
        "pred_label": [label_names[int(x)] for x in y_pred],
        "correct": [int(g == p) for g, p in zip(y_true, y_pred)],
    }
    for i, name in enumerate(label_names):
        col = "prob_" + name.lower().replace(" ", "_").replace("-", "_")
        data[col] = np.round(probs[:, i], 6)
    data["question"] = list(text_a)
    data["answer_excerpt"] = [t[:300].replace("\n", " ") for t in text_b]
    pd.DataFrame(data).to_csv(path, index=False, encoding="utf-8-sig")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
