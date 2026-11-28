from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import StratifiedShuffleSplit


@dataclass
class UnifiedDatasetSplit:
    """Unified text-pair schema: text_a, text_b, label, group + metadata."""
    sample_ids: list[str]
    text_a: list[str]
    text_b: list[str]
    labels: np.ndarray
    groups: list[str]
    raw_df: pd.DataFrame


def configure_hf_cache(cache_dir: str) -> None:
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_DATASETS_CACHE"] = os.path.join(cache_dir, "datasets")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def format_pair_text(text_a: str, text_b: str) -> str:
    """Explicit role-prefixed separator concatenation for text-pair modeling."""
    q = " ".join(str(text_a).split())
    a = " ".join(str(text_b).split())
    return f"QUESTION: {q} [SEP] ANSWER: {a}"


def load_qevasion(config: dict[str, Any]) -> tuple[UnifiedDatasetSplit, UnifiedDatasetSplit, dict[str, Any]]:
    """Load ailsntua/QEvasion, perform full field/leakage audit, and map to unified schema."""
    configure_hf_cache(config["hf_cache_dir"])
    src_cfg = config["source_dataset"]
    ds = load_dataset(src_cfg["name"])
    label_to_id: dict[str, int] = src_cfg["label_to_id"]

    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()

    def build_split(df: pd.DataFrame, prefix: str) -> UnifiedDatasetSplit:
        q_clean = df["question"].fillna("").astype(str).str.strip().tolist()
        a_clean = df["interview_answer"].fillna("").astype(str).str.strip().tolist()
        y = np.array([label_to_id[val] for val in df["clarity_label"]], dtype=int)
        # Prefer URL as group identifier since it uniquely identifies each interview transcript across train & test
        groups = [
            str(u) if pd.notna(u) and str(u).strip() else f"{prefix}_idx_{i}"
            for i, u in enumerate(df["url"])
        ]
        sids = [f"{prefix}_{i}" for i in range(len(df))]
        return UnifiedDatasetSplit(sids, q_clean, a_clean, y, groups, df)

    train_split = build_split(train_df, "train")
    test_split = build_split(test_df, "test")

    # Comprehensive Data Quality & Same-Interview Leakage Audit
    train_urls = set(train_df["url"].dropna().astype(str))
    test_urls = set(test_df["url"].dropna().astype(str))
    overlap_urls = train_urls & test_urls
    test_in_overlap_samples = int(test_df["url"].isin(overlap_urls).sum())

    def split_stats(df: pd.DataFrame) -> dict[str, Any]:
        q_str = df["question"].fillna("").astype(str).str.strip()
        a_str = df["interview_answer"].fillna("").astype(str).str.strip()
        missing_qa = int(
            df["question"].isna().sum()
            + df["interview_answer"].isna().sum()
            + (q_str == "").sum()
            + (a_str == "").sum()
        )
        q_chars = q_str.str.len()
        a_chars = a_str.str.len()
        q_words = q_str.str.split().str.len()
        a_words = a_str.str.split().str.len()
        return {
            "sample_count": int(len(df)),
            "missing_samples": missing_qa,
            "mean_question_length": float(q_chars.mean()),
            "median_question_length": float(q_chars.median()),
            "mean_answer_length": float(a_chars.mean()),
            "median_answer_length": float(a_chars.median()),
            "min_answer_length": int(a_chars.min()),
            "max_answer_length": int(a_chars.max()),
            "mean_question_words": float(q_words.mean()),
            "mean_answer_words": float(a_words.mean()),
            "pct_answer_over_256_words": float((a_words > 256).mean() * 100.0),
            "pct_answer_over_512_words": float((a_words > 512).mean() * 100.0),
            "clarity_counts": {k: int((df["clarity_label"] == k).sum()) for k in label_to_id},
        }

    field_missing = {}
    for sname, sdf in [("train", train_df), ("test", test_df)]:
        field_missing[sname] = {}
        for col in [
            "question", "interview_answer", "clarity_label",
            "evasion_label", "president", "title", "date", "url",
            "annotator1", "annotator2", "annotator3",
        ]:
            n_na = int(sdf[col].isna().sum())
            n_empty = int((sdf[col].fillna("__NA__").astype(str).str.strip() == "").sum())
            field_missing[sname][col] = {
                "dtype": str(sdf[col].dtype),
                "missing_or_empty": n_na + n_empty,
                "missing_rate": round((n_na + n_empty) / len(sdf), 4),
            }

    audit = {
        "dataset_name": src_cfg["name"],
        "revision": src_cfg["revision"],
        "label_mapping": label_to_id,
        "train": split_stats(train_df),
        "test": split_stats(test_df),
        "field_audit": field_missing,
        "duplicates": {
            "train_exact_qa_duplicate_rows": int(train_df.duplicated(subset=["question", "interview_answer"]).sum()),
            "train_in_duplicate_groups": int(train_df.duplicated(subset=["question", "interview_answer"], keep=False).sum()),
            "test_exact_qa_duplicate_rows": int(test_df.duplicated(subset=["question", "interview_answer"]).sum()),
            "cross_split_exact_qa_overlap": int(
                len(
                    set(zip(train_split.text_a, train_split.text_b))
                    & set(zip(test_split.text_a, test_split.text_b))
                )
            ),
        },
        "source_grouping_and_leakage": {
            "train_unique_presidents": int(train_df["president"].nunique()),
            "president_counts_train": {k: int(v) for k, v in train_df["president"].value_counts().items()},
            "train_unique_titles": int(train_df["title"].nunique()),
            "train_unique_urls": len(train_urls),
            "test_unique_urls": len(test_urls),
            "overlapping_urls_train_test": len(overlap_urls),
            "test_samples_from_train_interviews": test_in_overlap_samples,
            "test_samples_from_train_interviews_pct": round(test_in_overlap_samples / len(test_df) * 100.0, 2),
        },
        "evasion_counts_train": {k: int(v) for k, v in train_df["evasion_label"].value_counts().items()},
    }
    return train_split, test_split, audit


def load_qnli_transfer(config: dict[str, Any]) -> tuple[UnifiedDatasetSplit, UnifiedDatasetSplit, dict[str, Any]]:
    """Load GLUE QNLI and adapt (question, sentence, label) into the exact same UnifiedDatasetSplit."""
    configure_hf_cache(config["hf_cache_dir"])
    t_cfg = config["transfer_dataset"]
    seed = config["seed"]
    ds = load_dataset(t_cfg["name"], t_cfg["subset"])

    full_train = ds["train"].to_pandas()
    full_val = ds["validation"].to_pandas()

    sss_tr = StratifiedShuffleSplit(n_splits=1, train_size=t_cfg["train_size"], random_state=seed)
    tr_idx, _ = next(sss_tr.split(full_train, full_train["label"]))
    sub_train = full_train.iloc[tr_idx].reset_index(drop=True)

    sss_te = StratifiedShuffleSplit(n_splits=1, train_size=t_cfg["test_size"], random_state=seed)
    te_idx, _ = next(sss_te.split(full_val, full_val["label"]))
    sub_test = full_val.iloc[te_idx].reset_index(drop=True)

    def build_qnli_split(df: pd.DataFrame, prefix: str) -> UnifiedDatasetSplit:
        q = df["question"].fillna("").astype(str).str.strip().tolist()
        s = df["sentence"].fillna("").astype(str).str.strip().tolist()
        y = df["label"].to_numpy(dtype=int)  # 0: entailment (contains answer), 1: not_entailment
        groups = [f"{prefix}_q_{i}" for i in range(len(df))]
        sids = [f"qnli_{prefix}_{int(idx)}" for idx in df["idx"]]
        return UnifiedDatasetSplit(sids, q, s, y, groups, df)

    tr_split = build_qnli_split(sub_train, "train")
    te_split = build_qnli_split(sub_test, "test")

    def qnli_stats(split: UnifiedDatasetSplit) -> dict[str, Any]:
        q_lens = [len(x) for x in split.text_a]
        s_lens = [len(x) for x in split.text_b]
        missing = sum(1 for a, b in zip(split.text_a, split.text_b) if not a or not b)
        return {
            "sample_count": len(split.labels),
            "missing_samples": missing,
            "mean_question_length": float(np.mean(q_lens)),
            "mean_answer_length": float(np.mean(s_lens)),
            "label_counts": {
                "entailment(0)": int((split.labels == 0).sum()),
                "not_entailment(1)": int((split.labels == 1).sum()),
            },
        }

    stats = {
        "dataset_name": f"{t_cfg['name']}/{t_cfg['subset']}",
        "revision": t_cfg["revision"],
        "train": qnli_stats(tr_split),
        "test": qnli_stats(te_split),
    }
    return tr_split, te_split, stats
