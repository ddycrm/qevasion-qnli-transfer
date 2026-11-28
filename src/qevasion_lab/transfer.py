from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import UnifiedDatasetSplit, format_pair_text
from .utils import evaluate_predictions


def run_qnli_transfer_tfidf(
    src_train: UnifiedDatasetSplit,
    src_test: UnifiedDatasetSplit,
    tgt_train: UnifiedDatasetSplit,
    tgt_test: UnifiedDatasetSplit,
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Unified text-pair adapter transfer experiment (QEvasion -> QNLI).
    Binary label alignment:
      0 = Answered / Entailment (Clear Reply -> 0; QNLI entailment -> 0)
      1 = Unanswered / Not-Entailment (Ambivalent + Clear Non-Reply -> 1; QNLI not_entailment -> 1)
    """
    cfg = config["tfidf_lr"]
    seed = config["seed"]
    bin_names = ["Answered/Entailment", "Evasive/Not-Entailment"]

    src_tr_texts = [format_pair_text(q, a) for q, a in zip(src_train.text_a, src_train.text_b)]
    src_te_texts = [format_pair_text(q, a) for q, a in zip(src_test.text_a, src_test.text_b)]
    tgt_tr_texts = [format_pair_text(q, a) for q, a in zip(tgt_train.text_a, tgt_train.text_b)]
    tgt_te_texts = [format_pair_text(q, a) for q, a in zip(tgt_test.text_a, tgt_test.text_b)]

    y_src_tr_bin = (src_train.labels != 0).astype(int)
    y_src_te_bin = (src_test.labels != 0).astype(int)
    y_tgt_tr = tgt_train.labels
    y_tgt_te = tgt_test.labels

    # 1. Source binary baseline (trained on QEvasion, tested on QEvasion)
    vec_src = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=cfg["max_features"],
        sublinear_tf=cfg["sublinear_tf"],
        min_df=cfg["min_df"],
    )
    X_src_tr = vec_src.fit_transform(src_tr_texts)
    X_src_te = vec_src.transform(src_te_texts)
    clf_src = LogisticRegression(
        C=cfg["C"], max_iter=cfg["max_iter"], class_weight="balanced", random_state=seed
    )
    clf_src.fit(X_src_tr, y_src_tr_bin)
    src_bin_preds = clf_src.predict(X_src_te)
    src_bin_metrics = evaluate_predictions(y_src_te_bin, src_bin_preds, bin_names)

    # 2. Target majority baseline on QNLI
    counts = np.bincount(y_tgt_tr, minlength=2)
    maj = int(np.argmax(counts))
    maj_preds = np.full_like(y_tgt_te, maj)
    qnli_maj_metrics = evaluate_predictions(y_tgt_te, maj_preds, bin_names)

    # 3. Direct zero-shot transfer (QEvasion model directly applied to QNLI test)
    X_tgt_te_via_src = vec_src.transform(tgt_te_texts)
    direct_preds = clf_src.predict(X_tgt_te_via_src)
    direct_probs = clf_src.predict_proba(X_tgt_te_via_src)
    direct_metrics = evaluate_predictions(y_tgt_te, direct_preds, bin_names)

    # 4. Adapted training on QNLI using the exact same unified pipeline
    vec_tgt = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=cfg["max_features"],
        sublinear_tf=cfg["sublinear_tf"],
        min_df=cfg["min_df"],
    )
    X_tgt_tr = vec_tgt.fit_transform(tgt_tr_texts)
    X_tgt_te = vec_tgt.transform(tgt_te_texts)
    clf_tgt = LogisticRegression(
        C=cfg["C"], max_iter=cfg["max_iter"], class_weight="balanced", random_state=seed
    )
    clf_tgt.fit(X_tgt_tr, y_tgt_tr)
    adapted_preds = clf_tgt.predict(X_tgt_te)
    adapted_probs = clf_tgt.predict_proba(X_tgt_te)
    adapted_metrics = evaluate_predictions(y_tgt_te, adapted_preds, bin_names)

    vocab_src = set(vec_src.vocabulary_.keys())
    vocab_tgt = set(vec_tgt.vocabulary_.keys())
    vocab_jaccard = len(vocab_src & vocab_tgt) / max(1, len(vocab_src | vocab_tgt))

    return {
        "source_binary_baseline": src_bin_metrics,
        "qnli_majority": qnli_maj_metrics,
        "direct_transfer_tfidf": direct_metrics,
        "adapted_tfidf": adapted_metrics,
        "vocab_src_size": len(vocab_src),
        "vocab_tgt_size": len(vocab_tgt),
        "vocab_overlap_count": len(vocab_src & vocab_tgt),
        "vocab_jaccard": round(vocab_jaccard, 4),
        "adapted_preds": adapted_preds,
        "adapted_probs": adapted_probs,
        "direct_preds": direct_preds,
        "direct_probs": direct_probs,
    }
