from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold

from .data import UnifiedDatasetSplit, format_pair_text
from .utils import evaluate_predictions


def run_majority_baseline(
    train_split: UnifiedDatasetSplit,
    test_split: UnifiedDatasetSplit,
    label_names: list[str],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    counts = np.bincount(train_split.labels, minlength=len(label_names))
    maj_cls = int(np.argmax(counts))
    prior = counts / counts.sum()
    y_pred = np.full(len(test_split.labels), maj_cls, dtype=int)
    probs = np.tile(prior, (len(test_split.labels), 1))
    metrics = evaluate_predictions(test_split.labels, y_pred, label_names)
    return metrics, y_pred, probs


def run_tfidf_ablation_and_best(
    train_split: UnifiedDatasetSplit,
    test_split: UnifiedDatasetSplit,
    config: dict[str, Any],
    label_names: list[str],
) -> dict[str, Any]:
    cfg = config["tfidf_lr"]
    seed = config["seed"]

    train_texts = [format_pair_text(q, a) for q, a in zip(train_split.text_a, train_split.text_b)]
    test_texts = [format_pair_text(q, a) for q, a in zip(test_split.text_a, test_split.text_b)]
    y_train = train_split.labels
    y_test = test_split.labels
    groups = np.array(train_split.groups)

    variants = [
        ("unigram_unweighted", (1, 1), None),
        ("unigram_balanced", (1, 1), "balanced"),
        ("bigram_unweighted", (1, 2), None),
        ("bigram_balanced", (1, 2), "balanced"),
    ]

    ablation_results = {}
    best_name = None
    best_oof_f1 = -1.0
    best_artifacts: dict[str, Any] = {}

    gkf = GroupKFold(n_splits=5)

    for vname, ngram_range, cweight in variants:
        fold_f1s = []
        oof_preds = np.zeros_like(y_train)
        oof_probs = np.zeros((len(y_train), len(label_names)), dtype=float)

        for tr_idx, va_idx in gkf.split(train_texts, y_train, groups=groups):
            vec = TfidfVectorizer(
                ngram_range=ngram_range,
                max_features=cfg["max_features"],
                sublinear_tf=cfg["sublinear_tf"],
                min_df=cfg["min_df"],
            )
            X_tr = vec.fit_transform([train_texts[i] for i in tr_idx])
            X_va = vec.transform([train_texts[i] for i in va_idx])
            clf = LogisticRegression(
                C=cfg["C"],
                max_iter=cfg["max_iter"],
                class_weight=cweight,
                solver=cfg["solver"],
                random_state=seed,
            )
            clf.fit(X_tr, y_train[tr_idx])
            p_va = clf.predict(X_va)
            pr_va = clf.predict_proba(X_va)
            oof_preds[va_idx] = p_va
            oof_probs[va_idx] = pr_va
            fold_m = evaluate_predictions(y_train[va_idx], p_va, label_names)
            fold_f1s.append(fold_m["macro_f1"])

        oof_metrics = evaluate_predictions(y_train, oof_preds, label_names)

        # Fit on full train and evaluate on official test
        vec_full = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=cfg["max_features"],
            sublinear_tf=cfg["sublinear_tf"],
            min_df=cfg["min_df"],
        )
        X_train_full = vec_full.fit_transform(train_texts)
        X_test_full = vec_full.transform(test_texts)
        clf_full = LogisticRegression(
            C=cfg["C"],
            max_iter=cfg["max_iter"],
            class_weight=cweight,
            solver=cfg["solver"],
            random_state=seed,
        )
        clf_full.fit(X_train_full, y_train)
        test_preds = clf_full.predict(X_test_full)
        test_probs = clf_full.predict_proba(X_test_full)
        test_metrics = evaluate_predictions(y_test, test_preds, label_names)

        ablation_results[vname] = {
            "ngram_range": list(ngram_range),
            "class_weight": cweight,
            "vocab_size": int(X_train_full.shape[1]),
            "group_cv_macro_f1_mean": float(np.mean(fold_f1s)),
            "group_cv_macro_f1_std": float(np.std(fold_f1s)),
            "oof_macro_f1": oof_metrics["macro_f1"],
            "test_metrics": test_metrics,
        }

        if oof_metrics["macro_f1"] > best_oof_f1:
            best_oof_f1 = oof_metrics["macro_f1"]
            best_name = vname
            best_artifacts = {
                "vectorizer": vec_full,
                "classifier": clf_full,
                "oof_preds": oof_preds,
                "oof_probs": oof_probs,
                "test_preds": test_preds,
                "test_probs": test_probs,
                "test_metrics": test_metrics,
                "oof_metrics": oof_metrics,
            }

    # Quantify same-interview leakage: Random StratifiedKFold vs URL GroupKFold on best config
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rand_f1s = []
    best_ng = tuple(ablation_results[best_name]["ngram_range"])
    best_cw = ablation_results[best_name]["class_weight"]
    for tr_idx, va_idx in skf.split(train_texts, y_train):
        vec = TfidfVectorizer(
            ngram_range=best_ng,
            max_features=cfg["max_features"],
            sublinear_tf=cfg["sublinear_tf"],
            min_df=cfg["min_df"],
        )
        X_tr = vec.fit_transform([train_texts[i] for i in tr_idx])
        X_va = vec.transform([train_texts[i] for i in va_idx])
        clf = LogisticRegression(
            C=cfg["C"], max_iter=cfg["max_iter"], class_weight=best_cw, random_state=seed
        )
        clf.fit(X_tr, y_train[tr_idx])
        rand_f1s.append(evaluate_predictions(y_train[va_idx], clf.predict(X_va), label_names)["macro_f1"])

    # Top weighted n-grams per class
    feat_names = np.array(best_artifacts["vectorizer"].get_feature_names_out())
    coefs = best_artifacts["classifier"].coef_
    top_features = {}
    for cid, cname in enumerate(label_names):
        top_idx = np.argsort(coefs[cid])[::-1][:15]
        top_features[cname] = [
            {"feature": str(feat_names[j]), "weight": round(float(coefs[cid][j]), 4)}
            for j in top_idx
        ]

    return {
        "best_variant": best_name,
        "ablation": ablation_results,
        "leakage_comparison": {
            "random_stratified_5fold_macro_f1_mean": float(np.mean(rand_f1s)),
            "random_stratified_5fold_macro_f1_std": float(np.std(rand_f1s)),
            "interview_grouped_5fold_macro_f1_mean": ablation_results[best_name]["group_cv_macro_f1_mean"],
            "interview_grouped_5fold_macro_f1_std": ablation_results[best_name]["group_cv_macro_f1_std"],
        },
        "top_features": top_features,
        "best_artifacts": best_artifacts,
    }
