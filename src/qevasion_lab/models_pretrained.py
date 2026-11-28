from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import UnifiedDatasetSplit, format_pair_text
from .utils import evaluate_predictions


def _encoder(model_name: str, max_len: int):
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_len
    return model, device


def _encode(model, texts: list[str], bs: int) -> np.ndarray:
    return model.encode(texts, batch_size=bs, show_progress_bar=False,
                        convert_to_numpy=True, normalize_embeddings=True)


def _chunk_answer(text: str, words_per_chunk: int = 180, max_chunks: int = 6) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    chunks = [" ".join(words[i:i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]
    return chunks[:max_chunks]


def cached(path: Path, fn):
    if path.exists():
        return np.load(path)
    arr = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


def build_features(model, split: UnifiedDatasetSplit, bs: int, cache_dir: Path, tag: str) -> dict[str, np.ndarray]:
    # 1) 联合编码：问题+回答拼成一句
    joint = cached(cache_dir / f"{tag}_joint.npy", lambda: _encode(
        model, [format_pair_text(q, a) for q, a in zip(split.text_a, split.text_b)], bs))
    # 2) 分别编码问题
    q = cached(cache_dir / f"{tag}_q.npy", lambda: _encode(model, split.text_a, bs))

    # 3) 回答分块编码（改进：缓解 256 词片截断）
    def chunk_feats():
        flat, owner = [], []
        for i, a in enumerate(split.text_b):
            for c in _chunk_answer(a):
                flat.append(c)
                owner.append(i)
        emb = _encode(model, flat, bs)
        owner = np.array(owner)
        n, d = len(split.text_b), emb.shape[1]
        first = np.zeros((n, d), dtype=np.float32)
        mean = np.zeros((n, d), dtype=np.float32)
        maxsim = np.zeros((n, 1), dtype=np.float32)
        return np.concatenate([emb, owner[:, None].astype(np.float32)], axis=1)

    packed = cached(cache_dir / f"{tag}_chunks.npy", chunk_feats)
    emb, owner = packed[:, :-1], packed[:, -1].astype(int)
    n, d = len(split.text_b), emb.shape[1]
    a_first = np.zeros((n, d), dtype=np.float32)
    a_mean = np.zeros((n, d), dtype=np.float32)
    sim_stats = np.zeros((n, 4), dtype=np.float32)
    for i in range(n):
        e = emb[owner == i]
        a_first[i] = e[0]
        a_mean[i] = e.mean(axis=0)
        sims = e @ q[i]
        sim_stats[i] = [sims[0], sims.max(), sims.mean(), np.log1p(len(e))]
    return {"joint": joint, "q": q, "a_first": a_first, "a_mean": a_mean, "sim": sim_stats}


def improved_matrix(f: dict[str, np.ndarray]) -> np.ndarray:
    q, a1, am = f["q"], f["a_first"], f["a_mean"]
    return np.concatenate([q, am, np.abs(q - am), q * am, np.abs(q - a1), q * a1, f["sim"]], axis=1)


def fit_eval(Xtr, ytr, Xte, yte, names, C, max_iter, seed):
    clf = LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced", random_state=seed)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    prob = clf.predict_proba(Xte)
    return evaluate_predictions(yte, pred, names), pred, prob


def run_pretrained(train: UnifiedDatasetSplit, test: UnifiedDatasetSplit, config: dict[str, Any],
                   names: list[str], cache_dir: Path) -> dict[str, Any]:
    cfg = config["pretrained_biencoder"]
    seed = config["seed"]
    model, device = _encoder(cfg["model_name"], cfg["max_seq_length"])
    ftr = build_features(model, train, cfg["batch_size"], cache_dir, "qev_train")
    fte = build_features(model, test, cfg["batch_size"], cache_dir, "qev_test")

    joint_m, joint_p, joint_pr = fit_eval(ftr["joint"], train.labels, fte["joint"], test.labels,
                                          names, cfg["lr_C"], cfg["max_iter"], seed)
    Xtr, Xte = improved_matrix(ftr), improved_matrix(fte)
    imp_m, imp_p, imp_pr = fit_eval(Xtr, train.labels, Xte, test.labels,
                                    names, cfg["lr_C"], cfg["max_iter"], seed)
    return {
        "device": device,
        "joint_dim": int(ftr["joint"].shape[1]),
        "improved_dim": int(Xtr.shape[1]),
        "joint": joint_m, "improved": imp_m,
        "_joint_pred": joint_p, "_joint_prob": joint_pr,
        "_imp_pred": imp_p, "_imp_prob": imp_pr,
        "_model": model,
    }
