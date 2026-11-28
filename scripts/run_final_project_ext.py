from __future__ import annotations

"""
期末大作业扩展实验脚本：
1. 跨场景迁移数据效率对比（QEvasion -> QNLI）：
   固定模型结构与超参数，对比 0%（零样本直接迁移）、0%（去除源域 Ambivalent 消融）、
   10%（n=2,000）、30%（n=6,000）、100%（n=20,000）标注训练量下
   TF-IDF + LR 与 all-MiniLM-L6-v2 句对微调（Cross-Encoder）的表现（3 随机种子均值±标准差）。
   微调轮数先在 QNLI 训练集内部 90/10 验证集上选定，测试集（n=5,000）全程不参与调参。
2. 原任务细粒度子群体拆解分析（兑现期中汇报“拆开看”设计）：
   - 官方测试集（n=308）：单一问题（n=105）vs 复合多子问题（n=203）
   - 官方测试集（n=308）：确认追问型问题（affirmative=True, n=70）vs 一般提问（n=238）
   - 训练集按采访 URL 分组五折交叉验证（GroupKFold, n=3,448）：四位受访总统表现对比
"""

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(r"E:\nlp_lab1_qevasion")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from qevasion_lab.data import configure_hf_cache, format_pair_text, load_qevasion, load_qnli_transfer
from qevasion_lab.models_pretrained import _encoder, build_features, improved_matrix
from qevasion_lab.utils import evaluate_predictions, save_predictions_csv, seed_everything, write_json

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SEEDS = [42, 43, 44]
SRC_MAX_LEN, SRC_HEAD = 512, 160
TGT_MAX_LEN = 256
LR = 4e-5
BIN_NAMES = ["Answered/Entailment", "Evasive/Not-Entailment"]


def encode_pair_head_tail(tok, q: str, a: str, max_len: int, head: int) -> list[int]:
    q_ids = tok.encode(q, add_special_tokens=False)[:64]
    a_ids = tok.encode(a, add_special_tokens=False)
    budget = max_len - len(q_ids) - 3
    if len(a_ids) > budget:
        a_ids = a_ids[:head] + a_ids[-(budget - head):]
    return [tok.cls_token_id] + q_ids + [tok.sep_token_id] + a_ids + [tok.sep_token_id]


def iter_batches(ids: list[list[int]], labels: np.ndarray, bs: int, shuffle: bool, rng: np.random.Generator):
    order = rng.permutation(len(ids)) if shuffle else np.arange(len(ids))
    for s in range(0, len(ids), bs):
        idx = order[s:s + bs]
        L = max(len(ids[i]) for i in idx)
        x = torch.zeros((len(idx), L), dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(ids[i])] = torch.tensor(ids[i], dtype=torch.long)
            m[r, :len(ids[i])] = 1
        yield x, m, torch.tensor(labels[idx], dtype=torch.long)


class CrossEncoder(nn.Module):
    def __init__(self, n_cls: int):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL_NAME)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.enc.config.hidden_size, n_cls)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        h = self.enc(input_ids=x, attention_mask=m).last_hidden_state
        pooled = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
        return self.head(self.drop(pooled))


@torch.no_grad()
def predict_ce(model: nn.Module, ids: list[list[int]], labels: np.ndarray, dev: str, bs: int = 64) -> np.ndarray:
    model.eval()
    rng = np.random.default_rng(0)
    probs = []
    for x, m, _ in iter_batches(ids, labels, bs, False, rng):
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.softmax(model(x.to(dev), m.to(dev)).float(), dim=-1).cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def train_ce_binary(
    tr_ids: list[list[int]],
    tr_y: np.ndarray,
    epochs: int,
    bs: int,
    seed: int,
    dev: str,
) -> nn.Module:
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = CrossEncoder(2).to(dev)
    cnt = np.bincount(tr_y, minlength=2)
    w = torch.tensor(len(tr_y) / (2.0 * np.maximum(cnt, 1)), dtype=torch.float, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = epochs * ((len(tr_ids) + bs - 1) // bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda")

    for _ in range(epochs):
        model.train()
        for x, m, y in iter_batches(tr_ids, tr_y, bs, True, rng):
            x, m, y = x.to(dev), m.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x, m).float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
    return model


def summarize_seed_runs(runs: list[dict]) -> dict:
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "f1_class0", "f1_class1", "rec_class0", "rec_class1"]
    out = {}
    for k in keys:
        vals = [r[k] for r in runs]
        out[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
        }
    return out


def pack_bin_metrics(m: dict, seed: int) -> dict:
    return {
        "seed": seed,
        "accuracy": m["accuracy"],
        "macro_precision": m["macro_precision"],
        "macro_recall": m["macro_recall"],
        "macro_f1": m["macro_f1"],
        "f1_class0": m["per_class"][BIN_NAMES[0]]["f1"],
        "f1_class1": m["per_class"][BIN_NAMES[1]]["f1"],
        "rec_class0": m["per_class"][BIN_NAMES[0]]["recall"],
        "rec_class1": m["per_class"][BIN_NAMES[1]]["recall"],
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.loads((ROOT / "configs" / "experiment_config.json").read_text(encoding="utf-8"))
    configure_hf_cache(cfg["hf_cache_dir"])
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== 期末大作业扩展实验启动 (device={dev}, gpu={torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU'}) ===")

    src_tr, src_te, _ = load_qevasion(cfg)
    tgt_tr, tgt_te, _ = load_qnli_transfer(cfg)
    src_names = list(cfg["source_dataset"]["label_to_id"].keys())

    # ------------------------------------------------------------------
    # 第一部分：QEvasion 子群体拆解分析（单一/复合问题、追问型问题、按受访者 GroupKFold）
    # ------------------------------------------------------------------
    print("\n=== [1] 原任务 QEvasion 细粒度子群体拆解分析 ===")
    tfidf_pred_df = pd.read_csv(ROOT / "outputs" / "predictions" / "tfidf_best_test_predictions.csv")
    ce_pred_df = pd.read_csv(ROOT / "outputs" / "predictions" / "minilm_crossencoder_test_predictions.csv")
    y_te = src_te.labels
    p_tfidf = tfidf_pred_df["pred_id"].to_numpy(dtype=int)
    p_ce = ce_pred_df["pred_id"].to_numpy(dtype=int)

    iq_counts_te = Counter(src_te.raw_df["interview_question"])
    is_multi_te = np.array([iq_counts_te[q] >= 2 for q in src_te.raw_df["interview_question"]], dtype=bool)
    is_affirm_te = src_te.raw_df["affirmative_questions"].to_numpy(dtype=bool)

    subgroup_rows = []
    for grp_name, mask_dict in [
        ("问题复杂度", {"单一问题 (sQA=1)": ~is_multi_te, "复合多子问题 (sQA>=2)": is_multi_te}),
        ("提问句式", {"常规开放提问": ~is_affirm_te, "确认/追问型提问": is_affirm_te}),
    ]:
        for b_name, mask in mask_dict.items():
            yt = y_te[mask]
            mt = evaluate_predictions(yt, p_tfidf[mask], src_names)
            mc = evaluate_predictions(yt, p_ce[mask], src_names)
            cnts = {src_names[c]: int((yt == c).sum()) for c in range(3)}
            row = {
                "group": grp_name,
                "bucket": b_name,
                "n": int(mask.sum()),
                "class_counts": cnts,
                "tfidf_acc": mt["accuracy"],
                "tfidf_macro_f1": mt["macro_f1"],
                "ce_acc": mc["accuracy"],
                "ce_macro_f1": mc["macro_f1"],
                "ce_per_class_f1": {k: mc["per_class"][k]["f1"] for k in src_names},
            }
            subgroup_rows.append(row)
            print(
                f"  [{grp_name}] {b_name:<20} (n={row['n']:3d}, CR={cnts['Clear Reply']:2d}/Amb={cnts['Ambivalent']:3d}/CNR={cnts['Clear Non-Reply']:2d}) | "
                f"TF-IDF F1={mt['macro_f1']:.4f} | MiniLM-CE F1={mc['macro_f1']:.4f} (Acc={mc['accuracy']:.4f})"
            )

    # 按受访总统拆解：使用训练集（n=3448）按采访 URL 分组的 5-fold GroupKFold OOF 预测（严防同场采访泄漏）
    gkf = GroupKFold(n_splits=5)
    src_tr_pair_texts = [format_pair_text(q, a) for q, a in zip(src_tr.text_a, src_tr.text_b)]
    oof_tfidf = np.zeros_like(src_tr.labels)
    tcfg = cfg["tfidf_lr"]

    # 同时加载已缓存的 MiniLM 预训练特征做 GroupKFold OOF 对比
    st_model, _ = _encoder(cfg["pretrained_biencoder"]["model_name"], cfg["pretrained_biencoder"]["max_seq_length"])
    ftr_cache = build_features(st_model, src_tr, cfg["pretrained_biencoder"]["batch_size"], ROOT / "outputs" / "cache", "qev_train")
    X_st_all = improved_matrix(ftr_cache)
    oof_st = np.zeros_like(src_tr.labels)
    del st_model
    torch.cuda.empty_cache()

    for tr_idx, va_idx in gkf.split(src_tr_pair_texts, src_tr.labels, groups=src_tr.groups):
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=tcfg["max_features"],
            sublinear_tf=tcfg["sublinear_tf"],
            min_df=tcfg["min_df"],
        )
        Xtr = vec.fit_transform([src_tr_pair_texts[i] for i in tr_idx])
        Xva = vec.transform([src_tr_pair_texts[i] for i in va_idx])
        clf = LogisticRegression(C=tcfg["C"], max_iter=tcfg["max_iter"], class_weight="balanced", random_state=42)
        clf.fit(Xtr, src_tr.labels[tr_idx])
        oof_tfidf[va_idx] = clf.predict(Xva)

        clf_st = LogisticRegression(C=cfg["pretrained_biencoder"]["lr_C"], max_iter=2000, class_weight="balanced", random_state=42)
        clf_st.fit(X_st_all[tr_idx], src_tr.labels[tr_idx])
        oof_st[va_idx] = clf_st.predict(X_st_all[va_idx])

    president_rows = []
    pres_col = src_tr.raw_df["president"].astype(str)
    for pres in ["Donald J. Trump", "Barack Obama", "George W. Bush", "Joseph R. Biden"]:
        pmask = (pres_col == pres).to_numpy()
        yt = src_tr.labels[pmask]
        mt = evaluate_predictions(yt, oof_tfidf[pmask], src_names)
        ms = evaluate_predictions(yt, oof_st[pmask], src_names)
        cnts = {src_names[c]: int((yt == c).sum()) for c in range(3)}
        ans_words = float(src_tr.raw_df.loc[pmask, "interview_answer"].str.split().str.len().mean())
        prow = {
            "president": pres,
            "n": int(pmask.sum()),
            "mean_answer_words": round(ans_words, 1),
            "class_counts": cnts,
            "ambivalent_ratio": round(cnts["Ambivalent"] / int(pmask.sum()), 4),
            "tfidf_oof_macro_f1": mt["macro_f1"],
            "tfidf_oof_acc": mt["accuracy"],
            "minilm_oof_macro_f1": ms["macro_f1"],
            "minilm_oof_acc": ms["accuracy"],
        }
        president_rows.append(prow)
        print(
            f"  [受访总统 OOF] {pres:<18} (n={prow['n']:4d}, 均词长={ans_words:5.1f}, Amb占比={prow['ambivalent_ratio']:.1%}) | "
            f"TF-IDF F1={mt['macro_f1']:.4f} | MiniLM特征 F1={ms['macro_f1']:.4f}"
        )

    # ------------------------------------------------------------------
    # 第二部分：跨场景迁移与 QNLI 数据效率对比（0% / 10% / 30% / 100%）
    # ------------------------------------------------------------------
    print("\n=== [2] QNLI 跨场景迁移与标注数据效率实验 (0% / 10% / 30% / 100%) ===")
    src_tr_texts = src_tr_pair_texts
    src_te_texts = [format_pair_text(q, a) for q, a in zip(src_te.text_a, src_te.text_b)]
    tgt_tr_texts = [format_pair_text(q, a) for q, a in zip(tgt_tr.text_a, tgt_tr.text_b)]
    tgt_te_texts = [format_pair_text(q, a) for q, a in zip(tgt_te.text_a, tgt_te.text_b)]

    y_src_tr_bin = (src_tr.labels != 0).astype(int)
    y_src_te_bin = (src_te.labels != 0).astype(int)
    y_tgt_tr = tgt_tr.labels
    y_tgt_te = tgt_te.labels

    # 源域去 Ambivalent 子集（仅保留 Clear Reply=0 与 Clear Non-Reply=2 -> 1）
    no_amb_mask = src_tr.labels != 1
    src_tr_noamb_texts = [src_tr_texts[i] for i in range(len(src_tr_texts)) if no_amb_mask[i]]
    y_src_tr_noamb = (src_tr.labels[no_amb_mask] == 2).astype(int)

    # 2.1 TF-IDF + LR 在 0% / 0%(去Amb) / 10% / 30% / 100% 下的表现
    def eval_tfidf_on_qnli(train_texts: list[str], train_y: np.ndarray, seed: int = 42) -> tuple[dict, int]:
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=tcfg["max_features"],
            sublinear_tf=tcfg["sublinear_tf"],
            min_df=tcfg["min_df"],
        )
        Xtr = vec.fit_transform(train_texts)
        Xte = vec.transform(tgt_te_texts)
        clf = LogisticRegression(C=tcfg["C"], max_iter=tcfg["max_iter"], class_weight="balanced", random_state=seed)
        clf.fit(Xtr, train_y)
        preds = clf.predict(Xte)
        return evaluate_predictions(y_tgt_te, preds, BIN_NAMES), len(vec.vocabulary_)

    tfidf_efficiency = {}
    m_z, v_z = eval_tfidf_on_qnli(src_tr_texts, y_src_tr_bin, 42)
    tfidf_efficiency["0%_zeroshot_full"] = {"runs": [pack_bin_metrics(m_z, 42)], "summary": summarize_seed_runs([pack_bin_metrics(m_z, 42)]), "vocab_size": v_z}
    print(f"  [TF-IDF]  0% 零样本迁移(全源域 n=3448)  : Acc={m_z['accuracy']:.4f}, Macro-F1={m_z['macro_f1']:.4f} (Ent_R={m_z['per_class'][BIN_NAMES[0]]['recall']:.4f})")

    m_na, v_na = eval_tfidf_on_qnli(src_tr_noamb_texts, y_src_tr_noamb, 42)
    tfidf_efficiency["0%_zeroshot_no_amb"] = {"runs": [pack_bin_metrics(m_na, 42)], "summary": summarize_seed_runs([pack_bin_metrics(m_na, 42)]), "vocab_size": v_na}
    print(f"  [TF-IDF]  0% 零样本迁移(去Amb  n=1408)  : Acc={m_na['accuracy']:.4f}, Macro-F1={m_na['macro_f1']:.4f} (Ent_R={m_na['per_class'][BIN_NAMES[0]]['recall']:.4f})")

    # 预先为 10% / 30% 生成固定的分层抽样索引（保证 TF-IDF 与 MiniLM 使用完全同一批样本！）
    subsample_indices: dict[str, dict[int, np.ndarray]] = {"10%": {}, "30%": {}}
    for frac_key, frac_val in [("10%", 0.10), ("30%", 0.30)]:
        n_sub = int(round(len(y_tgt_tr) * frac_val))
        for sd in SEEDS:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=n_sub, random_state=sd)
            sub_idx, _ = next(sss.split(np.zeros(len(y_tgt_tr)), y_tgt_tr))
            subsample_indices[frac_key][sd] = sub_idx

    for frac_key in ["10%", "30%"]:
        runs = []
        vocabs = []
        for sd in SEEDS:
            idx = subsample_indices[frac_key][sd]
            sub_texts = [tgt_tr_texts[i] for i in idx]
            m_sub, v_sub = eval_tfidf_on_qnli(sub_texts, y_tgt_tr[idx], sd)
            runs.append(pack_bin_metrics(m_sub, sd))
            vocabs.append(v_sub)
        summ = summarize_seed_runs(runs)
        tfidf_efficiency[frac_key] = {"n_train": int(len(subsample_indices[frac_key][42])), "runs": runs, "summary": summ, "mean_vocab_size": int(np.mean(vocabs))}
        print(f"  [TF-IDF] {frac_key:>3s} QNLI 标注 (n={len(subsample_indices[frac_key][42]):5d}) : Acc={summ['accuracy']['mean']:.4f}±{summ['accuracy']['std']:.4f}, Macro-F1={summ['macro_f1']['mean']:.4f}±{summ['macro_f1']['std']:.4f}")

    m_100, v_100 = eval_tfidf_on_qnli(tgt_tr_texts, y_tgt_tr, 42)
    tfidf_efficiency["100%"] = {"n_train": len(y_tgt_tr), "runs": [pack_bin_metrics(m_100, 42)], "summary": summarize_seed_runs([pack_bin_metrics(m_100, 42)]), "vocab_size": v_100}
    print(f"  [TF-IDF] 100% QNLI 标注 (n={len(y_tgt_tr):5d}) : Acc={m_100['accuracy']:.4f}, Macro-F1={m_100['macro_f1']:.4f}")

    # 2.2 MiniLM Cross-Encoder 分词与 QNLI 内部验证集选轮（严禁碰测试集）
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    src_tr_ids = [encode_pair_head_tail(tok, q, a, SRC_MAX_LEN, SRC_HEAD) for q, a in zip(src_tr.text_a, src_tr.text_b)]
    src_te_ids = [encode_pair_head_tail(tok, q, a, SRC_MAX_LEN, SRC_HEAD) for q, a in zip(src_te.text_a, src_te.text_b)]
    src_tr_noamb_ids = [src_tr_ids[i] for i in range(len(src_tr_ids)) if no_amb_mask[i]]

    tgt_tr_ids = [encode_pair_head_tail(tok, q, s, TGT_MAX_LEN, 128) for q, s in zip(tgt_tr.text_a, tgt_tr.text_b)]
    tgt_te_ids = [encode_pair_head_tail(tok, q, s, TGT_MAX_LEN, 128) for q, s in zip(tgt_te.text_a, tgt_te.text_b)]

    print("\n=== [3] MiniLM-CE 在 QNLI 内部 90/10 验证集选定训练轮数 (test=5000 全程隔离) ===")
    val_sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=42)
    q_tr_idx, q_va_idx = next(val_sss.split(np.zeros(len(y_tgt_tr)), y_tgt_tr))
    q_in_ids = [tgt_tr_ids[i] for i in q_tr_idx]
    q_va_ids = [tgt_tr_ids[i] for i in q_va_idx]
    q_in_y, q_va_y = y_tgt_tr[q_tr_idx], y_tgt_tr[q_va_idx]

    seed_everything(42)
    rng_val = np.random.default_rng(42)
    val_model = CrossEncoder(2).to(dev)
    cnt_v = np.bincount(q_in_y, minlength=2)
    w_v = torch.tensor(len(q_in_y) / (2.0 * cnt_v), dtype=torch.float, device=dev)
    loss_v = nn.CrossEntropyLoss(weight=w_v)
    opt_v = torch.optim.AdamW(val_model.parameters(), lr=LR, weight_decay=0.01)
    max_ep_val = 4
    tot_steps_v = max_ep_val * ((len(q_in_ids) + 32 - 1) // 32)
    sch_v = get_linear_schedule_with_warmup(opt_v, int(0.1 * tot_steps_v), tot_steps_v)
    scaler_v = torch.amp.GradScaler("cuda")

    qnli_val_curve = []
    best_qnli_ep, best_qnli_f1 = 1, -1.0
    for ep in range(1, max_ep_val + 1):
        val_model.train()
        ep_loss = 0.0
        for x, m, y in iter_batches(q_in_ids, q_in_y, 32, True, rng_val):
            x, m, y = x.to(dev), m.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_v(val_model(x, m).float(), y)
            opt_v.zero_grad()
            scaler_v.scale(loss).backward()
            scaler_v.unscale_(opt_v)
            nn.utils.clip_grad_norm_(val_model.parameters(), 1.0)
            scaler_v.step(opt_v)
            scaler_v.update()
            sch_v.step()
            ep_loss += loss.item() * len(y)
        va_probs = predict_ce(val_model, q_va_ids, q_va_y, dev, bs=64)
        va_met = evaluate_predictions(q_va_y, va_probs.argmax(1), BIN_NAMES)
        tag = ""
        if va_met["macro_f1"] > best_qnli_f1:
            best_qnli_f1 = va_met["macro_f1"]
            best_qnli_ep = ep
            tag = " <-- Best Val"
        qnli_val_curve.append({
            "epoch": ep,
            "train_loss": round(ep_loss / len(q_in_ids), 4),
            "val_acc": va_met["accuracy"],
            "val_macro_f1": va_met["macro_f1"],
        })
        print(f"  Epoch {ep}/{max_ep_val}: train_loss={ep_loss / len(q_in_ids):.4f} | val_Acc={va_met['accuracy']:.4f}, val_Macro-F1={va_met['macro_f1']:.4f}{tag}")
    del val_model
    torch.cuda.empty_cache()
    print(f"  => QNLI 验证集选定训练轮数 best_epoch={best_qnli_ep} (val Macro-F1={best_qnli_f1:.4f})")

    # 2.3 MiniLM Cross-Encoder 在 0%(全源域) / 0%(去Amb) / 10% / 30% / 100% 下的 3 种子评测
    print("\n=== [4] MiniLM-CE 跨场景零样本迁移与数据效率对比 (seeds=[42, 43, 44]) ===")
    ce_efficiency = {}

    # (a) 0% 零样本迁移（全源域二分类：Clear Reply vs Ambivalent+Non-Reply，轮数采用源域验证最佳 3 轮）
    runs_z_qnli, runs_z_src = [], []
    for sd in SEEDS:
        m_ce = train_ce_binary(src_tr_ids, y_src_tr_bin, epochs=3, bs=16, seed=sd, dev=dev)
        p_src = predict_ce(m_ce, src_te_ids, y_src_te_bin, dev, bs=32)
        p_tgt = predict_ce(m_ce, tgt_te_ids, y_tgt_te, dev, bs=64)
        runs_z_src.append(pack_bin_metrics(evaluate_predictions(y_src_te_bin, p_src.argmax(1), BIN_NAMES), sd))
        runs_z_qnli.append(pack_bin_metrics(evaluate_predictions(y_tgt_te, p_tgt.argmax(1), BIN_NAMES), sd))
        del m_ce
        torch.cuda.empty_cache()
    s_z_src = summarize_seed_runs(runs_z_src)
    s_z_qnli = summarize_seed_runs(runs_z_qnli)
    ce_efficiency["source_binary_test"] = {"runs": runs_z_src, "summary": s_z_src}
    ce_efficiency["0%_zeroshot_full"] = {"runs": runs_z_qnli, "summary": s_z_qnli}
    print(f"  [MiniLM-CE] 源域二分类测试集 (QEvasion) : Acc={s_z_src['accuracy']['mean']:.4f}±{s_z_src['accuracy']['std']:.4f}, Macro-F1={s_z_src['macro_f1']['mean']:.4f}±{s_z_src['macro_f1']['std']:.4f}")
    print(f"  [MiniLM-CE] 0% 零样本迁移 (全源域 n=3448): Acc={s_z_qnli['accuracy']['mean']:.4f}±{s_z_qnli['accuracy']['std']:.4f}, Macro-F1={s_z_qnli['macro_f1']['mean']:.4f}±{s_z_qnli['macro_f1']['std']:.4f} (Ent_R={s_z_qnli['rec_class0']['mean']:.4f})")

    # (b) 0% 零样本迁移（源域去 Ambivalent：仅 Clear Reply vs Clear Non-Reply）
    runs_na_qnli = []
    for sd in SEEDS:
        m_ce = train_ce_binary(src_tr_noamb_ids, y_src_tr_noamb, epochs=3, bs=16, seed=sd, dev=dev)
        p_tgt = predict_ce(m_ce, tgt_te_ids, y_tgt_te, dev, bs=64)
        runs_na_qnli.append(pack_bin_metrics(evaluate_predictions(y_tgt_te, p_tgt.argmax(1), BIN_NAMES), sd))
        del m_ce
        torch.cuda.empty_cache()
    s_na_qnli = summarize_seed_runs(runs_na_qnli)
    ce_efficiency["0%_zeroshot_no_amb"] = {"runs": runs_na_qnli, "summary": s_na_qnli}
    print(f"  [MiniLM-CE] 0% 零样本迁移 (去Amb  n=1408): Acc={s_na_qnli['accuracy']['mean']:.4f}±{s_na_qnli['accuracy']['std']:.4f}, Macro-F1={s_na_qnli['macro_f1']['mean']:.4f}±{s_na_qnli['macro_f1']['std']:.4f} (Ent_R={s_na_qnli['rec_class0']['mean']:.4f})")

    # (c) 10% / 30% / 100% QNLI 标注训练（使用验证集选定的 best_qnli_ep）
    for frac_key in ["10%", "30%"]:
        runs_sub = []
        for sd in SEEDS:
            idx = subsample_indices[frac_key][sd]
            sub_ids = [tgt_tr_ids[i] for i in idx]
            m_ce = train_ce_binary(sub_ids, y_tgt_tr[idx], epochs=best_qnli_ep, bs=32, seed=sd, dev=dev)
            p_tgt = predict_ce(m_ce, tgt_te_ids, y_tgt_te, dev, bs=64)
            runs_sub.append(pack_bin_metrics(evaluate_predictions(y_tgt_te, p_tgt.argmax(1), BIN_NAMES), sd))
            del m_ce
            torch.cuda.empty_cache()
        summ_sub = summarize_seed_runs(runs_sub)
        ce_efficiency[frac_key] = {"n_train": int(len(subsample_indices[frac_key][42])), "epochs": best_qnli_ep, "runs": runs_sub, "summary": summ_sub}
        print(f"  [MiniLM-CE] {frac_key:>3s} QNLI 标注 (n={len(subsample_indices[frac_key][42]):5d}) : Acc={summ_sub['accuracy']['mean']:.4f}±{summ_sub['accuracy']['std']:.4f}, Macro-F1={summ_sub['macro_f1']['mean']:.4f}±{summ_sub['macro_f1']['std']:.4f}")

    runs_100 = []
    for sd in SEEDS:
        m_ce = train_ce_binary(tgt_tr_ids, y_tgt_tr, epochs=best_qnli_ep, bs=32, seed=sd, dev=dev)
        p_tgt = predict_ce(m_ce, tgt_te_ids, y_tgt_te, dev, bs=64)
        met_100 = evaluate_predictions(y_tgt_te, p_tgt.argmax(1), BIN_NAMES)
        runs_100.append(pack_bin_metrics(met_100, sd))
        if sd == 42:
            save_predictions_csv(
                ROOT / "outputs" / "predictions" / "qnli_adapted_minilm_predictions.csv",
                tgt_te.sample_ids,
                tgt_te.text_a,
                tgt_te.text_b,
                y_tgt_te,
                p_tgt.argmax(1),
                p_tgt,
                BIN_NAMES,
            )
        del m_ce
        torch.cuda.empty_cache()
    summ_100 = summarize_seed_runs(runs_100)
    ce_efficiency["100%"] = {"n_train": len(y_tgt_tr), "epochs": best_qnli_ep, "runs": runs_100, "summary": summ_100}
    print(f"  [MiniLM-CE] 100% QNLI 标注 (n={len(y_tgt_tr):5d}) : Acc={summ_100['accuracy']['mean']:.4f}±{summ_100['accuracy']['std']:.4f}, Macro-F1={summ_100['macro_f1']['mean']:.4f}±{summ_100['macro_f1']['std']:.4f}")

    elapsed = round(time.perf_counter() - t0, 2)
    final_payload = {
        "seeds": SEEDS,
        "qnli_val_best_epoch": best_qnli_ep,
        "qnli_val_curve": qnli_val_curve,
        "qevasion_subgroups_test": subgroup_rows,
        "qevasion_presidents_oof": president_rows,
        "tfidf_qnli_data_efficiency": tfidf_efficiency,
        "minilm_ce_qnli_data_efficiency": ce_efficiency,
        "runtime_seconds": elapsed,
    }
    out_json = ROOT / "outputs" / "tables" / "final_extension_results.json"
    write_json(out_json, final_payload)
    print(f"\n全部扩展实验完成！总耗时 {elapsed:.2f}s，结果已保存至 {out_json}")


if __name__ == "__main__":
    main()
