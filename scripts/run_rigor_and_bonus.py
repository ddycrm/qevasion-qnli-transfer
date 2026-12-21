# -*- coding: utf-8 -*-
from __future__ import annotations

"""
期末大作业严谨性补强与加分扩展实验脚本（run_rigor_and_bonus.py）：
针对评审建议新增三组严格控制变量实验（测试集全程隔离，3 随机种子均值±标准差）：
1. [问题五 · 加分消融] 源域截断策略独立控制变量消融（固定 MiniLM-CE 微调架构、超参数与类别加权）：
   - 256 直接前截断 (max_len=256, head-only)
   - 512 直接前截断 (max_len=512, head-only)
   - 512 头尾双端保留 (max_len=512, head=160 + tail=285)
   同步拆解官方测试集总体（n=308）、短回答子集（<=256词, n=172）与超长回答子集（>256词, n=136）。
2. [问题二 · 因果控制消融] 源域去 Ambivalent 的“同规模 + 同正负比（n=1,408, 1052:356）”随机负类对照实验：
   - 固定总样本量 1,408 与正负比 1,052:356，仅对比负类为“纯 Clear Non-Reply”与“按原比例含 Ambivalent”的零样本迁移差异，
     剥离样本规模缩减与类别先验变化对 QNLI 零样本召回率的混淆影响。
3. [问题三 & 四 · 核心加分实验] 各标注预算独立 90/10 内部验证选轮 + 两阶段迁移学习对比（10% / 30% / 100%）：
   - 路线 A（Direct Fine-Tuning）：从通用预训练 MiniLM 出发，仅在当前标注预算内部划 90/10 验证集独立选定轮数后重训测试；
   - 路线 B（Two-Stage Intermediate Transfer）：先在源域 QEvasion（n=3,448）预微调 3 轮，再在目标域各预算下独立选轮继续微调。
"""

import copy
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\nlp_lab1_qevasion")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
except Exception:
    pass

from qevasion_lab.data import configure_hf_cache, format_pair_text, load_qevasion, load_qnli_transfer
from qevasion_lab.utils import evaluate_predictions, seed_everything, write_json

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SEEDS = [42, 43, 44]
LR = 4e-5
BIN_NAMES = ["Answered/Entailment", "Evasive/Not-Entailment"]


def encode_pair_strategy(tok, q: str, a: str, max_len: int, mode: str, head: int = 160) -> list[int]:
    q_ids = tok.encode(q, add_special_tokens=False)[:64]
    a_ids = tok.encode(a, add_special_tokens=False)
    budget = max_len - len(q_ids) - 3
    if len(a_ids) > budget:
        if mode == "head_only":
            a_ids = a_ids[:budget]
        elif mode == "head_tail":
            a_ids = a_ids[:head] + a_ids[-(budget - head):]
        else:
            raise ValueError(f"Unknown truncation mode: {mode}")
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


def train_ce(
    tr_ids: list[list[int]],
    tr_y: np.ndarray,
    n_cls: int,
    epochs: int,
    bs: int,
    seed: int,
    dev: str,
    init_state: dict | None = None,
) -> nn.Module:
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = CrossEncoder(n_cls).to(dev)
    if init_state is not None:
        model.load_state_dict(init_state)
    cnt = np.bincount(tr_y, minlength=n_cls)
    w = torch.tensor(len(tr_y) / (float(n_cls) * np.maximum(cnt, 1)), dtype=torch.float, device=dev)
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


def select_best_epoch_internal(
    sub_ids: list[list[int]],
    sub_y: np.ndarray,
    max_epochs: int,
    bs: int,
    seed: int,
    dev: str,
    init_state: dict | None = None,
) -> tuple[int, float, list[dict]]:
    """仅在当前标注预算内部划 90/10 分层验证集选定最佳训练轮数（绝不使用预算外标注数据）。"""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=seed)
    in_tr_idx, in_va_idx = next(sss.split(np.zeros(len(sub_y)), sub_y))
    in_tr_ids = [sub_ids[i] for i in in_tr_idx]
    in_va_ids = [sub_ids[i] for i in in_va_idx]
    in_tr_y, in_va_y = sub_y[in_tr_idx], sub_y[in_va_idx]

    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = CrossEncoder(2).to(dev)
    if init_state is not None:
        model.load_state_dict(init_state)
    cnt = np.bincount(in_tr_y, minlength=2)
    w = torch.tensor(len(in_tr_y) / (2.0 * np.maximum(cnt, 1)), dtype=torch.float, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max_epochs * ((len(in_tr_ids) + bs - 1) // bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda")

    best_ep, best_f1 = 1, -1.0
    curve = []
    for ep in range(1, max_epochs + 1):
        model.train()
        ep_loss = 0.0
        for x, m, y in iter_batches(in_tr_ids, in_tr_y, bs, True, rng):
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
            ep_loss += loss.item() * len(y)
        va_probs = predict_ce(model, in_va_ids, in_va_y, dev, bs=64)
        va_met = evaluate_predictions(in_va_y, va_probs.argmax(1), BIN_NAMES)
        curve.append({
            "epoch": ep,
            "train_loss": round(ep_loss / len(in_tr_ids), 4),
            "val_acc": round(va_met["accuracy"], 4),
            "val_macro_f1": round(va_met["macro_f1"], 4),
        })
        if va_met["macro_f1"] > best_f1:
            best_f1 = va_met["macro_f1"]
            best_ep = ep

    del model
    torch.cuda.empty_cache()
    return best_ep, round(float(best_f1), 4), curve


def summarize_dicts(runs: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        vals = [r[k] for r in runs]
        out[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
        }
    return out


def pack_bin_metrics(m: dict, seed: int, extra: dict | None = None) -> dict:
    d = {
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
    if extra:
        d.update(extra)
    return d


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.loads((ROOT / "configs" / "experiment_config.json").read_text(encoding="utf-8"))
    configure_hf_cache(cfg["hf_cache_dir"])
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    print(f"=== 期末大作业严谨性补强与加分实验启动 (device={dev}, gpu={gpu_name}) ===")

    src_tr, src_te, _ = load_qevasion(cfg)
    tgt_tr, tgt_te, _ = load_qnli_transfer(cfg)
    src_names = list(cfg["source_dataset"]["label_to_id"].keys())
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ------------------------------------------------------------------
    # [实验 1] 源域截断策略独立控制变量消融（256前截断 vs 512前截断 vs 512头尾保留）
    # ------------------------------------------------------------------
    print("\n=== [实验 1] 源域 MiniLM-CE 截断策略控制变量消融 (seeds=[42, 43, 44], epochs=4, bs=16) ===")
    te_ans_words = np.array([len(str(a).split()) for a in src_te.text_b])
    long_mask = te_ans_words > 256
    short_mask = ~long_mask
    print(f"  测试集回答长度划分: 短回答 (<=256词) n={int(short_mask.sum())} | 长回答 (>256词) n={int(long_mask.sum())}")

    trunc_configs = [
        ("256_head_only", "256词片 直接前截断", 256, "head_only", 0),
        ("512_head_only", "512词片 直接前截断", 512, "head_only", 0),
        ("512_head_tail", "512词片 头尾保留(160+285)", 512, "head_tail", 160),
    ]
    trunc_results = {}
    trunc_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "cr_f1", "amb_f1", "cnr_f1", "short_f1", "long_f1"]

    for key, label_cn, mlen, mode, head_tok in trunc_configs:
        tr_ids = [encode_pair_strategy(tok, q, a, mlen, mode, head_tok) for q, a in zip(src_tr.text_a, src_tr.text_b)]
        te_ids = [encode_pair_strategy(tok, q, a, mlen, mode, head_tok) for q, a in zip(src_te.text_a, src_te.text_b)]
        runs = []
        for sd in SEEDS:
            m_ce = train_ce(tr_ids, src_tr.labels, n_cls=3, epochs=4, bs=16, seed=sd, dev=dev)
            probs = predict_ce(m_ce, te_ids, src_te.labels, dev, bs=32)
            preds = probs.argmax(1)
            met_all = evaluate_predictions(src_te.labels, preds, src_names)
            met_short = evaluate_predictions(src_te.labels[short_mask], preds[short_mask], src_names)
            met_long = evaluate_predictions(src_te.labels[long_mask], preds[long_mask], src_names)
            runs.append({
                "seed": sd,
                "accuracy": met_all["accuracy"],
                "macro_precision": met_all["macro_precision"],
                "macro_recall": met_all["macro_recall"],
                "macro_f1": met_all["macro_f1"],
                "cr_f1": met_all["per_class"]["Clear Reply"]["f1"],
                "amb_f1": met_all["per_class"]["Ambivalent"]["f1"],
                "cnr_f1": met_all["per_class"]["Clear Non-Reply"]["f1"],
                "short_f1": met_short["macro_f1"],
                "long_f1": met_long["macro_f1"],
            })
            del m_ce
            torch.cuda.empty_cache()
        summ = summarize_dicts(runs, trunc_keys)
        trunc_results[key] = {"label": label_cn, "max_len": mlen, "mode": mode, "head": head_tok, "runs": runs, "summary": summ}
        print(
            f"  [{label_cn:<22}] Overall F1={summ['macro_f1']['mean']:.4f}±{summ['macro_f1']['std']:.4f} "
            f"(Acc={summ['accuracy']['mean']:.4f}±{summ['accuracy']['std']:.4f}, CNR_F1={summ['cnr_f1']['mean']:.4f}) | "
            f"<=256词 F1={summ['short_f1']['mean']:.4f} | >256词 F1={summ['long_f1']['mean']:.4f}"
        )

    # ------------------------------------------------------------------
    # [实验 2] 源域去 Ambivalent 的“同规模 + 同正负比 (n=1,408, 1052:356)”严格对照实验
    # ------------------------------------------------------------------
    print("\n=== [实验 2] 源域零样本消融的同规模同比例控制对照 (n=1,408, 正:负=1052:356) ===")
    src_tr_texts = [format_pair_text(q, a) for q, a in zip(src_tr.text_a, src_tr.text_b)]
    tgt_tr_texts = [format_pair_text(q, a) for q, a in zip(tgt_tr.text_a, tgt_tr.text_b)]
    tgt_te_texts = [format_pair_text(q, a) for q, a in zip(tgt_te.text_a, tgt_te.text_b)]

    src_tr_ids_512 = [encode_pair_strategy(tok, q, a, 512, "head_tail", 160) for q, a in zip(src_tr.text_a, src_tr.text_b)]
    tgt_tr_ids_256 = [encode_pair_strategy(tok, q, s, 256, "head_tail", 128) for q, s in zip(tgt_tr.text_a, tgt_tr.text_b)]
    tgt_te_ids_256 = [encode_pair_strategy(tok, q, s, 256, "head_tail", 128) for q, s in zip(tgt_te.text_a, tgt_te.text_b)]

    y_src_tr_bin = (src_tr.labels != 0).astype(int)
    y_tgt_tr = tgt_tr.labels
    y_tgt_te = tgt_te.labels

    pos_idx_all = np.where(src_tr.labels == 0)[0]        # 1,052 Clear Reply
    neg_idx_all = np.where(src_tr.labels != 0)[0]        # 2,396 (2,040 Amb + 356 CNR)
    neg_orig_labels = src_tr.labels[neg_idx_all]         # 用于按原比例分层抽取 356 条混合负样本

    tcfg = cfg["tfidf_lr"]
    bin_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "f1_class0", "f1_class1", "rec_class0", "rec_class1"]
    tfidf_matched_runs, ce_matched_runs = [], []

    for sd in SEEDS:
        sss_neg = StratifiedShuffleSplit(n_splits=1, train_size=356, random_state=sd)
        sub_neg_rel, _ = next(sss_neg.split(np.zeros(len(neg_idx_all)), neg_orig_labels))
        chosen_neg = neg_idx_all[sub_neg_rel]
        matched_idx = np.concatenate([pos_idx_all, chosen_neg])
        matched_y = (src_tr.labels[matched_idx] != 0).astype(int)

        # TF-IDF 同规模同比例对照
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=tcfg["max_features"], sublinear_tf=tcfg["sublinear_tf"], min_df=tcfg["min_df"])
        Xtr = vec.fit_transform([src_tr_texts[i] for i in matched_idx])
        Xte = vec.transform(tgt_te_texts)
        clf = LogisticRegression(C=tcfg["C"], max_iter=tcfg["max_iter"], class_weight="balanced", random_state=sd)
        clf.fit(Xtr, matched_y)
        mt_tf = evaluate_predictions(y_tgt_te, clf.predict(Xte), BIN_NAMES)
        tfidf_matched_runs.append(pack_bin_metrics(mt_tf, sd))

        # MiniLM-CE 同规模同比例对照
        m_ce = train_ce([src_tr_ids_512[i] for i in matched_idx], matched_y, n_cls=2, epochs=3, bs=16, seed=sd, dev=dev)
        p_tgt = predict_ce(m_ce, tgt_te_ids_256, y_tgt_te, dev, bs=64)
        mt_ce = evaluate_predictions(y_tgt_te, p_tgt.argmax(1), BIN_NAMES)
        ce_matched_runs.append(pack_bin_metrics(mt_ce, sd))
        del m_ce
        torch.cuda.empty_cache()

    s_tf_m = summarize_dicts(tfidf_matched_runs, bin_keys)
    s_ce_m = summarize_dicts(ce_matched_runs, bin_keys)
    print(f"  [TF-IDF   含Amb同规模对照 n=1408] Macro-F1={s_tf_m['macro_f1']['mean']:.4f}±{s_tf_m['macro_f1']['std']:.4f} (Ent_R={s_tf_m['rec_class0']['mean']:.4f}±{s_tf_m['rec_class0']['std']:.4f})")
    print(f"  [MiniLM-CE 含Amb同规模对照 n=1408] Macro-F1={s_ce_m['macro_f1']['mean']:.4f}±{s_ce_m['macro_f1']['std']:.4f} (Ent_R={s_ce_m['rec_class0']['mean']:.4f}±{s_ce_m['rec_class0']['std']:.4f})")

    # ------------------------------------------------------------------
    # [实验 3] 各预算独立 90/10 验证选轮 + 两阶段迁移对比（路线 A 直接微调 vs 路线 B 源域预微调后迁移）
    # ------------------------------------------------------------------
    print("\n=== [实验 3] 独立预算选轮与两阶段迁移对比 (Route A 直接微调 vs Route B QEvasion->QNLI) ===")
    ext_prev = json.loads((ROOT / "outputs" / "tables" / "final_extension_results.json").read_text(encoding="utf-8"))

    # 复用与 run_final_project_ext.py 完全一致的 10% / 30% / 100% 样本索引
    subsample_indices: dict[str, dict[int, np.ndarray]] = {"10%": {}, "30%": {}, "100%": {}}
    for frac_key, frac_val in [("10%", 0.10), ("30%", 0.30)]:
        n_sub = int(round(len(y_tgt_tr) * frac_val))
        for sd in SEEDS:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=n_sub, random_state=sd)
            sub_idx, _ = next(sss.split(np.zeros(len(y_tgt_tr)), y_tgt_tr))
            subsample_indices[frac_key][sd] = sub_idx
    for sd in SEEDS:
        subsample_indices["100%"][sd] = np.arange(len(y_tgt_tr))

    # 先训练并缓存 3 个种子的 Stage-1 源域政治问答二分类编码器权重
    print("  -> 正在训练第一阶段源域 QEvasion 二分类模型 (n=3,448, epochs=3, seeds=[42,43,44])...")
    stage1_states: dict[int, dict] = {}
    for sd in SEEDS:
        m_s1 = train_ce(src_tr_ids_512, y_src_tr_bin, n_cls=2, epochs=3, bs=16, seed=sd, dev=dev)
        stage1_states[sd] = {k: v.detach().cpu().clone() for k, v in m_s1.state_dict().items()}
        del m_s1
        torch.cuda.empty_cache()

    route_a_isolated = {}
    route_b_twostage_isolated = {}
    route_b_twostage_ep4 = {}

    for frac_key in ["10%", "30%", "100%"]:
        n_budget = len(subsample_indices[frac_key][42])
        runs_a_iso, runs_b_iso, runs_b_ep4 = [], [], []
        ep_a_list, ep_b_list = [], []

        for sd in SEEDS:
            idx = subsample_indices[frac_key][sd]
            sub_ids = [tgt_tr_ids_256[i] for i in idx]
            sub_y = y_tgt_tr[idx]

            # --- 路线 A：直接微调（仅在当前预算 90/10 内部验证选轮）---
            if frac_key == "100%" and sd == 42:
                best_ep_a = int(ext_prev["qnli_val_best_epoch"])
                best_val_a = float(ext_prev["qnli_val_curve"][best_ep_a - 1]["val_macro_f1"])
                curve_a = ext_prev["qnli_val_curve"]
            else:
                best_ep_a, best_val_a, curve_a = select_best_epoch_internal(
                    sub_ids, sub_y, max_epochs=4, bs=32, seed=sd, dev=dev, init_state=None
                )
            ep_a_list.append(best_ep_a)

            # 若独立验证选出的轮数恰好等于原实验的 4 轮，直接复用同一确定性种子的已存结果避免重复计算
            prev_run = next(r for r in ext_prev["minilm_ce_qnli_data_efficiency"][frac_key]["runs"] if r["seed"] == sd)
            if best_ep_a == 4:
                r_a = copy.deepcopy(prev_run)
                r_a.update({"selected_epoch": best_ep_a, "internal_val_f1": best_val_a, "val_curve": curve_a})
                runs_a_iso.append(r_a)
            else:
                m_a = train_ce(sub_ids, sub_y, n_cls=2, epochs=best_ep_a, bs=32, seed=sd, dev=dev, init_state=None)
                p_a = predict_ce(m_a, tgt_te_ids_256, y_tgt_te, dev, bs=64)
                met_a = evaluate_predictions(y_tgt_te, p_a.argmax(1), BIN_NAMES)
                runs_a_iso.append(pack_bin_metrics(met_a, sd, {"selected_epoch": best_ep_a, "internal_val_f1": best_val_a, "val_curve": curve_a}))
                del m_a
                torch.cuda.empty_cache()

            # --- 路线 B：源域 QEvasion 预微调 -> 目标域 QNLI 两阶段迁移（当前预算 90/10 内部独立选轮）---
            s1_state = stage1_states[sd]
            best_ep_b, best_val_b, curve_b = select_best_epoch_internal(
                sub_ids, sub_y, max_epochs=4, bs=32, seed=sd, dev=dev, init_state=s1_state
            )
            ep_b_list.append(best_ep_b)

            # (1) 按独立验证选定的 best_ep_b 完整调度训练
            m_b_iso = train_ce(sub_ids, sub_y, n_cls=2, epochs=best_ep_b, bs=32, seed=sd, dev=dev, init_state=s1_state)
            p_b_iso = predict_ce(m_b_iso, tgt_te_ids_256, y_tgt_te, dev, bs=64)
            met_b_iso = evaluate_predictions(y_tgt_te, p_b_iso.argmax(1), BIN_NAMES)
            runs_b_iso.append(pack_bin_metrics(met_b_iso, sd, {"selected_epoch": best_ep_b, "internal_val_f1": best_val_b, "val_curve": curve_b}))

            if best_ep_b == 4:
                runs_b_ep4.append(pack_bin_metrics(met_b_iso, sd, {"epochs": 4}))
            else:
                m_b_4 = train_ce(sub_ids, sub_y, n_cls=2, epochs=4, bs=32, seed=sd, dev=dev, init_state=s1_state)
                p_b_4 = predict_ce(m_b_4, tgt_te_ids_256, y_tgt_te, dev, bs=64)
                met_b_4 = evaluate_predictions(y_tgt_te, p_b_4.argmax(1), BIN_NAMES)
                runs_b_ep4.append(pack_bin_metrics(met_b_4, sd, {"epochs": 4}))
                del m_b_4

            del m_b_iso
            torch.cuda.empty_cache()

        sa = summarize_dicts(runs_a_iso, bin_keys)
        sb_iso = summarize_dicts(runs_b_iso, bin_keys)
        sb_ep4 = summarize_dicts(runs_b_ep4, bin_keys)

        route_a_isolated[frac_key] = {"n_budget": n_budget, "selected_epochs": ep_a_list, "runs": runs_a_iso, "summary": sa}
        route_b_twostage_isolated[frac_key] = {"n_budget": n_budget, "selected_epochs": ep_b_list, "runs": runs_b_iso, "summary": sb_iso}
        route_b_twostage_ep4[frac_key] = {"n_budget": n_budget, "epochs": 4, "runs": runs_b_ep4, "summary": sb_ep4}

        print(
            f"  [预算 {frac_key:>4s} (n={n_budget:5d}, 内验 {int(n_budget*0.9)}/{int(n_budget*0.1)})]\n"
            f"    路线A 直接微调 (独立选轮 {ep_a_list}) : Acc={sa['accuracy']['mean']:.4f}±{sa['accuracy']['std']:.4f}, Macro-F1={sa['macro_f1']['mean']:.4f}±{sa['macro_f1']['std']:.4f}\n"
            f"    路线B 两阶段迁移(独立选轮 {ep_b_list}) : Acc={sb_iso['accuracy']['mean']:.4f}±{sb_iso['accuracy']['std']:.4f}, Macro-F1={sb_iso['macro_f1']['mean']:.4f}±{sb_iso['macro_f1']['std']:.4f}\n"
            f"    路线B 两阶段迁移(固定4轮对照)         : Acc={sb_ep4['accuracy']['mean']:.4f}±{sb_ep4['accuracy']['std']:.4f}, Macro-F1={sb_ep4['macro_f1']['mean']:.4f}±{sb_ep4['macro_f1']['std']:.4f}"
        )

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "seeds": SEEDS,
        "gpu": gpu_name,
        "runtime_seconds": elapsed,
        "exp1_truncation_ablation": {
            "short_test_n": int(short_mask.sum()),
            "long_test_n": int(long_mask.sum()),
            "variants": trunc_results,
        },
        "exp2_matched_size_ratio_zeroshot_control": {
            "n_train": 1408,
            "pos_clear_reply": 1052,
            "neg_mixed_amb_cnr": 356,
            "tfidf": {"runs": tfidf_matched_runs, "summary": s_tf_m},
            "minilm_ce": {"runs": ce_matched_runs, "summary": s_ce_m},
        },
        "exp3_budget_isolated_and_twostage_transfer": {
            "route_a_direct_budget_isolated": route_a_isolated,
            "route_b_twostage_budget_isolated": route_b_twostage_isolated,
            "route_b_twostage_fixed_ep4": route_b_twostage_ep4,
        },
    }
    out_path = ROOT / "outputs" / "tables" / "rigor_and_bonus_results.json"
    write_json(out_path, payload)
    print(f"\n全部严谨性补强与加分实验完成！总耗时 {elapsed:.2f}s，结果已保存至 {out_path}")


if __name__ == "__main__":
    main()
