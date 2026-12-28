# -*- coding: utf-8 -*-
from __future__ import annotations

"""
逐样本预测配对审计、错误模式拆解与预测置信度校准分析脚本（run_paired_and_error_audit.py）：
基于已保存的源域 QEvasion（n=308）与目标域 QNLI（n=5,000）逐样本预测文件及完整原始文本，计算：
1. TF-IDF + LR 与微调 MiniLM-CE 的逐样本配对得失表（均正确 / 仅 MiniLM 正确 / 仅 TF-IDF 正确 / 均错误）及分类别净增益；
2. QNLI 目标域按问题核心疑问词（what / which / how / when / where / who / 其他）划分的正确率与误报/漏报分布；
3. QNLI 目标域按完整原句计算的提问词覆盖率分桶（<25% / 25%-50% / 50%-75% / >=75%）及高重合负例误报率；
4. 源域与目标域预测最大概率（置信度）分箱校准统计，以及不同置信度阈值下的人工复核覆盖率-保留正确率权衡；
5. 提取 QNLI 高置信度（P > 0.95）典型误报与漏报样本完整原文供案例核对。
"""

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(r"E:\nlp_lab1_qevasion")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from qevasion_lab.data import configure_hf_cache, load_qevasion, load_qnli_transfer
from qevasion_lab.utils import write_json


def load_paired_predictions(pred_dir: Path, ce_name: str, tf_name: str) -> tuple[np.ndarray, dict[str, dict]]:
    def _read_csv(fname: str) -> dict[str, dict]:
        with (pred_dir / f"{fname}_predictions.csv").open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        mapping = {r["sample_id"]: r for r in rows}
        if len(mapping) != len(rows):
            raise ValueError(f"Duplicate sample_id in {fname}")
        return mapping

    ce_map = _read_csv(ce_name)
    tf_map = _read_csv(tf_name)
    if set(ce_map.keys()) != set(tf_map.keys()):
        raise ValueError(f"Sample ID mismatch between {ce_name} and {tf_name}")

    arr = []
    for sid, r_ce in ce_map.items():
        r_tf = tf_map[sid]
        if r_ce["gold_id"] != r_tf["gold_id"]:
            raise ValueError(f"Gold label mismatch at {sid}")
        max_prob = max(float(v) for k, v in r_ce.items() if k.startswith("prob_"))
        arr.append([int(r_ce["gold_id"]), int(r_ce["pred_id"]), int(r_tf["pred_id"]), max_prob])
    return np.array(arr, dtype=float).T, ce_map


def compute_paired_summary(z: np.ndarray, class_names: list[str]) -> dict:
    gold = z[0].astype(int)
    p_ce = z[1].astype(int)
    p_tf = z[2].astype(int)

    both_ok = int(np.sum((p_ce == gold) & (p_tf == gold)))
    only_ce = int(np.sum((p_ce == gold) & (p_tf != gold)))
    only_tf = int(np.sum((p_ce != gold) & (p_tf == gold)))
    both_err = int(np.sum((p_ce != gold) & (p_tf != gold)))

    per_class = []
    for cid, cname in enumerate(class_names):
        m = gold == cid
        c_both_ok = int(np.sum(m & (p_ce == gold) & (p_tf == gold)))
        c_only_ce = int(np.sum(m & (p_ce == gold) & (p_tf != gold)))
        c_only_tf = int(np.sum(m & (p_ce != gold) & (p_tf == gold)))
        c_both_err = int(np.sum(m & (p_ce != gold) & (p_tf != gold)))
        per_class.append({
            "class_id": cid,
            "class_name": cname,
            "n": int(np.sum(m)),
            "both_correct": c_both_ok,
            "only_minilm_correct": c_only_ce,
            "only_tfidf_correct": c_only_tf,
            "both_wrong": c_both_err,
            "net_gain": c_only_ce - c_only_tf,
        })

    return {
        "total": int(len(gold)),
        "both_correct": both_ok,
        "only_minilm_correct": only_ce,
        "only_tfidf_correct": only_tf,
        "both_wrong": both_err,
        "net_gain": only_ce - only_tf,
        "minilm_acc": round((both_ok + only_ce) / len(gold), 4),
        "tfidf_acc": round((both_ok + only_tf) / len(gold), 4),
        "per_class": per_class,
    }


def compute_calibration_and_review(z: np.ndarray) -> dict:
    gold = z[0].astype(int)
    pred = z[1].astype(int)
    conf = z[3]

    bins_lo = [0.0, 0.60, 0.70, 0.80, 0.90, 0.95]
    bins_hi = [0.60, 0.70, 0.80, 0.90, 0.95, 1.01]
    bin_labels = ["<0.60", "0.60-0.70", "0.70-0.80", "0.80-0.90", "0.90-0.95", ">=0.95"]

    cal_bins = []
    for lbl, lo, hi in zip(bin_labels, bins_lo, bins_hi):
        m = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(m))
        err = int(np.sum(m & (pred != gold)))
        cal_bins.append({
            "bin": lbl,
            "n": cnt,
            "errors": err,
            "accuracy_pct": round(float(np.mean(pred[m] == gold[m]) * 100.0), 2) if cnt > 0 else 0.0,
            "mean_conf_pct": round(float(np.mean(conf[m]) * 100.0), 2) if cnt > 0 else 0.0,
        })

    thresholds = [0.0, 0.60, 0.70, 0.80, 0.90, 0.95]
    thr_labels = ["全部保留", ">=0.60", ">=0.70", ">=0.80", ">=0.90", ">=0.95"]
    review_curve = []
    for lbl, thr in zip(thr_labels, thresholds):
        keep = conf >= thr
        kept_n = int(np.sum(keep))
        rev_n = int(len(gold) - kept_n)
        kept_err = int(np.sum(keep & (pred != gold)))
        rev_err = int(np.sum((~keep) & (pred != gold)))
        review_curve.append({
            "threshold_label": lbl,
            "threshold": thr,
            "kept_n": kept_n,
            "review_n": rev_n,
            "coverage_pct": round(kept_n / len(gold) * 100.0, 2),
            "kept_accuracy_pct": round((kept_n - kept_err) / kept_n * 100.0, 2) if kept_n > 0 else 0.0,
            "kept_errors": kept_err,
            "review_errors": rev_err,
            "review_error_density_pct": round(rev_err / rev_n * 100.0, 2) if rev_n > 0 else 0.0,
        })

    return {
        "overall_mean_conf_pct": round(float(np.mean(conf) * 100.0), 2),
        "overall_accuracy_pct": round(float(np.mean(pred == gold) * 100.0), 2),
        "calibration_bins": cal_bins,
        "selective_review": review_curve,
    }


def extract_wh_word(q: str) -> str:
    q_low = q.lower().strip()
    tokens = re.findall(r"[a-z]+", q_low)
    if not tokens:
        return "其他"
    first_tok = tokens[0]
    wh_set = {"what", "which", "how", "when", "where", "who"}
    if first_tok in wh_set:
        return first_tok
    # 兼顾以介词引导的疑问句（如 "In what year...", "By how much...", "To whom..."）
    for tok in tokens[:3]:
        if tok in wh_set:
            return tok
        if tok == "whom" or tok == "whose":
            return "who"
    return "其他"


def question_word_overlap(q: str, full_sent: str) -> float:
    q_words = set(re.findall(r"[a-z0-9]+", q.lower()))
    s_words = set(re.findall(r"[a-z0-9]+", full_sent.lower()))
    return len(q_words & s_words) / max(1, len(q_words))


def main() -> None:
    cfg = json.loads((ROOT / "configs" / "experiment_config.json").read_text(encoding="utf-8"))
    configure_hf_cache(cfg["hf_cache_dir"])
    _, src_te, _ = load_qevasion(cfg)
    _, tgt_te, _ = load_qnli_transfer(cfg)

    pred_dir = ROOT / "outputs" / "predictions"
    s_arr, s_map = load_paired_predictions(pred_dir, "minilm_crossencoder_test", "tfidf_best_test")
    t_arr, t_map = load_paired_predictions(pred_dir, "qnli_adapted_minilm", "qnli_adapted_tfidf")

    src_paired = compute_paired_summary(s_arr, ["明确回答 (Clear Reply)", "模糊回答 (Ambivalent)", "明确拒答 (Clear Non-Reply)"])
    tgt_paired = compute_paired_summary(t_arr, ["蕴含答案 (Entailment)", "未蕴含答案 (Not-Entailment)"])

    # QNLI 剩余错误方向（FP: 真实1判为0；FN: 真实0判为1）
    t_gold = t_arr[0].astype(int)
    t_ce = t_arr[1].astype(int)
    t_tf = t_arr[2].astype(int)
    t_conf = t_arr[3]
    qnli_fp_not_to_ent = int(np.sum((t_gold == 1) & (t_ce == 0)))
    qnli_fn_ent_to_not = int(np.sum((t_gold == 0) & (t_ce == 1)))

    # 用完整 QNLI 原句（非 300 字符截断摘录）计算疑问词分组与提问词覆盖率分组
    sid_to_full_q = dict(zip(tgt_te.sample_ids, tgt_te.text_a))
    sid_to_full_s = dict(zip(tgt_te.sample_ids, tgt_te.text_b))
    ordered_sids = list(t_map.keys())

    wh_kinds = np.array([extract_wh_word(sid_to_full_q[sid]) for sid in ordered_sids])
    full_overlaps = np.array([question_word_overlap(sid_to_full_q[sid], sid_to_full_s[sid]) for sid in ordered_sids])

    wh_order = ["what", "which", "how", "when", "where", "who", "其他"]
    wh_rows = []
    for k in wh_order:
        m = wh_kinds == k
        n_k = int(np.sum(m))
        neg_n = int(np.sum(m & (t_gold == 1)))
        pos_n = int(np.sum(m & (t_gold == 0)))
        fp_k = int(np.sum(m & (t_gold == 1) & (t_ce == 0)))
        fn_k = int(np.sum(m & (t_gold == 0) & (t_ce == 1)))
        wh_rows.append({
            "wh_type": k,
            "n": n_k,
            "pos_n": pos_n,
            "neg_n": neg_n,
            "minilm_acc_pct": round(float(np.mean(t_ce[m] == t_gold[m]) * 100.0), 2),
            "tfidf_acc_pct": round(float(np.mean(t_tf[m] == t_gold[m]) * 100.0), 2),
            "false_positives": fp_k,
            "false_negatives": fn_k,
            "neg_fpr_pct": round(fp_k / neg_n * 100.0, 2) if neg_n > 0 else 0.0,
            "pos_fnr_pct": round(fn_k / pos_n * 100.0, 2) if pos_n > 0 else 0.0,
        })

    ov_bins = [
        ("不足 25%", 0.0, 0.25),
        ("25%–50%", 0.25, 0.50),
        ("50%–75%", 0.50, 0.75),
        ("75% 及以上", 0.75, 1.01),
    ]
    ov_rows = []
    for lbl, lo, hi in ov_bins:
        m = (full_overlaps >= lo) & (full_overlaps < hi)
        n_b = int(np.sum(m))
        neg_b = int(np.sum(m & (t_gold == 1)))
        fp_b = int(np.sum(m & (t_gold == 1) & (t_ce == 0)))
        ov_rows.append({
            "overlap_bin": lbl,
            "n": n_b,
            "pos_n": int(np.sum(m & (t_gold == 0))),
            "neg_n": neg_b,
            "minilm_acc_pct": round(float(np.mean(t_ce[m] == t_gold[m]) * 100.0), 2),
            "tfidf_acc_pct": round(float(np.mean(t_tf[m] == t_gold[m]) * 100.0), 2),
            "neg_false_positives": fp_b,
            "neg_fpr_pct": round(fp_b / neg_b * 100.0, 2) if neg_b > 0 else 0.0,
        })

    # 提取 4 个典型高置信度（P > 0.95）QNLI 误判案例完整句子
    case_ids = ["qnli_test_3845", "qnli_test_1594", "qnli_test_1051", "qnli_test_1251"]
    qnli_cases = []
    for cid in case_ids:
        idx = ordered_sids.index(cid)
        qnli_cases.append({
            "sample_id": cid,
            "question": sid_to_full_q[cid],
            "sentence": sid_to_full_s[cid],
            "gold_id": int(t_gold[idx]),
            "pred_id": int(t_ce[idx]),
            "confidence": round(float(t_conf[idx]), 4),
            "overlap": round(float(full_overlaps[idx]), 4),
        })

    src_cal = compute_calibration_and_review(s_arr)
    tgt_cal = compute_calibration_and_review(t_arr)

    out = {
        "qevasion_paired": src_paired,
        "qnli_paired": {
            **tgt_paired,
            "remaining_errors_total": qnli_fp_not_to_ent + qnli_fn_ent_to_not,
            "false_positive_not_to_ent": qnli_fp_not_to_ent,
            "false_negative_ent_to_not": qnli_fn_ent_to_not,
        },
        "qnli_by_question_word": wh_rows,
        "qnli_by_lexical_overlap_full_sentence": ov_rows,
        "qevasion_calibration": src_cal,
        "qnli_calibration": tgt_cal,
        "qnli_high_conf_cases": qnli_cases,
    }

    out_path = ROOT / "outputs" / "tables" / "paired_and_calibration_audit.json"
    write_json(out_path, out)
    print(f"Saved paired & calibration audit to {out_path}")
    print("QEvasion paired:", src_paired["both_correct"], src_paired["only_minilm_correct"], src_paired["only_tfidf_correct"], src_paired["both_wrong"])
    print("QNLI paired:", tgt_paired["both_correct"], tgt_paired["only_minilm_correct"], tgt_paired["only_tfidf_correct"], tgt_paired["both_wrong"])
    print("QNLI wh-words (full parse):", [(r["wh_type"], r["n"], r["minilm_acc_pct"], r["neg_fpr_pct"]) for r in wh_rows])
    print("QNLI lexical overlap (full sentence):", [(r["overlap_bin"], r["n"], r["neg_n"], r["minilm_acc_pct"], r["neg_fpr_pct"]) for r in ov_rows])
    for c in qnli_cases:
        print("Case:", c["sample_id"], f"gold={c['gold_id']}->pred={c['pred_id']} (P={c['confidence']})", "| Q:", c["question"], "| S:", c["sentence"])


if __name__ == "__main__":
    main()
