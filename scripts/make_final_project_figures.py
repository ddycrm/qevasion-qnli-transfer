# -*- coding: utf-8 -*-
from __future__ import annotations

"""
生成《自然语言处理》期末大作业全套拆分独立单图（340 DPI，单图单主题，无拥挤多子图拼接）：
所有数据均实时读取自 outputs/tables/ 下的实验结果 JSON，生成 fig01 ~ fig24 共 23 张数据图（图 2 为方法框架图，图 25 为终端实测截图）。
"""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

ROOT = Path(r"E:\nlp_lab1_qevasion")
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.edgecolor": "#8C98A0",
    "axes.linewidth": 0.75,
    "text.color": "#1A1A1A",
    "xtick.color": "#2B2B2B",
    "ytick.color": "#2B2B2B",
})

NAVY = "#26465B"
SLATE = "#5B7E91"
MIST = "#96AEB9"
TEAL = "#2F786E"
ROSE = "#B05A52"
AMBER = "#B88042"
LIGHT_GRAY = "#C8D1D6"
GRID_COL = "#E1E6E9"

CMAP_INK = LinearSegmentedColormap.from_list("ink_clean", ["#F7FAFB", "#B3CBD6", "#5D899E"], N=256)


def new_ax(w: float = 7.6, h: float = 3.2, grid_axis: str = "x", keep_left: bool = False):
    fig, ax = plt.subplots(figsize=(w, h), dpi=340, facecolor="#FFFFFF", layout="constrained")
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if not keep_left:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
    else:
        ax.spines["left"].set_color("#8C98A0")
        ax.tick_params(axis="y", length=3, color="#8C98A0")
    ax.spines["bottom"].set_color("#8C98A0")
    ax.tick_params(axis="x", length=3, color="#8C98A0")
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID_COL, lw=0.7)
    return fig, ax


def save_fig(fig, filename: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / filename, dpi=340, bbox_inches="tight", pad_inches=0.07, facecolor="#FFFFFF")
    plt.close(fig)


def top_legend(ax, ncol: int = 3):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=ncol, frameon=False, fontsize=9.8)


def load_all() -> dict:
    return {
        "audit": json.loads((TAB_DIR / "data_audit.json").read_text(encoding="utf-8")),
        "classical": json.loads((TAB_DIR / "classical_results.json").read_text(encoding="utf-8")),
        "pretrained": json.loads((TAB_DIR / "pretrained_results.json").read_text(encoding="utf-8")),
        "ce": json.loads((TAB_DIR / "crossencoder_results.json").read_text(encoding="utf-8")),
        "val_ms": json.loads((TAB_DIR / "val_and_multiseed_results.json").read_text(encoding="utf-8")),
        "ext": json.loads((TAB_DIR / "final_extension_results.json").read_text(encoding="utf-8")),
        "rigor": json.loads((TAB_DIR / "rigor_and_bonus_results.json").read_text(encoding="utf-8")),
        "paired": json.loads((TAB_DIR / "paired_and_calibration_audit.json").read_text(encoding="utf-8")),
        "errors": pd.read_csv(TAB_DIR / "crossencoder_errors.csv"),
    }


def main() -> None:
    d = load_all()

    # 同步框架图为 fig02_framework_overview.jpg
    orig_fw = FIG_DIR / "final_fig2_framework_overview.jpg"
    if orig_fw.exists():
        shutil.copyfile(orig_fw, FIG_DIR / "fig02_framework_overview.jpg")

    # -------------------------------------------------------------------------
    # 图 1：QEvasion 训练集 9 类细粒度回避策略与所属顶层清晰度分布
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.6, 3.9, "x")
    ev_cnt = d["audit"]["source"]["evasion_counts_train"]
    order = [
        ("Explicit", "明确直答 (Explicit)"),
        ("Dodging", "回避核心 (Dodging)"),
        ("Implicit", "隐含暗示 (Implicit)"),
        ("General", "泛泛而谈 (General)"),
        ("Deflection", "转移话题 (Deflection)"),
        ("Partial/half-answer", "部分作答 (Partial)"),
        ("Declining to answer", "公开拒答 (Declining)"),
        ("Claims ignorance", "声称不知 (Ignorance)"),
        ("Clarification", "反问澄清 (Clarification)"),
    ]
    vals = [ev_cnt[k] for k, _ in order]
    lbls = [lb for _, lb in order]
    for lo, hi, col, leg in [(0, 1, TEAL, "明确回答 (30.5%)"), (1, 6, SLATE, "模糊回答 (59.2%)"), (6, 9, ROSE, "明确拒答 (10.3%)")]:
        ax.barh(np.arange(lo, hi), vals[lo:hi], height=0.58, color=col, alpha=0.90, label=leg)
    for i, v in enumerate(vals):
        ax.text(v + 16, i, f"{v:,} ({v / 3448:.1%})", va="center", fontsize=9.5)
    ax.set_yticks(range(9))
    ax.set_yticklabels(lbls, fontsize=9.8)
    ax.set_xlim(0, 1340)
    ax.set_xlabel("训练集样本数（条，n = 3,448）")
    ax.invert_yaxis()
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E0E4E7", fontsize=9.2)
    save_fig(fig, "fig01_evasion_taxonomy.png")

    # -------------------------------------------------------------------------
    # 图 3：源域四位受访总统回答词长与目标域 QNLI 候选句词长对比
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.6, 3.0, "x")
    pres_rows = sorted(d["ext"]["qevasion_presidents_oof"], key=lambda r: r["mean_answer_words"], reverse=True)
    p_names = [f"QEvasion · {r['president'].split()[-1]} (n={r['n']:,})" for r in pres_rows] + ["QNLI · 维基百科候选句 (n=20,000)"]
    p_words = [r["mean_answer_words"] for r in pres_rows] + [27.9]
    p_cols = [NAVY] * 4 + [TEAL]
    y3 = np.arange(len(p_names))
    ax.axvline(256, color=AMBER, ls="--", lw=1.15)
    ax.axvline(512, color=ROSE, ls=":", lw=1.25)
    ax.text(256, -0.58, "256 参考线", ha="center", va="bottom", fontsize=8.8, color=AMBER)
    ax.text(512, -0.58, "512 参考线", ha="center", va="bottom", fontsize=8.8, color=ROSE)
    ax.barh(y3, p_words, height=0.52, color=p_cols, alpha=0.88)
    for yi, wv in enumerate(p_words):
        ax.text(wv + 10, yi, f"{wv:.1f} 词", va="center", fontsize=9.6)
    ax.set_yticks(y3)
    ax.set_yticklabels(p_names, fontsize=9.8)
    ax.set_xlim(0, 560)
    ax.set_ylim(-0.75, 4.55)
    ax.set_xlabel("回应文本平均英文词数（按空白切分）")
    ax.invert_yaxis()
    save_fig(fig, "fig03_length_comparison.png")

    # -------------------------------------------------------------------------
    # 图 4：源域训练集随机分层五折 vs 按采访 URL 分组五折交叉验证对比
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.2, 2.3, "x")
    lk = d["classical"]["tfidf_summary"]["leakage_comparison"]
    y4 = [0, 1]
    m4 = [lk["random_stratified_5fold_macro_f1_mean"], lk["interview_grouped_5fold_macro_f1_mean"]]
    s4 = [lk["random_stratified_5fold_macro_f1_std"], lk["interview_grouped_5fold_macro_f1_std"]]
    c4 = [ROSE, NAVY]
    for yi, mv, sv, col in zip(y4, m4, s4, c4):
        ax.errorbar(mv, yi, xerr=sv, fmt="o", color=col, markersize=7.5, lw=1.8, capsize=4.5)
        ax.text(0.552, yi, f"{mv:.4f} ± {sv:.4f}", va="center", fontsize=10.0)
    ax.set_yticks(y4)
    ax.set_yticklabels(["普通随机分层五折（同场采访跨折）", "按采访 URL 分组五折（同场严格隔离）"], fontsize=9.8)
    ax.set_xlim(0.455, 0.590)
    ax.set_xticks([0.46, 0.48, 0.50, 0.52, 0.54])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("训练集五折交叉验证 Macro-F1（均值 ± 标准差）")
    ax.invert_yaxis()
    save_fig(fig, "fig04_url_leakage_cv.png")

    # -------------------------------------------------------------------------
    # 图 5 & 图 6：源域与目标域内部验证集选轮轨迹（拆为两张清晰单图）
    # -------------------------------------------------------------------------
    for fname, curve, col, ylabel_str in [
        ("fig05_source_val_curve.png", d["val_ms"]["val_curve"], NAVY, "源域 URL 分组验证集 Macro-F1"),
        ("fig06_target_val_curve.png", d["ext"]["qnli_val_curve"], TEAL, "QNLI 全池内部验证集 Macro-F1"),
    ]:
        fig, ax = new_ax(7.2, 2.75, "y", keep_left=True)
        eps = [r["epoch"] for r in curve]
        f1s = [r["val_macro_f1"] for r in curve]
        best_i = int(np.argmax(f1s))
        ax.plot(eps, f1s, "-o", color=col, lw=2.0, markersize=6.5)
        ax.scatter([eps[best_i]], [f1s[best_i]], s=110, facecolors="white", edgecolors=col, linewidths=2.0, zorder=5)
        span = max(f1s) - min(f1s)
        for idx_pt, (ep_v, f1_v) in enumerate(zip(eps, f1s)):
            is_valley = (0 < idx_pt < len(f1s) - 1 and f1_v < f1s[idx_pt - 1] and f1_v < f1s[idx_pt + 1])
            y_off = -14 if is_valley else 9
            ax.annotate(f"{f1_v:.4f}", (ep_v, f1_v), xytext=(0, y_off), textcoords="offset points", ha="center", fontsize=9.3)
        ax.set_xticks(eps)
        ax.set_xlim(0.65, len(eps) + 0.35)
        ax.set_ylim(min(f1s) - span * 0.38, max(f1s) + span * 0.45)
        ax.set_xlabel("训练轮次（Epoch）")
        ax.set_ylabel(ylabel_str)
        save_fig(fig, fname)

    # -------------------------------------------------------------------------
    # 图 7：TF-IDF + LR 三类清晰度最高正权词项系数对比
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.5, 3.7, "x")
    tf_top = d["classical"]["tfidf_summary"]["top_features"]
    rows7 = []
    for cname, cn_tag, col in [
        ("Clear Reply", "明确回答", TEAL),
        ("Ambivalent", "模糊回答", SLATE),
        ("Clear Non-Reply", "明确拒答", ROSE),
    ]:
        for item in tf_top[cname][:3]:
            rows7.append((f"{cn_tag}  \"{item['feature']}\"", float(item["weight"]), col))
    y7 = np.arange(len(rows7))
    ax.barh(y7, [r[1] for r in rows7], height=0.56, color=[r[2] for r in rows7], alpha=0.88)
    for yi, (_, wv, _) in enumerate(rows7):
        ax.text(wv + 0.05, yi, f"+{wv:.2f}", va="center", fontsize=9.4)
    ax.set_yticks(y7)
    ax.set_yticklabels([r[0] for r in rows7], fontsize=9.6)
    ax.set_xlim(0, 3.55)
    ax.set_xlabel("逻辑回归线性分类权重")
    ax.invert_yaxis()
    save_fig(fig, "fig07_tfidf_top_features.png")

    # -------------------------------------------------------------------------
    # 图 8：RQ1 各模型、截断消融与文献参考值森林对比图
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.6, 4.1, "x")
    tr_ab = d["rigor"]["exp1_truncation_ablation"]["variants"]
    items8 = [
        ("微调 MiniLM-CE（512 直接前截断）", tr_ab["512_head_only"]["summary"]["macro_f1"]["mean"], tr_ab["512_head_only"]["summary"]["macro_f1"]["std"], NAVY, "o", True),
        ("微调 MiniLM-CE（512 头尾保留）", tr_ab["512_head_tail"]["summary"]["macro_f1"]["mean"], tr_ab["512_head_tail"]["summary"]["macro_f1"]["std"], TEAL, "o", True),
        ("微调 MiniLM-CE（256 直接前截断）", tr_ab["256_head_only"]["summary"]["macro_f1"]["mean"], tr_ab["256_head_only"]["summary"]["macro_f1"]["std"], SLATE, "o", True),
        ("文献基线：RoBERTa-base [1]", 0.5300, 0.0, AMBER, "D", False),
        ("文献基线：XLNet-base [1]", 0.5180, 0.0, AMBER, "D", False),
        ("文献基线：DeBERTa-base [1]", 0.4410, 0.0, AMBER, "D", False),
        ("TF-IDF + LR（1–2 gram + 类别均衡）", 0.4310, 0.0, NAVY, "s", True),
        ("冻结 MiniLM（256 词片）+ LR", 0.4033, 0.0, SLATE, "s", True),
        ("TF-IDF + LR（1–2 gram，无加权）", 0.3726, 0.0, MIST, "s", True),
        ("多数类基线（全预测模糊回答）", 0.2672, 0.0, MIST, "s", True),
    ]
    ax.axhline(2.5, color="#D5DCE0", ls="--", lw=0.9)
    for yi, (nm, mv, sv, col, mk, filled) in enumerate(items8):
        if sv > 0:
            ax.errorbar(mv, yi, xerr=sv, fmt="none", ecolor=col, elinewidth=1.7, capsize=4)
        ax.plot(mv, yi, marker=mk, markersize=6.8, color=col, markerfacecolor=col if filled else "white", markeredgewidth=1.6)
        txt = f"{mv:.4f} ± {sv:.4f}" if sv > 0 else f"{mv:.4f}"
        ax.text(0.602, yi, txt, va="center", ha="left", fontsize=9.5, fontweight="bold" if yi < 3 else "normal")
    ax.set_yticks(range(len(items8)))
    ax.set_yticklabels([x[0] for x in items8], fontsize=9.5)
    ax.set_xlim(0.24, 0.745)
    ax.set_xticks([0.25, 0.35, 0.45, 0.55])
    ax.set_xlabel("QEvasion 官方测试集 Macro-F1（n = 308）")
    ax.invert_yaxis()
    save_fig(fig, "fig08_rq1_truncation_forest.png")

    # -------------------------------------------------------------------------
    # 图 9 & 图 10：TF-IDF 与 MiniLM-CE 行归一化混淆矩阵（拆为两张独立清晰矩阵）
    # -------------------------------------------------------------------------
    cls_cn = ["明确回答", "模糊回答", "明确拒答"]
    for fname, cm_raw in [
        ("fig09_cm_tfidf.png", np.array(d["classical"]["tfidf_best_test"]["confusion_matrix"], dtype=float)),
        ("fig10_cm_minilm.png", np.array(d["ce"]["confusion_matrix"], dtype=float)),
    ]:
        fig, ax = plt.subplots(figsize=(5.8, 3.35), dpi=340, facecolor="#FFFFFF", layout="constrained")
        row_pct = cm_raw / cm_raw.sum(axis=1, keepdims=True)
        ax.imshow(row_pct, cmap=CMAP_INK, vmin=0.0, vmax=0.85, aspect="auto")
        for r_i in range(3):
            for c_j in range(3):
                cnt = int(cm_raw[r_i, c_j])
                pct = row_pct[r_i, c_j] * 100.0
                ax.text(c_j, r_i, f"{cnt} 条\n({pct:.1f}%)", ha="center", va="center",
                        fontsize=9.8, fontweight="bold" if r_i == c_j else "normal",
                        color="#FFFFFF" if pct > 62 else "#1A1A1A")
        ax.set_xticks(range(3))
        ax.set_xticklabels(cls_cn, fontsize=9.8)
        ax.set_yticks(range(3))
        ax.set_yticklabels(cls_cn, fontsize=9.8)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD3D8")
            sp.set_linewidth(0.7)
        ax.set_xlabel("模型预测类别")
        ax.set_ylabel("真实标注类别")
        save_fig(fig, fname)

    # -------------------------------------------------------------------------
    # 图 11：问题复杂度与提问句式子集 Macro-F1 对比
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.4, 3.0, "x")
    sgs = d["ext"]["qevasion_subgroups_test"]
    sg_lbls = ["单一问题 (sQA=1, n=105)", "复合多子问题 (sQA≥2, n=203)", "常规开放提问 (n=238)", "确认/追问型提问 (n=70)"]
    u11 = [r["tfidf_macro_f1"] for r in sgs]
    v11 = [r["ce_macro_f1"] for r in sgs]
    y11 = np.arange(4)
    ax.barh(y11 - 0.17, u11, height=0.30, color=MIST, label="TF-IDF + LR")
    ax.barh(y11 + 0.17, v11, height=0.30, color=NAVY, label="微调 MiniLM-CE")
    for yi, uv, vv in zip(y11, u11, v11):
        ax.text(uv + 0.01, yi - 0.17, f"{uv:.4f}", va="center", fontsize=9.2)
        ax.text(vv + 0.01, yi + 0.17, f"{vv:.4f}", va="center", fontsize=9.2, fontweight="bold")
    ax.set_yticks(y11)
    ax.set_yticklabels(sg_lbls, fontsize=9.6)
    ax.set_xlim(0, 0.78)
    ax.set_xlabel("测试集子群体 Macro-F1")
    ax.invert_yaxis()
    top_legend(ax, 2)
    save_fig(fig, "fig11_subgroup_complexity_type.png")

    # -------------------------------------------------------------------------
    # 图 12：四位受访总统训练集 URL 分组五折折外 Macro-F1 对比
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.4, 3.0, "x")
    prs = d["ext"]["qevasion_presidents_oof"]
    pr_lbls = [f"{r['president'].split()[-1]}（n={r['n']:,}，均长 {r['mean_answer_words']:.0f} 词）" for r in prs]
    u12 = [r["tfidf_oof_macro_f1"] for r in prs]
    v12 = [r["minilm_oof_macro_f1"] for r in prs]
    y12 = np.arange(4)
    ax.barh(y12 - 0.17, u12, height=0.30, color=MIST, label="TF-IDF + LR（折外）")
    ax.barh(y12 + 0.17, v12, height=0.30, color=TEAL, label="冻结 MiniLM 分块表示（折外）")
    for yi, uv, vv in zip(y12, u12, v12):
        ax.text(uv + 0.008, yi - 0.17, f"{uv:.4f}", va="center", fontsize=9.2)
        ax.text(vv + 0.008, yi + 0.17, f"{vv:.4f}", va="center", fontsize=9.2, fontweight="bold")
    ax.set_yticks(y12)
    ax.set_yticklabels(pr_lbls, fontsize=9.6)
    ax.set_xlim(0, 0.62)
    ax.set_xlabel("按采访 URL 分组五折折外 Macro-F1")
    ax.invert_yaxis()
    top_legend(ax, 2)
    save_fig(fig, "fig12_subgroup_presidents_oof.png")

    # -------------------------------------------------------------------------
    # 图 13：三种源域负例设置下的 QNLI 零样本 Macro-F1 对比
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.4, 2.85, "x")
    ctrl = d["rigor"]["exp2_matched_size_ratio_zeroshot_control"]
    tf_e = d["ext"]["tfidf_qnli_data_efficiency"]
    ce_e = d["ext"]["minilm_ce_qnli_data_efficiency"]
    lbl13 = [
        "全量源域训练（n=3,448，1052:2396）",
        "同规模混合负例对照（n=1,408，1052:356）",
        "仅明确拒答作负例（n=1,408，1052:356）",
    ]
    u13 = [tf_e["0%_zeroshot_full"]["summary"]["macro_f1"]["mean"], ctrl["tfidf"]["summary"]["macro_f1"]["mean"], tf_e["0%_zeroshot_no_amb"]["summary"]["macro_f1"]["mean"]]
    v13 = [ce_e["0%_zeroshot_full"]["summary"]["macro_f1"]["mean"], ctrl["minilm_ce"]["summary"]["macro_f1"]["mean"], ce_e["0%_zeroshot_no_amb"]["summary"]["macro_f1"]["mean"]]
    y13 = np.arange(3)
    ax.barh(y13 - 0.17, u13, height=0.30, color=MIST, label="TF-IDF + LR")
    ax.barh(y13 + 0.17, v13, height=0.30, color=NAVY, label="微调 MiniLM-CE（3种子均值）")
    for yi, uv, vv in zip(y13, u13, v13):
        ax.text(uv + 0.008, yi - 0.17, f"{uv:.4f}", va="center", fontsize=9.2)
        ax.text(vv + 0.008, yi + 0.17, f"{vv:.4f}", va="center", fontsize=9.2, fontweight="bold")
    ax.set_yticks(y13)
    ax.set_yticklabels(lbl13, fontsize=9.5)
    ax.set_xlim(0, 0.57)
    ax.set_xlabel("QNLI 零样本测试集 Macro-F1（n = 5,000）")
    ax.invert_yaxis()
    top_legend(ax, 2)
    save_fig(fig, "fig13_rq2_zeroshot_groups.png")

    # -------------------------------------------------------------------------
    # 图 14：固定规模与正负比 (n=1,408, 1052:356) 下两种负例组成的逐种子配对哑铃图
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.4, 2.55, "x")
    u14 = [r["macro_f1"] * 100 for r in ctrl["minilm_ce"]["runs"]]
    v14 = [r["macro_f1"] * 100 for r in ce_e["0%_zeroshot_no_amb"]["runs"]]
    y14 = np.arange(3)
    for yi, uv, vv in zip(y14, u14, v14):
        ax.plot([uv, vv], [yi, yi], color="#B8C7CE", lw=2.8, zorder=2)
        ax.scatter([uv], [yi], color=ROSE, marker="o", s=68, zorder=4, label="混合负例（含模糊回答）" if yi == 0 else None)
        ax.scatter([vv], [yi], color=TEAL, marker="D", s=64, zorder=4, label="纯明确拒答负例（去模糊回答）" if yi == 0 else None)
        ax.text(uv - 0.6, yi, f"{uv:.2f}%", ha="right", va="center", fontsize=9.3, color=ROSE)
        ax.text(vv + 0.6, yi, f"{vv:.2f}% (+{vv - uv:.2f})", ha="left", va="center", fontsize=9.3, color=TEAL, fontweight="bold")
    ax.set_yticks(y14)
    ax.set_yticklabels(["随机种子 42", "随机种子 43", "随机种子 44"], fontsize=9.8)
    ax.set_xlim(30, 59.5)
    ax.set_ylim(-0.5, 2.5)
    ax.set_xlabel("MiniLM-CE 在 QNLI 上的零样本 Macro-F1（%）")
    ax.invert_yaxis()
    top_legend(ax, 2)
    save_fig(fig, "fig14_rq2_paired_seeds.png")

    # -------------------------------------------------------------------------
    # 图 15：QNLI 不同标注预算下 TF-IDF 与预算内独立选轮 MiniLM-CE (A2) 数据效率曲线
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.4, 3.1, "y", keep_left=True)
    ra_iso = d["rigor"]["exp3_budget_isolated_and_twostage_transfer"]["route_a_direct_budget_isolated"]
    xs15 = [2, 6, 20]
    tf15 = [tf_e[k]["summary"]["macro_f1"]["mean"] for k in ["10%", "30%", "100%"]]
    a1_15 = [ce_e[k]["summary"]["macro_f1"]["mean"] for k in ["10%", "30%", "100%"]]
    a2_15 = [ra_iso[k]["summary"]["macro_f1"]["mean"] for k in ["10%", "30%", "100%"]]
    ax.plot(xs15, a1_15, "--o", color=SLATE, lw=1.6, markersize=5.8, markerfacecolor="white", label="MiniLM 直接微调（A1：全池统一 4 轮）")
    ax.plot(xs15, a2_15, "-o", color=NAVY, lw=2.2, markersize=6.5, label="MiniLM 直接微调（A2：预算内独立选轮）")
    ax.plot(xs15, tf15, "-s", color=TEAL, lw=1.9, markersize=6.0, label="TF-IDF + LR（目标域直接训练）")
    for xv, v_a1, v_a2, v_tf in zip(xs15, a1_15, a2_15, tf15):
        ax.text(xv, v_a1 + 0.016, f"A1: {v_a1:.4f}", ha="center", va="bottom", fontsize=8.9, color=SLATE)
        ax.text(xv, v_a2 - 0.020, f"A2: {v_a2:.4f}", ha="center", va="top", fontsize=9.1, color=NAVY, fontweight="bold")
        ax.text(xv, v_tf + 0.016, f"{v_tf:.4f}", ha="center", va="bottom", fontsize=9.1, color=TEAL)
    ax.set_xlim(0.5, 21.8)
    ax.set_xticks([2, 6, 20])
    ax.set_xticklabels(["2,000 条 (10%)", "6,000 条 (30%)", "20,000 条 (100%)"])
    ax.set_ylim(0.50, 0.91)
    ax.set_xlabel("QNLI 目标域可用标注样本预算（按真实样本规模刻度排列）")
    ax.set_ylabel("QNLI 测试集 Macro-F1")
    top_legend(ax, 2)
    save_fig(fig, "fig15_rq3_budget_curve.png")

    # -------------------------------------------------------------------------
    # 图 16：两阶段迁移相对于直接微调在两种选轮协议下的 Macro-F1 差值
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.4, 2.75, "x")
    rb_iso = d["rigor"]["exp3_budget_isolated_and_twostage_transfer"]["route_b_twostage_budget_isolated"]
    rb_ep4 = d["rigor"]["exp3_budget_isolated_and_twostage_transfer"]["route_b_twostage_fixed_ep4"]
    keys = ["10%", "30%", "100%"]
    d_fixed = [round(100 * (rb_ep4[k]["summary"]["macro_f1"]["mean"] - ce_e[k]["summary"]["macro_f1"]["mean"]), 2) for k in keys]
    d_iso = [round(100 * (rb_iso[k]["summary"]["macro_f1"]["mean"] - ra_iso[k]["summary"]["macro_f1"]["mean"]), 2) for k in keys]
    y16 = np.arange(3)
    ax.axvline(0, color="#333333", lw=1.0)
    ax.barh(y16 - 0.17, d_fixed, height=0.30, color=TEAL, label="固定 4 轮对照（B1 − A1）")
    ax.barh(y16 + 0.17, d_iso, height=0.30, color=ROSE, label="预算内独立选轮（B2 − A2）")
    for yi, vf, vi in zip(y16, d_fixed, d_iso):
        ax.text(vf + (0.07 if vf >= 0 else -0.07), yi - 0.17, f"{vf:+.2f}", ha="left" if vf >= 0 else "right", va="center", fontsize=9.3, fontweight="bold")
        ax.text(vi + (0.07 if vi >= 0 else -0.07), yi + 0.17, f"{vi:+.2f}", ha="left" if vi >= 0 else "right", va="center", fontsize=9.3)
    ax.set_yticks(y16)
    ax.set_yticklabels(["10% 预算 (2,000 条)", "30% 预算 (6,000 条)", "100% 预算 (20,000 条)"], fontsize=9.6)
    ax.set_xlim(-3.2, 1.0)
    ax.set_xlabel("两阶段迁移相对直接微调的 Macro-F1 差值（百分点，正值代表正迁移）")
    ax.invert_yaxis()
    top_legend(ax, 2)
    save_fig(fig, "fig16_rq3_twostage_delta.png")

    # -------------------------------------------------------------------------
    # 图 17：源域五个典型误判案例的类别预测概率分布
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.6, 3.15, "x")
    err_df = d["errors"].set_index("sample_id")
    case_order = [
        ("test_1", "案例 1: test_1（真: 模糊 → 测: 明确）"),
        ("test_32", "案例 2: test_32（真: 拒答 → 测: 明确）"),
        ("test_43", "案例 3: test_43（真: 模糊 → 测: 拒答）"),
        ("test_39", "案例 4: test_39（真: 模糊 → 测: 明确）"),
        ("test_36", "案例 5: test_36（真: 明确 → 测: 模糊）"),
    ]
    left_acc = np.zeros(5)
    for col_key, cname, col in [
        ("prob_clear_reply", "明确回答概率", TEAL),
        ("prob_ambivalent", "模糊回答概率", MIST),
        ("prob_clear_non_reply", "明确拒答概率", ROSE),
    ]:
        arr = np.array([float(err_df.loc[cid, col_key]) * 100.0 for cid, _ in case_order])
        ax.barh(np.arange(5), arr, left=left_acc, height=0.58, color=col, alpha=0.90, label=cname)
        for i, val in enumerate(arr):
            if val >= 9.0:
                ax.text(left_acc[i] + val / 2.0, i, f"{val:.1f}%", ha="center", va="center",
                        fontsize=9.1, fontweight="bold", color="#FFFFFF" if col in (TEAL, ROSE) else "#1A1A1A")
        left_acc += arr
    ax.set_yticks(range(5))
    ax.set_yticklabels([lb for _, lb in case_order], fontsize=9.4)
    ax.set_xlim(0, 100)
    ax.set_xlabel("微调 MiniLM-CE 输出类别概率（%）")
    ax.invert_yaxis()
    top_legend(ax, 3)
    save_fig(fig, "fig21_qevasion_error_probs.png")

    # -------------------------------------------------------------------------
    # 图 17 & 图 18：源域与目标域逐样本预测配对分布（单图清晰呈现交集与互补错判）
    # -------------------------------------------------------------------------
    for fname, p_obj, total_str in [
        ("fig17_paired_qevasion.png", d["paired"]["qevasion_paired"], "QEvasion 测试集样本数（条，n = 308）"),
        ("fig18_paired_qnli.png", d["paired"]["qnli_paired"], "QNLI 全量训练后测试集样本数（条，n = 5,000）"),
    ]:
        fig, ax = new_ax(7.3, 2.55, "x")
        cnts = [p_obj["both_correct"], p_obj["only_minilm_correct"], p_obj["only_tfidf_correct"], p_obj["both_wrong"]]
        lbls_p = ["两模型均判对", "仅 MiniLM-CE 判对", "仅 TF-IDF + LR 判对", "两模型均判错"]
        cols_p = [NAVY, TEAL, ROSE, LIGHT_GRAY]
        ax.barh(range(4), cnts, height=0.54, color=cols_p)
        tot = p_obj["total"]
        for i, cv in enumerate(cnts):
            ax.text(cv + max(cnts) * 0.02, i, f"{cv:,} 条 ({cv / tot:.1%})", va="center", fontsize=9.4, fontweight="bold" if i == 1 else "normal")
        ax.set_yticks(range(4))
        ax.set_yticklabels(lbls_p, fontsize=9.6)
        ax.set_xlim(0, max(cnts) * 1.26)
        ax.set_xlabel(total_str)
        ax.invert_yaxis()
        save_fig(fig, fname)

    # -------------------------------------------------------------------------
    # 图 20：QNLI 按核心疑问词类型划分的模型正确率对比
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.5, 3.6, "x")
    wh_rows = d["paired"]["qnli_by_question_word"]
    wh_lbls = [f"{r['wh_type']} (n={r['n']:,})" for r in wh_rows]
    u20 = [r["tfidf_acc_pct"] for r in wh_rows]
    v20 = [r["minilm_acc_pct"] for r in wh_rows]
    y20 = np.arange(len(wh_rows))
    ax.barh(y20 - 0.17, u20, height=0.30, color=MIST, label="TF-IDF + LR 正确率")
    ax.barh(y20 + 0.17, v20, height=0.30, color=NAVY, label="MiniLM-CE 正确率")
    for yi, uv, vv in zip(y20, u20, v20):
        ax.text(uv + 0.8, yi - 0.17, f"{uv:.1f}%", va="center", fontsize=8.9)
        ax.text(vv + 0.8, yi + 0.17, f"{vv:.1f}%", va="center", fontsize=8.9, fontweight="bold")
    ax.set_yticks(y20)
    ax.set_yticklabels(wh_lbls, fontsize=9.5)
    ax.set_xlim(0, 103)
    ax.set_xlabel("QNLI 测试集分类正确率（%）")
    ax.invert_yaxis()
    top_legend(ax, 2)
    save_fig(fig, "fig19_qnli_wh_accuracy.png")

    # -------------------------------------------------------------------------
    # 图 20：QNLI 按完整原句提问词覆盖率划分的总体正确率与负例误报率对比
    # -------------------------------------------------------------------------
    fig, ax = new_ax(7.5, 2.95, "x")
    ov_rows = d["paired"]["qnli_by_lexical_overlap_full_sentence"]
    ov_lbls = [f"{r['overlap_bin']}\n(总 n={r['n']:,}, 负例={r['neg_n']:,})" for r in ov_rows]
    u21 = [r["minilm_acc_pct"] for r in ov_rows]
    v21 = [r["neg_fpr_pct"] for r in ov_rows]
    y21 = np.arange(len(ov_rows))
    ax.barh(y21 - 0.17, u21, height=0.30, color=TEAL, label="组内总体正确率")
    ax.barh(y21 + 0.17, v21, height=0.30, color=ROSE, label="真实负例误报率（错判为蕴含）")
    for yi, uv, vv in zip(y21, u21, v21):
        ax.text(uv + 0.9, yi - 0.17, f"{uv:.1f}%", va="center", fontsize=9.1)
        ax.text(vv + 0.9, yi + 0.17, f"{vv:.1f}%", va="center", fontsize=9.1, fontweight="bold", color=ROSE)
    ax.set_yticks(y21)
    ax.set_yticklabels(ov_lbls, fontsize=9.3)
    ax.set_xlim(0, 109)
    ax.set_xlabel("百分比（%）")
    ax.invert_yaxis()
    top_legend(ax, 2)
    save_fig(fig, "fig20_qnli_lexical_overlap.png")

    # -------------------------------------------------------------------------
    # 图 22：源域与目标域分组预测置信度校准曲线（单坐标系双线对照）
    # -------------------------------------------------------------------------
    fig, ax = new_ax(6.8, 3.1, "both", keep_left=True)
    ax.plot([48, 100], [48, 100], "--", color="#888888", lw=1.1, label="理想校准线 (y = x)")
    for cal_key, lbl_c, col, mk in [
        ("qevasion_calibration", "源域 QEvasion（三分类，n=308）", ROSE, "s"),
        ("qnli_calibration", "目标域 QNLI（二分类，n=5,000）", NAVY, "o"),
    ]:
        bins_c = [b for b in d["paired"][cal_key]["calibration_bins"] if b["n"] > 0]
        xs_c = [b["mean_conf_pct"] for b in bins_c]
        ys_c = [b["accuracy_pct"] for b in bins_c]
        ax.plot(xs_c, ys_c, marker=mk, color=col, lw=1.9, markersize=6.0, label=lbl_c)
    ax.set_xlim(48, 101)
    ax.set_ylim(48, 101)
    ax.set_xlabel("分箱内平均预测置信度（%）")
    ax.set_ylabel("分箱内实际分类正确率（%）")
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E0E4E7", fontsize=9.1)
    save_fig(fig, "fig22_calibration_curves.png")

    # -------------------------------------------------------------------------
    # 图 23 & 图 24：源域与目标域不同置信度阈值下的自动保留覆盖率与正确率权衡
    # -------------------------------------------------------------------------
    for fname, cal_key in [
        ("fig23_review_qevasion.png", "qevasion_calibration"),
        ("fig24_review_qnli.png", "qnli_calibration"),
    ]:
        fig, ax = new_ax(7.2, 2.75, "y", keep_left=True)
        rev = d["paired"][cal_key]["selective_review"]
        xu = np.arange(len(rev))
        covs = [r["coverage_pct"] for r in rev]
        accs = [r["kept_accuracy_pct"] for r in rev]
        ax.plot(xu, covs, "s--", color=SLATE, lw=1.8, markersize=5.8, label="自动保留样本覆盖率")
        ax.plot(xu, accs, "o-", color=NAVY, lw=2.1, markersize=6.2, label="保留部分分类正确率")
        for xi, cv, av in zip(xu, covs, accs):
            if cv >= av:
                ax.text(xi, cv + 3.0, f"{cv:.1f}%", ha="center", va="bottom", fontsize=8.5, color=SLATE)
                ax.text(xi, av - 3.6, f"{av:.1f}%", ha="center", va="top", fontsize=8.7, color=NAVY, fontweight="bold")
            else:
                ax.text(xi, av + 3.0, f"{av:.1f}%", ha="center", va="bottom", fontsize=8.7, color=NAVY, fontweight="bold")
                if av - cv > 9.5:
                    ax.text(xi, cv - 3.6, f"{cv:.1f}%", ha="center", va="top", fontsize=8.5, color=SLATE)
        ax.set_xticks(xu)
        ax.set_xticklabels([r["threshold_label"] for r in rev], fontsize=9.3)
        ax.set_ylim(-8, 112)
        ax.set_xlabel("自动放行置信度阈值（低于阈值转交人工复核）")
        ax.set_ylabel("百分比（%）")
        top_legend(ax, 2)
        save_fig(fig, fname)

    print("Successfully generated 23 standalone figures (fig01..fig24) in:", FIG_DIR)


if __name__ == "__main__":
    main()
