from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"E:\nlp_lab1_qevasion")
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"

plt.rcParams["font.sans-serif"] = ["SimSun", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300


def load_all() -> dict:
    return {
        "audit": json.loads((TAB_DIR / "data_audit.json").read_text(encoding="utf-8")),
        "classical": json.loads((TAB_DIR / "classical_results.json").read_text(encoding="utf-8")),
        "pretrained": json.loads((TAB_DIR / "pretrained_results.json").read_text(encoding="utf-8")),
        "ce": json.loads((TAB_DIR / "crossencoder_results.json").read_text(encoding="utf-8")),
        "val_ms": json.loads((TAB_DIR / "val_and_multiseed_results.json").read_text(encoding="utf-8")),
        "ext": json.loads((TAB_DIR / "final_extension_results.json").read_text(encoding="utf-8")),
    }


def make_fig1(d: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # (a) 类别分布对比
    ax = axes[0]
    cats = ["Clear Reply\n(明确回答)", "Ambivalent\n(模棱两可)", "Clear Non-Reply\n(明确拒答)"]
    tr_pct = [1052 / 3448 * 100, 2040 / 3448 * 100, 356 / 3448 * 100]
    te_pct = [79 / 308 * 100, 206 / 308 * 100, 23 / 308 * 100]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, tr_pct, w, label="QEvasion 训练集 (n=3,448)", color="#2B5C8F", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, te_pct, w, label="QEvasion 测试集 (n=308)", color="#D97724", edgecolor="black", linewidth=0.6)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylabel("样本占比 (%)", fontsize=10)
    ax.set_title("(a) 源域 QEvasion 类别不均衡分布", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0, 78)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper right")

    # (b) 同源采访 URL 泄漏与划分策略对比
    ax2 = axes[1]
    items = ["随机分层五折\n(含同场采访泄漏)", "按采访 URL 分组五折\n(严防同场泄漏)", "官方测试集:\n同源采访 URL (38.3%)", "官方测试集:\n全新采访 URL (61.7%)"]
    vals = [0.5276, 0.4964, 0.4494, 0.6018]
    cols = ["#C44E52", "#2B5C8F", "#8172B2", "#55A868"]
    bars = ax2.bar(np.arange(4), vals, width=0.52, color=cols, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.annotate("同场话术泄漏虚高\n+0.0312", xy=(0, 0.5276), xytext=(0.48, 0.625),
                 arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.2), fontsize=8.5, color="#8B1E22", ha="center")
    ax2.set_ylabel("Macro-F1", fontsize=10)
    ax2.set_title("(b) 同源采访泄漏效应与测试集来源分层表现", fontsize=11, fontweight="bold")
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(items, fontsize=8.5)
    ax2.set_ylim(0, 0.72)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_fig1_dataset_and_leakage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(d: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    # (a) RQ1: 原任务主模型表现与分类别 F1
    ax = axes[0]
    models = ["多数类基线", "冻结 MiniLM\n+ LR", "TF-IDF\n(1-2g+bal)", "微调 MiniLM-CE\n(3种子均值)"]
    macro_f1 = [0.2672, 0.4033, 0.4310, 0.5550]
    cr_f1 = [0.0000, 0.3243, 0.2500, 0.4052]
    amb_f1 = [0.8016, 0.5882, 0.6280, 0.7185]
    cnr_f1 = [0.0000, 0.2973, 0.4151, 0.5414]

    x = np.arange(len(models))
    w = 0.20
    ax.bar(x - 1.5 * w, macro_f1, w, label="Macro-F1 (主指标)", color="#1F4E79", edgecolor="black", linewidth=0.5)
    ax.bar(x - 0.5 * w, cr_f1, w, label="Clear Reply F1", color="#4C9F70", edgecolor="black", linewidth=0.5)
    ax.bar(x + 0.5 * w, amb_f1, w, label="Ambivalent F1", color="#E09F3E", edgecolor="black", linewidth=0.5)
    ax.bar(x + 1.5 * w, cnr_f1, w, label="Clear Non-Reply F1", color="#C85A53", edgecolor="black", linewidth=0.5)
    for i, v in enumerate(macro_f1):
        ax.text(x[i] - 1.5 * w, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1F4E79")
    ax.errorbar(x[3] - 1.5 * w, 0.5550, yerr=0.0145, fmt="none", ecolor="black", capsize=3, lw=1.1)
    ax.set_ylabel("F1 分数", fontsize=10)
    ax.set_title("(a) RQ1：QEvasion 原任务各模型整体与分类别 F1", fontsize=10.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.8)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, ncol=2, loc="upper left")

    # (b) 子群体拆解：单一 vs 复合问题、追问句式、四位受访总统
    ax2 = axes[1]
    sub_labels = [
        "单一问题\n(n=105)",
        "复合多子问题\n(n=203)",
        "常规提问\n(n=238)",
        "确认追问\n(n=70)",
        "Trump OOF\n(161词)",
        "Obama OOF\n(455词)",
    ]
    tf_vals = [0.4859, 0.3777, 0.4631, 0.3279, 0.5136, 0.4451]
    nn_vals = [0.6681, 0.4774, 0.5330, 0.5706, 0.4764, 0.4876]
    x2 = np.arange(len(sub_labels))
    w2 = 0.35
    b_tf = ax2.bar(x2 - w2 / 2, tf_vals, w2, label="TF-IDF + LR", color="#7F9EB2", edgecolor="black", linewidth=0.5)
    b_nn = ax2.bar(x2 + w2 / 2, nn_vals, w2, label="MiniLM (测试集微调 / OOF特征)", color="#C85A53", edgecolor="black", linewidth=0.5)
    for b in b_tf:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.3)
    for b in b_nn:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax2.axvline(3.5, color="gray", linestyle=":", lw=1.0)
    ax2.set_ylabel("Macro-F1", fontsize=10)
    ax2.set_title("(b) 子群体拆解：问题复杂度、追问句式与受访人差异", fontsize=10.8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sub_labels, fontsize=8.2)
    ax2.set_ylim(0, 0.78)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.2, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_fig2_rq1_models_and_subgroups.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(d: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # (a) RQ2: 零样本迁移中保留 vs 剔除源域 Ambivalent 的对比
    ax = axes[0]
    groups = ["TF-IDF\n全源域(n=3448)", "TF-IDF\n去Amb(n=1408)", "MiniLM-CE\n全源域(n=3448)", "MiniLM-CE\n去Amb(n=1408)"]
    m_f1 = [0.3939, 0.4711, 0.4460, 0.4727]
    ent_r = [0.0825, 0.2867, 0.1316, 0.3469]
    not_r = [0.9086, 0.6981, 0.9366, 0.6841]

    x = np.arange(len(groups))
    w = 0.25
    b1 = ax.bar(x - w, m_f1, w, label="QNLI 零样本 Macro-F1", color="#2B5C8F", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x, ent_r, w, label="Entailment 召回率", color="#4C9F70", edgecolor="black", linewidth=0.5)
    b3 = ax.bar(x + w, not_r, w, label="Not-Entailment 召回率", color="#D97724", edgecolor="black", linewidth=0.5)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylabel("指标数值", fontsize=10)
    ax.set_title("(a) RQ2：源域 Ambivalent 合并对零样本迁移召回偏置的影响", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_ylim(0, 1.06)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper right")

    # (b) 源域二分类 vs QNLI 零样本 vs QNLI 100% 重训对比
    ax2 = axes[1]
    stages = ["源域二分类\n(QEvasion 测试集)", "跨场景零样本复用\n(0% QNLI 标注)", "目标域完整适配\n(100% QNLI 标注)"]
    tf_s = [0.4875, 0.3939, 0.5812]
    ce_s = [0.5910, 0.4460, 0.8465]
    ce_err = [0.0134, 0.0064, 0.0021]
    x2 = np.arange(3)
    w2 = 0.34
    b_t = ax2.bar(x2 - w2 / 2, tf_s, w2, label="TF-IDF + LR", color="#7F9EB2", edgecolor="black", linewidth=0.6)
    b_c = ax2.bar(x2 + w2 / 2, ce_s, w2, yerr=ce_err, capsize=3, label="MiniLM Cross-Encoder", color="#C85A53", edgecolor="black", linewidth=0.6)
    for b in b_t:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=8.3)
    for b, e in zip(b_c, ce_err):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + e + 0.015, f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.axhline(0.3309, color="gray", linestyle="--", lw=1.0, label="QNLI 多数类基线 (0.3309)")
    ax2.set_ylabel("Macro-F1", fontsize=10)
    ax2.set_title("(b) 统一适配器从源域到目标域零样本与重训表现", fontsize=10.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages, fontsize=8.8)
    ax2.set_ylim(0, 0.96)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.2, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_fig3_rq2_zeroshot_boundary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4(d: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # (a) RQ3: QNLI 标注数据效率曲线 (0% / 10% / 30% / 100%)
    ax = axes[0]
    budgets = ["0%\n(零样本)", "10%\n(n=2,000)", "30%\n(n=6,000)", "100%\n(n=20,000)"]
    bx = np.arange(4)

    tf_m = [0.3939, 0.5543, 0.5656, 0.5812]
    tf_s = [0.0000, 0.0053, 0.0026, 0.0000]
    ce_m = [0.4460, 0.7764, 0.8109, 0.8465]
    ce_s = [0.0064, 0.0055, 0.0048, 0.0021]

    ax.errorbar(bx, ce_m, yerr=ce_s, fmt="-o", color="#C85A53", lw=2.2, markersize=6.5, capsize=4, label="MiniLM-CE 微调 (均值±标准差)")
    ax.errorbar(bx, tf_m, yerr=tf_s, fmt="-s", color="#2B5C8F", lw=2.2, markersize=6.5, capsize=4, label="TF-IDF + LR (均值±标准差)")
    ax.axhline(0.5812, color="#2B5C8F", linestyle=":", lw=1.1, alpha=0.8, label="100% TF-IDF 上限 (0.5812)")
    ax.axhline(0.3309, color="gray", linestyle="--", lw=1.0, alpha=0.8, label="QNLI 多数类基线 (0.3309)")

    for i, (vm, vt) in enumerate(zip(ce_m, tf_m)):
        ax.text(bx[i], vm + 0.022, f"{vm:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#9E2A2B")
        offset = -0.028 if i == 0 else -0.036
        ax.text(bx[i], vt + offset, f"{vt:.4f}", ha="center", va="top", fontsize=8.5, color="#1D3557")

    ax.annotate("仅 10% 标注即超出\n100% TF-IDF +19.52 个点", xy=(1, 0.7764), xytext=(1.55, 0.66),
                arrowprops=dict(arrowstyle="->", color="#C85A53", lw=1.2), fontsize=8.5, color="#9E2A2B", ha="center")

    ax.set_ylabel("QNLI 测试集 Macro-F1 (n=5,000)", fontsize=10)
    ax.set_xlabel("目标域 QNLI 训练标注数据比例", fontsize=10)
    ax.set_title("(a) RQ3：不同标注规模下两类模型的数据效率曲线", fontsize=10.8, fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels(budgets, fontsize=9)
    ax.set_ylim(0.28, 0.93)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    # (b) MiniLM-CE 在不同标注量下的分类别 F1 与内部验证集选轮曲线
    ax2 = axes[1]
    c0_f1 = [0.2198, 0.7910, 0.8212, 0.8511]
    c1_f1 = [0.6722, 0.7618, 0.8006, 0.8418]
    w = 0.34
    b0 = ax2.bar(bx - w / 2, c0_f1, w, label="MiniLM-CE: Entailment F1", color="#4C9F70", edgecolor="black", linewidth=0.5)
    b1 = ax2.bar(bx + w / 2, c1_f1, w, label="MiniLM-CE: Not-Entailment F1", color="#E09F3E", edgecolor="black", linewidth=0.5)
    for b in b0:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    ax2.set_ylabel("类别 F1 分数", fontsize=10)
    ax2.set_xlabel("目标域 QNLI 训练标注数据比例", fontsize=10)
    ax2.set_title("(b) MiniLM-CE 两类 F1 均衡化过程（消除零样本偏置）", fontsize=10.8, fontweight="bold")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(budgets, fontsize=9)
    ax2.set_ylim(0, 0.96)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_fig4_rq3_data_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data = load_all()
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    make_fig4(data)
    print("Generated 4 Final Project figures in", FIG_DIR)
