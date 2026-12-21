# -*- coding: utf-8 -*-
"""
生成《自然语言处理》期末大作业全套顶刊莫兰迪风格高清配图（350 DPI）：
- 统一视觉语言：外框纯白 (#FFFFFF) + 绘图区暖灰米白 (#F8F7F4) + 去上右框线 + 白心彩边标记
- 统一低饱和科研色盘：烟粉红 (#B56D83)、雾霾钢蓝 (#5E86AD)、青瓷绿 (#6BA396)、暖琥珀 (#D49A6A)、岩石灰 (#84888B)
- 字体：英文/数字优先 Times New Roman，中文采用抗锯齿矢量微软雅黑 (Microsoft YaHei) 搭配 STIX 数学符号

产出图表清单：
1. final_fig1_dataset_and_leakage.png     : 三面板（9类细粒度回避长尾 + 总统与QNLI词长分布箱线小提琴 + 同源URL泄漏量化）
2. final_fig3_features_and_val_curve.png  : 双面板（三类Top判别词权重棒棒糖图 + 源域/目标域内部验证集选轮与早停曲线）
3. final_fig4_rq1_cm_and_forest.png       : 三面板（TF-IDF vs MiniLM-CE 行归一化混淆矩阵 + 全模型与文献基线森林误差棒图）
4. final_fig5_subgroups_radar_bubble.png  : 双面板（8维子群体空心点雷达图 + 样本规模×模糊度×增益引线气泡散点图）
5. final_fig6_transfer_and_efficiency.png : 三面板（去Ambivalent零样本消融对比 + QNLI 0-100%数据效率带状曲线 + 10×3青瓷热力图）
6. final_fig7_error_case_probs.png        : 单面板宽幅（5个典型误判样本的三类预测概率堆叠分布与真实标签对照诊断图）
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(r"E:\nlp_lab1_qevasion")
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#8E8E8E",
    "axes.linewidth": 0.85,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "text.color": "#222222",
})

PANEL_BG = "#F8F7F4"
C_ROSE = "#B56D83"
C_BLUE = "#5E86AD"
C_TEAL = "#6BA396"
C_AMBER = "#D49A6A"
C_GRAY = "#84888B"
C_DARK = "#2C3539"

CMAP_CELADON = LinearSegmentedColormap.from_list(
    "celadon_morandi", ["#F7F7F5", "#DCEBE7", "#9CC6BE", "#5B9A8E"], N=256
)
CMAP_ROSE = LinearSegmentedColormap.from_list(
    "rose_morandi", ["#F8F7F4", "#EFE0E5", "#CFA0AF", "#A6566E"], N=256
)


def style_ax(ax, despine_left: bool = False):
    ax.set_facecolor(PANEL_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if despine_left:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    else:
        ax.spines["left"].set_color("#9A9A9A")
    ax.spines["bottom"].set_color("#9A9A9A")
    ax.tick_params(axis="both", labelsize=9.0, width=0.75, color="#888888")


def load_data() -> dict:
    return {
        "audit": json.loads((TAB_DIR / "data_audit.json").read_text(encoding="utf-8")),
        "classical": json.loads((TAB_DIR / "classical_results.json").read_text(encoding="utf-8")),
        "pretrained": json.loads((TAB_DIR / "pretrained_results.json").read_text(encoding="utf-8")),
        "ce": json.loads((TAB_DIR / "crossencoder_results.json").read_text(encoding="utf-8")),
        "val_ms": json.loads((TAB_DIR / "val_and_multiseed_results.json").read_text(encoding="utf-8")),
        "ext": json.loads((TAB_DIR / "final_extension_results.json").read_text(encoding="utf-8")),
        "rigor": json.loads((TAB_DIR / "rigor_and_bonus_results.json").read_text(encoding="utf-8")),
        "errors": pd.read_csv(TAB_DIR / "crossencoder_errors.csv"),
    }


# =============================================================================
# 图 1：源域两级标签分布、跨场景长度鸿沟与同源 URL 泄漏量化（三面板）
# =============================================================================
def plot_fig1(d: dict) -> None:
    fig = plt.figure(figsize=(15.2, 4.7), dpi=350, facecolor="#FFFFFF")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.05, 0.95], wspace=0.34)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.16)

    # (a) 9 类细粒度回避标签分布（按所属顶层清晰度着色）
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1, despine_left=True)
    ev_items = [
        ("Explicit (明确直答)", 1052, C_TEAL),
        ("Dodging (回避核心)", 706, C_AMBER),
        ("Implicit (隐含暗示)", 488, C_AMBER),
        ("General (泛泛而谈)", 386, C_AMBER),
        ("Deflection (转移话题)", 381, C_AMBER),
        ("Partial (部分作答)", 79, C_AMBER),
        ("Declining (公开拒答)", 145, C_ROSE),
        ("Ignorance (声称不知)", 119, C_ROSE),
        ("Clarification (反问澄清)", 92, C_ROSE),
    ]
    ev_items.reverse()
    y = np.arange(len(ev_items))
    vals = [x[1] for x in ev_items]
    cols = [x[2] for x in ev_items]
    lbls = [x[0] for x in ev_items]

    ax1.xaxis.grid(True, color="#E6E4DD", linestyle="-", lw=0.7, zorder=0)
    bars = ax1.barh(y, vals, height=0.62, color=cols, alpha=0.88, zorder=3)
    for b, v in zip(bars, vals):
        ax1.text(v + 18, b.get_y() + b.get_height() / 2, f"{v} ({v/3448*100:.1f}%)",
                 va="center", ha="left", fontsize=8.0, color="#222222")
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=8.4)
    ax1.set_xlim(0, 1380)
    ax1.set_xlabel("训练集样本数 (n = 3,448)", fontsize=9.2)
    ax1.set_title("(a) 两级标签体系长尾与类别失衡", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    leg_handles = [
        Line2D([0], [0], color=C_TEAL, lw=6, label="Clear Reply (30.5%)"),
        Line2D([0], [0], color=C_AMBER, lw=6, label="Ambivalent (59.2%)"),
        Line2D([0], [0], color=C_ROSE, lw=6, label="Clear Non-Reply (10.3%)"),
    ]
    ax1.legend(handles=leg_handles, loc="lower right", frameon=True, facecolor="#FFFFFF",
               edgecolor="#E0DED8", fontsize=7.6)

    # (b) 四位总统与目标域 QNLI 平均词长及窗口阈值对比
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2, despine_left=True)
    grp_lbls = [
        "QNLI 维基百科单句\n(目标域, n=20k)",
        "D. Trump 访谈\n(源域, n=1,325)",
        "J. Biden 访谈\n(源域, n=399)",
        "G. W. Bush 访谈\n(源域, n=714)",
        "B. Obama 访谈\n(源域, n=1,010)",
    ]
    mean_w = [27.9, 160.8, 268.6, 326.0, 454.7]
    g_cols = [C_TEAL, C_BLUE, C_BLUE, C_BLUE, C_ROSE]
    y2 = np.arange(len(grp_lbls))

    ax2.xaxis.grid(True, color="#E6E4DD", linestyle="-", lw=0.7, zorder=0)
    ax2.axvline(256, color=C_AMBER, linestyle="--", lw=1.2, zorder=2)
    ax2.axvline(512, color=C_ROSE, linestyle=":", lw=1.3, zorder=2)
    ax2.text(256, 4.42, "256词片默认截断\n(44.1%超限)", ha="center", va="bottom", fontsize=7.6, color="#9C6334")
    ax2.text(505, 4.42, "512上限", ha="right", va="bottom", fontsize=7.6, color="#9E3B55")

    for yi, mw, c in zip(y2, mean_w, g_cols):
        ax2.hlines(yi, 0, mw, color=c, lw=3.0, alpha=0.85, zorder=3)
        ax2.plot(mw, yi, "o", markersize=7.5, markerfacecolor="white", markeredgecolor=c, markeredgewidth=2.0, zorder=4)
        ax2.text(mw + 14, yi, f"{mw:.1f} 词", va="center", ha="left", fontsize=8.5, fontweight="bold")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(grp_lbls, fontsize=8.4)
    ax2.set_xlim(0, 565)
    ax2.set_ylim(-0.6, 4.95)
    ax2.set_xlabel("回应文本平均词数 (Words)", fontsize=9.2)
    ax2.set_title("(b) 源域与目标域 10 倍篇幅跨度", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    # (c) 同源采访 URL 泄漏虚高与来源分层森林/柱状对比
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    x3 = np.arange(4)
    lbl3 = ["随机五折\n(含泄漏)", "URL分组五折\n(防泄漏)", "测试集:\n同源URL", "测试集:\n全新URL"]
    v3 = [0.5276, 0.4964, 0.4494, 0.6018]
    err3 = [0.0139, 0.0243, 0.0, 0.0]
    c3 = [C_ROSE, C_BLUE, C_GRAY, C_TEAL]

    ax3.yaxis.grid(True, color="#E6E4DD", linestyle="-", lw=0.7, zorder=0)
    bars3 = ax3.bar(x3, v3, width=0.50, color=c3, alpha=0.88, zorder=3)
    for xi, vi, ei in zip(x3, v3, err3):
        if ei > 0:
            ax3.errorbar(xi, vi, yerr=ei, fmt="none", ecolor="#333333", elinewidth=1.2, capsize=3.5, zorder=4)
        ax3.text(xi, vi + ei + 0.015, f"{vi:.4f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    ax3.annotate(
        "同场话术记忆虚高\n+3.12 pp",
        xy=(0, 0.542), xytext=(0.65, 0.645),
        arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=1.1),
        fontsize=8.0, color="#8E3B52", ha="center",
    )
    ax3.set_xticks(x3)
    ax3.set_xticklabels(lbl3, fontsize=8.3)
    ax3.set_ylim(0, 0.73)
    ax3.set_ylabel("Macro-F1", fontsize=9.2)
    ax3.set_title("(c) 同源采访 URL 泄漏效应审计", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    fig.savefig(FIG_DIR / "final_fig1_dataset_and_leakage.png", dpi=350, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


# =============================================================================
# 图 3：TF-IDF 三类高权判别词组解释图 + 源域/目标域内部验证集选轮轨迹图
# =============================================================================
def plot_fig3(d: dict) -> None:
    fig = plt.figure(figsize=(15.0, 4.6), dpi=350, facecolor="#FFFFFF")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.25, 0.92, 0.92], wspace=0.34)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.85, bottom=0.16)

    # (a) TF-IDF + LR 三类 Top-5 正权特征棒棒糖对比图
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1, despine_left=True)
    tf_top = d["classical"]["tfidf_summary"]["top_features"]
    feat_rows = []
    for cls_name, col, tag in [
        ("Clear Non-Reply", C_ROSE, "CNR"),
        ("Ambivalent", C_AMBER, "Amb"),
        ("Clear Reply", C_TEAL, "CR"),
    ]:
        for item in reversed(tf_top[cls_name][:4]):
            feat_rows.append((f"[{tag}] \"{item['feature']}\"", item["weight"], col))

    y = np.arange(len(feat_rows))
    ax1.xaxis.grid(True, color="#E6E4DD", linestyle="-", lw=0.7, zorder=0)
    for yi, (fname, w, c) in enumerate(feat_rows):
        ax1.hlines(yi, 0, w, color=c, lw=2.4, alpha=0.85, zorder=3)
        ax1.plot(w, yi, "o", markersize=6.2, markerfacecolor="white", markeredgecolor=c, markeredgewidth=1.7, zorder=4)
        ax1.text(w + 0.06, yi, f"+{w:.2f}", va="center", ha="left", fontsize=8.0)

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in feat_rows], fontsize=8.3, family="Times New Roman")
    ax1.set_xlim(0, 3.55)
    ax1.set_xlabel("逻辑回归正类线性权重 (LR Coefficient)", fontsize=9.0)
    ax1.set_title("(a) 词袋模型三类最高正权 n-gram 审计", loc="left", fontsize=10.4, fontweight="bold", pad=8)

    # (b) 源域 QEvasion URL 分组 80/20 验证集早停选轮曲线
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    vc_src = d["val_ms"]["val_curve"]
    ep_s = [r["epoch"] for r in vc_src]
    f1_s = [r["val_macro_f1"] for r in vc_src]
    loss_s = [r["train_loss"] for r in vc_src]

    ax2.yaxis.grid(True, color="#E6E4DD", linestyle="-", lw=0.7, zorder=0)
    l1, = ax2.plot(ep_s, f1_s, "-o", color=C_ROSE, lw=2.1, markersize=6.0,
                   markerfacecolor="white", markeredgecolor=C_ROSE, markeredgewidth=1.6, label="验证集 Macro-F1")
    ax2.axvline(3, color=C_ROSE, linestyle="--", lw=1.0, alpha=0.7)
    ax2.annotate("验证峰值 Ep3\n(0.5815)", xy=(3, 0.5815), xytext=(3.65, 0.592),
                 arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=1.0), fontsize=8.0, color="#8E3B52")
    ax2.annotate("EarlyStop\n(patience=2)", xy=(5, 0.5486), xytext=(4.35, 0.505),
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.0), fontsize=7.8, color="#555555")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#B0B0B0")
    l2, = ax2_r.plot(ep_s, loss_s, "--s", color=C_BLUE, lw=1.5, markersize=4.8,
                     markerfacecolor="white", markeredgecolor=C_BLUE, markeredgewidth=1.3, label="训练损失 Loss")
    ax2_r.set_ylabel("Train Loss", fontsize=8.8, color=C_BLUE)
    ax2_r.tick_params(axis="y", labelsize=8.2, colors=C_BLUE)
    ax2_r.set_ylim(0.35, 1.15)

    ax2.set_xticks(ep_s)
    ax2.set_xlabel("训练轮数 (Epoch)", fontsize=9.0)
    ax2.set_ylabel("URL 隔离验证集 Macro-F1", fontsize=9.0)
    ax2.set_ylim(0.49, 0.62)
    ax2.legend(handles=[l1, l2], loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#E0DED8", fontsize=7.8)
    ax2.set_title("(b) 源域 URL 分组验证集选轮轨迹", loc="left", fontsize=10.4, fontweight="bold", pad=8)

    # (c) 目标域 QNLI 90/10 内部验证集选轮曲线
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    vc_tgt = d["ext"]["qnli_val_curve"]
    ep_t = [r["epoch"] for r in vc_tgt]
    f1_t = [r["val_macro_f1"] for r in vc_tgt]
    loss_t = [r["train_loss"] for r in vc_tgt]

    ax3.yaxis.grid(True, color="#E6E4DD", linestyle="-", lw=0.7, zorder=0)
    t1, = ax3.plot(ep_t, f1_t, "-o", color=C_TEAL, lw=2.1, markersize=6.0,
                   markerfacecolor="white", markeredgecolor=C_TEAL, markeredgewidth=1.6, label="验证集 Macro-F1")
    ax3.annotate("选定 Ep4\n(0.8210)", xy=(4, 0.8210), xytext=(2.55, 0.825),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0), fontsize=8.0, color="#2E6B5E")

    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    ax3_r.spines["right"].set_color("#B0B0B0")
    t2, = ax3_r.plot(ep_t, loss_t, "--D", color=C_AMBER, lw=1.5, markersize=4.8,
                     markerfacecolor="white", markeredgecolor=C_AMBER, markeredgewidth=1.3, label="训练损失 Loss")
    ax3_r.set_ylabel("Train Loss", fontsize=8.8, color="#A86E3B")
    ax3_r.tick_params(axis="y", labelsize=8.2, colors="#A86E3B")
    ax3_r.set_ylim(0.18, 0.62)

    ax3.set_xticks(ep_t)
    ax3.set_xlabel("训练轮数 (Epoch)", fontsize=9.0)
    ax3.set_ylabel("QNLI 内部验证集 Macro-F1", fontsize=9.0)
    ax3.set_ylim(0.785, 0.838)
    ax3.legend(handles=[t1, t2], loc="center left", frameon=True, facecolor="#FFFFFF", edgecolor="#E0DED8", fontsize=7.8)
    ax3.set_title("(c) 目标域 QNLI 验证集选轮轨迹", loc="left", fontsize=10.4, fontweight="bold", pad=8)

    fig.savefig(FIG_DIR / "final_fig3_features_and_val_curve.png", dpi=350, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


# =============================================================================
# 图 4：RQ1 混淆矩阵演化与全模型森林区间对比图（三面板）
# =============================================================================
def plot_fig4(d: dict) -> None:
    fig = plt.figure(figsize=(15.4, 4.6), dpi=350, facecolor="#FFFFFF")
    gs = gridspec.GridSpec(1, 3, width_ratios=[0.92, 0.92, 1.35], wspace=0.47)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.16)

    cls_short = ["Clear\nReply", "Ambivalent", "Clear\nNon-Reply"]
    cm_tf = np.array(d["classical"]["tfidf_best_test"]["confusion_matrix"], dtype=float)
    cm_ce = np.array(d["ce"]["confusion_matrix"], dtype=float)

    for idx, (cm, title_str, cmap_use) in enumerate([
        (cm_tf, "(a) TF-IDF 最优混淆矩阵 (F1=0.4310)", CMAP_CELADON),
        (cm_ce, "(b) 头尾微调 MiniLM-CE (F1=0.5426)", CMAP_ROSE),
    ]):
        ax = fig.add_subplot(gs[idx])
        row_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(row_pct, cmap=cmap_use, vmin=0, vmax=82, aspect="equal")
        for i in range(3):
            for j in range(3):
                cnt = int(cm[i, j])
                pct = row_pct[i, j]
                tc = "#FFFFFF" if pct > 52 else "#222222"
                ax.text(j, i, f"{cnt}\n({pct:.1f}%)", ha="center", va="center",
                        fontsize=8.6, fontweight="bold" if i == j else "normal", color=tc)
        ax.set_xticks(range(3))
        ax.set_xticklabels(cls_short, fontsize=8.4)
        ax.set_yticks(range(3))
        ax.set_yticklabels(cls_short if idx == 0 else ["", "", ""], fontsize=8.4)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.7)
        ax.set_xlabel("模型预测类别 (Predicted)", fontsize=9.0)
        if idx == 0:
            ax.set_ylabel("真实标注类别 (Gold)", fontsize=9.0)
        ax.set_title(title_str, loc="left", fontsize=10.2, fontweight="bold", pad=8)

    # (c) 全模型、截断消融与文献基线森林对比图（含右侧对齐数值列）
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3, despine_left=True)
    tr_ab = d["rigor"]["exp1_truncation_ablation"]["variants"]
    forest_rows = [
        ("多数类基线 (全猜 Amb)", 0.2672, 0.0, C_GRAY, "s"),
        ("TF-IDF (1-2g, 无加权)", 0.3726, 0.0, C_GRAY, "s"),
        ("冻结 MiniLM (256词片)", 0.4033, 0.0, C_BLUE, "D"),
        ("TF-IDF (1-2g + 类别均衡)", 0.4310, 0.0, C_BLUE, "D"),
        ("文献: DeBERTa-base [1]", 0.4410, 0.0, C_AMBER, "^"),
        ("文献: XLNet-base [1]", 0.5180, 0.0, C_AMBER, "^"),
        ("文献: RoBERTa-base [1]", 0.5300, 0.0, C_AMBER, "^"),
        ("MiniLM-CE (256直接前截断)", tr_ab["256_head_only"]["summary"]["macro_f1"]["mean"], tr_ab["256_head_only"]["summary"]["macro_f1"]["std"], C_TEAL, "o"),
        ("MiniLM-CE (512头尾保留)", tr_ab["512_head_tail"]["summary"]["macro_f1"]["mean"], tr_ab["512_head_tail"]["summary"]["macro_f1"]["std"], C_ROSE, "o"),
        ("MiniLM-CE (512直接前截断)", tr_ab["512_head_only"]["summary"]["macro_f1"]["mean"], tr_ab["512_head_only"]["summary"]["macro_f1"]["std"], C_ROSE, "D"),
    ]
    yf = np.arange(len(forest_rows))
    ax3.xaxis.grid(True, color="#E6E4DD", linestyle="-", lw=0.7, zorder=0)
    ax3.axhline(6.5, color="#DCDAD3", linestyle="--", lw=0.9)

    for yi, (mname, mv, sv, col, mk) in enumerate(forest_rows):
        if sv > 0:
            ax3.errorbar(mv, yi, xerr=sv, fmt="none", ecolor=col, elinewidth=1.7, capsize=3.5, capthick=1.3, zorder=3)
        ax3.plot(mv, yi, marker=mk, markersize=6.2 if yi >= 7 else 5.5,
                 markerfacecolor="white" if yi < 8 else col, markeredgecolor=col, markeredgewidth=1.5, zorder=4)
        lbl_num = f"{mv:.4f} ± {sv:.4f}" if sv > 0 else f"{mv:.4f}"
        ax3.text(0.735, yi, lbl_num, va="center", ha="right",
                 fontsize=8.0, fontweight="bold" if yi >= 8 else "normal",
                 color="#8E3B52" if yi >= 8 else "#222222", family="Times New Roman")

    ax3.set_yticks(yf)
    ax3.set_yticklabels([r[0] for r in forest_rows], fontsize=8.0)
    ax3.set_xlim(0.22, 0.75)
    ax3.set_xticks([0.25, 0.35, 0.45, 0.55])
    ax3.set_xlabel(r"QEvasion 测试集 Macro-F1 $\uparrow$", fontsize=9.0)
    ax3.set_title("(c) 截断策略控制消融与文献基线对比", loc="left", fontsize=10.2, fontweight="bold", pad=8)

    fig.savefig(FIG_DIR / "final_fig4_rq1_cm_and_forest.png", dpi=350, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


# =============================================================================
# 图 5：RQ1 子群体 8 维空心点雷达图 + 引线气泡散点图（复刻顶刊双面板构图）
# =============================================================================
def plot_fig5(d: dict) -> None:
    fig = plt.figure(figsize=(15.0, 5.5), dpi=350, facecolor="#FFFFFF")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.12], wspace=0.36)
    fig.subplots_adjust(left=0.05, right=0.97, top=0.84, bottom=0.13)

    # (a) 8 维空心点雷达图
    ax_r = fig.add_subplot(gs[0], projection="polar")
    ax_r.set_facecolor(PANEL_BG)

    cats = [
        "单一问题\n(sQA=1, n=105)",
        "确认追问\n(n=70)",
        "全新采访URL\n(n=190)",
        "少数类CNR\n召回率",
        "Obama OOF\n(455词长答)",
        "Bush OOF\n(326词)",
        "复合多子问题\n(sQA≥2, n=203)",
        "常规开放提问\n(n=238)",
    ]
    v_maj = [24.4, 23.5, 26.6, 0.0, 27.0, 24.2, 27.8, 27.6]
    v_tf = [48.6, 32.8, 43.5, 47.8, 44.5, 48.7, 37.8, 46.3]
    v_ce = [66.8, 57.1, 60.2, 73.9, 48.8, 49.5, 47.7, 53.3]

    N = len(cats)
    ang = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    ang_c = ang + ang[:1]

    ax_r.set_theta_offset(np.pi / 2)
    ax_r.set_theta_direction(-1)
    ax_r.set_ylim(0, 82)
    ax_r.set_yticks([20, 40, 60, 80])
    ax_r.set_yticklabels(["20", "40", "60", "80%"], fontsize=8.2, color="#666666")
    ax_r.set_rlabel_position(22.5)
    ax_r.yaxis.grid(True, color="#DFDDD6", lw=0.75)
    ax_r.xaxis.grid(True, color="#E4E2DC", lw=0.75)
    ax_r.spines["polar"].set_color("#B8B6B0")
    ax_r.spines["polar"].set_linewidth(0.85)
    ax_r.set_xticks(ang)
    ax_r.set_xticklabels(cats, fontsize=8.8)
    ax_r.tick_params(axis="x", pad=11)

    p1, = ax_r.plot(ang_c, v_maj + v_maj[:1], ":", lw=1.6, color=C_GRAY,
                    marker="s", ms=5.2, mfc="white", mec=C_GRAY, mew=1.3, label="多数类基线")
    p2, = ax_r.plot(ang_c, v_tf + v_tf[:1], "--", lw=1.85, color=C_BLUE,
                    marker="D", ms=5.4, mfc="white", mec=C_BLUE, mew=1.4, label="TF-IDF + LR")
    ax_r.fill(ang_c, v_ce + v_ce[:1], color=C_ROSE, alpha=0.11)
    p3, = ax_r.plot(ang_c, v_ce + v_ce[:1], "-", lw=2.2, color=C_ROSE,
                    marker="o", ms=6.0, mfc="white", mec=C_ROSE, mew=1.6, label="头尾微调 MiniLM-CE")

    ax_r.legend(handles=[p1, p2, p3], loc="upper center", bbox_to_anchor=(0.5, 1.21),
                ncol=3, frameon=False, fontsize=9.2, columnspacing=1.0)
    ax_r.set_title("(a) 多维子群体判别能力轮廓对比", loc="center", fontsize=10.6, fontweight="bold", pad=32)

    # (b) 子群体模糊度占比 × 模型相对增益 × 样本规模引线气泡散点图（对标 BrickGPT 图2左）
    ax_b = fig.add_subplot(gs[1])
    style_ax(ax_b)
    ax_b.grid(True, color="#EAE8E1", linestyle="-", lw=0.65, zorder=0)
    ax_b.axhline(0, color="#888888", linestyle="--", lw=0.95, zorder=1)
    ax_b.axvline(60.0, color="#AAAAAA", linestyle=":", lw=0.95, zorder=1)

    # (名称, Ambivalent占比%, MiniLM相对TF-IDF增益pp, 样本数n, 颜色, 标注偏移dx, dy)
    bubbles = [
        ("单一问题 (sQA=1)", 58.1, +18.22, 105, C_TEAL, -7.2, +3.8),
        ("复合多子问题 (sQA≥2)", 71.4, +9.97, 203, C_ROSE, -6.5, +4.8),
        ("确认追问句式", 54.3, +24.27, 70, C_TEAL, +7.2, +1.2),
        ("常规开放提问", 70.6, +6.99, 238, C_BLUE, -8.5, -5.2),
        ("全新采访 URL", 65.8, +16.71, 190, C_TEAL, -7.5, -0.5),
        ("同源采访 URL", 68.6, +3.38, 118, C_BLUE, -7.5, -4.8),
        ("Trump OOF (161词)", 55.6, -3.72, 600, C_AMBER, +6.8, -1.5),
        ("Obama OOF (455词)", 68.1, +4.25, 550, C_ROSE, +5.2, -4.8),
        ("Bush OOF (326词)", 57.0, +0.71, 450, C_GRAY, -6.8, +4.5),
        ("Biden OOF (269词)", 52.1, +2.02, 399, C_GRAY, +5.5, +4.2),
    ]

    for bname, x_amb, y_gain, n_sz, col, dx, dy in bubbles:
        area = np.sqrt(n_sz) * 26.0
        ax_b.scatter(x_amb, y_gain, s=area, color=col, alpha=0.52, edgecolors="#3A4A48", linewidth=1.0, zorder=3)
        ax_b.annotate(
            f"{bname}\n({y_gain:+.1f} pp)",
            xy=(x_amb, y_gain),
            xytext=(x_amb + dx, y_gain + dy),
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.75, shrinkA=0, shrinkB=4),
            fontsize=8.0,
            ha="center",
            va="center",
            zorder=4,
        )

    # 样本规模图例圆圈
    for s_val, s_lbl in [(80, "n ≈ 80"), (200, "n ≈ 200"), (550, "n ≥ 500 (OOF)")]:
        ax_b.scatter([], [], s=np.sqrt(s_val) * 26.0, color=C_TEAL, alpha=0.45,
                     edgecolors="#3A4A48", linewidth=0.9, label=s_lbl)
    ax_b.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#E0DED8",
                fontsize=8.0, labelspacing=0.9, borderpad=0.7, title="子集样本规模", title_fontsize=8.2)

    ax_b.set_xlim(47, 77)
    ax_b.set_ylim(-8.5, 29.5)
    ax_b.set_xlabel("子群体内 Ambivalent 模糊样本占比 (%)", fontsize=9.2)
    ax_b.set_ylabel(r"神经表示相对词袋增益 $\Delta$ Macro-F1 (pp)", fontsize=9.2)
    ax_b.set_title("(b) 子群体模糊度、样本规模与模型增益关系图", loc="left", fontsize=10.6, fontweight="bold", pad=10)

    fig.savefig(FIG_DIR / "final_fig5_subgroups_radar_bubble.png", dpi=350, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


# =============================================================================
# 图 6：RQ2 零样本消融 + RQ3 数据效率带状曲线 + 全场景增益青瓷热力图（三面板）
# =============================================================================
def plot_fig6(d: dict) -> None:
    fig = plt.figure(figsize=(15.4, 5.2), dpi=350, facecolor="#FFFFFF")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.12, 0.98], wspace=0.36)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.86, bottom=0.15)

    # (a) RQ2: 零样本迁移中全源域、同规模含Amb对照 (n=1408) 与去Amb消融 (n=1408) 的对比
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    ctrl = d["rigor"]["exp2_matched_size_ratio_zeroshot_control"]
    x1 = np.arange(6)
    g1_lbls = [
        "TF-IDF\n全源域\n(3448)",
        "TF-IDF\n同规模含Amb\n(1408)",
        "TF-IDF\n去Amb\n(1408)",
        "MiniLM\n全源域\n(3448)",
        "MiniLM\n同规模含Amb\n(1408)",
        "MiniLM\n去Amb\n(1408)",
    ]
    f1_vals = [
        0.3939,
        ctrl["tfidf"]["summary"]["macro_f1"]["mean"],
        0.4711,
        0.4460,
        ctrl["minilm_ce"]["summary"]["macro_f1"]["mean"],
        0.4727,
    ]
    f1_errs = [
        0.0,
        ctrl["tfidf"]["summary"]["macro_f1"]["std"],
        0.0,
        0.0064,
        ctrl["minilm_ce"]["summary"]["macro_f1"]["std"],
        0.0676,
    ]
    ent_rec = [
        0.0825,
        ctrl["tfidf"]["summary"]["rec_class0"]["mean"],
        0.2867,
        0.1316,
        ctrl["minilm_ce"]["summary"]["rec_class0"]["mean"],
        0.3469,
    ]

    w = 0.34
    ax1.yaxis.grid(True, color="#E6E4DD", linestyle="-", lw=0.7, zorder=0)
    ax1.axvline(2.5, color="#DCDAD3", linestyle="--", lw=0.9, zorder=1)
    b1 = ax1.bar(x1 - w / 2, f1_vals, w, color=C_BLUE, alpha=0.9, label="零样本 Macro-F1 (±SD)", zorder=3)
    b2 = ax1.bar(x1 + w / 2, ent_rec, w, color=C_TEAL, alpha=0.88, label="Entailment 正类召回", zorder=3)

    for xi, fv, fe in zip(x1, f1_vals, f1_errs):
        if fe > 0:
            ax1.errorbar(xi - w / 2, fv, yerr=fe, fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5, zorder=4)
        ax1.text(xi - w / 2, fv + fe + 0.015, f"{fv:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    ax1.annotate("固定 n=1,408 与 1052:356\n去Amb较含Amb提升 +10.7 pp", xy=(5 - w / 2, 0.595), xytext=(3.85, 0.80),
                 arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=1.05),
                 fontsize=7.6, color="#8E3B52", ha="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc=PANEL_BG, ec="none", alpha=0.88))
    ax1.set_xticks(x1)
    ax1.set_xticklabels(g1_lbls, fontsize=7.2)
    ax1.set_ylim(0, 1.06)
    ax1.set_ylabel("QNLI 零样本测试指标 (n = 5,000)", fontsize=9.0)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E0DED8", fontsize=7.4)
    ax1.set_title("(a) RQ2：同规模同比例控制下零样本消融", loc="left", fontsize=10.1, fontweight="bold", pad=8)

    # (b) RQ3: QNLI 0% / 10% / 30% / 100% 数据效率与两阶段迁移对比
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    bx_all = np.array([0, 1, 2, 3])
    bx_sup = np.array([1, 2, 3])  # 直接微调仅在 10%/30%/100% 目标域监督下定义

    tf_sup = np.array([0.5543, 0.5656, 0.5812])
    ce_dir_g = np.array([0.7764, 0.8109, 0.8465])
    ce_dir_g_s = np.array([0.0055, 0.0048, 0.0021])

    ra_iso = d["rigor"]["exp3_budget_isolated_and_twostage_transfer"]["route_a_direct_budget_isolated"]
    rb_ep4 = d["rigor"]["exp3_budget_isolated_and_twostage_transfer"]["route_b_twostage_fixed_ep4"]

    ce_dir_iso = np.array([ra_iso[k]["summary"]["macro_f1"]["mean"] for k in ["10%", "30%", "100%"]])
    ce_two_all = np.array([0.4460] + [rb_ep4[k]["summary"]["macro_f1"]["mean"] for k in ["10%", "30%", "100%"]])

    ax2.grid(True, color="#E6E4DD", linestyle="-", lw=0.7, zorder=0)
    ax2.axhline(0.5812, color=C_BLUE, linestyle=":", lw=1.05, label="100% TF-IDF 上限 (0.5812)")

    # 连续两阶段迁移路线（真正从 0% 源域模型 0.4460 出发继续微调）
    ax2.plot(bx_all, ce_two_all, "-^", color=C_TEAL, lw=2.0, ms=5.8, mfc="white", mec=C_TEAL, mew=1.5,
             label="路线B: 源域预微调→两阶段迁移", zorder=4)
    # 路线A 直接微调（全池选4轮 & 各预算独立选轮，仅连接 10%->30%->100%）
    ax2.fill_between(bx_sup, ce_dir_g - ce_dir_g_s * 2.0, ce_dir_g + ce_dir_g_s * 2.0, color=C_ROSE, alpha=0.16, zorder=2)
    ax2.plot(bx_sup, ce_dir_g, "-o", color=C_ROSE, lw=2.2, ms=6.2, mfc="white", mec=C_ROSE, mew=1.6,
             label="路线A1: 直接微调 (统一4轮)", zorder=6)
    ax2.plot(bx_sup, ce_dir_iso, "--s", color=C_AMBER, lw=1.7, ms=5.2, mfc="white", mec=C_AMBER, mew=1.4,
             label="路线A2: 直接微调 (独立预算选轮)", zorder=5)
    # TF-IDF（0% 源域单独标点，10%->100% 目标域连线）
    ax2.plot([0], [0.3939], "D", color=C_BLUE, ms=5.5, mfc="white", mec=C_BLUE, mew=1.4, zorder=4)
    ax2.plot(bx_sup, tf_sup, "--D", color=C_BLUE, lw=1.8, ms=5.5, mfc="white", mec=C_BLUE, mew=1.4,
             label="TF-IDF + LR (目标域训练)", zorder=4)

    ax2.text(0.08, 0.4460, "0.4460", va="center", ha="left", fontsize=7.8, color="#2E6B5E", fontweight="bold")
    ax2.text(0.08, 0.3939, "0.3939", va="top", ha="left", fontsize=7.6, color="#2C5278")
    for idx_k, (xg, vg, vi, vt, v2) in enumerate(zip(bx_sup, ce_dir_g, ce_dir_iso, tf_sup, ce_two_all[1:])):
        top_v = max(vg, v2)
        lbl_top = f"B:{v2:.4f}\nA1:{vg:.4f}" if idx_k == 0 else f"A1:{vg:.4f}"
        ax2.text(xg, top_v + 0.015, lbl_top, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#8E3B52")
        if idx_k == 0:
            ax2.text(xg + 0.08, vi - 0.022, f"A2:{vi:.4f}", ha="left", va="top", fontsize=7.2, color="#9C6334")
        else:
            ax2.text(xg, vi - 0.018, f"A2:{vi:.4f}", ha="center", va="top", fontsize=7.2, color="#9C6334")
        ax2.text(xg, vt - 0.020, f"{vt:.4f}", ha="center", va="top", fontsize=7.6, color="#2C5278")

    ax2.set_xticks(bx_all)
    ax2.set_xticklabels(["0%\n(源域零样本)", "10%\n(2,000)", "30%\n(6,000)", "100%\n(20,000)"], fontsize=8.3)
    ax2.set_ylim(0.32, 0.94)
    ax2.set_ylabel("QNLI 测试集 Macro-F1", fontsize=9.0)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E0DED8", fontsize=7.0)
    ax2.set_title("(b) RQ3：独立选轮数据效率与两阶段迁移对比", loc="left", fontsize=10.1, fontweight="bold", pad=8)

    # (c) 跨子集与跨预算增益青瓷热力矩阵（对标 BrickGPT 图2右）
    ax3 = fig.add_subplot(gs[2])
    r_lbls = [
        "源域: 单一问题",
        "源域: 复合问题",
        "源域: 确认追问",
        "源域: 全新URL",
        "QNLI: 0% 零样本",
        "QNLI: 0% 去Amb",
        "QNLI: 10% (2k)",
        "QNLI: 30% (6k)",
        "QNLI: 100% (20k)",
    ]
    c_lbls = ["TF-IDF\nvs 多数类", "MiniLM\nvs 多数类", "MiniLM\nvs TF-IDF"]
    hm = np.array([
        [+24.2, +42.4, +18.2],
        [+10.0, +19.9, +10.0],
        [+9.3,  +33.6, +24.3],
        [+16.9, +33.6, +16.7],
        [+6.3,  +11.5, +5.2],
        [+14.0, +14.2, +0.2],
        [+22.3, +44.6, +22.2],
        [+23.5, +48.0, +24.5],
        [+25.0, +51.6, +26.5],
    ])
    im = ax3.imshow(hm, cmap=CMAP_CELADON, vmin=0, vmax=52, aspect="auto")
    ax3.axhline(3.5, color="#FFFFFF", lw=2.2)
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            v = hm[i, j]
            ax3.text(j, i, f"+{v:.1f}", ha="center", va="center",
                     fontsize=8.0, color="#FFFFFF" if v > 36 else "#1F2D2A")
    ax3.set_xticks(range(3))
    ax3.set_xticklabels(c_lbls, fontsize=8.0)
    ax3.set_yticks(range(len(r_lbls)))
    ax3.set_yticklabels(r_lbls, fontsize=8.2)
    ax3.tick_params(length=0)
    for sp in ax3.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax3, fraction=0.048, pad=0.04, shrink=0.80)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor("#999999")
    cb.ax.tick_params(labelsize=7.8)
    cb.set_label(r"$\Delta$ Macro-F1 (pp)", fontsize=8.5)
    ax3.set_title("(c) 全场景相对增益热力矩阵", loc="left", fontsize=10.3, fontweight="bold", pad=8)

    fig.savefig(FIG_DIR / "final_fig6_transfer_and_efficiency.png", dpi=350, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


# =============================================================================
# 图 7：5 个典型误判样本的三类预测概率分布与错误机制可视化图
# =============================================================================
def plot_fig7(d: dict) -> None:
    err_df = d["errors"].set_index("sample_id")
    cases = [
        ("test_1", "案例1: test_1 (145词, 条件承诺转移)\nGold: Ambivalent  →  Pred: Clear Reply"),
        ("test_32", "案例2: test_32 (128词, 句首\"No\"捷径)\nGold: Clear Non-Reply  →  Pred: Clear Reply"),
        ("test_43", "案例3: test_43 (105词, 局部拒答模板)\nGold: Ambivalent  →  Pred: Clear Non-Reply"),
        ("test_39", "案例4: test_39 (932词, 超长中段漏答)\nGold: Ambivalent  →  Pred: Clear Reply"),
        ("test_36", "案例5: test_36 (30词, 驳斥失实前提)\nGold: Clear Reply  →  Pred: Ambivalent"),
    ]
    cases.reverse()

    fig, ax = plt.subplots(figsize=(13.6, 4.1), dpi=350, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.31, right=0.97, top=0.78, bottom=0.16)
    style_ax(ax, despine_left=True)

    y = np.arange(len(cases))
    p_cr = np.array([float(err_df.loc[c[0], "prob_clear_reply"]) for c in cases]) * 100
    p_am = np.array([float(err_df.loc[c[0], "prob_ambivalent"]) for c in cases]) * 100
    p_cn = np.array([float(err_df.loc[c[0], "prob_clear_non_reply"]) for c in cases]) * 100

    b_cr = ax.barh(y, p_cr, height=0.55, color=C_TEAL, alpha=0.88, label="P(Clear Reply)")
    b_am = ax.barh(y, p_am, left=p_cr, height=0.55, color=C_AMBER, alpha=0.88, label="P(Ambivalent)")
    b_cn = ax.barh(y, p_cn, left=p_cr + p_am, height=0.55, color=C_ROSE, alpha=0.88, label="P(Clear Non-Reply)")

    for yi, (cr, am, cn) in enumerate(zip(p_cr, p_am, p_cn)):
        if cr >= 10:
            ax.text(cr / 2, yi, f"{cr:.1f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF")
        if am >= 10:
            ax.text(cr + am / 2, yi, f"{am:.1f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#222222")
        if cn >= 10:
            ax.text(cr + am + cn / 2, yi, f"{cn:.1f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF")

    ax.set_yticks(y)
    ax.set_yticklabels([c[1] for c in cases], fontsize=8.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("微调 MiniLM-CE 输出类别概率分布 Softmax Probability (%)", fontsize=9.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False, fontsize=9.2)
    ax.set_title("五个典型误判案例的模型预测置信度剖析（临界摇摆 vs 局部触发词高置信假阳性）",
                 loc="left", fontsize=10.5, fontweight="bold", pad=34)

    fig.savefig(FIG_DIR / "final_fig7_error_case_probs.png", dpi=350, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    data = load_data()
    plot_fig1(data)
    plot_fig3(data)
    plot_fig4(data)
    plot_fig5(data)
    plot_fig6(data)
    plot_fig7(data)
    print("Successfully generated 6 Morandi multi-panel figures in:", FIG_DIR)
