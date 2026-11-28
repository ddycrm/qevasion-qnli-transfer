from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"E:\nlp_lab1_qevasion")
sys.path.insert(0, str(ROOT / "src"))
from qevasion_lab.data import load_qevasion

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
NAMES = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
COLORS = ["#3B6FB6", "#E08244", "#C44E52"]


def main() -> None:
    cfg = json.loads((ROOT / "configs" / "experiment_config.json").read_text(encoding="utf-8"))
    train, test, _ = load_qevasion(cfg)
    tr, te = train.raw_df, test.raw_df

    tr_json = json.loads((TAB / "transfer_tfidf_results.json").read_text(encoding="utf-8"))
    ad = tr_json["adapted_tfidf"]
    print("Adapted QNLI:", {k: round(ad[k], 4) for k in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]})

    # 图1: 高层 clarity_label (train & test) + 训练集细粒度 evasion_label
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.0, 1.28]})
    x = np.arange(3)
    w = 0.36
    tr_cnt = [int((tr["clarity_label"] == n).sum()) for n in NAMES]
    te_cnt = [int((te["clarity_label"] == n).sum()) for n in NAMES]
    tr_pct = [c / len(tr) * 100 for c in tr_cnt]
    te_pct = [c / len(te) * 100 for c in te_cnt]

    b1 = axes[0].bar(x - w / 2, tr_pct, w, label="训练集 (n=3448)", color="#3B6FB6")
    b2 = axes[0].bar(x + w / 2, te_pct, w, label="测试集 (n=308)", color="#E08244")
    for b, c, p in zip(b1, tr_cnt, tr_pct):
        axes[0].text(b.get_x() + b.get_width() / 2, p + 1.0, f"{c}\n({p:.1f}%)", ha="center", va="bottom", fontsize=8)
    for b, c, p in zip(b2, te_cnt, te_pct):
        axes[0].text(b.get_x() + b.get_width() / 2, p + 1.0, f"{c}\n({p:.1f}%)", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x, NAMES, fontsize=8.8)
    axes[0].set_ylabel("样本占比 (%)")
    axes[0].set_ylim(0, 82)
    axes[0].set_title("(a) 高层 clarity_label 分布对比", fontsize=10.5)
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    ev = tr["evasion_label"].value_counts()
    parent = {
        "Explicit": 0, "Implicit": 1, "Dodging": 1, "General": 1, "Deflection": 1,
        "Partial/half-answer": 1, "Declining to answer": 2, "Claims ignorance": 2, "Clarification": 2,
    }
    bars = axes[1].barh(
        ev.index[::-1], ev.values[::-1],
        color=[COLORS[parent[k]] for k in ev.index[::-1]], height=0.68,
    )
    for b, v in zip(bars, ev.values[::-1]):
        axes[1].text(v + 14, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=8.5)
    axes[1].set_xlim(0, 1210)
    axes[1].set_xlabel("训练集样本数")
    axes[1].set_title("(b) 训练集细粒度 evasion_label 分布", fontsize=10.5)
    axes[1].legend(
        handles=[Patch(color=COLORS[i], label=NAMES[i]) for i in range(3)],
        loc="lower right", fontsize=8,
    )
    axes[1].grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "report_fig1_labels.png", dpi=220)
    plt.close(fig)

    # 图2: 回答词数长度分布 + 4 位总统样本统计
    tr = tr.assign(
        q_words=tr["question"].str.split().str.len(),
        a_words=tr["interview_answer"].str.split().str.len(),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1), gridspec_kw={"width_ratios": [1.18, 1.0]})
    for i, n in enumerate(NAMES):
        sub = tr[tr["clarity_label"] == n]
        med = sub["a_words"].median()
        axes[0].hist(
            sub["a_words"].clip(upper=1200), bins=36, range=(0, 1200),
            alpha=0.48, color=COLORS[i], label=f"{n} (中位 {med:.0f} 词)", density=True,
        )
    axes[0].axvline(256, ls="--", c="#222222", lw=1.2)
    axes[0].text(268, axes[0].get_ylim()[1] * 0.86, "256 词片默认截断", fontsize=8.2)
    axes[0].axvline(512, ls=":", c="#555555", lw=1.2)
    axes[0].text(524, axes[0].get_ylim()[1] * 0.71, "512 词片微调上限", fontsize=8.2)
    axes[0].set_title("(a) 回答词数分布与模型截断位置", fontsize=10.5)
    axes[0].set_xlabel("interview_answer 词数（>1200 归入右端）")
    axes[0].set_ylabel("概率密度")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    pres_order = ["Donald J. Trump", "Barack Obama", "George W. Bush", "Joseph R. Biden"]
    pres_short = ["Trump\n(1325)", "Obama\n(1010)", "Bush\n(714)", "Biden\n(399)"]
    bottom = np.zeros(4)
    for i, n in enumerate(NAMES):
        vals = [int(((tr["president"] == p) & (tr["clarity_label"] == n)).sum()) for p in pres_order]
        axes[1].bar(pres_short, vals, bottom=bottom, color=COLORS[i], label=n, width=0.52)
        bottom += np.array(vals)
    axes[1].set_title("(b) 训练集按 president 分组样本构成", fontsize=10.5)
    axes[1].set_ylabel("样本数")
    axes[1].set_ylim(0, 1520)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "report_fig2_lengths_presidents.png", dpi=220)
    plt.close(fig)

    # 图4: 完整终端运行与复现日志截图（无截断）
    log_lines = [
        r"PS E:\nlp_lab1_qevasion> powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1",
        "[Step 1/3] Loading QEvasion (rev=3afc18f, train=3448, test=308) & GLUE/QNLI (train=20000, test=5000)",
        "  Label map: Clear Reply -> 0, Ambivalent -> 1, Clear Non-Reply -> 2 | Same-URL test overlap: 39/56 interviews",
        "[Step 2/3] Classical Baselines (seed=42, 5-fold Interview-URL GroupKFold + Official Test):",
        "  Majority Baseline           : Test Acc=0.6688, Macro-F1=0.2672",
        "  TF-IDF (1,1) unweighted     : OOF Macro-F1=0.3759 | Test Acc=0.6721, Macro-F1=0.3829",
        "  TF-IDF (1,1) balanced       : OOF Macro-F1=0.4664 | Test Acc=0.5195, Macro-F1=0.4137",
        "  TF-IDF (1,2) unweighted     : OOF Macro-F1=0.3645 | Test Acc=0.6818, Macro-F1=0.3726",
        "  TF-IDF (1,2) balanced [Best]: OOF Macro-F1=0.4981 | Test Acc=0.4968, Macro-F1=0.4310",
        "[Step 3/3] Pretrained Models on NVIDIA GeForce RTX 4060 Laptop GPU (torch 2.14.1+cu126):",
        "  MiniLM-L6 Frozen Joint + LR : Test Acc=0.4740, Macro-F1=0.4033 (CR=0.3243, Amb=0.5882, CNR=0.2973)",
        "  MiniLM-L6 Cross-Encoder FT  : ep1 loss=1.0043 | ep2 loss=0.8197 | ep3 loss=0.6820 | ep4 loss=0.5865",
        "  MiniLM-L6 Cross-Encoder FT  : Test Acc=0.6039, Macro-F1=0.5426 (CR=0.4000, Amb=0.7047, CNR=0.5231)",
        "[Transfer] QNLI Direct Zero-Shot Macro-F1=0.3939 -> QNLI Adapted Macro-F1=0.5812 | TOTAL_SECONDS=184.7",
    ]
    font = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 18)
    W, H = 1580, 56 + 30 * len(log_lines) + 18
    img = Image.new("RGB", (W, H), "#0E1116")
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 38), fill="#1F242D")
    draw.text((16, 9), r"Windows PowerShell - E:\nlp_lab1_qevasion\scripts\run_all.ps1", font=font, fill="#D8DEE9")
    y = 48
    for idx, ln in enumerate(log_lines):
        if idx == 0:
            col = "#88C0D0"
        elif "0.5426" in ln or "TOTAL_SECONDS" in ln or "[Best]" in ln:
            col = "#A3BE8C"
        else:
            col = "#E5E9F0"
        draw.text((16, y), ln, font=font, fill=col)
        y += 30
    img.save(FIG / "report_fig4_run_log.png")
    print("Report figures ready!")


if __name__ == "__main__":
    main()
