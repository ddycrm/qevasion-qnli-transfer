from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"E:\nlp_lab1_qevasion")
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from qevasion_lab.data import load_qevasion
from qevasion_lab.utils import evaluate_predictions, write_json

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
PRED = ROOT / "outputs" / "predictions"
FIG.mkdir(parents=True, exist_ok=True)
NAMES = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
COLORS = ["#4C72B0", "#DD8452", "#C44E52"]

cfg = json.loads((ROOT / "configs" / "experiment_config.json").read_text(encoding="utf-8"))
train, test, audit = load_qevasion(cfg)
tr, te = train.raw_df, test.raw_df

# 图1 标签分布
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, df, title in [(axes[0], tr, "训练集 (n=3448)"), (axes[1], te, "测试集 (n=308)")]:
    c = [int((df["clarity_label"] == n).sum()) for n in NAMES]
    bars = ax.bar(NAMES, c, color=COLORS)
    for b, v in zip(bars, c):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / sum(c) * 100:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_title(title); ax.set_ylabel("样本数"); ax.set_ylim(0, max(c) * 1.25)
fig.suptitle("clarity_label 类别分布")
fig.tight_layout(); fig.savefig(FIG / "fig1_label_distribution.png", dpi=200); plt.close(fig)

# 图2 细粒度 evasion_label 分布（仅训练集）
ev = tr["evasion_label"].value_counts()
parent = {"Explicit": 0, "Implicit": 1, "Dodging": 1, "General": 1, "Deflection": 1,
          "Partial/half-answer": 1, "Declining to answer": 2, "Claims ignorance": 2, "Clarification": 2}
fig, ax = plt.subplots(figsize=(9, 4.2))
bars = ax.barh(ev.index[::-1], ev.values[::-1], color=[COLORS[parent[k]] for k in ev.index[::-1]])
for b, v in zip(bars, ev.values[::-1]):
    ax.text(v + 8, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=9)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=COLORS[i], label=NAMES[i]) for i in range(3)], loc="lower right")
ax.set_xlabel("样本数"); ax.set_title("训练集 evasion_label 细粒度分布（颜色表示所属高层类别）")
fig.tight_layout(); fig.savefig(FIG / "fig2_evasion_distribution.png", dpi=200); plt.close(fig)

# 图3 长度分布（按类别）
tr = tr.assign(q_words=tr["question"].str.split().str.len(), a_words=tr["interview_answer"].str.split().str.len())
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for i, n in enumerate(NAMES):
    sub = tr[tr["clarity_label"] == n]
    axes[0].hist(sub["q_words"], bins=40, range=(0, 60), alpha=0.5, color=COLORS[i], label=n, density=True)
    axes[1].hist(sub["a_words"], bins=50, range=(0, 1500), alpha=0.5, color=COLORS[i], label=n, density=True)
axes[0].set_title("question 词数分布"); axes[0].set_xlabel("词数"); axes[0].legend()
axes[1].set_title("interview_answer 词数分布"); axes[1].set_xlabel("词数")
axes[1].axvline(256, ls="--", c="k", lw=1); axes[1].text(262, axes[1].get_ylim()[1] * 0.9, "MiniLM 256词片截断", fontsize=8)
axes[1].legend()
fig.suptitle("训练集问题与回答长度分布（按 clarity_label，密度归一化）")
fig.tight_layout(); fig.savefig(FIG / "fig3_length_distribution.png", dpi=200); plt.close(fig)
len_by_cls = tr.groupby("clarity_label")[["q_words", "a_words"]].agg(["mean", "median"]).round(1)

# 图4 混淆矩阵：TF-IDF vs 微调
preds = {"TF-IDF + LR (bigram, balanced)": pd.read_csv(PRED / "tfidf_best_test_predictions.csv"),
         "MiniLM 句对微调（改进）": pd.read_csv(PRED / "minilm_crossencoder_test_predictions.csv")}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, (title, df) in zip(axes, preds.items()):
    cm = evaluate_predictions(df["gold_id"], df["pred_id"], NAMES)["confusion_matrix"]
    cm = np.array(cm)
    ax.imshow(cm, cmap="Blues")
    for r in range(3):
        for c in range(3):
            ax.text(c, r, cm[r, c], ha="center", va="center", color="white" if cm[r, c] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks(range(3), NAMES, fontsize=8); ax.set_yticks(range(3), NAMES, fontsize=8)
    ax.set_xlabel("预测标签"); ax.set_ylabel("真实标签"); ax.set_title(title, fontsize=10)
fig.suptitle("测试集混淆矩阵对比")
fig.tight_layout(); fig.savefig(FIG / "fig4_confusion_matrices.png", dpi=200); plt.close(fig)

# 分组分析：回答长度分桶 + 是否来自训练集出现过的采访
ce = preds["MiniLM 句对微调（改进）"].copy()
tf = preds["TF-IDF + LR (bigram, balanced)"].copy()
aw = te["interview_answer"].str.split().str.len().values
train_urls = set(tr["url"])
seen = te["url"].isin(train_urls).values
buckets = pd.cut(aw, [0, 150, 350, 600, 10000], labels=["≤150词", "151-350词", "351-600词", ">600词"])
group_rows = []
for gname, mask_fn in [("回答长度", None), ("采访来源", None)]:
    pass
for b in buckets.categories:
    m = buckets == b
    group_rows.append({"group": "回答长度", "bucket": str(b), "n": int(m.sum()),
                       "tfidf_macro_f1": round(evaluate_predictions(tf["gold_id"][m], tf["pred_id"][m], NAMES)["macro_f1"], 4),
                       "ce_macro_f1": round(evaluate_predictions(ce["gold_id"][m], ce["pred_id"][m], NAMES)["macro_f1"], 4),
                       "ce_acc": round(float((ce["correct"][m]).mean()), 4)})
for name, m in [("采访在训练集出现过", seen), ("全新采访", ~seen)]:
    group_rows.append({"group": "采访来源", "bucket": name, "n": int(m.sum()),
                       "tfidf_macro_f1": round(evaluate_predictions(tf["gold_id"][m], tf["pred_id"][m], NAMES)["macro_f1"], 4),
                       "ce_macro_f1": round(evaluate_predictions(ce["gold_id"][m], ce["pred_id"][m], NAMES)["macro_f1"], 4),
                       "ce_acc": round(float((ce["correct"][m]).mean()), 4)})
write_json(TAB / "group_analysis.json", group_rows)

# 误判候选
ce["answer_full"] = te["interview_answer"].values
ce["a_words"] = aw
ce["annotator1"] = te["annotator1"].values
wrong = ce[ce["correct"] == 0]
wrong.to_csv(TAB / "crossencoder_errors.csv", index=False, encoding="utf-8-sig")

# 图5 运行日志截图
lines = []
for p in ["phase2.log", "phase3.log"]:
    lines += (ROOT / "outputs" / "logs" / p).read_text(encoding="utf-8").strip().splitlines()
font = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 20)
W, H = 1500, 70 + 34 * (len(lines) + 2)
img = Image.new("RGB", (W, H), "#0C0C0C"); d = ImageDraw.Draw(img)
d.rectangle((0, 0, W, 40), fill="#1F1F1F")
d.text((16, 9), r"PS E:\nlp_lab1_qevasion> python scripts\run_phase2_pretrained.py ; python scripts\run_phase3_finetune.py", font=font, fill="#CCCCCC")
y = 56
for ln in lines:
    col = "#16C60C" if ("Macro-F1" in ln or "done" in ln) else "#CCCCCC"
    d.text((16, y), ln[:118], font=font, fill=col); y += 34
img.save(FIG / "fig5_run_log.png")

print(json.dumps(group_rows, ensure_ascii=False, indent=1))
print(len_by_cls)
print("errors:", len(wrong), "confusion pairs:")
print(wrong.groupby(["gold_label", "pred_label"]).size())
pd.set_option("display.width", 250)
for _, r in wrong.sample(n=min(14, len(wrong)), random_state=7).iterrows():
    print("-----", r["sample_id"], "| gold:", r["gold_label"], "| pred:", r["pred_label"], "| ann1:", r["annotator1"], "| words:", r["a_words"])
    print("Q:", r["question"][:200])
    print("A:", r["answer_full"][:420].replace("\n", " "))
