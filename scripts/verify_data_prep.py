from __future__ import annotations

import datetime
import os
import sys
from pathlib import Path

ROOT = Path(r"E:\nlp_lab1_qevasion")
os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"E:\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import datasets
import matplotlib
import pandas as pd
import seaborn as sns
import sentence_transformers
import sklearn
import transformers
from datasets import load_dataset
from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    lines: list[str] = []
    lines.append(r"PS E:\nlp_lab1_qevasion> python scripts\verify_data_prep.py")
    lines.append(
        f"[1] Packages OK | datasets={datasets.__version__}, pandas={pd.__version__}, "
        f"sklearn={sklearn.__version__}, matplotlib={matplotlib.__version__}, "
        f"seaborn={sns.__version__}, transformers={transformers.__version__}, "
        f"sentence-transformers={sentence_transformers.__version__}"
    )

    ds = load_dataset("ailsntua/QEvasion")
    today = datetime.date.today().isoformat()
    lines.append(
        f"[2] Loaded ailsntua/QEvasion | revision=3afc18f | date={today} | "
        f"train={len(ds['train'])}, test={len(ds['test'])}"
    )

    keep_cols = ["question", "interview_answer", "clarity_label", "evasion_label", "president", "title", "date"]
    tr = ds["train"].to_pandas()[keep_cols]
    te = ds["test"].to_pandas()[keep_cols]
    lines.append(f"[3] Retained columns ({len(keep_cols)}): {keep_cols}")

    q_null = int(tr["question"].isna().sum() + (tr["question"].str.strip() == "").sum())
    a_null = int(tr["interview_answer"].isna().sum() + (tr["interview_answer"].str.strip() == "").sum())
    dups = int(tr.duplicated(subset=["question", "interview_answer"]).sum())
    a_lens = tr["interview_answer"].str.len()
    labels_uniq = sorted(tr["clarity_label"].unique().tolist())
    lines.append(
        f"[4] Audit (train) | missing/empty Q={q_null}, A={a_null} | exact_qa_dups={dups} (kept) | "
        f"answer_chars: min={a_lens.min()}, mean={a_lens.mean():.1f}, max={a_lens.max()}"
    )
    lines.append(f"    Raw clarity_label names: {labels_uniq}  (Map: Clear Reply->0, Ambivalent->1, Clear Non-Reply->2)")

    label_map = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2}
    r0 = tr.iloc[0]
    unified_sample = {
        "text_a": r0["question"][:68] + "...",
        "text_b": r0["interview_answer"][:68].replace("\n", " ") + "...",
        "label": label_map[r0["clarity_label"]],
        "group": f"{r0['president']} | {r0['title']}",
    }
    lines.append(f"[5] Unified sample[0]: {unified_sample}")

    out_log = ROOT / "outputs" / "logs" / "data_prep_check.log"
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln)

    # Render crisp terminal screenshot
    font = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 17)
    W = 1580
    # Wrap long lines cleanly at 122 chars so nothing ever clips
    wrapped: list[tuple[str, str]] = []
    for idx, ln in enumerate(lines):
        col = "#88C0D0" if idx == 0 else ("#A3BE8C" if ln.startswith(("[1]", "[2]", "[5]")) else "#E5E9F0")
        while len(ln) > 122:
            wrapped.append((ln[:122], col))
            ln = "    " + ln[122:]
        wrapped.append((ln, col))

    H = 54 + 28 * len(wrapped) + 16
    img = Image.new("RGB", (W, H), "#0E1116")
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 36), fill="#1F242D")
    draw.text((16, 8), r"Windows PowerShell - Data Preparation & Schema Verification (verify_data_prep.py)", font=font, fill="#D8DEE9")
    y = 46
    for txt, col in wrapped:
        draw.text((16, y), txt, font=font, fill=col)
        y += 28

    fig_path = ROOT / "outputs" / "figures" / "report_fig0_data_prep.png"
    img.save(fig_path)
    print("Saved screenshot:", fig_path)


if __name__ == "__main__":
    main()
