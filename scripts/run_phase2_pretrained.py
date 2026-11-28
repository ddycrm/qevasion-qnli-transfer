from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\nlp_lab1_qevasion")
sys.path.insert(0, str(ROOT / "src"))

import torch

from qevasion_lab.data import load_qevasion
from qevasion_lab.models_pretrained import run_pretrained
from qevasion_lab.utils import save_predictions_csv, seed_everything, write_json

LOG = ROOT / "outputs" / "logs" / "phase2.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text("", encoding="utf-8")
    t0 = time.perf_counter()
    config = json.loads((ROOT / "configs" / "experiment_config.json").read_text(encoding="utf-8"))
    seed_everything(config["seed"])
    names = list(config["source_dataset"]["label_to_id"].keys())
    log(f"torch {torch.__version__}, cuda={torch.cuda.is_available()}, "
        f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    log("[1/2] Loading QEvasion")
    train, test, _ = load_qevasion(config)
    log("[2/2] Encoding with all-MiniLM-L6-v2 (joint + question/answer-chunk interaction)")
    res = run_pretrained(train, test, config, names, ROOT / "outputs" / "cache")

    save_predictions_csv(ROOT / "outputs" / "predictions" / "minilm_joint_test_predictions.csv",
                         test.sample_ids, test.text_a, test.text_b, test.labels,
                         res.pop("_joint_pred"), res.pop("_joint_prob"), names)
    save_predictions_csv(ROOT / "outputs" / "predictions" / "minilm_improved_test_predictions.csv",
                         test.sample_ids, test.text_a, test.text_b, test.labels,
                         res.pop("_imp_pred"), res.pop("_imp_prob"), names)
    res.pop("_model")
    res["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    write_json(ROOT / "outputs" / "tables" / "pretrained_results.json", res)

    for k in ["joint", "improved"]:
        m = res[k]
        pc = ", ".join(f"{n}={m['per_class'][n]['f1']:.4f}" for n in names)
        log(f"MiniLM [{k}] Acc={m['accuracy']:.4f} Macro-F1={m['macro_f1']:.4f} | {pc}")
    log(f"Phase 2 done in {res['runtime_seconds']}s")


if __name__ == "__main__":
    main()
