from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\nlp_lab1_qevasion")
sys.path.insert(0, str(ROOT / "src"))

from qevasion_lab.data import load_qevasion, load_qnli_transfer
from qevasion_lab.models_classical import run_majority_baseline, run_tfidf_ablation_and_best
from qevasion_lab.transfer import run_qnli_transfer_tfidf
from qevasion_lab.utils import save_predictions_csv, seed_everything, write_json


def main() -> None:
    t0 = time.perf_counter()
    config = json.loads((ROOT / "configs" / "experiment_config.json").read_text(encoding="utf-8"))
    seed_everything(config["seed"])
    label_names = list(config["source_dataset"]["label_to_id"].keys())

    print("[Step 1/3] Loading and auditing QEvasion & QNLI datasets...")
    src_train, src_test, src_audit = load_qevasion(config)
    tgt_train, tgt_test, tgt_audit = load_qnli_transfer(config)
    write_json(ROOT / "outputs" / "tables" / "data_audit.json", {"source": src_audit, "transfer": tgt_audit})

    print("[Step 2/3] Running Majority & TF-IDF 2x2 Ablations + Leakage Check...")
    maj_metrics, maj_preds, maj_probs = run_majority_baseline(src_train, src_test, label_names)
    tfidf_res = run_tfidf_ablation_and_best(src_train, src_test, config, label_names)
    best_art = tfidf_res.pop("best_artifacts")

    save_predictions_csv(
        ROOT / "outputs" / "predictions" / "tfidf_best_test_predictions.csv",
        src_test.sample_ids, src_test.text_a, src_test.text_b,
        src_test.labels, best_art["test_preds"], best_art["test_probs"], label_names,
    )
    write_json(
        ROOT / "outputs" / "tables" / "classical_results.json",
        {
            "majority": maj_metrics,
            "tfidf_summary": tfidf_res,
            "tfidf_best_test": best_art["test_metrics"],
            "tfidf_best_oof": best_art["oof_metrics"],
        },
    )

    print("[Step 3/3] Running QNLI Cross-Domain Transfer (TF-IDF Unified Adapter)...")
    tr_res = run_qnli_transfer_tfidf(src_train, src_test, tgt_train, tgt_test, config)
    bin_names = ["Answered/Entailment", "Evasive/Not-Entailment"]
    save_predictions_csv(
        ROOT / "outputs" / "predictions" / "qnli_adapted_tfidf_predictions.csv",
        tgt_test.sample_ids, tgt_test.text_a, tgt_test.text_b,
        tgt_test.labels, tr_res.pop("adapted_preds"), tr_res.pop("adapted_probs"), bin_names,
    )
    tr_res.pop("direct_preds")
    tr_res.pop("direct_probs")
    write_json(ROOT / "outputs" / "tables" / "transfer_tfidf_results.json", tr_res)

    elapsed = time.perf_counter() - t0
    print(f"Done Phase 1 in {elapsed:.2f}s!")
    print(f"  Majority Macro-F1: {maj_metrics['macro_f1']:.4f} (Acc={maj_metrics['accuracy']:.4f})")
    for k, v in tfidf_res["ablation"].items():
        print(f"  TF-IDF [{k}]: OOF={v['oof_macro_f1']:.4f}, Test Macro-F1={v['test_metrics']['macro_f1']:.4f} (Acc={v['test_metrics']['accuracy']:.4f})")
    print(f"  Leakage check (Random 5-fold vs Interview-URL 5-fold): {tfidf_res['leakage_comparison']}")
    print(f"  QNLI Direct={tr_res['direct_transfer_tfidf']['macro_f1']:.4f} -> Adapted={tr_res['adapted_tfidf']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
