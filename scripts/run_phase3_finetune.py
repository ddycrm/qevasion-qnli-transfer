from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\nlp_lab1_qevasion")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from qevasion_lab.data import load_qevasion
from qevasion_lab.utils import evaluate_predictions, save_predictions_csv, seed_everything, write_json

LOG = ROOT / "outputs" / "logs" / "phase3.log"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN, HEAD = 512, 160          # 回答保留开头160个词片 + 结尾剩余部分
BS, EPOCHS, LR = 16, 4, 4e-5


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def encode_pair(tok, q: str, a: str) -> list[int]:
    q_ids = tok.encode(q, add_special_tokens=False)[:64]
    a_ids = tok.encode(a, add_special_tokens=False)
    budget = MAX_LEN - len(q_ids) - 3
    if len(a_ids) > budget:  # 头尾截断
        a_ids = a_ids[:HEAD] + a_ids[-(budget - HEAD):]
    return [tok.cls_token_id] + q_ids + [tok.sep_token_id] + a_ids + [tok.sep_token_id]


def batches(ids, labels, bs, shuffle, rng):
    order = rng.permutation(len(ids)) if shuffle else np.arange(len(ids))
    for s in range(0, len(ids), bs):
        idx = order[s:s + bs]
        L = max(len(ids[i]) for i in idx)
        x = torch.zeros((len(idx), L), dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
            m[r, :len(ids[i])] = 1
        yield x, m, torch.tensor(labels[idx])


class CrossEncoder(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.enc.config.hidden_size, n_cls)

    def forward(self, x, m):
        h = self.enc(input_ids=x, attention_mask=m).last_hidden_state
        pooled = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
        return self.head(self.drop(pooled))


def main() -> None:
    LOG.write_text("", encoding="utf-8")
    t0 = time.perf_counter()
    cfg = json.loads((ROOT / "configs" / "experiment_config.json").read_text(encoding="utf-8"))
    seed_everything(cfg["seed"])
    names = list(cfg["source_dataset"]["label_to_id"].keys())
    dev = "cuda"
    train, test, _ = load_qevasion(cfg)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tr_ids = [encode_pair(tok, q, a) for q, a in zip(train.text_a, train.text_b)]
    te_ids = [encode_pair(tok, q, a) for q, a in zip(test.text_a, test.text_b)]
    log(f"tokenized: train={len(tr_ids)} test={len(te_ids)} max_len={MAX_LEN} head={HEAD}")

    model = CrossEncoder(len(names)).to(dev)
    cnt = np.bincount(train.labels, minlength=len(names))
    w = torch.tensor(len(train.labels) / (len(names) * cnt), dtype=torch.float, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(tr_ids) + BS - 1) // BS)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler()
    rng = np.random.default_rng(cfg["seed"])

    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for x, m, y in batches(tr_ids, train.labels, BS, True, rng):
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
            tot += loss.item() * len(y)
        log(f"epoch {ep + 1}/{EPOCHS} train_loss={tot / len(tr_ids):.4f}")

    model.eval()
    probs = []
    with torch.no_grad():
        for x, m, _ in batches(te_ids, test.labels, 32, False, rng):
            with torch.autocast("cuda", dtype=torch.float16):
                probs.append(torch.softmax(model(x.to(dev), m.to(dev)).float(), -1).cpu().numpy())
    probs = np.concatenate(probs)
    pred = probs.argmax(1)
    met = evaluate_predictions(test.labels, pred, names)
    save_predictions_csv(ROOT / "outputs" / "predictions" / "minilm_crossencoder_test_predictions.csv",
                         test.sample_ids, test.text_a, test.text_b, test.labels, pred, probs, names)
    met.update({"max_len": MAX_LEN, "head_tokens": HEAD, "batch_size": BS, "epochs": EPOCHS,
                "learning_rate": LR, "runtime_seconds": round(time.perf_counter() - t0, 2),
                "gpu": torch.cuda.get_device_name(0)})
    write_json(ROOT / "outputs" / "tables" / "crossencoder_results.json", met)
    pc = ", ".join(f"{n}={met['per_class'][n]['f1']:.4f}" for n in names)
    log(f"CrossEncoder Acc={met['accuracy']:.4f} Macro-F1={met['macro_f1']:.4f} | {pc}")
    log(f"Phase 3 done in {met['runtime_seconds']}s")


if __name__ == "__main__":
    main()
