"""
推論腳本：載入訓練好的 ESGMultiTaskBert，對測試集執行預測。
- 套用 cascade 規則（task1=No → task2/3/4 強制 N/A）
- 有 ground truth 時同時印出各任務 Macro-F1
- 儲存預測結果至 OUTPUT_JSONL
"""
import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, classification_report

# ── 從訓練腳本 import 共用元件 ────────────────────────────────────────────────
from ckiplab_bert_multitask_all import (
    ESGDataset, ESGMultiTaskBert, apply_cascade,
    MODEL_NAME, MAX_LEN, MAX_WINS,
)
from transformers import AutoTokenizer, AutoConfig

# ─────────────────────────── 路徑設定 ────────────────────────────────────────
TEST_FILE  = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\vlm_predictions_from_qwen_tol_val.jsonl"
MODEL_DIR  = r"./esg_ckiplab_multitask_output/best_model"   # trainer.save_model() 的輸出
OUTPUT_JSONL = r"./esg_ckiplab_multitask_output/predictions.jsonl"

BATCH_SIZE = 4   # 滑動視窗 [W,L] 佔記憶體多，與訓練 eval batch 對齊

# ── 標籤反查字典 ──────────────────────────────────────────────────────────────
T1_INV = {0: "No",  1: "Yes"}
T2_INV = {0: "N/A", 1: "No",  2: "Yes"}
T3_INV = {0: "N/A", 1: "Not Clear", 2: "Clear", 3: "Misleading"}
T4_INV = {0: "N/A", 1: "already",   2: "within_2_years",
          3: "between_2_and_5_years", 4: "more_than_5_years"}


def collate_fn(batch):
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def run_inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Model  : {MODEL_DIR}")
    print(f"Test   : {TEST_FILE}\n")

    # 載入 tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    config    = AutoConfig.from_pretrained(MODEL_DIR)
    model     = ESGMultiTaskBert.from_pretrained(MODEL_DIR, config=config)
    model.to(device).eval()

    # 建立 dataset & dataloader
    ds     = ESGDataset(TEST_FILE, tokenizer)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        collate_fn=collate_fn, num_workers=0)
    print(f"Samples: {len(ds)}")

    # ── 推論 ─────────────────────────────────────────────────────────────────
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch  = {k: v.to(device) for k, v in batch.items()}
            out    = model(**batch)
            all_logits.append(out["logits"].cpu().numpy())
            all_labels.append(labels.numpy())

    logits = np.concatenate(all_logits, axis=0)   # [N, 14]
    labels = np.concatenate(all_labels, axis=0)   # [N, 4]

    # ── argmax → 套 cascade ──────────────────────────────────────────────────
    p1 = np.argmax(logits[:,  :2], axis=-1)
    p2 = np.argmax(logits[:, 2:5], axis=-1)
    p3 = np.argmax(logits[:, 5:9], axis=-1)
    p4 = np.argmax(logits[:, 9:],  axis=-1)
    p1, p2, p3, p4 = apply_cascade(p1, p2.copy(), p3.copy(), p4.copy())

    # ── 儲存預測 JSONL ────────────────────────────────────────────────────────
    raw_items = []
    with open(TEST_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_items.append(json.loads(line))

    os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as fo:
        for idx, item in enumerate(raw_items):
            fo.write(json.dumps({
                "id":    item.get("id", idx),
                "task1": T1_INV[p1[idx]],
                "task2": T2_INV[p2[idx]],
                "task3": T3_INV[p3[idx]],
                "task4": T4_INV[p4[idx]],
            }, ensure_ascii=False) + "\n")
    print(f"Predictions saved → {OUTPUT_JSONL}\n")

    # ── Ground truth F1（測試集有標籤時） ────────────────────────────────────
    y1, y2, y3, y4 = labels[:, 0], labels[:, 1], labels[:, 2], labels[:, 3]

    t1_names = ["No", "Yes"]
    t2_names = ["N/A", "No", "Yes"]
    t3_names = ["N/A", "Not Clear", "Clear", "Misleading"]
    t4_names = ["N/A", "Already", "Within2Y", "2-5Y", ">5Y"]

    results = [
        (y1, p1, t1_names, "Task1"),
        (y2, p2, t2_names, "Task2"),
        (y3, p3, t3_names, "Task3"),
        (y4, p4, t4_names, "Task4"),
    ]

    macro_scores = []
    print("=" * 60)
    for y, p, names, task in results:
        macro = f1_score(y, p, average="macro", zero_division=0)
        macro_scores.append(macro)
        print(f"\n--- {task} (Macro-F1: {macro:.4f}) ---")
        print(classification_report(
            y, p, labels=list(range(len(names))),
            target_names=names, zero_division=0,
        ))

    # 官方評分權重：task1=0.20, task2=0.30, task3=0.35, task4=0.15
    t1f, t2f, t3f, t4f = macro_scores
    weighted = 0.20 * t1f + 0.30 * t2f + 0.35 * t3f + 0.15 * t4f
    print("=" * 60)
    print(f"Weighted Score   : {weighted:.4f}")
    print(f"  T1={t1f:.4f}×0.20  T2={t2f:.4f}×0.30"
          f"  T3={t3f:.4f}×0.35  T4={t4f:.4f}×0.15")


if __name__ == "__main__":
    run_inference()
