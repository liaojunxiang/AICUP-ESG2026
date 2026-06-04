import json
import os
import numpy as np
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertConfig, BertPreTrainedModel, BertModel
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
from tqdm import tqdm

os.environ.setdefault("HF_HUB_DISABLE_DISCUSSIONS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ── Paths ─────────────────────────────────────────────────────────────────────
TEST_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\test.jsonl"
MODEL_DIR      = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\esg_macbert_output"
OUTPUT_DIR     = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\predictions"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Sliding-window config (must match training script) ────────────────────────
CHUNK_SIZE    = 512
CHUNK_OVERLAP = 50
BATCH_SIZE    = 32   # chunk-level batch size for GPU throughput


# ── Model (must match training definition exactly) ────────────────────────────
class ESGModel(BertPreTrainedModel):
    _tied_weights_keys: list[str] = []

    @property
    def all_tied_weights_keys(self) -> dict:
        return {}

    def tie_weights(self, **kwargs) -> None:
        return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert        = BertModel(config)
        self.dropout     = nn.Dropout(config.hidden_dropout_prob)
        self.classifier1 = nn.Linear(config.hidden_size, 2)
        self.classifier2 = nn.Linear(config.hidden_size, 3)
        self.init_weights()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **_):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled  = self.dropout(outputs.pooler_output)
        return {
            "logits1": self.classifier1(pooled),
            "logits2": self.classifier2(pooled),
        }


# ── Sliding-window chunker ────────────────────────────────────────────────────
def sliding_window(text: str, tokenizer: BertTokenizer) -> list[dict]:
    """
    Tokenize text fully (no truncation), then split into overlapping chunks.
    Returns a list of {input_ids, attention_mask, token_type_ids} tensors,
    each padded to CHUNK_SIZE.
    """
    token_ids   = tokenizer.encode(text, add_special_tokens=False)
    cls_id      = tokenizer.cls_token_id
    sep_id      = tokenizer.sep_token_id
    pad_id      = tokenizer.pad_token_id
    content_len = CHUNK_SIZE - 2          # room for [CLS] + [SEP]
    stride      = content_len - CHUNK_OVERLAP

    chunks, pos = [], 0
    while True:
        segment = token_ids[pos: pos + content_len]
        raw_ids = [cls_id] + segment + [sep_id]
        seq_len = len(raw_ids)
        pad_len = CHUNK_SIZE - seq_len

        chunks.append({
            "input_ids":      torch.tensor(raw_ids + [pad_id] * pad_len, dtype=torch.long),
            "attention_mask": torch.tensor([1] * seq_len + [0] * pad_len, dtype=torch.long),
            "token_type_ids": torch.zeros(CHUNK_SIZE, dtype=torch.long),
        })

        if pos + content_len >= len(token_ids):
            break
        pos += stride

    return chunks


# ── Per-document inference with max-pooling ───────────────────────────────────
def predict_document(
    model: ESGModel,
    tokenizer: BertTokenizer,
    text: str,
    threshold: float,
) -> tuple[int, int]:
    """
    1. Split the document into overlapping 512-token chunks.
    2. Run each chunk through the model to get logits.
    3. Stack logits across chunks and apply element-wise max-pooling:
         For each class dimension, take the maximum logit value seen in any chunk.
       Rationale: if ANY chunk contains a commitment sentence the max logit for
       "Yes" will be high — equivalent to a carpet-search over the full document.
    4. Apply the task1==0 → task2=0 constraint.

    threshold: P(task1=Yes) cut-off loaded from best_threshold.json.
    """
    chunks = sliding_window(text, tokenizer)

    # ── batch-process chunks ──────────────────────────────────────────────────
    all_logits1, all_logits2 = [], []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i: i + BATCH_SIZE]
        inp = {
            k: torch.stack([c[k] for c in batch]).to(DEVICE)
            for k in ("input_ids", "attention_mask", "token_type_ids")
        }
        with torch.no_grad():
            out = model(**inp)
        all_logits1.append(out["logits1"].cpu())
        all_logits2.append(out["logits2"].cpu())

    # ── max-pooling across chunks (element-wise) ──────────────────────────────
    stacked1 = torch.cat(all_logits1, dim=0)   # (n_chunks, 2)
    stacked2 = torch.cat(all_logits2, dim=0)   # (n_chunks, 3)

    max_logits1 = stacked1.max(dim=0).values   # (2,)  — max per class
    max_logits2 = stacked2.max(dim=0).values   # (3,)

    # ── Task 1 decision (threshold on P(Yes)) ────────────────────────────────
    prob_yes1 = torch.softmax(max_logits1, dim=-1)[1].item()
    pred1     = 1 if prob_yes1 >= threshold else 0

    # ── Task 2 decision ───────────────────────────────────────────────────────
    pred2 = int(max_logits2.argmax().item())

    # ── Logical constraint ────────────────────────────────────────────────────
    if pred1 == 0:
        pred2 = 0   # no commitment → evidence status must be N/A

    return pred1, pred2


# ── Label maps ────────────────────────────────────────────────────────────────
_T1_STR   = {0: "No",  1: "Yes"}
_T2_STR   = {0: "N/A", 1: "No", 2: "Yes"}
_GT1_MAP  = {"": 0, "no": 0, "0": 0, "yes": 1, "1": 1}
_GT2_MAP  = {"": 0, "n/a": 0, "0": 0, "no": 1, "1": 1, "yes": 2, "2": 2}

def _parse_gt1(raw) -> int | None:
    return _GT1_MAP.get(str(raw).strip().lower()) if raw is not None else None

def _parse_gt2(raw) -> int | None:
    return _GT2_MAP.get(str(raw).strip().lower()) if raw is not None else None


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_full    = os.path.join(OUTPUT_DIR, "predictions.jsonl")
    out_summary = os.path.join(OUTPUT_DIR, "summary.jsonl")

    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    config    = BertConfig.from_pretrained(MODEL_DIR)
    model     = ESGModel.from_pretrained(MODEL_DIR, config=config).to(DEVICE).eval()

    # Load best threshold found during training
    threshold_path = os.path.join(MODEL_DIR, "best_threshold.json")
    if os.path.exists(threshold_path):
        with open(threshold_path, encoding="utf-8") as f:
            threshold = json.load(f)["task1_threshold"]
        print(f"Loaded Task 1 threshold: {threshold}")
    else:
        threshold = 0.5
        print("best_threshold.json not found — using default 0.5")

    # Load raw records
    records = []
    with open(TEST_FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    # Predict each document (sliding-window + max-pooling)
    results = []
    for item in tqdm(records, desc="Inference"):
        esg_type  = item.get("ESG_Type", "")
        data      = item.get("data", "")
        image_raw = item.get("extract_image_raw", "")
        text      = f"[CLS] 類別: {esg_type} | 承諾內容: {data} | [EVIDENCE] {image_raw} [SEP]"

        p1, p2 = predict_document(model, tokenizer, text, threshold)
        gt1    = _parse_gt1(item.get("task1"))
        gt2    = _parse_gt2(item.get("task2"))
        results.append({"item": item, "p1": p1, "p2": p2, "gt1": gt1, "gt2": gt2})

    # ── predictions.jsonl — 完整欄位 + 預測結果 ───────────────────────────────
    with open(out_full, "w", encoding="utf-8") as fout:
        for r in results:
            row = dict(r["item"])
            row["task1_pred"]     = r["p1"]
            row["task1_pred_str"] = _T1_STR[r["p1"]]
            row["task2_pred"]     = r["p2"]
            row["task2_pred_str"] = _T2_STR[r["p2"]]
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ── summary.jsonl — id + 正確答案 + 預測答案 ─────────────────────────────
    with open(out_summary, "w", encoding="utf-8") as fout:
        for r in results:
            row = {
                "id":             r["item"].get("id", ""),
                "task1_gt":       r["item"].get("task1"),
                "task1_pred":     r["p1"],
                "task1_pred_str": _T1_STR[r["p1"]],
                "task2_gt":       r["item"].get("task2"),
                "task2_pred":     r["p2"],
                "task2_pred_str": _T2_STR[r["p2"]],
            }
            if r["gt1"] is not None:
                row["task1_correct"] = (r["p1"] == r["gt1"])
            if r["gt2"] is not None:
                row["task2_correct"] = (r["p2"] == r["gt2"])
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ── Metrics (只在有正確答案時計算) ──────────────────────────────────────
    total   = len(results)
    has_gt1 = results[0]["gt1"] is not None if results else False
    has_gt2 = results[0]["gt2"] is not None if results else False

    metrics = {"total": total}

    print(f"\n{'='*60}")
    print(f"  Total samples : {total}")

    if has_gt1:
        y1   = np.array([r["gt1"] for r in results])
        p1   = np.array([r["p1"]  for r in results])
        acc1 = float((p1 == y1).mean())
        f1_macro1   = f1_score(y1, p1, average="macro",  zero_division=0)
        f1_per1     = f1_score(y1, p1, average=None,     zero_division=0, labels=[0, 1])
        pr1         = precision_score(y1, p1, average=None, zero_division=0, labels=[0, 1])
        rc1         = recall_score   (y1, p1, average=None, zero_division=0, labels=[0, 1])

        print(f"\n  ── Task 1 (No=0 / Yes=1) ──")
        print(f"  Accuracy    : {acc1:.4f}")
        print(f"  Macro-F1    : {f1_macro1:.4f}")
        print(f"  {'Class':<8} {'Precision':>10} {'Recall':>10} {'F1':>8}")
        for i, name in enumerate(["No", "Yes"]):
            print(f"  {name:<8} {pr1[i]:>10.4f} {rc1[i]:>10.4f} {f1_per1[i]:>8.4f}")

        metrics["task1"] = {
            "accuracy": round(acc1, 4),
            "macro_f1": round(f1_macro1, 4),
            "per_class": {
                "No":  {"precision": round(pr1[0], 4), "recall": round(rc1[0], 4), "f1": round(f1_per1[0], 4)},
                "Yes": {"precision": round(pr1[1], 4), "recall": round(rc1[1], 4), "f1": round(f1_per1[1], 4)},
            },
        }

    if has_gt2:
        y2   = np.array([r["gt2"] for r in results])
        p2   = np.array([r["p2"]  for r in results])
        acc2 = float((p2 == y2).mean())
        f1_macro2   = f1_score(y2, p2, average="macro",  zero_division=0)
        f1_per2     = f1_score(y2, p2, average=None,     zero_division=0, labels=[0, 1, 2])
        pr2         = precision_score(y2, p2, average=None, zero_division=0, labels=[0, 1, 2])
        rc2         = recall_score   (y2, p2, average=None, zero_division=0, labels=[0, 1, 2])

        print(f"\n  ── Task 2 (N/A=0 / No=1 / Yes=2) ──")
        print(f"  Accuracy    : {acc2:.4f}")
        print(f"  Macro-F1    : {f1_macro2:.4f}")
        print(f"  {'Class':<8} {'Precision':>10} {'Recall':>10} {'F1':>8}")
        for i, name in enumerate(["N/A", "No", "Yes"]):
            print(f"  {name:<8} {pr2[i]:>10.4f} {rc2[i]:>10.4f} {f1_per2[i]:>8.4f}")

        metrics["task2"] = {
            "accuracy": round(acc2, 4),
            "macro_f1": round(f1_macro2, 4),
            "per_class": {
                "N/A": {"precision": round(pr2[0], 4), "recall": round(rc2[0], 4), "f1": round(f1_per2[0], 4)},
                "No":  {"precision": round(pr2[1], 4), "recall": round(rc2[1], 4), "f1": round(f1_per2[1], 4)},
                "Yes": {"precision": round(pr2[2], 4), "recall": round(rc2[2], 4), "f1": round(f1_per2[2], 4)},
            },
        }

    if has_gt1 and has_gt2:
        combined = round((metrics["task1"]["macro_f1"] + metrics["task2"]["macro_f1"]) / 2, 4)
        metrics["combined_macro_f1"] = combined
        print(f"\n  Combined Macro-F1 : {combined:.4f}  (avg of T1+T2)")

    # save metrics.json
    out_metrics = os.path.join(OUTPUT_DIR, "metrics.json")
    with open(out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"  predictions.jsonl → {out_full}")
    print(f"  summary.jsonl     → {out_summary}")
    print(f"  metrics.json      → {out_metrics}")


if __name__ == "__main__":
    main()
