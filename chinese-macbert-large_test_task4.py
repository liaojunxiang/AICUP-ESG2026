import json
import os
import numpy as np
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertConfig, BertPreTrainedModel, BertModel
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm

os.environ.setdefault("HF_HUB_DISABLE_DISCUSSIONS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TEST_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\test.jsonl"
MODEL_DIR      = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\esg_macbert_task4_output"
OUTPUT_DIR     = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\predictions\task4"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHUNK_SIZE    = 512
CHUNK_OVERLAP = 50
BATCH_SIZE    = 32

_T4_STR  = {0: "Already", 1: "Within 2 years", 2: "Between 2 and 5 years", 3: "More than 5 years", 4: "N/A"}
_GT4_MAP = {
    "": 4, "n/a": 4, "4": 4,
    "already": 0, "0": 0,
    "within 2 years": 1, "within_2_years": 1, "within2years": 1, "1": 1,
    "between 2 and 5 years": 2, "between_2_and_5_years": 2, "2-5 years": 2, "between2and5years": 2, "2": 2,
    "more than 5 years": 3, "more_than_5_years": 3, "morethan5years": 3, "3": 3,
}


class ESGModel(BertPreTrainedModel):
    _tied_weights_keys: list[str] = []

    @property
    def all_tied_weights_keys(self) -> dict:
        return {}

    def tie_weights(self, **_) -> None:
        return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert       = BertModel(config)
        self.dropout    = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 5)
        self.init_weights()

    @staticmethod
    def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        expanded = mask.unsqueeze(-1).float()
        return (hidden * expanded).sum(1) / expanded.sum(1).clamp(min=1e-9)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **_):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled = self.dropout(self._mean_pool(outputs.last_hidden_state, attention_mask))
        return {"logits4": self.classifier(pooled)}


def sliding_window(text: str, tokenizer: BertTokenizer) -> list[dict]:
    token_ids   = tokenizer.encode(text, add_special_tokens=False)
    cls_id      = tokenizer.cls_token_id
    sep_id      = tokenizer.sep_token_id
    pad_id      = tokenizer.pad_token_id
    content_len = CHUNK_SIZE - 2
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


def predict_document(
    model: ESGModel,
    tokenizer: BertTokenizer,
    text: str,
) -> int:
    chunks = sliding_window(text, tokenizer)

    all_probs = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i: i + BATCH_SIZE]
        inp = {
            k: torch.stack([c[k] for c in batch]).to(DEVICE)
            for k in ("input_ids", "attention_mask", "token_type_ids")
        }
        with torch.no_grad():
            out = model(**inp)
        probs = torch.softmax(out["logits4"].cpu(), dim=-1)  # (batch, 5)
        all_probs.append(probs)

    stacked    = torch.cat(all_probs, dim=0)    # (n_chunks, 5)
    mean_probs = stacked.mean(dim=0)            # (5,)
    return int(mean_probs.argmax().item())


def _parse_gt4(raw) -> int | None:
    if raw is None:
        return None
    return _GT4_MAP.get(str(raw).strip().lower())


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_full    = os.path.join(OUTPUT_DIR, "predictions_task4.jsonl")
    out_summary = os.path.join(OUTPUT_DIR, "summary_task4.jsonl")

    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    config    = BertConfig.from_pretrained(MODEL_DIR)
    model     = ESGModel.from_pretrained(MODEL_DIR, config=config).to(DEVICE).eval()

    records = []
    with open(TEST_FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    results = []
    for item in tqdm(records, desc="Task4 Inference"):
        esg_type  = item.get("ESG_Type", "")
        data      = item.get("data", "")
        image_raw = item.get("extract_image_raw", "")
        text      = f"[CLS] 判斷：以下ESG承諾的預期完成時間為何？類別: {esg_type} | 摘要: {data} | [原文] {image_raw} [SEP]"

        p4  = predict_document(model, tokenizer, text)
        gt4 = _parse_gt4(item.get("task4"))
        results.append({"item": item, "p4": p4, "gt4": gt4})

    with open(out_full, "w", encoding="utf-8") as fout:
        for r in results:
            row = dict(r["item"])
            row["task4_pred"]     = r["p4"]
            row["task4_pred_str"] = _T4_STR[r["p4"]]
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(out_summary, "w", encoding="utf-8") as fout:
        for r in results:
            row = {
                "id":             r["item"].get("id", ""),
                "task4_gt":       r["item"].get("task4"),
                "task4_pred":     r["p4"],
                "task4_pred_str": _T4_STR[r["p4"]],
            }
            if r["gt4"] is not None:
                row["task4_correct"] = (r["p4"] == r["gt4"])
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    total   = len(results)
    has_gt4 = results[0]["gt4"] is not None if results else False

    print(f"\n{'='*60}")
    print(f"  Total samples : {total}")

    if has_gt4:
        y4   = np.array([r["gt4"] for r in results])
        p4   = np.array([r["p4"]  for r in results])
        acc4 = float((p4 == y4).mean())
        f1_macro4 = f1_score(y4, p4, average="macro",  zero_division=0)
        f1_per4   = f1_score(y4, p4, average=None,     zero_division=0, labels=[0, 1, 2, 3, 4])
        pr4       = precision_score(y4, p4, average=None, zero_division=0, labels=[0, 1, 2, 3, 4])
        rc4       = recall_score   (y4, p4, average=None, zero_division=0, labels=[0, 1, 2, 3, 4])

        print(f"\n  ── Task 4 (Already=0 / Within2y=1 / 2-5y=2 / 5y+=3 / N/A=4) ──")
        print(f"  Accuracy : {acc4:.4f}")
        print(f"  Macro-F1 : {f1_macro4:.4f}")
        print(f"  {'Class':<24} {'Precision':>10} {'Recall':>10} {'F1':>8}")
        for i, name in enumerate(["Already", "Within 2 years", "Between 2-5 years", "More than 5 years", "N/A"]):
            print(f"  {name:<24} {pr4[i]:>10.4f} {rc4[i]:>10.4f} {f1_per4[i]:>8.4f}")

        metrics = {
            "total": total,
            "task4": {
                "accuracy": round(acc4, 4),
                "macro_f1": round(f1_macro4, 4),
                "per_class": {
                    "Already":           {"precision": round(pr4[0], 4), "recall": round(rc4[0], 4), "f1": round(f1_per4[0], 4)},
                    "Within 2 years":    {"precision": round(pr4[1], 4), "recall": round(rc4[1], 4), "f1": round(f1_per4[1], 4)},
                    "Between 2-5 years": {"precision": round(pr4[2], 4), "recall": round(rc4[2], 4), "f1": round(f1_per4[2], 4)},
                    "More than 5 years": {"precision": round(pr4[3], 4), "recall": round(rc4[3], 4), "f1": round(f1_per4[3], 4)},
                    "N/A":               {"precision": round(pr4[4], 4), "recall": round(rc4[4], 4), "f1": round(f1_per4[4], 4)},
                },
            },
        }
        out_metrics = os.path.join(OUTPUT_DIR, "metrics_task4.json")
        with open(out_metrics, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"  metrics saved → {out_metrics}")

    print(f"\n{'='*60}")
    print(f"  predictions → {out_full}")
    print(f"  summary     → {out_summary}")


if __name__ == "__main__":
    main()
