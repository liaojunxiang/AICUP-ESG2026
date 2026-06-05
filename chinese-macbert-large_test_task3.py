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
MODEL_DIR      = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\esg_macbert_task3_output"
OUTPUT_DIR     = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\predictions\task3"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHUNK_SIZE    = 512
CHUNK_OVERLAP = 50
BATCH_SIZE    = 32

_T3_STR  = {0: "Clear", 1: "Not Clear", 2: "Misleading", 3: "N/A"}
_GT3_MAP = {
    "": 3, "n/a": 3, "3": 3,
    "clear": 0, "0": 0,
    "not clear": 1, "not_clear": 1, "1": 1,
    "misleading": 2, "2": 2,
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
        self.classifier = nn.Linear(config.hidden_size, 4)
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
        return {"logits3": self.classifier(pooled)}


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
        probs = torch.softmax(out["logits3"].cpu(), dim=-1)  # (batch, 4)
        all_probs.append(probs)

    stacked    = torch.cat(all_probs, dim=0)    # (n_chunks, 4)
    mean_probs = stacked.mean(dim=0)            # (4,)
    return int(mean_probs.argmax().item())


def _parse_gt3(raw) -> int | None:
    if raw is None:
        return None
    return _GT3_MAP.get(str(raw).strip().lower())


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_full    = os.path.join(OUTPUT_DIR, "predictions_task3.jsonl")
    out_summary = os.path.join(OUTPUT_DIR, "summary_task3.jsonl")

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
    for item in tqdm(records, desc="Task3 Inference"):
        esg_type  = item.get("ESG_Type", "")
        data      = item.get("data", "")
        image_raw = item.get("extract_image_raw", "")
        text      = f"[CLS] 判斷：以下ESG承諾語義是否明確、無模糊字眼？請評估潛在漂綠風險。類別: {esg_type} | 摘要: {data} | [原文] {image_raw} [SEP]"

        p3  = predict_document(model, tokenizer, text)
        gt3 = _parse_gt3(item.get("task3"))
        results.append({"item": item, "p3": p3, "gt3": gt3})

    with open(out_full, "w", encoding="utf-8") as fout:
        for r in results:
            row = dict(r["item"])
            row["task3_pred"]     = r["p3"]
            row["task3_pred_str"] = _T3_STR[r["p3"]]
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(out_summary, "w", encoding="utf-8") as fout:
        for r in results:
            row = {
                "id":             r["item"].get("id", ""),
                "task3_gt":       r["item"].get("task3"),
                "task3_pred":     r["p3"],
                "task3_pred_str": _T3_STR[r["p3"]],
            }
            if r["gt3"] is not None:
                row["task3_correct"] = (r["p3"] == r["gt3"])
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    total   = len(results)
    has_gt3 = results[0]["gt3"] is not None if results else False

    print(f"\n{'='*60}")
    print(f"  Total samples : {total}")

    if has_gt3:
        y3   = np.array([r["gt3"] for r in results])
        p3   = np.array([r["p3"]  for r in results])
        acc3 = float((p3 == y3).mean())
        f1_macro3 = f1_score(y3, p3, average="macro",  zero_division=0)
        f1_per3   = f1_score(y3, p3, average=None,     zero_division=0, labels=[0, 1, 2, 3])
        pr3       = precision_score(y3, p3, average=None, zero_division=0, labels=[0, 1, 2, 3])
        rc3       = recall_score   (y3, p3, average=None, zero_division=0, labels=[0, 1, 2, 3])

        print(f"\n  ── Task 3 (Clear=0 / Not Clear=1 / Misleading=2 / N/A=3) ──")
        print(f"  Accuracy : {acc3:.4f}")
        print(f"  Macro-F1 : {f1_macro3:.4f}")
        print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>8}")
        for i, name in enumerate(["Clear", "Not Clear", "Misleading", "N/A"]):
            print(f"  {name:<12} {pr3[i]:>10.4f} {rc3[i]:>10.4f} {f1_per3[i]:>8.4f}")

        metrics = {
            "total": total,
            "task3": {
                "accuracy": round(acc3, 4),
                "macro_f1": round(f1_macro3, 4),
                "per_class": {
                    "Clear":      {"precision": round(pr3[0], 4), "recall": round(rc3[0], 4), "f1": round(f1_per3[0], 4)},
                    "Not Clear":  {"precision": round(pr3[1], 4), "recall": round(rc3[1], 4), "f1": round(f1_per3[1], 4)},
                    "Misleading": {"precision": round(pr3[2], 4), "recall": round(rc3[2], 4), "f1": round(f1_per3[2], 4)},
                    "N/A":        {"precision": round(pr3[3], 4), "recall": round(rc3[3], 4), "f1": round(f1_per3[3], 4)},
                },
            },
        }
        out_metrics = os.path.join(OUTPUT_DIR, "metrics_task3.json")
        with open(out_metrics, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"  metrics saved → {out_metrics}")

    print(f"\n{'='*60}")
    print(f"  predictions → {out_full}")
    print(f"  summary     → {out_summary}")


if __name__ == "__main__":
    main()
