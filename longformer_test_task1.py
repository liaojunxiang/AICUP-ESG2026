import json
import os
import numpy as np
import torch
import torch.nn as nn
from transformers import LongformerTokenizer, LongformerConfig, LongformerPreTrainedModel, LongformerModel
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm

os.environ.setdefault("HF_HUB_DISABLE_DISCUSSIONS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TEST_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\test.jsonl"
MODEL_DIR      = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\esg_longformer_task1_output"
OUTPUT_DIR     = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\predictions\task1_longformer"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHUNK_SIZE    = 2048
CHUNK_OVERLAP = 256
BATCH_SIZE    = 4   # Longformer seq=2048 needs smaller batches

ESG_KEYWORDS: list[str] = [
    "持續", "推動", "導入", "承諾", "提升", "落實", "強化", "實現"
    "達成", "執行", "減碳目標", "完成", "計畫", "2030", "改善", "淨零排放"
    "長期", "永續報告書", "不實", "GRI", "2050", "預計", "建立", "多元共融"
    "再生能源", "降低", "節能", "科學基礎", "節水", "已完成", "具體目標", "推進"
    "減少", "綠能", "揭露", "投入", "SASB", "旨在", "2028", "擴大"
    "2027", "基準年", "獨立董事", "反貪腐", "永續發展目標", "採用", "人權保障", "監測"
    "推廣", "永續發展", "在地採購", "2029", "認證", "查核", "評估", "目標設定"
    "甲烷", "模糊", "ESG", "碳足跡", "員工培訓", "內部控制", "太陽能"
]
NUM_KEYWORDS = len(ESG_KEYWORDS)


class ESGModel(LongformerPreTrainedModel):
    _tied_weights_keys: list[str] = []

    @property
    def all_tied_weights_keys(self) -> dict:
        return {}

    def tie_weights(self, **kwargs) -> None:
        return

    def __init__(self, config: LongformerConfig):
        super().__init__(config)
        self.longformer   = LongformerModel(config, add_pooling_layer=False)
        self.keyword_proj = nn.Linear(NUM_KEYWORDS, config.hidden_size)
        self.dropout_low  = nn.Dropout(0.1)
        self.dropout_high = nn.Dropout(0.3)
        self.classifier   = nn.Linear(config.hidden_size * 2, 2)
        self.init_weights()

    @staticmethod
    def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        expanded = mask.unsqueeze(-1).float()
        return (hidden * expanded).sum(1) / expanded.sum(1).clamp(min=1e-9)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        global_attention_mask=None,
        keyword_feat=None,
        **_,
    ):
        outputs  = self.longformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
        )
        cls_rep  = outputs.last_hidden_state[:, 0, :]
        mean_rep = self._mean_pool(outputs.last_hidden_state, attention_mask)

        if keyword_feat is not None:
            gate    = torch.sigmoid(self.keyword_proj(keyword_feat))
            cls_rep = cls_rep * gate

        pooled = torch.cat([cls_rep, mean_rep], dim=-1)
        logits = (self.classifier(self.dropout_low(pooled)) +
                  self.classifier(self.dropout_high(pooled))) / 2.0
        return {"logits1": logits}


def _build_kw_token_ids(tokenizer: LongformerTokenizer) -> set[int]:
    ids: set[int] = set()
    for kw in ESG_KEYWORDS:
        ids.update(tokenizer.encode(kw, add_special_tokens=False))
    return ids


def sliding_window(
    text: str,
    tokenizer: LongformerTokenizer,
    kw_token_ids: set[int],
    keyword_feat: torch.Tensor,
) -> list[dict]:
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

        global_attn    = [0] * CHUNK_SIZE
        global_attn[0] = 1
        for i in range(1, seq_len - 1):
            if raw_ids[i] in kw_token_ids:
                global_attn[i] = 1

        chunks.append({
            "input_ids":             torch.tensor(raw_ids + [pad_id] * pad_len, dtype=torch.long),
            "attention_mask":        torch.tensor([1] * seq_len + [0] * pad_len, dtype=torch.long),
            "global_attention_mask": torch.tensor(global_attn,                   dtype=torch.long),
            "keyword_feat":          keyword_feat,
        })

        if pos + content_len >= len(token_ids):
            break
        pos += stride

    return chunks


def predict_document(
    model: ESGModel,
    tokenizer: LongformerTokenizer,
    kw_token_ids: set[int],
    text: str,
    threshold: float,
) -> int:
    keyword_feat = torch.tensor(
        [1.0 if kw in text else 0.0 for kw in ESG_KEYWORDS], dtype=torch.float
    )
    chunks = sliding_window(text, tokenizer, kw_token_ids, keyword_feat)

    all_logits = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i: i + BATCH_SIZE]
        inp = {
            k: torch.stack([c[k] for c in batch]).to(DEVICE)
            for k in ("input_ids", "attention_mask", "global_attention_mask", "keyword_feat")
        }
        with torch.no_grad():
            out = model(**inp)
        all_logits.append(out["logits1"].cpu())

    stacked  = torch.cat(all_logits, dim=0)
    probs    = torch.softmax(stacked, dim=-1)
    prob_yes = probs[:, 1].mean().item()
    return 1 if prob_yes >= threshold else 0


_T1_STR  = {0: "No",  1: "Yes"}
_GT1_MAP = {"": 0, "no": 0, "0": 0, "yes": 1, "1": 1}

def _parse_gt1(raw) -> int | None:
    return _GT1_MAP.get(str(raw).strip().lower()) if raw is not None else None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_full    = os.path.join(OUTPUT_DIR, "predictions_task1.jsonl")
    out_summary = os.path.join(OUTPUT_DIR, "summary_task1.jsonl")

    tokenizer    = LongformerTokenizer.from_pretrained(MODEL_DIR)
    config       = LongformerConfig.from_pretrained(MODEL_DIR)
    model        = ESGModel.from_pretrained(MODEL_DIR, config=config).to(DEVICE).eval()
    kw_token_ids = _build_kw_token_ids(tokenizer)

    threshold_path = os.path.join(MODEL_DIR, "best_threshold.json")
    if os.path.exists(threshold_path):
        with open(threshold_path, encoding="utf-8") as f:
            threshold = json.load(f)["task1_threshold"]
        print(f"Loaded Task 1 threshold: {threshold}")
    else:
        threshold = 0.5
        print("best_threshold.json not found — using default 0.5")

    records = []
    with open(TEST_FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    results = []
    for item in tqdm(records, desc="Task1 Inference"):
        esg_type  = item.get("ESG_Type", "")
        data      = item.get("data", "")
        image_raw = item.get("extract_image_raw", "")
        text      = (
            f"判斷：以下ESG文字是否包含具體承諾？"
            f"原文: {image_raw} 摘要: {data} 類別: {esg_type}"
        )

        p1  = predict_document(model, tokenizer, kw_token_ids, text, threshold)
        gt1 = _parse_gt1(item.get("task1"))
        results.append({"item": item, "p1": p1, "gt1": gt1})

    with open(out_full, "w", encoding="utf-8") as fout:
        for r in results:
            row = dict(r["item"])
            row["task1_pred"]     = r["p1"]
            row["task1_pred_str"] = _T1_STR[r["p1"]]
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(out_summary, "w", encoding="utf-8") as fout:
        for r in results:
            row = {
                "id":             r["item"].get("id", ""),
                "task1_gt":       r["item"].get("task1"),
                "task1_pred":     r["p1"],
                "task1_pred_str": _T1_STR[r["p1"]],
            }
            if r["gt1"] is not None:
                row["task1_correct"] = (r["p1"] == r["gt1"])
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    total   = len(results)
    has_gt1 = results[0]["gt1"] is not None if results else False

    print(f"\n{'='*60}")
    print(f"  Total samples : {total}")

    if has_gt1:
        y1   = np.array([r["gt1"] for r in results])
        p1   = np.array([r["p1"]  for r in results])
        acc1 = float((p1 == y1).mean())
        f1_macro1 = f1_score(y1, p1, average="macro",  zero_division=0)
        f1_per1   = f1_score(y1, p1, average=None,     zero_division=0, labels=[0, 1])
        pr1       = precision_score(y1, p1, average=None, zero_division=0, labels=[0, 1])
        rc1       = recall_score   (y1, p1, average=None, zero_division=0, labels=[0, 1])

        print(f"\n  ── Task 1 (No=0 / Yes=1) ──")
        print(f"  Accuracy : {acc1:.4f}")
        print(f"  Macro-F1 : {f1_macro1:.4f}")
        print(f"  {'Class':<8} {'Precision':>10} {'Recall':>10} {'F1':>8}")
        for i, name in enumerate(["No", "Yes"]):
            print(f"  {name:<8} {pr1[i]:>10.4f} {rc1[i]:>10.4f} {f1_per1[i]:>8.4f}")

        metrics = {
            "total": total,
            "task1": {
                "accuracy": round(acc1, 4),
                "macro_f1": round(f1_macro1, 4),
                "per_class": {
                    "No":  {"precision": round(pr1[0], 4), "recall": round(rc1[0], 4), "f1": round(f1_per1[0], 4)},
                    "Yes": {"precision": round(pr1[1], 4), "recall": round(rc1[1], 4), "f1": round(f1_per1[1], 4)},
                },
            },
        }
        out_metrics = os.path.join(OUTPUT_DIR, "metrics_task1.json")
        with open(out_metrics, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"  metrics saved → {out_metrics}")

    print(f"\n{'='*60}")
    print(f"  predictions → {out_full}")
    print(f"  summary     → {out_summary}")


if __name__ == "__main__":
    main()
