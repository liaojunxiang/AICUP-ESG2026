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
MODEL_DIR      = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\esg_longformer_task2_output"
OUTPUT_DIR     = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\predictions\task2_longformer"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHUNK_SIZE    = 2048
CHUNK_OVERLAP = 256
BATCH_SIZE    = 4

ESG_KEYWORDS: list[str] = [
    "持續", "推動", "導入", "承諾", "提升", "實現", "執行", "落實"
    "計畫", "強化", "達成", "減碳目標", "投入", "完成", "預計", "長期"
    "2030", "改善", "淨零排放", "永續報告書", "不實", "GRI", "2050", "建立"
    "多元共融", "再生能源", "降低", "已完成", "節能", "科學基礎", "職場安全", "永續發展"
    "推進", "具體目標", "節水", "擴大", "減少", "監測", "評估", "揭露"
    "永續", "公益", "綠能", "採用", "人權保障", "SASB", "旨在", "2028"
    "CO2", "目標設定", "2027", "獨立董事", "基準年", "循環經濟", "永續發展目標", "反貪腐"
    "近期", "GHG", "推廣", "在地採購", "用電", "SDGs", "認證", "2029"
    "空氣品質", "驗證", "碳足跡", "查核", "甲烷", "2026", "太陽能", "植樹"
    "污染防治", "內部控制", "模糊", "ESG", "2040", "員工培訓", "綠化", "碳費"
    "包容性", "生態保育", "增加"
]
NUM_KEYWORDS = len(ESG_KEYWORDS)

_T2_STR  = {0: "N/A", 1: "No", 2: "Yes"}
_GT2_MAP = {"": 0, "n/a": 0, "0": 0, "no": 1, "1": 1, "yes": 2, "2": 2}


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
        self.classifier   = nn.Linear(config.hidden_size * 2, 3)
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
        return {"logits2": logits}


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
    t_no: float = 0.20,
    t_na: float = 0.28,
) -> int:
    keyword_feat = torch.tensor(
        [1.0 if kw in text else 0.0 for kw in ESG_KEYWORDS], dtype=torch.float
    )
    chunks = sliding_window(text, tokenizer, kw_token_ids, keyword_feat)

    all_probs = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i: i + BATCH_SIZE]
        inp = {
            k: torch.stack([c[k] for c in batch]).to(DEVICE)
            for k in ("input_ids", "attention_mask", "global_attention_mask", "keyword_feat")
        }
        with torch.no_grad():
            out = model(**inp)
        probs = torch.softmax(out["logits2"].cpu(), dim=-1)
        all_probs.append(probs)

    stacked = torch.cat(all_probs, dim=0)
    p       = stacked.mean(dim=0).numpy()   # (3,)
    if p[1] >= t_no:
        return 1
    if p[0] >= t_na:
        return 0
    return 2


def _parse_gt2(raw) -> int | None:
    return _GT2_MAP.get(str(raw).strip().lower()) if raw is not None else None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_full    = os.path.join(OUTPUT_DIR, "predictions_task2.jsonl")
    out_summary = os.path.join(OUTPUT_DIR, "summary_task2.jsonl")

    tokenizer    = LongformerTokenizer.from_pretrained(MODEL_DIR)
    config       = LongformerConfig.from_pretrained(MODEL_DIR)
    model        = ESGModel.from_pretrained(MODEL_DIR, config=config).to(DEVICE).eval()
    kw_token_ids = _build_kw_token_ids(tokenizer)

    metrics_path = os.path.join(MODEL_DIR, "final_metrics.json")
    t_no, t_na = 0.20, 0.28
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as _f:
            _m = json.load(_f)
        t_no = _m.get("threshold_no", t_no)
        t_na = _m.get("threshold_na", t_na)
    print(f"[Threshold] t_no={t_no:.2f}  t_na={t_na:.2f}")

    records = []
    with open(TEST_FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    results = []
    for item in tqdm(records, desc="Task2 Inference"):
        esg_type  = item.get("ESG_Type", "")
        data      = item.get("data", "")
        image_raw = item.get("extract_image_raw", "")
        text      = (
            f"判斷：以下ESG承諾是否附有具體執行計畫或支持佐證？"
            f"原文: {image_raw} 摘要: {data} 類別: {esg_type}"
        )

        p2  = predict_document(model, tokenizer, kw_token_ids, text, t_no=t_no, t_na=t_na)
        gt2 = _parse_gt2(item.get("task2"))
        results.append({"item": item, "p2": p2, "gt2": gt2})

    with open(out_full, "w", encoding="utf-8") as fout:
        for r in results:
            row = dict(r["item"])
            row["task2_pred"]     = r["p2"]
            row["task2_pred_str"] = _T2_STR[r["p2"]]
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(out_summary, "w", encoding="utf-8") as fout:
        for r in results:
            row = {
                "id":             r["item"].get("id", ""),
                "task2_gt":       r["item"].get("task2"),
                "task2_pred":     r["p2"],
                "task2_pred_str": _T2_STR[r["p2"]],
            }
            if r["gt2"] is not None:
                row["task2_correct"] = (r["p2"] == r["gt2"])
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    total   = len(results)
    has_gt2 = results[0]["gt2"] is not None if results else False

    print(f"\n{'='*60}")
    print(f"  Total samples : {total}")

    if has_gt2:
        y2   = np.array([r["gt2"] for r in results])
        p2   = np.array([r["p2"]  for r in results])
        acc2      = float((p2 == y2).mean())
        f1_macro2 = f1_score(y2, p2, average="macro",  zero_division=0)
        f1_per2   = f1_score(y2, p2, average=None,     zero_division=0, labels=[0, 1, 2])
        pr2       = precision_score(y2, p2, average=None, zero_division=0, labels=[0, 1, 2])
        rc2       = recall_score   (y2, p2, average=None, zero_division=0, labels=[0, 1, 2])

        print(f"\n  ── Task 2 (N/A=0 / No=1 / Yes=2) ──")
        print(f"  Accuracy : {acc2:.4f}")
        print(f"  Macro-F1 : {f1_macro2:.4f}")
        print(f"  {'Class':<8} {'Precision':>10} {'Recall':>10} {'F1':>8}")
        for i, name in enumerate(["N/A", "No", "Yes"]):
            print(f"  {name:<8} {pr2[i]:>10.4f} {rc2[i]:>10.4f} {f1_per2[i]:>8.4f}")

        metrics = {
            "total": total,
            "task2": {
                "accuracy": round(acc2, 4),
                "macro_f1": round(f1_macro2, 4),
                "per_class": {
                    "N/A": {"precision": round(pr2[0], 4), "recall": round(rc2[0], 4), "f1": round(f1_per2[0], 4)},
                    "No":  {"precision": round(pr2[1], 4), "recall": round(rc2[1], 4), "f1": round(f1_per2[1], 4)},
                    "Yes": {"precision": round(pr2[2], 4), "recall": round(rc2[2], 4), "f1": round(f1_per2[2], 4)},
                },
            },
        }
        out_metrics = os.path.join(OUTPUT_DIR, "metrics_task2.json")
        with open(out_metrics, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"  metrics saved → {out_metrics}")

    print(f"\n{'='*60}")
    print(f"  predictions → {out_full}")
    print(f"  summary     → {out_summary}")


if __name__ == "__main__":
    main()
