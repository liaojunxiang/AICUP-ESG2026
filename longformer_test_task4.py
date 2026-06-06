import json
import os
import numpy as np
import torch
import torch.nn as nn
from transformers import LongformerTokenizer, LongformerConfig, LongformerPreTrainedModel, LongformerModel
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from tqdm import tqdm

os.environ.setdefault("HF_HUB_DISABLE_DISCUSSIONS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TEST_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\test.jsonl"
MODEL_DIR      = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\esg_longformer_task4_output"
OUTPUT_DIR     = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\predictions\task4_longformer"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHUNK_SIZE    = 2048
CHUNK_OVERLAP = 256
BATCH_SIZE    = 4

ESG_KEYWORDS: list[str] = [
    "2030", "2050", "持續", "淨零排放", "2025", "減碳目標", "達成", "推動"
    "承諾", "實現", "導入", "預計", "提升", "基準年", "再生能源", "溫室氣體"
    "科學基礎", "落實", "強化", "長期", "2040", "執行", "完成", "2026"
    "碳中和", "計畫", "採用", "多元共融", "降低", "節能", "目標設定", "改善"
    "推進", "2027", "GRI", "永續報告書", "永續發展", "建立", "用電", "CO2"
    "2029", "2028", "近期", "不實", "減少", "ESG", "綠能", "太陽能"
    "節水", "監測", "已完成", "永續", "揭露", "碳費", "碳排放量", "生態保育"
    "投入", "誤導", "永續發展目標", "將於", "短期", "包容性", "具體目標", "SASB"
    "CDP", "2035", "在地採購", "節能減碳", "獨立董事", "認證", "擴大", "公司治理"
    "評估", "GHG", "推廣", "第三方驗證", "報告", "2045", "TCFD", "董事會"
    "綠化", "旨在", "人權保障", "風險管理", "弱勢群體", "員工福利", "SDGs", "性別平等"
    "供應鏈管理", "廢棄物管理", "反貪腐", "氣候變遷", "2031", "職場安全", "公益", "內部控制"
    "合規", "氣候風險", "增加", "植樹", "甲烷", "碳交易", "ISO14001", "職業健康"
    "查核", "透明度", "能源效率", "碳足跡", "空氣品質", "循環經濟", "員工培訓", "薪酬委員會"
    "驗證", "中期", "模糊", "本年度", "目前"
]
NUM_KEYWORDS = len(ESG_KEYWORDS)

_T4_STR  = {0: "Already", 1: "Within 2 years", 2: "Between 2 and 5 years", 3: "More than 5 years", 4: "N/A"}
_GT4_MAP = {
    "": 4, "n/a": 4, "4": 4,
    "already": 0, "0": 0,
    "within 2 years": 1, "within_2_years": 1, "within2years": 1, "1": 1,
    "between 2 and 5 years": 2, "between_2_and_5_years": 2, "2-5 years": 2, "between2and5years": 2, "2": 2,
    "more than 5 years": 3, "more_than_5_years": 3, "morethan5years": 3, "3": 3,
}


def _load_biases(model_dir: str) -> tuple[float, float]:
    cfg_path = os.path.join(model_dir, "threshold_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        w2y = float(cfg.get("within2y_bias", 0.0))
        na  = float(cfg.get("na_bias",       0.0))
        print(f"[Config] within2y_bias={w2y:.4f}  na_bias={na:.4f}")
        return w2y, na
    print("[Config] No threshold_config.json found, biases = 0.0")
    return 0.0, 0.0


class ESGModel(LongformerPreTrainedModel):
    _tied_weights_keys: list[str] = []

    @property
    def all_tied_weights_keys(self) -> dict:
        return {}

    def tie_weights(self, **_) -> None:
        return

    def __init__(self, config: LongformerConfig):
        super().__init__(config)
        self.longformer   = LongformerModel(config, add_pooling_layer=False)
        self.keyword_proj = nn.Linear(NUM_KEYWORDS, config.hidden_size)
        self.dropout      = nn.Dropout(0.2)
        hidden = config.hidden_size
        self.classifier   = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 5),
        )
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
        cls_vec  = outputs.last_hidden_state[:, 0]
        mean_vec = self._mean_pool(outputs.last_hidden_state, attention_mask)

        if keyword_feat is not None:
            gate    = torch.sigmoid(self.keyword_proj(keyword_feat))
            cls_vec = cls_vec * gate

        pooled = self.dropout(torch.cat([cls_vec, mean_vec], dim=-1))
        return {"logits4": self.classifier(pooled)}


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
    w2y_bias: float = 0.0,
    na_bias: float  = 0.0,
) -> tuple[int, np.ndarray]:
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
        probs = torch.softmax(out["logits4"].cpu(), dim=-1)
        all_probs.append(probs)

    stacked    = torch.cat(all_probs, dim=0)
    mean_probs = stacked.mean(dim=0).numpy()
    mean_probs[1] += w2y_bias
    mean_probs[4] += na_bias
    return int(mean_probs.argmax()), mean_probs


def _parse_gt4(raw) -> int | None:
    if raw is None:
        return None
    return _GT4_MAP.get(str(raw).strip().lower())


def _build_text(esg_type: str, data: str, image_raw: str) -> str:
    return (
        f"任務：判斷ESG承諾的預期完成時間。"
        f"Already=已完成或已實施或現況描述；"
        f"Within2y=2025或2026年等近兩年內計畫；"
        f"2to5y=2027至2029年等中期計畫；"
        f"5yplus=2030年及以後的長期目標；"
        f"N/A=無明確時間承諾或非ESG承諾。"
        f"[原文] {image_raw} | 摘要: {data} | 類別: {esg_type}"
    )


def _print_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    labels = [0, 1, 2, 3, 4]
    names  = ["Already", "Within2y", "2-5y", "5y+", "N/A"]
    cm     = confusion_matrix(y_true, y_pred, labels=labels)
    header = f"  {'':>10}" + "".join(f"{n:>10}" for n in names)
    print(f"\n  Confusion Matrix (rows=GT, cols=Pred):")
    print(header)
    for i, name in enumerate(names):
        row = f"  {name:>10}" + "".join(f"{cm[i, j]:>10}" for j in range(len(names)))
        print(row)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_full    = os.path.join(OUTPUT_DIR, "predictions_task4.jsonl")
    out_summary = os.path.join(OUTPUT_DIR, "summary_task4.jsonl")

    w2y_bias, na_bias = _load_biases(MODEL_DIR)

    tokenizer    = LongformerTokenizer.from_pretrained(MODEL_DIR)
    config       = LongformerConfig.from_pretrained(MODEL_DIR)
    model        = ESGModel.from_pretrained(MODEL_DIR, config=config).to(DEVICE).eval()
    kw_token_ids = _build_kw_token_ids(tokenizer)

    records = []
    with open(TEST_FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    results = []
    for item in tqdm(records, desc="Task4 Inference"):
        text = _build_text(
            item.get("ESG_Type", ""),
            item.get("data", ""),
            item.get("extract_image_raw", ""),
        )
        p4, probs = predict_document(
            model, tokenizer, kw_token_ids, text, w2y_bias=w2y_bias, na_bias=na_bias
        )
        gt4 = _parse_gt4(item.get("task4"))
        results.append({"item": item, "p4": p4, "gt4": gt4, "probs": probs.tolist()})

    with open(out_full, "w", encoding="utf-8") as fout:
        for r in results:
            row = dict(r["item"])
            row["task4_pred"]     = r["p4"]
            row["task4_pred_str"] = _T4_STR[r["p4"]]
            row["task4_probs"]    = [round(x, 4) for x in r["probs"]]
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(out_summary, "w", encoding="utf-8") as fout:
        for r in results:
            row = {
                "id":             r["item"].get("id", ""),
                "task4_gt":       r["item"].get("task4"),
                "task4_pred":     r["p4"],
                "task4_pred_str": _T4_STR[r["p4"]],
                "task4_probs":    [round(x, 4) for x in r["probs"]],
            }
            if r["gt4"] is not None:
                row["task4_correct"] = (r["p4"] == r["gt4"])
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    total   = len(results)
    has_gt4 = bool(results) and results[0]["gt4"] is not None

    print(f"\n{'='*60}")
    print(f"  Total samples : {total}")

    pred_counts = np.bincount([r["p4"] for r in results], minlength=5)
    print(f"\n  Prediction distribution:")
    for i, name in enumerate(["Already", "Within 2 years", "Between 2-5 years", "More than 5 years", "N/A"]):
        print(f"    {name:<22}: {pred_counts[i]:>4}  ({pred_counts[i]/total*100:.1f}%)")

    if has_gt4:
        y4   = np.array([r["gt4"] for r in results])
        p4   = np.array([r["p4"]  for r in results])
        acc4      = float((p4 == y4).mean())
        f1_macro4 = f1_score(y4, p4, average="macro",  zero_division=0)
        f1_per4   = f1_score(y4, p4, average=None,     zero_division=0, labels=[0, 1, 2, 3, 4])
        pr4       = precision_score(y4, p4, average=None, zero_division=0, labels=[0, 1, 2, 3, 4])
        rc4       = recall_score   (y4, p4, average=None, zero_division=0, labels=[0, 1, 2, 3, 4])

        gt_counts = np.bincount(y4.astype(int), minlength=5)
        print(f"\n  Ground Truth distribution:")
        for i, name in enumerate(["Already", "Within 2 years", "Between 2-5 years", "More than 5 years", "N/A"]):
            print(f"    {name:<22}: {gt_counts[i]:>4}  ({gt_counts[i]/total*100:.1f}%)")

        print(f"\n  ── Task 4 (Already=0 / Within2y=1 / 2-5y=2 / 5y+=3 / N/A=4) ──")
        print(f"  Accuracy : {acc4:.4f}")
        print(f"  Macro-F1 : {f1_macro4:.4f}")
        print(f"  {'Class':<24} {'Precision':>10} {'Recall':>10} {'F1':>8}")
        for i, name in enumerate(["Already", "Within 2 years", "Between 2-5 years", "More than 5 years", "N/A"]):
            print(f"  {name:<24} {pr4[i]:>10.4f} {rc4[i]:>10.4f} {f1_per4[i]:>8.4f}")

        _print_confusion_matrix(y4, p4)

        metrics = {
            "total": total,
            "within2y_bias": w2y_bias,
            "na_bias": na_bias,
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
        print(f"\n  metrics saved → {out_metrics}")

    print(f"\n{'='*60}")
    print(f"  predictions → {out_full}")
    print(f"  summary     → {out_summary}")


if __name__ == "__main__":
    main()
