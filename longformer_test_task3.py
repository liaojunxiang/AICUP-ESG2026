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
MODEL_DIR      = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\esg_longformer_task3_output"
OUTPUT_DIR     = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\predictions\task3_longformer"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHUNK_SIZE    = 2048
CHUNK_OVERLAP = 256
BATCH_SIZE    = 4

ESG_KEYWORDS: list[str] = [
    "執行", "導入", "計畫", "提升", "推動", "承諾", "持續", "減碳目標"
    "達成", "強化", "擴大", "長期", "完成", "永續報告書", "評估", "審計"
    "公司治理", "SASB", "ESG", "推進", "CO2", "不實", "科學基礎", "建立"
    "職場安全", "監測", "公益", "改善", "落實", "GRI", "採用", "2030"
    "淨零排放", "目標設定", "驗證", "中期", "2050", "降低", "董事會", "溫室氣體"
    "資訊揭露", "節能", "社會責任", "內部控制", "揭露", "透明度", "永續", "再生能源"
    "風力發電", "近期", "認證", "生態保育", "TCFD", "2040", "碳足跡", "在地採購"
    "CSR", "循環經濟", "永續發展", "用電", "實現", "短期", "多元共融", "獨立董事"
    "報告", "今年", "模糊", "污染防治", "綠能", "節水", "碳費", "永續發展目標"
    "2027", "植樹", "投入", "ISO14001", "勞工安全", "弱勢群體", "反貪腐", "節能減碳"
    "2029"
]
NUM_KEYWORDS = len(ESG_KEYWORDS)

_T3_STR  = {0: "Clear", 1: "Not Clear", 2: "Misleading", 3: "N/A"}
_GT3_MAP = {
    "": 3, "n/a": 3, "3": 3,
    "clear": 0, "0": 0,
    "not clear": 1, "not_clear": 1, "1": 1,
    "misleading": 2, "2": 2,
}


def _load_biases(model_dir: str) -> tuple[float, float]:
    cfg_path = os.path.join(model_dir, "threshold_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        nc = float(cfg.get("not_clear_bias",  0.0))
        ml = float(cfg.get("misleading_bias", 0.0))
        print(f"[Config] not_clear_bias={nc:.4f}  misleading_bias={ml:.4f}")
        return nc, ml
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
            nn.Linear(hidden, 4),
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
        return {"logits3": self.classifier(pooled)}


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
    nc_bias: float = 0.0,
    ml_bias: float = 0.0,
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
        probs = torch.softmax(out["logits3"].cpu(), dim=-1)
        all_probs.append(probs)

    stacked    = torch.cat(all_probs, dim=0)
    mean_probs = stacked.mean(dim=0).numpy()
    mean_probs[1] += nc_bias
    mean_probs[2] += ml_bias
    return int(mean_probs.argmax()), mean_probs


def _parse_gt3(raw) -> int | None:
    if raw is None:
        return None
    return _GT3_MAP.get(str(raw).strip().lower())


def _build_text(esg_type: str, data: str, image_raw: str) -> str:
    return (
        f"任務：判斷ESG承諾語義清晰度與漂綠風險。"
        f"Clear=有明確ESG承諾且含具體數字或年份或比例目標；"
        f"Not Clear=有ESG承諾但語義模糊缺乏量化指標；"
        f"Misleading=ESG陳述有誇大或誤導有漂綠疑慮；"
        f"N/A=非ESG承諾僅為一般業務或財務或背景描述。"
        f"[原文] {image_raw} | 摘要: {data} | 類別: {esg_type}"
    )


def _print_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    labels = [0, 1, 2, 3]
    names  = ["Clear", "NotClear", "Misleading", "N/A"]
    cm     = confusion_matrix(y_true, y_pred, labels=labels)
    header = f"  {'':>12}" + "".join(f"{n:>12}" for n in names)
    print(f"\n  Confusion Matrix (rows=GT, cols=Pred):")
    print(header)
    for i, name in enumerate(names):
        row = f"  {name:>12}" + "".join(f"{cm[i, j]:>12}" for j in range(len(names)))
        print(row)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_full    = os.path.join(OUTPUT_DIR, "predictions_task3.jsonl")
    out_summary = os.path.join(OUTPUT_DIR, "summary_task3.jsonl")

    nc_bias, ml_bias = _load_biases(MODEL_DIR)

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
    for item in tqdm(records, desc="Task3 Inference"):
        text = _build_text(
            item.get("ESG_Type", ""),
            item.get("data", ""),
            item.get("extract_image_raw", ""),
        )
        p3, probs = predict_document(
            model, tokenizer, kw_token_ids, text, nc_bias=nc_bias, ml_bias=ml_bias
        )
        gt3 = _parse_gt3(item.get("task3"))
        results.append({"item": item, "p3": p3, "gt3": gt3, "probs": probs.tolist()})

    with open(out_full, "w", encoding="utf-8") as fout:
        for r in results:
            row = dict(r["item"])
            row["task3_pred"]     = r["p3"]
            row["task3_pred_str"] = _T3_STR[r["p3"]]
            row["task3_probs"]    = [round(x, 4) for x in r["probs"]]
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(out_summary, "w", encoding="utf-8") as fout:
        for r in results:
            row = {
                "id":             r["item"].get("id", ""),
                "task3_gt":       r["item"].get("task3"),
                "task3_pred":     r["p3"],
                "task3_pred_str": _T3_STR[r["p3"]],
                "task3_probs":    [round(x, 4) for x in r["probs"]],
            }
            if r["gt3"] is not None:
                row["task3_correct"] = (r["p3"] == r["gt3"])
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    total   = len(results)
    has_gt3 = bool(results) and results[0]["gt3"] is not None

    print(f"\n{'='*60}")
    print(f"  Total samples : {total}")

    pred_counts = np.bincount([r["p3"] for r in results], minlength=4)
    print(f"\n  Prediction distribution:")
    for i, name in enumerate(["Clear", "Not Clear", "Misleading", "N/A"]):
        print(f"    {name:<12}: {pred_counts[i]:>4}  ({pred_counts[i]/total*100:.1f}%)")

    if has_gt3:
        y3   = np.array([r["gt3"] for r in results])
        p3   = np.array([r["p3"]  for r in results])
        acc3      = float((p3 == y3).mean())
        f1_macro3 = f1_score(y3, p3, average="macro",  zero_division=0)
        f1_per3   = f1_score(y3, p3, average=None,     zero_division=0, labels=[0, 1, 2, 3])
        pr3       = precision_score(y3, p3, average=None, zero_division=0, labels=[0, 1, 2, 3])
        rc3       = recall_score   (y3, p3, average=None, zero_division=0, labels=[0, 1, 2, 3])

        gt_counts = np.bincount(y3.astype(int), minlength=4)
        print(f"\n  Ground Truth distribution:")
        for i, name in enumerate(["Clear", "Not Clear", "Misleading", "N/A"]):
            print(f"    {name:<12}: {gt_counts[i]:>4}  ({gt_counts[i]/total*100:.1f}%)")

        print(f"\n  ── Task 3 (Clear=0 / Not Clear=1 / Misleading=2 / N/A=3) ──")
        print(f"  Accuracy : {acc3:.4f}")
        print(f"  Macro-F1 : {f1_macro3:.4f}")
        print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>8}")
        for i, name in enumerate(["Clear", "Not Clear", "Misleading", "N/A"]):
            print(f"  {name:<12} {pr3[i]:>10.4f} {rc3[i]:>10.4f} {f1_per3[i]:>8.4f}")

        _print_confusion_matrix(y3, p3)

        metrics = {
            "total": total,
            "not_clear_bias": nc_bias,
            "misleading_bias": ml_bias,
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
        print(f"\n  metrics saved → {out_metrics}")

    print(f"\n{'='*60}")
    print(f"  predictions → {out_full}")
    print(f"  summary     → {out_summary}")


if __name__ == "__main__":
    main()
