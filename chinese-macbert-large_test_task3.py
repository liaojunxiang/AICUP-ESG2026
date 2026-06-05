import json
import os
import numpy as np
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertConfig, BertPreTrainedModel, BertModel
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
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


def _load_biases(model_dir: str) -> tuple[float, float]:
    """Returns (not_clear_bias, misleading_bias)."""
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


class ESGModel(BertPreTrainedModel):
    """CLS + mean pool 雙特徵拼接 + 2 層 MLP classifier（與 train 保持一致）"""
    _tied_weights_keys: list[str] = []

    @property
    def all_tied_weights_keys(self) -> dict:
        return {}

    def tie_weights(self, **_) -> None:
        return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert    = BertModel(config)
        self.dropout = nn.Dropout(0.2)
        hidden = config.hidden_size
        self.classifier = nn.Sequential(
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

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **_):
        outputs  = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_vec  = outputs.last_hidden_state[:, 0]
        mean_vec = self._mean_pool(outputs.last_hidden_state, attention_mask)
        pooled   = self.dropout(torch.cat([cls_vec, mean_vec], dim=-1))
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
    nc_bias: float = 0.0,
    ml_bias: float = 0.0,
) -> tuple[int, np.ndarray]:
    """Returns (predicted_label, mean_probs_array)."""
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
        probs = torch.softmax(out["logits3"].cpu(), dim=-1)
        all_probs.append(probs)

    stacked    = torch.cat(all_probs, dim=0)     # (n_chunks, 4)
    mean_probs = stacked.mean(dim=0).numpy()     # (4,)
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
        text = _build_text(
            item.get("ESG_Type", ""),
            item.get("data", ""),
            item.get("extract_image_raw", ""),
        )
        p3, probs = predict_document(model, tokenizer, text, nc_bias=nc_bias, ml_bias=ml_bias)
        gt3       = _parse_gt3(item.get("task3"))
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

    # 預測分布統計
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
