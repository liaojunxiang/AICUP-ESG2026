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
CHUNK_OVERLAP = 96
BATCH_SIZE    = 32

_T3_STR  = {0: "Clear", 1: "Not Clear", 2: "Misleading", 3: "N/A"}
_GT3_MAP = {
    "": 3, "n/a": 3, "3": 3,
    "clear": 0, "0": 0,
    "not clear": 1, "not_clear": 1, "1": 1,
    "misleading": 2, "2": 2,
}


def _load_threshold_config(model_dir: str) -> tuple[float, float, float, str]:
    """Returns (t_ml, t_nc, t_na, pool_strategy)."""
    cfg_path = os.path.join(model_dir, "threshold_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        t_ml     = float(cfg.get("t_ml",          0.25))
        t_nc     = float(cfg.get("t_nc",          0.25))
        t_na     = float(cfg.get("t_na",          0.25))
        strategy = str(cfg.get("pool_strategy",  "mean"))
        print(f"[Config] pool={strategy}  t_ml={t_ml:.2f}  t_nc={t_nc:.2f}  t_na={t_na:.2f}")
        return t_ml, t_nc, t_na, strategy
    print("[Config] No threshold_config.json found — using defaults")
    return 0.25, 0.25, 0.25, "mean"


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


def _max_pool_doc(chunk_probs: np.ndarray) -> np.ndarray:
    pooled = chunk_probs.max(axis=0)
    return pooled / pooled.sum()


def _topk_mean_pool(chunk_probs: np.ndarray, k: int = 2) -> np.ndarray:
    k = min(k, len(chunk_probs))
    scores = np.array([
        np.sort(chunk_probs[:, c])[-k:].mean()
        for c in range(chunk_probs.shape[1])
    ])
    return scores / scores.sum()


_POOL_FN = {
    "mean":      lambda c: c.mean(axis=0),
    "max":       _max_pool_doc,
    "top2_mean": lambda c: _topk_mean_pool(c, k=2),
}


def _apply_task3_rule(p: np.ndarray, t_ml: float, t_nc: float, t_na: float) -> int:
    if p[2] >= t_ml:
        return 2
    if p[1] >= t_nc:
        return 1
    if p[3] >= t_na:
        return 3
    return int(np.argmax(p))


def sliding_window_with_prefix(
    prefix: str,
    body: str,
    tokenizer: BertTokenizer,
) -> list[dict]:
    cls_id     = tokenizer.cls_token_id
    sep_id     = tokenizer.sep_token_id
    pad_id     = tokenizer.pad_token_id
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    body_ids   = tokenizer.encode(body,   add_special_tokens=False)

    content_len = CHUNK_SIZE - 2
    body_len    = content_len - len(prefix_ids)

    if body_len < 64:
        prefix_ids = prefix_ids[: content_len - 64]
        body_len   = 64

    stride = max(1, body_len - CHUNK_OVERLAP)
    chunks, pos = [], 0
    while True:
        segment = prefix_ids + body_ids[pos: pos + body_len]
        raw_ids = [cls_id] + segment + [sep_id]
        seq_len = len(raw_ids)
        pad_len = CHUNK_SIZE - seq_len
        chunks.append({
            "input_ids":      torch.tensor(raw_ids + [pad_id] * pad_len, dtype=torch.long),
            "attention_mask": torch.tensor([1] * seq_len + [0] * pad_len, dtype=torch.long),
            "token_type_ids": torch.zeros(CHUNK_SIZE, dtype=torch.long),
        })
        if pos + body_len >= len(body_ids):
            break
        pos += stride
    return chunks


def _build_prefix(esg_type: str, data: str) -> str:
    return (
        "任務：判斷 ESG 陳述屬於 Clear、Not Clear、Misleading 或 N/A。"
        "Clear=有明確 ESG 承諾，且包含具體數字、年份、比例、目標、完成狀態、認證或查核。"
        "Not Clear=有 ESG 承諾，但只有願景、方向、持續推動、強化、提升等模糊描述，缺少量化指標或具體佐證。"
        "Misleading=ESG 陳述可能誇大、宣稱不實、缺乏依據、與事實矛盾，或有漂綠疑慮。"
        "N/A=不是 ESG 承諾，或只是一般業務、財務、產品、背景、新聞描述。"
        f"類別：{esg_type}。摘要：{data}。原文："
    )


def predict_document(
    model: ESGModel,
    tokenizer: BertTokenizer,
    prefix: str,
    body: str,
    t_ml: float,
    t_nc: float,
    t_na: float,
    pool_strategy: str = "mean",
) -> tuple[int, np.ndarray]:
    """Returns (predicted_label, pooled_probs_array)."""
    chunks = sliding_window_with_prefix(prefix, body, tokenizer)
    pool_fn = _POOL_FN.get(pool_strategy, _POOL_FN["mean"])

    all_probs = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i: i + BATCH_SIZE]
        inp = {
            k: torch.stack([c[k] for c in batch]).to(DEVICE)
            for k in ("input_ids", "attention_mask", "token_type_ids")
        }
        with torch.no_grad():
            out = model(**inp)
        probs = torch.softmax(out["logits3"].cpu(), dim=-1).numpy()
        all_probs.append(probs)

    chunk_probs = np.vstack(all_probs)          # (n_chunks, 4)
    pooled      = pool_fn(chunk_probs)          # (4,)
    label       = _apply_task3_rule(pooled, t_ml, t_nc, t_na)
    return label, pooled


def _parse_gt3(raw) -> int | None:
    if raw is None:
        return None
    return _GT3_MAP.get(str(raw).strip().lower())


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

    t_ml, t_nc, t_na, pool_strategy = _load_threshold_config(MODEL_DIR)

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
        prefix = _build_prefix(item.get("ESG_Type", ""), item.get("data", ""))
        body   = item.get("extract_image_raw", "")
        p3, pooled = predict_document(
            model, tokenizer, prefix, body,
            t_ml=t_ml, t_nc=t_nc, t_na=t_na, pool_strategy=pool_strategy,
        )
        gt3 = _parse_gt3(item.get("task3"))
        results.append({"item": item, "p3": p3, "gt3": gt3, "probs": pooled.tolist()})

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
        y3 = np.array([r["gt3"] for r in results])
        p3 = np.array([r["p3"]  for r in results])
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
            "total":         total,
            "pool_strategy": pool_strategy,
            "t_ml":          t_ml,
            "t_nc":          t_nc,
            "t_na":          t_na,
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
