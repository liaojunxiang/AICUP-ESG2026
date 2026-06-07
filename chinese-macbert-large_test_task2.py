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
MODEL_DIR      = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\esg_macbert_task2_output"
OUTPUT_DIR     = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\predictions\task2"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHUNK_SIZE    = 512
CHUNK_OVERLAP = 96
BATCH_SIZE    = 32


class ESGModel(BertPreTrainedModel):
    _tied_weights_keys: list[str] = []

    @property
    def all_tied_weights_keys(self) -> dict:
        return {}

    def tie_weights(self, **kwargs) -> None:
        return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert         = BertModel(config)
        self.dropout_low  = nn.Dropout(0.1)
        self.dropout_high = nn.Dropout(0.3)
        num_classes = getattr(config, "num_labels2", 3)
        self.classifier   = nn.Linear(config.hidden_size * 2, num_classes)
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
        cls_rep  = outputs.last_hidden_state[:, 0, :]
        mean_rep = self._mean_pool(outputs.last_hidden_state, attention_mask)
        pooled   = torch.cat([cls_rep, mean_rep], dim=-1)
        logits   = (self.classifier(self.dropout_low(pooled)) +
                    self.classifier(self.dropout_high(pooled))) / 2.0
        return {"logits2": logits}


def sliding_window_with_prefix(
    prefix: str, body: str, tokenizer: BertTokenizer
) -> list[dict]:
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    body_ids   = tokenizer.encode(body,   add_special_tokens=False)

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id

    max_body_len = CHUNK_SIZE - 2 - len(prefix_ids)
    if max_body_len <= 32:
        prefix_ids   = prefix_ids[: CHUNK_SIZE // 3]
        max_body_len = CHUNK_SIZE - 2 - len(prefix_ids)

    stride = max_body_len - CHUNK_OVERLAP
    if stride <= 0:
        stride = max(1, max_body_len)

    chunks: list[dict] = []
    pos = 0
    while True:
        body_segment = body_ids[pos: pos + max_body_len]
        raw_ids  = [cls_id] + prefix_ids + body_segment + [sep_id]
        seq_len  = len(raw_ids)
        pad_len  = CHUNK_SIZE - seq_len

        chunks.append({
            "input_ids":      torch.tensor(raw_ids + [pad_id] * pad_len, dtype=torch.long),
            "attention_mask": torch.tensor([1] * seq_len + [0] * pad_len, dtype=torch.long),
            "token_type_ids": torch.zeros(CHUNK_SIZE, dtype=torch.long),
        })

        if pos + max_body_len >= len(body_ids):
            break
        pos += stride

    return chunks


def _topk_mean_pool(chunk_probs: np.ndarray, k: int = 2) -> np.ndarray:
    k = min(k, len(chunk_probs))
    scores = np.array([np.sort(chunk_probs[:, c])[-k:].mean() for c in range(chunk_probs.shape[1])])
    return scores / scores.sum()


def _apply_rule(rule: str, p: np.ndarray, t_no: float, t_na: float) -> int:
    if rule == "rule1":
        return 1 if p[1] >= t_no else (0 if p[0] >= t_na else 2)
    elif rule == "rule2":
        return 0 if p[0] >= t_na else (1 if p[1] >= t_no else 2)
    elif rule == "rule3":
        return 1 if p[1] >= t_no else (0 if p[0] >= t_na else int(np.argmax(p)))
    else:  # "argmax" or unknown
        return int(np.argmax(p))


def predict_document(
    model: ESGModel,
    tokenizer: BertTokenizer,
    prefix: str,
    body: str,
    rule: str  = "rule3",
    t_no: float = 0.20,
    t_na: float = 0.28,
) -> int:
    chunks = sliding_window_with_prefix(prefix, body, tokenizer)

    all_probs: list[np.ndarray] = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i: i + BATCH_SIZE]
        inp = {
            k: torch.stack([c[k] for c in batch]).to(DEVICE)
            for k in ("input_ids", "attention_mask", "token_type_ids")
        }
        with torch.no_grad():
            out = model(**inp)
        probs = torch.softmax(out["logits2"].cpu(), dim=-1).numpy()
        all_probs.append(probs)

    chunk_probs = np.concatenate(all_probs, axis=0)   # (N_chunks, num_classes)
    doc_prob    = _topk_mean_pool(chunk_probs, k=2)
    return _apply_rule(rule, doc_prob, t_no, t_na)


_T2_STR  = {0: "N/A", 1: "No", 2: "Yes"}
_GT2_MAP = {"": 0, "n/a": 0, "0": 0, "no": 1, "1": 1, "yes": 2, "2": 2}

def _parse_gt2(raw) -> int | None:
    return _GT2_MAP.get(str(raw).strip().lower()) if raw is not None else None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_full    = os.path.join(OUTPUT_DIR, "predictions_task2.jsonl")
    out_summary = os.path.join(OUTPUT_DIR, "summary_task2.jsonl")

    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    config    = BertConfig.from_pretrained(MODEL_DIR)
    model     = ESGModel.from_pretrained(MODEL_DIR, config=config).to(DEVICE).eval()

    # Load best threshold / rule from training final_metrics.json
    rule, t_no, t_na = "rule3", 0.20, 0.28
    metrics_path = os.path.join(MODEL_DIR, "final_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as _f:
            _m = json.load(_f)
        rule = _m.get("decision_rule", rule)
        t_no = _m.get("threshold_no",  t_no)
        t_na = _m.get("threshold_na",  t_na)
    print(f"[Inference] rule={rule}, t_no={t_no:.2f}, t_na={t_na:.2f}")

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

        prefix = (
            "任務：判斷ESG承諾是否有具體執行計畫或支持佐證。"
            "N/A=文字沒有ESG承諾或不適用；"
            "No=有承諾但缺少具體計畫、佐證、量化指標或執行方式；"
            "Yes=有承諾且包含具體計畫、行動、時程、量化目標、完成狀態、查核、認證或佐證。"
            f"摘要：{data}。"
            f"類別：{esg_type}。"
            "原文："
        )

        p2  = predict_document(model, tokenizer, prefix, image_raw, rule=rule, t_no=t_no, t_na=t_na)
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
        acc2 = float((p2 == y2).mean())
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
