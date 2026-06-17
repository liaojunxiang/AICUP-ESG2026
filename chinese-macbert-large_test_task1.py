import csv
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

TEST_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_predictions_from_qwen_test.jsonl"
MODEL_DIR      = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\esg_macbert_task1_output"
OUTPUT_DIR     = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\predictions\task1"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEQ_A     = 256
SEQ_B     = 256
OVERLAP_B = 64

_T1_STR  = {0: "No", 1: "Yes"}
_GT1_MAP = {"": 0, "no": 0, "0": 0, "yes": 1, "1": 1}


def _load_threshold(model_dir: str) -> float:
    for fname in ("best_threshold.json", "final_metrics.json"):
        p = os.path.join(model_dir, fname)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                cfg = json.load(f)
            t = float(cfg.get("task1_threshold", cfg.get("threshold", 0.5)))
            print(f"[Config] threshold={t:.3f}  (from {fname})")
            return t
    print("[Config] No threshold file found — using 0.5")
    return 0.5


class SiameseBert(BertPreTrainedModel):
    _tied_weights_keys: list = []

    @property
    def all_tied_weights_keys(self): return {}
    def tie_weights(self, **_): return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        num_labels = getattr(config, "num_labels", 2)
        self.bert = BertModel(config)
        self.drop = nn.Dropout(0.1)
        h = config.hidden_size * 2
        self.classifier = nn.Sequential(
            nn.Linear(h * 4, h),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(h, h // 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(h // 4, num_labels),
        )
        self.init_weights()

    @staticmethod
    def _pool(hid, mask):
        cls  = hid[:, 0]
        exp  = mask.unsqueeze(-1).float()
        mean = (hid * exp).sum(1) / exp.sum(1).clamp(min=1e-9)
        return torch.cat([cls, mean], dim=-1)

    def _encode(self, ids, mask, ttype):
        out = self.bert(input_ids=ids, attention_mask=mask, token_type_ids=ttype)
        return self._pool(out.last_hidden_state, mask)

    def forward(self, input_ids_a=None, attention_mask_a=None, token_type_ids_a=None,
                input_ids_b=None, attention_mask_b=None, token_type_ids_b=None, **_):
        u = self._encode(input_ids_a, attention_mask_a, token_type_ids_a)
        v = self._encode(input_ids_b, attention_mask_b, token_type_ids_b)
        x = torch.cat([u, v, (u - v).abs(), u * v], dim=-1)
        return {"logits1": self.classifier(self.drop(x))}


def _enc_single(text: str, max_len: int, tokenizer: BertTokenizer) -> dict:
    ids = tokenizer.encode(text, add_special_tokens=False)[: max_len - 2]
    cls, sep, pad = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id
    raw = [cls] + ids + [sep]
    n = len(raw); p = max_len - n
    return {
        "input_ids":      torch.tensor(raw + [pad] * p, dtype=torch.long).unsqueeze(0),
        "attention_mask": torch.tensor([1] * n + [0] * p, dtype=torch.long).unsqueeze(0),
        "token_type_ids": torch.zeros(max_len, dtype=torch.long).unsqueeze(0),
    }


def _chunk_b(text: str, tokenizer: BertTokenizer) -> list[dict]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    cls, sep, pad = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id
    content_len = SEQ_B - 2
    stride = max(1, content_len - OVERLAP_B)
    chunks, pos = [], 0
    while True:
        seg  = ids[pos: pos + content_len]
        raw  = [cls] + seg + [sep]
        n    = len(raw); p = SEQ_B - n
        chunks.append({
            "input_ids":      torch.tensor(raw + [pad] * p, dtype=torch.long).unsqueeze(0),
            "attention_mask": torch.tensor([1] * n + [0] * p, dtype=torch.long).unsqueeze(0),
            "token_type_ids": torch.zeros(SEQ_B, dtype=torch.long).unsqueeze(0),
        })
        if pos + content_len >= len(ids):
            break
        pos += stride
    return chunks


def predict_document(
    model: SiameseBert,
    tokenizer: BertTokenizer,
    text_a: str,
    text_b: str,
    threshold: float = 0.5,
) -> tuple[int, float]:
    enc_a = {k + "_a": v.to(DEVICE) for k, v in _enc_single(text_a, SEQ_A, tokenizer).items()}
    b_chunks = _chunk_b(text_b, tokenizer)
    probs_list = []
    with torch.no_grad():
        for enc_b_raw in b_chunks:
            enc_b = {k + "_b": v.to(DEVICE) for k, v in enc_b_raw.items()}
            out = model(**enc_a, **enc_b)
            probs_list.append(torch.softmax(out["logits1"].cpu(), dim=-1).squeeze(0).numpy())
    p    = np.mean(probs_list, axis=0)
    pred = 1 if p[1] >= threshold else 0
    return pred, float(p[1])


def _parse_gt1(raw) -> int | None:
    if raw is None:
        return None
    return _GT1_MAP.get(str(raw).strip().lower())


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_full    = os.path.join(OUTPUT_DIR, "predictions_task1.jsonl")
    out_summary = os.path.join(OUTPUT_DIR, "summary_task1.jsonl")
    out_csv     = os.path.join(OUTPUT_DIR, "predictions_task1.csv")

    threshold = _load_threshold(MODEL_DIR)

    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    config    = BertConfig.from_pretrained(MODEL_DIR)
    model     = SiameseBert.from_pretrained(MODEL_DIR, config=config).to(DEVICE).eval()

    records = []
    with open(TEST_FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    results = []
    for item in tqdm(records, desc="Task1 Inference"):
        data   = item.get("data", "")
        img    = item.get("extract_image", "") or data
        text_a = f"任務:判斷ESG是否有具體承諾。{data}"
        p1, prob_yes = predict_document(model, tokenizer, text_a, img, threshold=threshold)
        gt1          = _parse_gt1(item.get("task1"))
        results.append({"item": item, "p1": p1, "gt1": gt1, "prob_yes": prob_yes})

    with open(out_full, "w", encoding="utf-8") as fout:
        for r in results:
            row = dict(r["item"])
            row["task1_pred"]     = r["p1"]
            row["task1_pred_str"] = _T1_STR[r["p1"]]
            row["task1_prob_yes"] = round(r["prob_yes"], 4)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(out_summary, "w", encoding="utf-8") as fout:
        for r in results:
            row = {
                "id":             r["item"].get("id", ""),
                "task1_gt":       r["item"].get("task1"),
                "task1_pred":     r["p1"],
                "task1_pred_str": _T1_STR[r["p1"]],
                "task1_prob_yes": round(r["prob_yes"], 4),
            }
            if r["gt1"] is not None:
                row["task1_correct"] = (r["p1"] == r["gt1"])
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(out_csv, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["id", "has_commitment"])
        for r in results:
            writer.writerow([r["item"].get("id", ""), _T1_STR[r["p1"]]])

    total   = len(results)
    has_gt1 = bool(results) and results[0]["gt1"] is not None

    print(f"\n{'='*60}")
    print(f"  Total samples : {total}")

    pred_counts = np.bincount([r["p1"] for r in results], minlength=2)
    print(f"\n  Prediction distribution:")
    for i, name in enumerate(["No", "Yes"]):
        print(f"    {name:<6}: {pred_counts[i]:>4}  ({pred_counts[i]/total*100:.1f}%)")

    if has_gt1:
        y1 = np.array([r["gt1"] for r in results])
        p1 = np.array([r["p1"]  for r in results])
        acc1      = float((p1 == y1).mean())
        f1_macro1 = f1_score(y1, p1, average="macro",  zero_division=0)
        f1_per1   = f1_score(y1, p1, average=None,     zero_division=0, labels=[0, 1])
        pr1       = precision_score(y1, p1, average=None, zero_division=0, labels=[0, 1])
        rc1       = recall_score   (y1, p1, average=None, zero_division=0, labels=[0, 1])

        print(f"\n  ── Task 1 (No=0 / Yes=1) ──")
        print(f"  Accuracy : {acc1:.4f}")
        print(f"  Macro-F1 : {f1_macro1:.4f}")
        print(f"  {'Class':<6} {'Precision':>10} {'Recall':>10} {'F1':>8}")
        for i, name in enumerate(["No", "Yes"]):
            print(f"  {name:<6} {pr1[i]:>10.4f} {rc1[i]:>10.4f} {f1_per1[i]:>8.4f}")

        metrics = {
            "total": total, "threshold": threshold,
            "task1": {
                "accuracy": round(acc1, 4), "macro_f1": round(f1_macro1, 4),
                "per_class": {
                    "No":  {"precision": round(pr1[0], 4), "recall": round(rc1[0], 4), "f1": round(f1_per1[0], 4)},
                    "Yes": {"precision": round(pr1[1], 4), "recall": round(rc1[1], 4), "f1": round(f1_per1[1], 4)},
                },
            },
        }
        out_metrics = os.path.join(OUTPUT_DIR, "metrics_task1.json")
        with open(out_metrics, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"\n  metrics saved → {out_metrics}")

    print(f"\n{'='*60}")
    print(f"  predictions → {out_full}")
    print(f"  summary     → {out_summary}")
    print(f"  csv         → {out_csv}")


if __name__ == "__main__":
    main()
