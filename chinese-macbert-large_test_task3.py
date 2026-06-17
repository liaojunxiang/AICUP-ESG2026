import csv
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

TEST_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_predictions_from_qwen_test.jsonl"
MODEL_DIR      = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\esg_macbert_task3_output"
OUTPUT_DIR     = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\predictions\task3"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEQ_A     = 256
SEQ_B     = 256
OVERLAP_B = 64

_T3_STR  = {0: "Clear", 1: "Not Clear", 2: "Misleading", 3: "N/A"}
_GT3_MAP = {
    "": 3, "n/a": 3, "3": 3,
    "clear": 0, "0": 0,
    "not clear": 1, "not_clear": 1, "1": 1,
    "misleading": 2, "2": 2,
}


def _load_threshold_config(model_dir: str) -> tuple[float, float, float]:
    cfg_path = os.path.join(model_dir, "threshold_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        t_ml = float(cfg.get("misleading_bias",  0.0))
        t_nc = float(cfg.get("not_clear_bias",   0.0))
        t_na = float(cfg.get("t_na",             0.0))
        print(f"[Config] misleading_bias={t_ml:.3f}  not_clear_bias={t_nc:.3f}  t_na={t_na:.3f}")
        return t_ml, t_nc, t_na
    print("[Config] No threshold_config.json found — using defaults")
    return 0.0, 0.0, 0.0


class SiameseBert(BertPreTrainedModel):
    _tied_weights_keys: list = []

    @property
    def all_tied_weights_keys(self): return {}
    def tie_weights(self, **_): return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        num_labels = getattr(config, "num_labels", 4)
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
        return {"logits3": self.classifier(self.drop(x))}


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


def _apply_task3_rule(p: np.ndarray, t_ml: float, t_nc: float, t_na: float) -> int:
    adj = p.copy(); adj[1] += t_nc; adj[2] += t_ml; adj[3] += t_na
    return int(adj.argmax())


def predict_document(
    model: SiameseBert,
    tokenizer: BertTokenizer,
    text_a: str,
    text_b: str,
    t_ml: float = 0.0,
    t_nc: float = 0.0,
    t_na: float = 0.0,
) -> tuple[int, np.ndarray]:
    enc_a = {k + "_a": v.to(DEVICE) for k, v in _enc_single(text_a, SEQ_A, tokenizer).items()}
    b_chunks = _chunk_b(text_b, tokenizer)
    probs_list = []
    with torch.no_grad():
        for enc_b_raw in b_chunks:
            enc_b = {k + "_b": v.to(DEVICE) for k, v in enc_b_raw.items()}
            out = model(**enc_a, **enc_b)
            probs_list.append(torch.softmax(out["logits3"].cpu(), dim=-1).squeeze(0).numpy())
    p     = np.mean(probs_list, axis=0)
    label = _apply_task3_rule(p, t_ml, t_nc, t_na)
    return label, p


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
    out_csv     = os.path.join(OUTPUT_DIR, "predictions_task3.csv")

    t_ml, t_nc, t_na = _load_threshold_config(MODEL_DIR)

    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    config    = BertConfig.from_pretrained(MODEL_DIR)
    model     = SiameseBert.from_pretrained(MODEL_DIR, config=config).to(DEVICE).eval()

    with open(TEST_FILE_PATH, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if raw.startswith("["):
        records = json.loads(raw)
    else:
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]

    results = []
    for item in tqdm(records, desc="Task3 Inference"):
        data   = item.get("data", "")
        img    = item.get("extract_image", "") or data
        text_a = (
            f"任務:判斷ESG承諾語義清晰度與漂綠風險。"
            f"Clear=有明確ESG承諾且含具體數字或年份或比例目標；"
            f"Not Clear=有ESG承諾但語義模糊缺乏量化指標；"
            f"Misleading=ESG陳述有誇大或誤導有漂綠疑慮；"
            f"N/A=非ESG承諾。"
            f"{data}"
        )
        p3, pooled = predict_document(model, tokenizer, text_a, img, t_ml=t_ml, t_nc=t_nc, t_na=t_na)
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

    with open(out_csv, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["id", "evidence_quality"])
        for r in results:
            writer.writerow([r["item"].get("id", ""), _T3_STR[r["p3"]]])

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
            "total": total, "t_ml": t_ml, "t_nc": t_nc, "t_na": t_na,
            "task3": {
                "accuracy": round(acc3, 4), "macro_f1": round(f1_macro3, 4),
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
    print(f"  csv         → {out_csv}")


if __name__ == "__main__":
    main()
