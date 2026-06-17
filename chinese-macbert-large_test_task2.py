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
MODEL_DIR      = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\esg_macbert_task2_output"
OUTPUT_DIR     = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\predictions\task2"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEQ_A     = 256
SEQ_B     = 256
OVERLAP_B = 64


class SiameseBert(BertPreTrainedModel):
    _tied_weights_keys: list = []

    @property
    def all_tied_weights_keys(self): return {}
    def tie_weights(self, **_): return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        num_labels = getattr(config, "num_labels", 3)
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
        return {"logits2": self.classifier(self.drop(x))}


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
    t_no: float = 0.20,
    t_na: float = 0.28,
) -> int:
    enc_a = {k + "_a": v.to(DEVICE) for k, v in _enc_single(text_a, SEQ_A, tokenizer).items()}
    b_chunks = _chunk_b(text_b, tokenizer)
    probs_list = []
    with torch.no_grad():
        for enc_b_raw in b_chunks:
            enc_b = {k + "_b": v.to(DEVICE) for k, v in enc_b_raw.items()}
            out = model(**enc_a, **enc_b)
            probs_list.append(torch.softmax(out["logits2"].cpu(), dim=-1).squeeze(0).numpy())
    p = np.mean(probs_list, axis=0)
    if p[1] >= t_no:
        return 1
    if p[0] >= t_na:
        return 0
    return 2


_T2_STR  = {0: "N/A", 1: "No", 2: "Yes"}
_GT2_MAP = {"": 0, "n/a": 0, "0": 0, "no": 1, "1": 1, "yes": 2, "2": 2}

def _parse_gt2(raw) -> int | None:
    return _GT2_MAP.get(str(raw).strip().lower()) if raw is not None else None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_full    = os.path.join(OUTPUT_DIR, "predictions_task2.jsonl")
    out_summary = os.path.join(OUTPUT_DIR, "summary_task2.jsonl")
    out_csv     = os.path.join(OUTPUT_DIR, "predictions_task2.csv")

    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    config    = BertConfig.from_pretrained(MODEL_DIR)
    model     = SiameseBert.from_pretrained(MODEL_DIR, config=config).to(DEVICE).eval()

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
        data   = item.get("data", "")
        img    = item.get("extract_image", "") or data
        text_a = (
            f"判斷ESG承諾是否附有具體執行計畫或支持佐證。"
            f"Yes=有計畫有數據；No=有承諾但無計畫；N/A=非ESG承諾。"
            f"{data}"
        )

        p2  = predict_document(model, tokenizer, text_a, img, t_no=t_no, t_na=t_na)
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

    with open(out_csv, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["id", "commitment_support"])
        for r in results:
            writer.writerow([r["item"].get("id", ""), _T2_STR[r["p2"]]])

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
    print(f"  csv         → {out_csv}")


if __name__ == "__main__":
    main()
