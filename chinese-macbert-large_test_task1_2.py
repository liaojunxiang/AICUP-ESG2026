import json
import os
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertConfig, BertPreTrainedModel, BertModel
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
TEST_FILE_PATH = ""
MODEL_DIR      = "./esg_macbert_output"
OUTPUT_JSONL   = "./predictions.jsonl"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Sliding-window config (must match training script) ────────────────────────
CHUNK_SIZE    = 512
CHUNK_OVERLAP = 50
BATCH_SIZE    = 32   # chunk-level batch size for GPU throughput


# ── Model (must match training definition exactly) ────────────────────────────
class ESGModel(BertPreTrainedModel):
    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert        = BertModel(config)
        self.dropout     = nn.Dropout(config.hidden_dropout_prob)
        self.classifier1 = nn.Linear(config.hidden_size, 2)
        self.classifier2 = nn.Linear(config.hidden_size, 3)
        self.init_weights()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **_):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled  = self.dropout(outputs.pooler_output)
        return {
            "logits1": self.classifier1(pooled),
            "logits2": self.classifier2(pooled),
        }


# ── Sliding-window chunker ────────────────────────────────────────────────────
def sliding_window(text: str, tokenizer: BertTokenizer) -> list[dict]:
    """
    Tokenize text fully (no truncation), then split into overlapping chunks.
    Returns a list of {input_ids, attention_mask, token_type_ids} tensors,
    each padded to CHUNK_SIZE.
    """
    token_ids   = tokenizer.encode(text, add_special_tokens=False)
    cls_id      = tokenizer.cls_token_id
    sep_id      = tokenizer.sep_token_id
    pad_id      = tokenizer.pad_token_id
    content_len = CHUNK_SIZE - 2          # room for [CLS] + [SEP]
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


# ── Per-document inference with max-pooling ───────────────────────────────────
def predict_document(
    model: ESGModel,
    tokenizer: BertTokenizer,
    text: str,
    threshold: float,
) -> tuple[int, int]:
    """
    1. Split the document into overlapping 512-token chunks.
    2. Run each chunk through the model to get logits.
    3. Stack logits across chunks and apply element-wise max-pooling:
         For each class dimension, take the maximum logit value seen in any chunk.
       Rationale: if ANY chunk contains a commitment sentence the max logit for
       "Yes" will be high — equivalent to a carpet-search over the full document.
    4. Apply the task1==0 → task2=0 constraint.

    threshold: P(task1=Yes) cut-off loaded from best_threshold.json.
    """
    chunks = sliding_window(text, tokenizer)

    # ── batch-process chunks ──────────────────────────────────────────────────
    all_logits1, all_logits2 = [], []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i: i + BATCH_SIZE]
        inp = {
            k: torch.stack([c[k] for c in batch]).to(DEVICE)
            for k in ("input_ids", "attention_mask", "token_type_ids")
        }
        with torch.no_grad():
            out = model(**inp)
        all_logits1.append(out["logits1"].cpu())
        all_logits2.append(out["logits2"].cpu())

    # ── max-pooling across chunks (element-wise) ──────────────────────────────
    stacked1 = torch.cat(all_logits1, dim=0)   # (n_chunks, 2)
    stacked2 = torch.cat(all_logits2, dim=0)   # (n_chunks, 3)

    max_logits1 = stacked1.max(dim=0).values   # (2,)  — max per class
    max_logits2 = stacked2.max(dim=0).values   # (3,)

    # ── Task 1 decision (threshold on P(Yes)) ────────────────────────────────
    prob_yes1 = torch.softmax(max_logits1, dim=-1)[1].item()
    pred1     = 1 if prob_yes1 >= threshold else 0

    # ── Task 2 decision ───────────────────────────────────────────────────────
    pred2 = int(max_logits2.argmax().item())

    # ── Logical constraint ────────────────────────────────────────────────────
    if pred1 == 0:
        pred2 = 0   # no commitment → evidence status must be N/A

    return pred1, pred2


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    config    = BertConfig.from_pretrained(MODEL_DIR)
    model     = ESGModel.from_pretrained(MODEL_DIR, config=config).to(DEVICE).eval()

    # Load best threshold found during training
    threshold_path = os.path.join(MODEL_DIR, "best_threshold.json")
    if os.path.exists(threshold_path):
        with open(threshold_path, encoding="utf-8") as f:
            threshold = json.load(f)["task1_threshold"]
        print(f"Loaded Task 1 threshold: {threshold}")
    else:
        threshold = 0.5
        print("best_threshold.json not found — using default 0.5")

    # Load raw records
    records = []
    with open(TEST_FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    # Predict each document (sliding-window + max-pooling)
    pred1_list, pred2_list = [], []
    for item in tqdm(records, desc="Inference"):
        esg_type  = item.get("ESG_Type", "")
        data      = item.get("data", "")
        image_raw = item.get("extract_image_raw", "")
        text      = f"[CLS] 類別: {esg_type} | 內容: {data} | 影像資訊: {image_raw} [SEP]"

        p1, p2 = predict_document(model, tokenizer, text, threshold)
        pred1_list.append(p1)
        pred2_list.append(p2)

    # Write output JSONL
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f_out:
        for record, p1, p2 in zip(records, pred1_list, pred2_list):
            record["task1_pred"] = p1
            record["task2_pred"] = p2
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Predictions written → {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()
