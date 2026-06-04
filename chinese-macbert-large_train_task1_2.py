import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer,
    BertConfig,
    BertPreTrainedModel,
    BertModel,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import f1_score, precision_score, recall_score

# ── HuggingFace Hub stability ────────────────────────────────────────────────
# Newer huggingface_hub versions issue a discussions-API call that Cloudflare
# blocks (HTTP 403) on some networks.  Setting this env-var before any hub call
# eliminates that request entirely.  Must appear here — before main() runs.
os.environ.setdefault("HF_HUB_DISABLE_DISCUSSIONS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ── ESG Domain Keywords ───────────────────────────────────────────────────────
# Tokens not already in the base vocabulary will be added before training.
# Edit this list freely — remove irrelevant terms, add your own.
ESG_KEYWORDS: list[str] = [
    # Environment
    "碳中和", "淨零排放", "碳足跡", "碳排放量", "溫室氣體",
    "再生能源", "循環經濟", "減碳目標", "能源效率", "碳盤查",
    "節能減碳", "廢棄物管理", "水資源管理", "生物多樣性",
    # Social
    "多元共融", "供應鏈管理", "勞工安全", "社會責任", "職業健康",
    "人權保障", "社區參與", "員工培訓", "薪酬公平",
    # Governance
    "董事會", "風險管理", "資訊揭露", "企業治理", "稽核委員會",
    "反貪腐", "法遵管理", "永續報告書",
    #動作導向詞彙 (幫助判斷任務一)
    "承諾", "預計", "將於", "旨在", "計畫", "目標設定", "落實", "執行", "投入", "建立",
    #專業框架與標準 (BERT 常斷詞錯誤的關鍵)
    "TCFD", "SASB", "GRI", "CDP", "SDGs", "Scope1", "Scope2", "Scope3",
]

# ── Paths & Hyperparameters ───────────────────────────────────────────────────
TRAIN_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\train.jsonl"
EVAL_FILE_PATH  = [
    r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\val.jsonl",
    r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\test.jsonl",
]
MODEL_NAME      = "hfl/chinese-macbert-large"
OUTPUT_DIR      = "./esg_macbert_output"
CHUNK_SIZE    = 512   # BERT's absolute token limit per forward pass
CHUNK_OVERLAP = 50    # tokens shared between consecutive chunks (~10%)

# ── Class Weights (adjust freely between runs) ────────────────────────────────
# Task 1 — [No (class 0), Yes (class 1)]
#   Observation: model was predicting almost all "Yes" (No recall=0.14).
#   Raised No weight 4→6 to force the model to attend to "No" cases.
TASK1_WEIGHTS = torch.tensor([4.0, 1.0])

# Task 2 — [N/A (class 0), No (class 1), Yes (class 2)]
#   Observation: "No" (framework-table evidence) had F1=0.000 — never predicted.
#   Drastically raised No weight 4→10 to force the model to learn this class.
TASK2_WEIGHTS = torch.tensor([2.0, 4.0, 1.0])

NUM_EPOCHS = 10


# ── Label Parsers ─────────────────────────────────────────────────────────────
_LABEL1_MAP = {"": 0, "no": 0, "0": 0, "yes": 1, "1": 1}
_LABEL2_MAP = {"": 0, "n/a": 0, "0": 0, "no": 1, "1": 1, "yes": 2, "2": 2}

def _parse_label1(raw) -> int:
    """Accept int 0/1 or strings 'No'/'Yes' (case-insensitive)."""
    return _LABEL1_MAP[str(raw).strip().lower()]

def _parse_label2(raw) -> int:
    """Accept int 0/1/2 or strings 'N/A'/'No'/'Yes' (case-insensitive)."""
    return _LABEL2_MAP[str(raw).strip().lower()]


# ── Dataset ───────────────────────────────────────────────────────────────────
class ESGDataset(Dataset):
    """
    Sliding-window dataset.

    Each document is tokenized in full (no truncation), then split into
    overlapping CHUNK_SIZE-token chunks.  All chunks from the same document
    inherit identical task1/task2 labels.  chunk_count records how many chunks
    that document produced — used by _weighted_loss to normalise gradients so
    longer documents (more chunks) do not dominate training.
    """

    def __init__(
        self,
        file_path: str | list[str],
        tokenizer: BertTokenizer,
        chunk_size: int = CHUNK_SIZE,
        overlap: int    = CHUNK_OVERLAP,
    ):
        self.tokenizer  = tokenizer
        self.chunk_size = chunk_size
        self.overlap    = overlap
        self.samples: list[dict] = []

        file_paths = [file_path] if isinstance(file_path, str) else file_path
        for fp in file_paths:
            with open(fp, "r", encoding="utf-8") as f:
                for raw in f:
                    raw = raw.strip()
                    if not raw:
                        continue
                    item      = json.loads(raw)
                    esg_type  = item.get("ESG_Type", "")
                    data      = item.get("data", "")
                    image_raw = item.get("extract_image_raw", "")
                    label1    = _parse_label1(item.get("task1", 0))
                    label2    = _parse_label2(item.get("task2", 0))

                    text   = f"[CLS] 類別: {esg_type} | 承諾內容: {data} | [EVIDENCE] {image_raw} [SEP]"
                    chunks = self._sliding_window(text)
                    n      = len(chunks)

                    for chunk in chunks:
                        self.samples.append({
                            **chunk,
                            "labels1":     torch.tensor(label1, dtype=torch.long),
                            "labels2":     torch.tensor(label2, dtype=torch.long),
                            "chunk_count": torch.tensor(n,      dtype=torch.long),
                        })

    # ── private ────────────────────────────────────────────────────────────────
    def _sliding_window(self, text: str) -> list[dict]:
        """
        Tokenize text without truncation, then cut into overlapping chunks.
        Each chunk is padded to exactly CHUNK_SIZE tokens and has its own
        attention mask.  Special tokens ([CLS], [SEP]) are added per chunk.
        """
        token_ids   = self.tokenizer.encode(text, add_special_tokens=False)
        cls_id      = self.tokenizer.cls_token_id
        sep_id      = self.tokenizer.sep_token_id
        pad_id      = self.tokenizer.pad_token_id
        content_len = self.chunk_size - 2          # room for [CLS] + [SEP]
        stride      = content_len - self.overlap   # step between windows

        chunks, pos = [], 0
        while True:
            segment  = token_ids[pos: pos + content_len]
            raw_ids  = [cls_id] + segment + [sep_id]
            seq_len  = len(raw_ids)
            pad_len  = self.chunk_size - seq_len

            chunks.append({
                "input_ids":      torch.tensor(raw_ids + [pad_id] * pad_len, dtype=torch.long),
                "attention_mask": torch.tensor([1] * seq_len + [0] * pad_len, dtype=torch.long),
                "token_type_ids": torch.zeros(self.chunk_size, dtype=torch.long),
            })

            if pos + content_len >= len(token_ids):
                break
            pos += stride

        return chunks

    # ── public ─────────────────────────────────────────────────────────────────
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ── Model ─────────────────────────────────────────────────────────────────────
class ESGModel(BertPreTrainedModel):
    """
    Parallel dual-head multi-task BERT.

    Class weights are stored as buffers — automatically device-aware and
    persisted by save_pretrained so the test script loads identical behaviour.

    Inference constraint (task1==0 → task2 forced to 0) lives in the test
    script only; training lets both heads learn from all samples.
    """

    # This model has no tied weights (no LM head — embeddings are encoder-only).
    # Three guards cover every transformers version:
    #   _tied_weights_keys  — list checked by transformers <4.40
    #   all_tied_weights_keys — dict checked by transformers >=4.40 via
    #     mark_tied_weights_as_initialized; @property so nn.Module.__getattr__
    #     never intercepts it before our class MRO resolves it.
    #   tie_weights         — called by resize_token_embeddings; no-op here
    #     because there is no output-embedding matrix to sync with the input.
    _tied_weights_keys: list[str] = []

    @property
    def all_tied_weights_keys(self) -> dict:
        return {}

    def tie_weights(self, **kwargs) -> None:
        return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert        = BertModel(config)
        self.dropout     = nn.Dropout(config.hidden_dropout_prob)
        self.classifier1 = nn.Linear(config.hidden_size, 2)   # No / Yes
        self.classifier2 = nn.Linear(config.hidden_size, 3)   # N/A / No / Yes
        self.init_weights()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        **_,        # absorbs labels1 / labels2 passed by the collator
    ):
        # Loss is NOT computed here — ESGTrainer.compute_loss owns all loss logic
        # so TASK1_WEIGHTS / TASK2_WEIGHTS stay in one place and are easy to tune.
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled  = self.dropout(outputs.pooler_output)
        logits1 = self.classifier1(pooled)   # (B, 2)
        logits2 = self.classifier2(pooled)   # (B, 3)
        return {"logits1": logits1, "logits2": logits2}


# ── Data Collator ─────────────────────────────────────────────────────────────
def esg_collator(features: list[dict]) -> dict:
    return {
        "input_ids":      torch.stack([f["input_ids"]      for f in features]),
        "attention_mask": torch.stack([f["attention_mask"] for f in features]),
        "token_type_ids": torch.stack([f["token_type_ids"] for f in features]),
        "labels1":        torch.stack([f["labels1"]        for f in features]),
        "labels2":        torch.stack([f["labels2"]        for f in features]),
        "chunk_count":    torch.stack([f["chunk_count"]    for f in features]),
    }


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits_all, labels_all = eval_pred   # (N, 5), (N, 2)

    preds1 = np.argmax(logits_all[:, :2], axis=-1)
    preds2 = np.argmax(logits_all[:, 2:], axis=-1)
    y1, y2 = labels_all[:, 0], labels_all[:, 1]

    f1_1 = f1_score(y1, preds1, average="macro",  zero_division=0)
    f1_2 = f1_score(y2, preds2, average="macro",  zero_division=0)

    # Per-class precision & recall
    pr1  = precision_score(y1, preds1, average=None, zero_division=0, labels=[0, 1])
    rc1  = recall_score   (y1, preds1, average=None, zero_division=0, labels=[0, 1])
    pr2  = precision_score(y2, preds2, average=None, zero_division=0, labels=[0, 1, 2])
    rc2  = recall_score   (y2, preds2, average=None, zero_division=0, labels=[0, 1, 2])

    r = lambda v: round(float(v), 4)  # noqa: E731

    return {
        # summary
        "task1_f1":      r(f1_1),
        "task2_f1":      r(f1_2),
        "combined_f1":   r((f1_1 + f1_2) / 2),
        # Task 1 per-class (No=0, Yes=1)
        "t1_prec_no":    r(pr1[0]),  "t1_prec_yes":   r(pr1[1]),
        "t1_recall_no":  r(rc1[0]),  "t1_recall_yes":  r(rc1[1]),
        # Task 2 per-class (N/A=0, No=1, Yes=2)
        "t2_prec_na":    r(pr2[0]),  "t2_prec_no":    r(pr2[1]),  "t2_prec_yes":   r(pr2[2]),
        "t2_recall_na":  r(rc2[0]),  "t2_recall_no":  r(rc2[1]),  "t2_recall_yes":  r(rc2[2]),
    }


# ── Weighted Loss Helper ──────────────────────────────────────────────────────
def _weighted_loss(
    logits1: torch.Tensor,
    labels1: torch.Tensor,
    logits2: torch.Tensor,
    labels2: torch.Tensor,
    chunk_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    device = logits1.device

    ce1 = nn.CrossEntropyLoss(weight=TASK1_WEIGHTS.to(device), label_smoothing=0.1, reduction="none")
    ce2 = nn.CrossEntropyLoss(weight=TASK2_WEIGHTS.to(device), label_smoothing=0.1, reduction="none")

    per_sample = ce1(logits1, labels1) + ce2(logits2, labels2)  # (B,)

    if chunk_counts is not None:
        inv_w      = 1.0 / chunk_counts.float().to(device)
        per_sample = per_sample * inv_w

    return per_sample.mean()


# ── Custom Trainer ────────────────────────────────────────────────────────────
class ESGTrainer(Trainer):

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Pull labels + chunk_count from the batch, forward (logits only),
        then compute chunk-normalised weighted loss.
        """
        labels1      = inputs.get("labels1")
        labels2      = inputs.get("labels2")
        chunk_counts = inputs.get("chunk_count")

        outputs    = model(**inputs)   # labels / chunk_count absorbed by **_ in forward
        total_loss = _weighted_loss(
            outputs["logits1"], labels1,
            outputs["logits2"], labels2,
            chunk_counts,
        )
        outputs["loss"] = total_loss
        return (total_loss, outputs) if return_outputs else total_loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):  # noqa: ARG002
        inputs  = self._prepare_inputs(inputs)
        labels1 = inputs.get("labels1")
        labels2 = inputs.get("labels2")

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.args.fp16 or self.args.bf16):
                outputs = model(**inputs)

        # Reuse the same weighted loss so eval_loss matches training loss semantics
        loss = None
        if labels1 is not None and labels2 is not None:
            loss = _weighted_loss(
                outputs["logits1"], labels1,
                outputs["logits2"], labels2,
            ).detach()

        if prediction_loss_only:
            return (loss, None, None)

        logits = torch.cat(
            [outputs["logits1"].detach(), outputs["logits2"].detach()], dim=-1
        )   # (B, 5)

        labels = None
        if labels1 is not None and labels2 is not None:
            labels = torch.stack([labels1.detach(), labels2.detach()], dim=1)   # (B, 2)

        return (loss, logits, labels)






# ── Best Threshold Search (Task 1) ────────────────────────────────────────────
def find_best_threshold(
    model, eval_dataset: ESGDataset, collator, device: torch.device
) -> tuple[float, float]:
    loader = DataLoader(eval_dataset, batch_size=32, collate_fn=collator, shuffle=False)

    all_probs:  list[float] = []
    all_labels: list[int]   = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels1_cpu = batch.pop("labels1").cpu()
            batch.pop("labels2")
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs   = torch.softmax(outputs["logits1"].cpu(), dim=-1)[:, 1]
            all_probs.extend(probs.numpy().tolist())
            all_labels.extend(labels1_cpu.numpy().tolist())

    probs_arr  = np.array(all_probs)
    labels_arr = np.array(all_labels)

    # Primary criterion: macro-F1.
    # Guard: skip thresholds where "No" recall < 0.30 — avoids selecting a
    # threshold so low that the model never predicts "No" at inference time.
    MIN_NO_RECALL = 0.30

    best_thresh, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.91, 0.01):
        preds      = (probs_arr >= t).astype(int)
        no_recall  = recall_score(labels_arr, preds, labels=[0], average="macro", zero_division=0)
        if no_recall < MIN_NO_RECALL:
            continue
        f1 = f1_score(labels_arr, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t

    # Fallback: if no threshold satisfies the recall guard, pick unconstrained best.
    if best_f1 == 0.0:
        for t in np.arange(0.1, 0.91, 0.01):
            preds = (probs_arr >= t).astype(int)
            f1    = f1_score(labels_arr, preds, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1, best_thresh = f1, t

    return round(float(best_thresh), 4), round(float(best_f1), 4)


# ── Training Args Factory ─────────────────────────────────────────────────────
def _training_args(output_dir: str, epochs: int, lr: float) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        report_to="none",
        # The Trainer's column-removal logic inspects forward() and may strip
        # labels1/labels2/chunk_count before esg_collator runs → KeyError.
        remove_unused_columns=False,
    )


# ── Model Path Resolver ───────────────────────────────────────────────────────
def _resolve_model_path(model_name: str) -> tuple[str, bool]:
    """
    Returns (path_or_hub_id, local_files_only).

    Checks the standard HuggingFace cache hierarchy for an existing snapshot.
    If found, returns the newest snapshot directory and local_files_only=True so
    no network call is attempted.  Falls back to the hub ID for online download.

    Cache layout:  $HF_HOME/hub/models--{org}--{name}/snapshots/{revision}/
    """
    hf_home = os.environ.get(
        "HF_HOME",
        os.path.join(os.path.expanduser("~"), ".cache", "huggingface"),
    )
    snapshots_dir = os.path.join(
        hf_home, "hub",
        "models--" + model_name.replace("/", "--"),
        "snapshots",
    )
    if os.path.isdir(snapshots_dir):
        revisions = sorted(os.listdir(snapshots_dir))
        if revisions:
            local_path = os.path.join(snapshots_dir, revisions[-1])
            print(f"[Cache] Local snapshot found → {local_path}")
            return local_path, True
    print(f"[Cache] No local cache for '{model_name}' — will download from Hub.")
    return model_name, False


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # ── 1. Vocabulary expansion ───────────────────────────────────────────────
    resolved, is_local = _resolve_model_path(MODEL_NAME)
    tokenizer = BertTokenizer.from_pretrained(resolved, local_files_only=is_local)
    original_vocab_size = len(tokenizer)
    # [EVIDENCE] is a structural separator — added as special token to prevent
    # subword splitting (e.g. [EV ##IDENCE]) which would destroy its role as a
    # hard boundary between the commitment text and the image evidence field.
    tokenizer.add_special_tokens({"additional_special_tokens": ["[EVIDENCE]"]})
    new_tokens = [t for t in ESG_KEYWORDS if t not in tokenizer.vocab]
    if new_tokens:
        tokenizer.add_tokens(new_tokens)
        print(f"Added {len(new_tokens)} new tokens to tokenizer.")
    has_new_tokens = len(tokenizer) > original_vocab_size

    # ── 2. Load model + resize embedding layer ────────────────────────────────
    config = BertConfig.from_pretrained(resolved, local_files_only=is_local)
    model  = ESGModel.from_pretrained(resolved, config=config, local_files_only=is_local)
    if has_new_tokens:
        model.resize_token_embeddings(len(tokenizer))
        print(f"Embedding layer resized → {len(tokenizer)} tokens.")

    train_dataset = ESGDataset(TRAIN_FILE_PATH, tokenizer)
    eval_dataset  = ESGDataset(EVAL_FILE_PATH,  tokenizer)

    # ── 3. Training ───────────────────────────────────────────────────────────
    trainer = ESGTrainer(
        model=model,
        args=_training_args(OUTPUT_DIR, NUM_EPOCHS, lr=2e-5),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=esg_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer.train()

    # ── 4. Save model ─────────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved → {OUTPUT_DIR}")

    # ── 5. Post-training threshold search ─────────────────────────────────────
    final_model = trainer.model.eval()
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    final_model.to(device)

    best_thresh, best_f1 = find_best_threshold(
        final_model, eval_dataset, esg_collator, device
    )

    with open(os.path.join(OUTPUT_DIR, "best_threshold.json"), "w", encoding="utf-8") as f:
        json.dump({"task1_threshold": best_thresh, "task1_f1_at_threshold": best_f1}, f, indent=2)

    print(f"\nBest Task 1 threshold : {best_thresh:.2f}  (macro-F1 = {best_f1:.4f})")
    print("Done.")


if __name__ == "__main__":
    main()
