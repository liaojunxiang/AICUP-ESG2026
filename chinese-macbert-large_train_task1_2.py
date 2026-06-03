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
from peft import get_peft_model, LoraConfig
from sklearn.metrics import f1_score, precision_score, recall_score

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
TRAIN_FILE_PATH = ""
EVAL_FILE_PATH  = ""
MODEL_NAME      = "hfl/chinese-macbert-large"
OUTPUT_DIR      = "./esg_macbert_output"
CHUNK_SIZE    = 512   # BERT's absolute token limit per forward pass
CHUNK_OVERLAP = 50    # tokens shared between consecutive chunks (~10%)

# ── Class Weights (adjust freely between runs) ────────────────────────────────
# Task 1 — [No (class 0), Yes (class 1)]
#   No is the minority class → raise its weight to penalise misses more.
TASK1_WEIGHTS = torch.tensor([4.0, 1.0])

# Task 2 — [N/A (class 0), No (class 1), Yes (class 2)]
#   No is the rarest → highest weight; N/A is structural → moderate weight.
TASK2_WEIGHTS = torch.tensor([3.0, 4.0, 1.0])

# Two-stage epochs
STAGE1_EPOCHS = 3   # head-only warmup (BERT + LoRA frozen)
STAGE2_EPOCHS = 7   # LoRA fine-tuning  (adapters + heads)

# LoRA
LORA_R              = 32
LORA_ALPHA          = 64
LORA_DROPOUT        = 0.1
LORA_TARGET_MODULES = ["query", "value"]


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
        file_path: str,
        tokenizer: BertTokenizer,
        chunk_size: int = CHUNK_SIZE,
        overlap: int    = CHUNK_OVERLAP,
    ):
        self.tokenizer  = tokenizer
        self.chunk_size = chunk_size
        self.overlap    = overlap
        self.samples: list[dict] = []

        with open(file_path, "r", encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                item      = json.loads(raw)
                esg_type  = item.get("ESG_Type", "")
                data      = item.get("data", "")
                image_raw = item.get("extract_image_raw", "")
                label1    = int(item.get("task1", 0))
                label2    = int(item.get("task2", 0))

                text   = f"[CLS] 類別: {esg_type} | 內容: {data} | 影像資訊: {image_raw} [SEP]"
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
    """
    Per-sample weighted cross-entropy with optional chunk-count normalisation.

    TASK1_WEIGHTS / TASK2_WEIGHTS correct class imbalance.
    chunk_counts normalises gradient contribution so a document split into N
    chunks contributes the same total gradient as a single-chunk document —
    preventing long ESG reports from dominating training.
    """
    device = logits1.device

    # reduction="none" → per-sample scalar loss, shape (B,)
    ce1 = nn.CrossEntropyLoss(weight=TASK1_WEIGHTS.to(device), label_smoothing=0.1, reduction="none")
    ce2 = nn.CrossEntropyLoss(weight=TASK2_WEIGHTS.to(device), label_smoothing=0.1, reduction="none")

    per_sample = ce1(logits1, labels1) + ce2(logits2, labels2)  # (B,)

    if chunk_counts is not None:
        # Each chunk is down-weighted by 1/N — sum over a doc's N chunks = 1 doc's contribution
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


# ── Stage Transition Helpers ──────────────────────────────────────────────────
def set_stage1_trainable(model, has_new_tokens: bool = False) -> None:
    """Freeze everything; unfreeze classifier heads (+ embeddings if vocab expanded)."""
    for param in model.parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        if "classifier1" in name or "classifier2" in name:
            param.requires_grad = True
        if has_new_tokens and "word_embeddings" in name:
            param.requires_grad = True

    _log_trainable(model, "Stage 1")


def set_stage2_trainable(model) -> None:
    """Unfreeze LoRA adapters; classifier heads remain trainable from Stage 1."""
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad = True
        if "classifier1" in name or "classifier2" in name:
            param.requires_grad = True

    _log_trainable(model, "Stage 2")


def _log_trainable(model, label: str) -> None:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{label}] trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")


# ── Post-Training Save ────────────────────────────────────────────────────────
def save_merged_model(peft_model, tokenizer, output_dir: str) -> None:
    """
    Merge LoRA into BERT weights and save as a plain ESGModel.
    The test script can then load it with ESGModel.from_pretrained(output_dir)
    without any PEFT dependency.
    """
    merged = peft_model.merge_and_unload()

    # modules_to_save wraps classifiers in ModulesToSaveWrapper after get_peft_model.
    # Unwrap them so save_pretrained writes standard nn.Linear state-dict keys.
    for head in ("classifier1", "classifier2"):
        wrapper = getattr(merged, head, None)
        if wrapper is not None and hasattr(wrapper, "modules_to_save"):
            trained_linear = next(iter(wrapper.modules_to_save.values()))
            setattr(merged, head, trained_linear)

    merged.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Merged model saved → {output_dir}")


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

    best_thresh, best_f1 = 0.5, 0.0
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
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="task1_f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        report_to="none",
    )


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # ── 1. Vocabulary expansion ───────────────────────────────────────────────
    tokenizer  = BertTokenizer.from_pretrained(MODEL_NAME)
    new_tokens = [t for t in ESG_KEYWORDS if t not in tokenizer.vocab]
    if new_tokens:
        tokenizer.add_tokens(new_tokens)
        print(f"Added {len(new_tokens)} new tokens to tokenizer.")

    # ── 2. Load model + resize embedding layer ────────────────────────────────
    config = BertConfig.from_pretrained(MODEL_NAME)
    model  = ESGModel.from_pretrained(MODEL_NAME, config=config)
    if new_tokens:
        model.resize_token_embeddings(len(tokenizer))
        print(f"Embedding layer resized → {len(tokenizer)} tokens.")

    # ── 3. Apply LoRA ─────────────────────────────────────────────────────────
    # modules_to_save ensures classifier heads are checkpointed by PEFT alongside
    # the adapter weights, so load_best_model_at_end restores them correctly.
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        modules_to_save=["classifier1", "classifier2"],
    )
    model = get_peft_model(model, lora_cfg)

    train_dataset = ESGDataset(TRAIN_FILE_PATH, tokenizer)
    eval_dataset  = ESGDataset(EVAL_FILE_PATH,  tokenizer)

    # ── 4. Stage 1 — Head-only warmup ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 1  Classifier head warmup  (BERT + LoRA frozen)")
    print("=" * 60)
    set_stage1_trainable(model, has_new_tokens=bool(new_tokens))

    ESGTrainer(
        model=model,
        args=_training_args(f"{OUTPUT_DIR}/stage1", STAGE1_EPOCHS, lr=1e-3),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=esg_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    ).train()

    # ── 5. Stage 2 — LoRA fine-tuning ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 2  LoRA fine-tuning  (adapters + heads)")
    print("=" * 60)
    set_stage2_trainable(model)

    s2 = ESGTrainer(
        model=model,
        args=_training_args(OUTPUT_DIR, STAGE2_EPOCHS, lr=2e-4),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=esg_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    s2.train()

    # ── 6. Merge LoRA + save plain ESGModel ───────────────────────────────────
    print("\nMerging LoRA weights into base model...")
    save_merged_model(s2.model, tokenizer, OUTPUT_DIR)

    # ── 7. Post-training threshold search ─────────────────────────────────────
    # Reload from the saved plain model so find_best_threshold runs without PEFT
    final_model = ESGModel.from_pretrained(OUTPUT_DIR).eval()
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
