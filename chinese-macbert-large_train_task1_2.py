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
from sklearn.metrics import f1_score

# ── Paths & Hyperparameters ───────────────────────────────────────────────────
TRAIN_FILE_PATH = ""
EVAL_FILE_PATH  = ""
MODEL_NAME      = "hfl/chinese-macbert-large"
OUTPUT_DIR      = "./esg_macbert_output"
MAX_LENGTH      = 512

LOSS_W1 = 1.0   # weight for Task 1
LOSS_W2 = 1.0   # weight for Task 2

LORA_R              = 32
LORA_ALPHA          = 64
LORA_DROPOUT        = 0.1
LORA_TARGET_MODULES = ["query", "value"]


# ── Dataset ───────────────────────────────────────────────────────────────────
class ESGDataset(Dataset):
    def __init__(self, file_path: str, tokenizer: BertTokenizer, max_length: int = MAX_LENGTH):
        self.samples = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item      = self.samples[idx]
        esg_type  = item.get("ESG_Type", "")
        data      = item.get("data", "")
        image_raw = item.get("extract_image_raw", "")
        label1    = int(item.get("task1", 0))
        label2    = int(item.get("task2", 0))

        text = (
            f"[CLS] 類別: {esg_type} | 內容: {data} | 影像資訊: {image_raw} [SEP]"
        )

        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # labels1 / labels2 are separate keys so compute_loss can access each
        # independently; they are intentionally NOT merged into a single tensor.
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc["token_type_ids"].squeeze(0),
            "labels1":        torch.tensor(label1, dtype=torch.long),
            "labels2":        torch.tensor(label2, dtype=torch.long),
        }


# ── Model ─────────────────────────────────────────────────────────────────────
class ESGModel(BertPreTrainedModel):
    """
    Parallel dual-head multi-task model.

    classifier1 and classifier2 both read from the same pooler_output so their
    gradient paths are independent during training. No masking is applied to
    Task 2 loss: the model learns the full spectrum of "no-commitment" and
    "commitment-without-evidence" as distinct negative patterns.

    Inference constraint (task1==0 → task2=0) is enforced in the test script.
    """

    def __init__(self, config: BertConfig, w1: float = 1.0, w2: float = 1.0):
        super().__init__(config)
        self.bert        = BertModel(config)
        self.dropout     = nn.Dropout(config.hidden_dropout_prob)
        self.classifier1 = nn.Linear(config.hidden_size, 2)   # Task 1: No / Yes
        self.classifier2 = nn.Linear(config.hidden_size, 3)   # Task 2: N/A / No / Yes
        self.w1 = w1
        self.w2 = w2
        self.init_weights()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels1=None,
        labels2=None,
    ):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled = self.dropout(outputs.pooler_output)

        logits1 = self.classifier1(pooled)   # (B, 2)
        logits2 = self.classifier2(pooled)   # (B, 3)

        loss = None
        if labels1 is not None and labels2 is not None:
            ce    = nn.CrossEntropyLoss(label_smoothing=0.1)
            loss1 = ce(logits1, labels1)
            loss2 = ce(logits2, labels2)
            loss  = self.w1 * loss1 + self.w2 * loss2

        return {"loss": loss, "logits1": logits1, "logits2": logits2}


# ── Data Collator ─────────────────────────────────────────────────────────────
def esg_collator(features: list[dict]) -> dict:
    return {
        "input_ids":      torch.stack([f["input_ids"]      for f in features]),
        "attention_mask": torch.stack([f["attention_mask"] for f in features]),
        "token_type_ids": torch.stack([f["token_type_ids"] for f in features]),
        "labels1":        torch.stack([f["labels1"]        for f in features]),
        "labels2":        torch.stack([f["labels2"]        for f in features]),
    }


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    # prediction_step returns combined (N, 5) logits and (N, 2) labels
    logits_all, labels_all = eval_pred

    preds1 = np.argmax(logits_all[:, :2], axis=-1)
    preds2 = np.argmax(logits_all[:, 2:], axis=-1)

    f1_1 = f1_score(labels_all[:, 0], preds1, average="macro", zero_division=0)
    f1_2 = f1_score(labels_all[:, 1], preds2, average="macro", zero_division=0)

    return {
        "task1_f1":    round(float(f1_1), 4),
        "task2_f1":    round(float(f1_2), 4),
        "combined_f1": round(float((f1_1 + f1_2) / 2), 4),
    }


# ── Custom Trainer ────────────────────────────────────────────────────────────
class ESGTrainer(Trainer):

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Route labels1 / labels2 from the batch dict into the model."""
        outputs = model(**inputs)
        loss    = outputs["loss"]
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):  # noqa: ARG002
        """
        Custom evaluation step.

        The standard Trainer prediction_step expects a single `labels` key and
        a single `logits` tensor. Since we use dual labels and dual logits, we
        override this method to:
          1. Forward labels1 + labels2 to the model so eval loss is computed.
          2. Concatenate logits1 (2-dim) and logits2 (3-dim) → shape (B, 5).
          3. Stack labels1 and labels2              → shape (B, 2).
        compute_metrics then receives these combined tensors as usual.
        """
        inputs = self._prepare_inputs(inputs)

        labels1 = inputs.get("labels1")
        labels2 = inputs.get("labels2")

        with torch.no_grad():
            with torch.amp.autocast(
                "cuda", enabled=self.args.fp16 or self.args.bf16
            ):
                outputs = model(**inputs)

        loss = outputs.get("loss")
        if loss is not None:
            loss = loss.mean().detach()

        if prediction_loss_only:
            return (loss, None, None)

        logits = torch.cat(
            [outputs["logits1"].detach(), outputs["logits2"].detach()], dim=-1
        )   # (B, 5)

        if labels1 is not None and labels2 is not None:
            labels = torch.stack(
                [labels1.detach(), labels2.detach()], dim=1
            )   # (B, 2)
        else:
            labels = None

        return (loss, logits, labels)


# ── Best Threshold Search (Task 1) ────────────────────────────────────────────
def find_best_threshold(
    model, eval_dataset: ESGDataset, collator, device: torch.device
) -> tuple[float, float]:
    """Grid-search the best P(task1=Yes) decision threshold on the eval set."""
    loader = DataLoader(
        eval_dataset, batch_size=32, collate_fn=collator, shuffle=False
    )

    all_probs: list[float] = []
    all_labels: list[int]  = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels1_cpu = batch.pop("labels1").cpu()
            batch.pop("labels2")   # not needed for task-1 threshold search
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
            best_f1     = f1
            best_thresh = t

    return round(float(best_thresh), 4), round(float(best_f1), 4)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    config    = BertConfig.from_pretrained(MODEL_NAME)
    model     = ESGModel.from_pretrained(
        MODEL_NAME, config=config, w1=LOSS_W1, w2=LOSS_W2
    )

    # ── LoRA injection ────────────────────────────────────────────────────────
    # Injects low-rank adapters into attention q/v; freezes all other BERT weights.
    # modules_to_save keeps classifier1 / classifier2 fully trainable and
    # persists them alongside the LoRA adapter weights on save.
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        modules_to_save=["classifier1", "classifier2"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_dataset = ESGDataset(TRAIN_FILE_PATH, tokenizer)
    eval_dataset  = ESGDataset(EVAL_FILE_PATH,  tokenizer)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=10,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,       # effective batch size = 16
        learning_rate=2e-4,                  # LoRA adapters tolerate higher LR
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

    trainer = ESGTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=esg_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()

    # ── Save LoRA adapter + heads ─────────────────────────────────────────────
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # ── Post-training threshold search on eval set ────────────────────────────
    device = next(trainer.model.parameters()).device
    best_thresh, best_f1 = find_best_threshold(
        trainer.model, eval_dataset, esg_collator, device
    )

    threshold_path = os.path.join(OUTPUT_DIR, "best_threshold.json")
    with open(threshold_path, "w", encoding="utf-8") as f:
        json.dump(
            {"task1_threshold": best_thresh, "task1_f1_at_threshold": best_f1},
            f,
            indent=2,
        )

    print(f"\nBest Task 1 threshold : {best_thresh:.2f}  (macro-F1 = {best_f1:.4f})")
    print(f"Adapter + heads saved → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
