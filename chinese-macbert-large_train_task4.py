import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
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

os.environ.setdefault("HF_HUB_DISABLE_DISCUSSIONS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ESG_KEYWORDS: list[str] = [
    "碳中和", "淨零排放", "碳足跡", "碳排放量", "溫室氣體",
    "再生能源", "循環經濟", "減碳目標", "能源效率", "碳盤查",
    "節能減碳", "廢棄物管理", "水資源管理", "生物多樣性",
    "多元共融", "供應鏈管理", "勞工安全", "社會責任", "職業健康",
    "人權保障", "社區參與", "員工培訓", "薪酬公平",
    "董事會", "風險管理", "資訊揭露", "企業治理", "稽核委員會",
    "反貪腐", "法遵管理", "永續報告書",
    "承諾", "預計", "將於", "旨在", "計畫", "目標設定", "落實", "執行", "投入", "建立",
    "TCFD", "SASB", "GRI", "CDP", "SDGs", "Scope1", "Scope2", "Scope3",
    "2025", "2026", "2030", "2035", "2040", "2050",
    "短期", "中期", "長期", "已完成", "已實施", "已達成", "持續",
]

TRAIN_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\train.jsonl"
EVAL_FILE_PATH  = [
    r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\val.jsonl",
    r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\test.jsonl",
]
MODEL_NAME  = "hfl/chinese-macbert-large"
OUTPUT_DIR  = "./esg_macbert_task4_output"
CHUNK_SIZE    = 512
CHUNK_OVERLAP = 50

# Already=0, Within2y=1, 2-5y=2, 5y+=3, N/A=4
TASK4_WEIGHTS = torch.tensor([1.5, 1.0, 2.0, 3.0, 2.0])
FOCAL_GAMMA   = 2.5
MARGIN        = 0.2
NUM_EPOCHS    = 10

_LABEL4_MAP = {
    "": 4, "n/a": 4, "4": 4,
    "already": 0, "0": 0,
    "within 2 years": 1, "within_2_years": 1, "within2years": 1, "1": 1,
    "between 2 and 5 years": 2, "between_2_and_5_years": 2, "2-5 years": 2, "between2and5years": 2, "2": 2,
    "more than 5 years": 3, "more_than_5_years": 3, "morethan5years": 3, "3": 3,
}

def _parse_label4(raw) -> int:
    return _LABEL4_MAP[str(raw).strip().lower()]


class ESGDataset(Dataset):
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
                    label4    = _parse_label4(item.get("task4", 4))

                    text   = f"[CLS] 判斷：以下ESG承諾的預期完成時間為何？類別: {esg_type} | 摘要: {data} | [原文] {image_raw} [SEP]"
                    chunks = self._sliding_window(text)
                    n      = len(chunks)

                    for chunk in chunks:
                        self.samples.append({
                            **chunk,
                            "labels4":     torch.tensor(label4, dtype=torch.long),
                            "chunk_count": torch.tensor(n,      dtype=torch.long),
                        })

    def _sliding_window(self, text: str) -> list[dict]:
        token_ids   = self.tokenizer.encode(text, add_special_tokens=False)
        cls_id      = self.tokenizer.cls_token_id
        sep_id      = self.tokenizer.sep_token_id
        pad_id      = self.tokenizer.pad_token_id
        content_len = self.chunk_size - 2
        stride      = content_len - self.overlap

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

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class ESGModel(BertPreTrainedModel):
    _tied_weights_keys: list[str] = []

    @property
    def all_tied_weights_keys(self) -> dict:
        return {}

    def tie_weights(self, **_) -> None:
        return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert       = BertModel(config)
        self.dropout    = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 5)   # Already / Within2y / 2-5y / 5y+ / N/A
        self.init_weights()

    @staticmethod
    def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        expanded = mask.unsqueeze(-1).float()
        return (hidden * expanded).sum(1) / expanded.sum(1).clamp(min=1e-9)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **_):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled = self.dropout(self._mean_pool(outputs.last_hidden_state, attention_mask))
        return {"logits4": self.classifier(pooled)}


def esg_collator(features: list[dict]) -> dict:
    return {
        "input_ids":      torch.stack([f["input_ids"]      for f in features]),
        "attention_mask": torch.stack([f["attention_mask"] for f in features]),
        "token_type_ids": torch.stack([f["token_type_ids"] for f in features]),
        "labels4":        torch.stack([f["labels4"]        for f in features]),
        "chunk_count":    torch.stack([f["chunk_count"]    for f in features]),
    }


def _make_weighted_sampler(dataset: ESGDataset) -> WeightedRandomSampler:
    labels = [s["labels4"].item() for s in dataset.samples]
    counts = np.bincount(labels, minlength=5).astype(float)
    weights_per_class = 1.0 / np.where(counts == 0, 1.0, counts)
    sample_weights = torch.tensor([weights_per_class[l] for l in labels], dtype=torch.float)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def compute_metrics(eval_pred):
    logits_all, labels_all = eval_pred

    preds4 = np.argmax(logits_all, axis=-1)
    f1_4   = f1_score(labels_all, preds4, average="macro", zero_division=0)
    pr4    = precision_score(labels_all, preds4, average=None, zero_division=0, labels=[0, 1, 2, 3, 4])
    rc4    = recall_score   (labels_all, preds4, average=None, zero_division=0, labels=[0, 1, 2, 3, 4])

    r = lambda v: round(float(v), 4)
    return {
        "task4_f1":            r(f1_4),
        "t4_prec_already":     r(pr4[0]), "t4_prec_within2y":   r(pr4[1]),
        "t4_prec_2to5y":       r(pr4[2]), "t4_prec_5yplus":     r(pr4[3]), "t4_prec_na":     r(pr4[4]),
        "t4_recall_already":   r(rc4[0]), "t4_recall_within2y": r(rc4[1]),
        "t4_recall_2to5y":     r(rc4[2]), "t4_recall_5yplus":   r(rc4[3]), "t4_recall_na":   r(rc4[4]),
    }


def _focal_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weight: torch.Tensor | None = None,
    gamma: float = FOCAL_GAMMA,
    margin: float = MARGIN,
) -> torch.Tensor:
    if margin > 0.0:
        one_hot = torch.zeros_like(logits).scatter_(1, labels.unsqueeze(1), 1.0)
        logits  = logits - margin * one_hot
    log_probs = torch.log_softmax(logits, dim=-1)
    pt        = torch.exp(log_probs).gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    log_pt    = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    focal_w   = (1.0 - pt) ** gamma
    if weight is not None:
        focal_w = weight[labels] * focal_w
    return -(focal_w * log_pt)


def _weighted_loss(
    logits4: torch.Tensor,
    labels4: torch.Tensor,
    chunk_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    device = logits4.device
    loss   = _focal_loss(logits4, labels4, weight=TASK4_WEIGHTS.to(device))

    if chunk_counts is not None:
        loss = loss * (1.0 / chunk_counts.float().to(device))

    return loss.mean()


class ESGTrainer(Trainer):

    def _get_train_sampler(self, *_):
        if self.train_dataset is None:
            return None
        return _make_weighted_sampler(self.train_dataset)

    def compute_loss(self, model, inputs, return_outputs=False, **_):
        labels4      = inputs.get("labels4")
        chunk_counts = inputs.get("chunk_count")
        outputs      = model(**inputs)
        loss         = _weighted_loss(outputs["logits4"], labels4, chunk_counts)
        outputs["loss"] = loss
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs  = self._prepare_inputs(inputs)
        labels4 = inputs.get("labels4")

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.args.fp16 or self.args.bf16):
                outputs = model(**inputs)

        loss = None
        if labels4 is not None:
            loss = _weighted_loss(outputs["logits4"], labels4).detach()

        if prediction_loss_only:
            return (loss, None, None)

        logits = outputs["logits4"].detach()
        labels = labels4.detach() if labels4 is not None else None
        return (loss, logits, labels)


def evaluate_final_metrics(
    model, eval_dataset: ESGDataset, collator, device: torch.device
) -> dict:
    loader = DataLoader(eval_dataset, batch_size=32, collate_fn=collator, shuffle=False)

    all_probs: list[list]    = []
    all_labels: list[int]    = []
    all_chunk_counts: list[int] = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels4_cpu   = batch.pop("labels4").cpu()
            chunk_cnt_cpu = batch.pop("chunk_count").cpu()
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs   = torch.softmax(outputs["logits4"].cpu(), dim=-1)
            all_probs.extend(probs.numpy().tolist())
            all_labels.extend(labels4_cpu.numpy().tolist())
            all_chunk_counts.extend(chunk_cnt_cpu.numpy().tolist())

    raw_probs  = np.array(all_probs)   # (N, 5)
    raw_labels = np.array(all_labels)
    raw_counts = np.array(all_chunk_counts, dtype=int)

    doc_probs: list[np.ndarray] = []
    doc_labels: list[int]       = []
    i = 0
    while i < len(raw_probs):
        n = int(raw_counts[i])
        doc_probs.append(raw_probs[i:i + n].mean(axis=0))
        doc_labels.append(int(raw_labels[i]))
        i += n

    probs_arr  = np.array(doc_probs)
    labels_arr = np.array(doc_labels)
    preds_arr  = np.argmax(probs_arr, axis=1)

    f1_macro = float(f1_score(labels_arr, preds_arr, average="macro", zero_division=0))
    f1_per   = f1_score(labels_arr, preds_arr, average=None, zero_division=0, labels=[0, 1, 2, 3, 4]).tolist()

    return {
        "task4_macro_f1":      round(f1_macro,  4),
        "task4_f1_already":    round(f1_per[0], 4),
        "task4_f1_within_2y":  round(f1_per[1], 4),
        "task4_f1_2to5y":      round(f1_per[2], 4),
        "task4_f1_5y_plus":    round(f1_per[3], 4),
        "task4_f1_na":         round(f1_per[4], 4),
    }


def _upsample_hard_negatives(
    model: ESGModel,
    train_dataset: ESGDataset,
    collator,
    device: torch.device,
    hn_threshold: float = 0.3,
    upsample_factor: int = 5,
) -> ESGDataset:
    """Duplicate samples where the model confuses adjacent time-horizon classes."""
    loader = DataLoader(train_dataset, batch_size=32, collate_fn=collator, shuffle=False)
    all_probs: list[list] = []
    all_labels: list[int] = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels_cpu = batch.pop("labels4").cpu()
            batch.pop("chunk_count", None)
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs   = torch.softmax(outputs["logits4"].cpu(), dim=-1)
            all_probs.extend(probs.numpy().tolist())
            all_labels.extend(labels_cpu.numpy().tolist())

    # Hard negatives: non-N/A samples where model's top prediction differs from
    # true class by ≥1 time step and model is confident enough
    hard_neg_idx = []
    for i, (p, l) in enumerate(zip(all_probs, all_labels)):
        if l == 4:  # skip N/A
            continue
        pred_class = int(np.argmax(p))
        if pred_class != 4 and abs(pred_class - l) >= 1 and p[pred_class] >= hn_threshold:
            hard_neg_idx.append(i)

    print(f"[HNM] {len(hard_neg_idx)} hard negatives (time-horizon confusion, "
          f"confidence>={hn_threshold:.2f}) → upsampled ×{upsample_factor}")

    extra = [train_dataset.samples[i] for i in hard_neg_idx for _ in range(upsample_factor - 1)]

    aug: ESGDataset = ESGDataset.__new__(ESGDataset)
    aug.tokenizer  = train_dataset.tokenizer
    aug.chunk_size = train_dataset.chunk_size
    aug.overlap    = train_dataset.overlap
    aug.samples    = train_dataset.samples + extra
    print(f"[HNM] Dataset size: {len(train_dataset)} → {len(aug)}")
    return aug


def _resolve_model_path(model_name: str) -> tuple[str, bool]:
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
        metric_for_best_model="eval_task4_f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        report_to="none",
        remove_unused_columns=False,
    )


def main():
    resolved, is_local = _resolve_model_path(MODEL_NAME)
    tokenizer = BertTokenizer.from_pretrained(resolved, local_files_only=is_local)
    original_vocab_size = len(tokenizer)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[原文]"]})
    new_tokens = [t for t in ESG_KEYWORDS if t not in tokenizer.vocab]
    if new_tokens:
        tokenizer.add_tokens(new_tokens)
        print(f"Added {len(new_tokens)} new tokens to tokenizer.")
    has_new_tokens = len(tokenizer) > original_vocab_size

    config = BertConfig.from_pretrained(resolved, local_files_only=is_local)
    model  = ESGModel.from_pretrained(resolved, config=config, local_files_only=is_local)
    if has_new_tokens:
        model.resize_token_embeddings(len(tokenizer))
        print(f"Embedding layer resized → {len(tokenizer)} tokens.")

    train_dataset = ESGDataset(TRAIN_FILE_PATH, tokenizer)
    eval_dataset  = ESGDataset(EVAL_FILE_PATH,  tokenizer)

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

    # ── Phase 2: Hard Negative Mining fine-tune ────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer.model.to(device)

    aug_train = _upsample_hard_negatives(
        trainer.model, train_dataset, esg_collator, device,
        hn_threshold=0.3, upsample_factor=5,
    )
    hnm_output = OUTPUT_DIR + "_hnm"
    trainer2 = ESGTrainer(
        model=trainer.model,
        args=_training_args(hnm_output, epochs=3, lr=5e-6),
        train_dataset=aug_train,
        eval_dataset=eval_dataset,
        data_collator=esg_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer2.train()
    # ── End Phase 2 ────────────────────────────────────────────────────────

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer2.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved → {OUTPUT_DIR}")

    final_model = trainer2.model.eval()
    final_model.to(device)

    metrics = evaluate_final_metrics(final_model, eval_dataset, esg_collator, device)

    with open(os.path.join(OUTPUT_DIR, "final_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nTask 4 final metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print("Done.")


if __name__ == "__main__":
    main()
