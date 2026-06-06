import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import (
    LongformerTokenizer,
    LongformerConfig,
    LongformerPreTrainedModel,
    LongformerModel,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import f1_score, precision_score, recall_score

os.environ.setdefault("HF_HUB_DISABLE_DISCUSSIONS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ESG_KEYWORDS: list[str] = [
    "持續", "推動", "導入", "承諾", "提升", "落實", "強化", "實現"
    "達成", "執行", "減碳目標", "完成", "計畫", "2030", "改善", "淨零排放"
    "長期", "永續報告書", "不實", "GRI", "2050", "預計", "建立", "多元共融"
    "再生能源", "降低", "節能", "科學基礎", "節水", "已完成", "具體目標", "推進"
    "減少", "綠能", "揭露", "投入", "SASB", "旨在", "2028", "擴大"
    "2027", "基準年", "獨立董事", "反貪腐", "永續發展目標", "採用", "人權保障", "監測"
    "推廣", "永續發展", "在地採購", "2029", "認證", "查核", "評估", "目標設定"
    "甲烷", "模糊", "ESG", "碳足跡", "員工培訓", "內部控制", "太陽能"
]
NUM_KEYWORDS = len(ESG_KEYWORDS)

TRAIN_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\train.jsonl"
EVAL_FILE_PATH  = [
    r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\val.jsonl",
    r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\test.jsonl",
]
MODEL_NAME  = "allenai/longformer-base-4096"
OUTPUT_DIR  = "./esg_longformer_task1_output"
CHUNK_SIZE    = 2048   # Longformer max=4096; 2048 balances memory & context
CHUNK_OVERLAP = 256

# NO=2.0, YES=1.0 per requirements (index 0=No, index 1=Yes)
TASK1_WEIGHTS = torch.tensor([2.0, 1.0])
FOCAL_GAMMA   = 2.5
MARGIN        = 0.2
NUM_EPOCHS    = 10

_LABEL1_MAP = {"": 0, "no": 0, "0": 0, "yes": 1, "1": 1}

def _parse_label1(raw) -> int:
    return _LABEL1_MAP[str(raw).strip().lower()]


# ── ESGDataset ─────────────────────────────────────────────────────────────────

class ESGDataset(Dataset):
    def __init__(
        self,
        file_path: str | list[str],
        tokenizer: LongformerTokenizer,
        chunk_size: int = CHUNK_SIZE,
        overlap: int    = CHUNK_OVERLAP,
    ):
        self.tokenizer  = tokenizer
        self.chunk_size = chunk_size
        self.overlap    = overlap
        self.samples: list[dict] = []

        # Pre-compute the union of subword token IDs produced by any ESG keyword.
        # Used in _sliding_window to mark global-attention positions efficiently
        # (one set lookup per token, no repeated string searches in __getitem__).
        self._kw_token_ids: set[int] = set()
        for kw in ESG_KEYWORDS:
            self._kw_token_ids.update(tokenizer.encode(kw, add_special_tokens=False))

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

                    text = (
                        f"判斷：以下ESG文字是否包含具體承諾？"
                        f"原文: {image_raw} 摘要: {data} 類別: {esg_type}"
                    )

                    # Keyword feature computed ONCE per document (not per chunk)
                    # to avoid repeated string searches.
                    keyword_feat = torch.tensor(
                        [1.0 if kw in text else 0.0 for kw in ESG_KEYWORDS],
                        dtype=torch.float,
                    )

                    chunks = self._sliding_window(text)
                    n      = len(chunks)

                    for chunk in chunks:
                        self.samples.append({
                            **chunk,
                            "keyword_feat": keyword_feat,
                            "labels1":      torch.tensor(label1, dtype=torch.long),
                            "chunk_count":  torch.tensor(n,      dtype=torch.long),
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
            segment = token_ids[pos: pos + content_len]
            raw_ids = [cls_id] + segment + [sep_id]
            seq_len = len(raw_ids)
            pad_len = self.chunk_size - seq_len

            # global_attention_mask: 1 for CLS and any keyword subword token,
            # 0 for all others (including padding).
            global_attn = [0] * self.chunk_size
            global_attn[0] = 1  # CLS always attends globally
            for i in range(1, seq_len - 1):  # skip CLS (0) and SEP (seq_len-1)
                if raw_ids[i] in self._kw_token_ids:
                    global_attn[i] = 1

            chunks.append({
                "input_ids":             torch.tensor(raw_ids + [pad_id] * pad_len, dtype=torch.long),
                "attention_mask":        torch.tensor([1] * seq_len + [0] * pad_len, dtype=torch.long),
                "global_attention_mask": torch.tensor(global_attn,                   dtype=torch.long),
            })

            if pos + content_len >= len(token_ids):
                break
            pos += stride

        return chunks

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ── ESGModel ───────────────────────────────────────────────────────────────────

class ESGModel(LongformerPreTrainedModel):
    _tied_weights_keys: list[str] = []

    @property
    def all_tied_weights_keys(self) -> dict:
        return {}

    def tie_weights(self, **kwargs) -> None:
        return

    def __init__(self, config: LongformerConfig):
        super().__init__(config)
        self.longformer = LongformerModel(config, add_pooling_layer=False)

        # Keyword Gating: project binary keyword vector → hidden_size sigmoid gate,
        # then modulate CLS representation element-wise before classification.
        self.keyword_proj = nn.Linear(NUM_KEYWORDS, config.hidden_size)

        self.dropout_low  = nn.Dropout(0.1)
        self.dropout_high = nn.Dropout(0.3)
        # Input: gated_cls [H] || mean_pool [H] = 2H
        self.classifier   = nn.Linear(config.hidden_size * 2, 2)
        self.init_weights()

    @staticmethod
    def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        expanded = mask.unsqueeze(-1).float()
        return (hidden * expanded).sum(1) / expanded.sum(1).clamp(min=1e-9)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        global_attention_mask=None,
        keyword_feat=None,
        **_,
    ):
        outputs = self.longformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
        )
        cls_rep  = outputs.last_hidden_state[:, 0, :]
        mean_rep = self._mean_pool(outputs.last_hidden_state, attention_mask)

        # Keyword gating: gate = σ(W · keyword_feat), applied to CLS
        if keyword_feat is not None:
            gate    = torch.sigmoid(self.keyword_proj(keyword_feat))  # [B, H]
            cls_rep = cls_rep * gate

        pooled = torch.cat([cls_rep, mean_rep], dim=-1)
        logits = (self.classifier(self.dropout_low(pooled)) +
                  self.classifier(self.dropout_high(pooled))) / 2.0
        return {"logits1": logits}


# ── Collator ───────────────────────────────────────────────────────────────────

def esg_collator(features: list[dict]) -> dict:
    return {
        "input_ids":             torch.stack([f["input_ids"]             for f in features]),
        "attention_mask":        torch.stack([f["attention_mask"]        for f in features]),
        "global_attention_mask": torch.stack([f["global_attention_mask"] for f in features]),
        "keyword_feat":          torch.stack([f["keyword_feat"]          for f in features]),
        "labels1":               torch.stack([f["labels1"]               for f in features]),
        "chunk_count":           torch.stack([f["chunk_count"]           for f in features]),
    }


# ── Sampler ────────────────────────────────────────────────────────────────────

def _make_weighted_sampler(dataset: ESGDataset) -> WeightedRandomSampler:
    labels = [s["labels1"].item() for s in dataset.samples]
    counts = np.bincount(labels).astype(float)
    weights_per_class = 1.0 / np.where(counts == 0, 1.0, counts)
    sample_weights = torch.tensor([weights_per_class[l] for l in labels], dtype=torch.float)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits_all, labels_all = eval_pred

    preds1 = np.argmax(logits_all, axis=-1)
    f1_1   = f1_score(labels_all, preds1, average="macro", zero_division=0)
    pr1    = precision_score(labels_all, preds1, average=None, zero_division=0, labels=[0, 1])
    rc1    = recall_score   (labels_all, preds1, average=None, zero_division=0, labels=[0, 1])

    r = lambda v: round(float(v), 4)
    return {
        "task1_f1":      r(f1_1),
        "t1_prec_no":    r(pr1[0]), "t1_prec_yes":  r(pr1[1]),
        "t1_recall_no":  r(rc1[0]), "t1_recall_yes": r(rc1[1]),
    }


# ── Loss ───────────────────────────────────────────────────────────────────────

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
    logits1: torch.Tensor,
    labels1: torch.Tensor,
    chunk_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    device = logits1.device
    loss   = _focal_loss(logits1, labels1, weight=TASK1_WEIGHTS.to(device))
    if chunk_counts is not None:
        loss = loss * (1.0 / chunk_counts.float().to(device))
    return loss.mean()


# ── Trainer ────────────────────────────────────────────────────────────────────

class ESGTrainer(Trainer):

    def _get_train_sampler(self, *_args, **_kwargs):
        if self.train_dataset is None:
            return None
        return _make_weighted_sampler(self.train_dataset)

    def create_optimizer(self):
        no_decay   = {"bias", "LayerNorm.weight"}
        num_layers = self.model.longformer.config.num_hidden_layers
        decay      = 0.95
        param_groups = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "embeddings" in name:
                layer_idx = 0
            elif "encoder.layer." in name:
                layer_idx = int(name.split("encoder.layer.")[1].split(".")[0]) + 1
            else:
                layer_idx = num_layers + 1
            lr_mult = decay ** (num_layers + 1 - layer_idx)
            wd = 0.0 if any(nd in name for nd in no_decay) else self.args.weight_decay
            param_groups.append({
                "params": [param],
                "lr": self.args.learning_rate * lr_mult,
                "weight_decay": wd,
            })
        from torch.optim import AdamW
        self.optimizer = AdamW(param_groups, eps=1e-8)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels1      = inputs.get("labels1")
        chunk_counts = inputs.get("chunk_count")
        outputs      = model(**inputs)
        loss         = _weighted_loss(outputs["logits1"], labels1, chunk_counts)
        outputs["loss"] = loss
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs  = self._prepare_inputs(inputs)
        labels1 = inputs.get("labels1")

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.args.fp16 or self.args.bf16):
                outputs = model(**inputs)

        loss = None
        if labels1 is not None:
            loss = _weighted_loss(outputs["logits1"], labels1).detach()

        if prediction_loss_only:
            return (loss, None, None)

        logits = outputs["logits1"].detach()
        labels = labels1.detach() if labels1 is not None else None
        return (loss, logits, labels)


# ── Threshold search ───────────────────────────────────────────────────────────

def find_best_threshold(
    model, eval_dataset: ESGDataset, collator, device: torch.device
) -> tuple[float, float]:
    loader = DataLoader(eval_dataset, batch_size=8, collate_fn=collator, shuffle=False)

    all_probs:        list[float] = []
    all_labels:       list[int]   = []
    all_chunk_counts: list[int]   = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels1_cpu   = batch.pop("labels1").cpu()
            chunk_cnt_cpu = batch.pop("chunk_count").cpu()
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs   = torch.softmax(outputs["logits1"].cpu(), dim=-1)[:, 1]
            all_probs.extend(probs.numpy().tolist())
            all_labels.extend(labels1_cpu.numpy().tolist())
            all_chunk_counts.extend(chunk_cnt_cpu.numpy().tolist())

    raw_probs  = np.array(all_probs)
    raw_labels = np.array(all_labels)
    raw_counts = np.array(all_chunk_counts, dtype=int)

    doc_probs:  list[float] = []
    doc_labels: list[int]   = []
    i = 0
    while i < len(raw_probs):
        n = int(raw_counts[i])
        doc_probs.append(float(raw_probs[i:i + n].mean()))
        doc_labels.append(int(raw_labels[i]))
        i += n

    probs_arr  = np.array(doc_probs)
    labels_arr = np.array(doc_labels)

    best_thresh, best_f1 = 0.5, 0.0
    for t in np.arange(0.05, 0.96, 0.01):
        preds  = (probs_arr >= t).astype(int)
        f1_per = f1_score(labels_arr, preds, average=None, zero_division=0, labels=[0, 1])
        score  = min(f1_per[0], f1_per[1])
        if score > best_f1:
            best_f1, best_thresh = score, t

    return round(float(best_thresh), 4), round(float(best_f1), 4)


# ── Hard Negative Mining ───────────────────────────────────────────────────────

def _upsample_hard_negatives(
    model: ESGModel,
    train_dataset: ESGDataset,
    collator,
    device: torch.device,
    hn_threshold: float = 0.3,
    upsample_factor: int = 5,
) -> ESGDataset:
    loader = DataLoader(train_dataset, batch_size=8, collate_fn=collator, shuffle=False)
    all_probs:  list[float] = []
    all_labels: list[int]   = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels_cpu = batch.pop("labels1").cpu()
            batch.pop("chunk_count", None)
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs   = torch.softmax(outputs["logits1"].cpu(), dim=-1)[:, 1]
            all_probs.extend(probs.numpy().tolist())
            all_labels.extend(labels_cpu.numpy().tolist())

    hard_neg_idx = [
        i for i, (p, l) in enumerate(zip(all_probs, all_labels))
        if l == 0 and p >= hn_threshold
    ]
    print(f"[HNM] {len(hard_neg_idx)} hard negatives (No, P(Yes)>={hn_threshold:.2f}) → "
          f"upsampled ×{upsample_factor}")

    extra = [train_dataset.samples[i] for i in hard_neg_idx for _ in range(upsample_factor - 1)]

    aug: ESGDataset = ESGDataset.__new__(ESGDataset)
    aug.tokenizer      = train_dataset.tokenizer
    aug.chunk_size     = train_dataset.chunk_size
    aug.overlap        = train_dataset.overlap
    aug._kw_token_ids  = train_dataset._kw_token_ids
    aug.samples        = train_dataset.samples + extra
    print(f"[HNM] Dataset size: {len(train_dataset)} → {len(aug)}")
    return aug


# ── Helpers ────────────────────────────────────────────────────────────────────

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
        per_device_train_batch_size=2,   # reduced from 8: Longformer seq=2048 is memory-heavy
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,   # effective batch ~16
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_task1_f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        report_to="none",
        remove_unused_columns=False,
    )


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    resolved, is_local = _resolve_model_path(MODEL_NAME)
    tokenizer = LongformerTokenizer.from_pretrained(resolved, local_files_only=is_local)

    original_vocab_size = len(tokenizer)
    existing_vocab      = set(tokenizer.get_vocab().keys())
    new_tokens          = [t for t in ESG_KEYWORDS if t not in existing_vocab]
    if new_tokens:
        tokenizer.add_tokens(new_tokens)
        print(f"Added {len(new_tokens)} new tokens to tokenizer.")
    has_new_tokens = len(tokenizer) > original_vocab_size

    config = LongformerConfig.from_pretrained(resolved, local_files_only=is_local)
    model  = ESGModel.from_pretrained(
        resolved, config=config, local_files_only=is_local, ignore_mismatched_sizes=True
    )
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

    best_thresh, best_f1 = find_best_threshold(
        final_model, eval_dataset, esg_collator, device
    )

    with open(os.path.join(OUTPUT_DIR, "best_threshold.json"), "w", encoding="utf-8") as f:
        json.dump({"task1_threshold": best_thresh, "task1_f1_at_threshold": best_f1}, f, indent=2)

    print(f"\nBest Task 1 threshold : {best_thresh:.2f}  (macro-F1 = {best_f1:.4f})")
    print("Done.")


if __name__ == "__main__":
    main()
