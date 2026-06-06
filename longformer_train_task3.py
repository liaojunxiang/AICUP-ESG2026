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
    "執行", "導入", "計畫", "提升", "推動", "承諾", "持續", "減碳目標"
    "達成", "強化", "擴大", "長期", "完成", "永續報告書", "評估", "審計"
    "公司治理", "SASB", "ESG", "推進", "CO2", "不實", "科學基礎", "建立"
    "職場安全", "監測", "公益", "改善", "落實", "GRI", "採用", "2030"
    "淨零排放", "目標設定", "驗證", "中期", "2050", "降低", "董事會", "溫室氣體"
    "資訊揭露", "節能", "社會責任", "內部控制", "揭露", "透明度", "永續", "再生能源"
    "風力發電", "近期", "認證", "生態保育", "TCFD", "2040", "碳足跡", "在地採購"
    "CSR", "循環經濟", "永續發展", "用電", "實現", "短期", "多元共融", "獨立董事"
    "報告", "今年", "模糊", "污染防治", "綠能", "節水", "碳費", "永續發展目標"
    "2027", "植樹", "投入", "ISO14001", "勞工安全", "弱勢群體", "反貪腐", "節能減碳"
    "2029"
]
NUM_KEYWORDS = len(ESG_KEYWORDS)

TRAIN_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\train.jsonl"
VAL_FILE_PATH   = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\val.jsonl"
EVAL_FILE_PATH  = [
    r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\val.jsonl",
    r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\test.jsonl",
]
MODEL_NAME  = "allenai/longformer-base-4096"
OUTPUT_DIR  = "./esg_longformer_task3_output"
CHUNK_SIZE    = 2048
CHUNK_OVERLAP = 256

# Clear=0, Not Clear=1, Misleading=2, N/A=3
TASK3_WEIGHTS = torch.tensor([1.5, 5.0, 10.0, 1.0])
FOCAL_GAMMA   = 2.5
MARGIN        = 0.2
NUM_EPOCHS    = 12

_LABEL3_MAP = {
    "": 3, "n/a": 3, "3": 3,
    "clear": 0, "0": 0,
    "not clear": 1, "not_clear": 1, "1": 1,
    "misleading": 2, "2": 2,
}

def _parse_label3(raw) -> int:
    return _LABEL3_MAP[str(raw).strip().lower()]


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
                    label3    = _parse_label3(item.get("task3", 3))

                    text = (
                        f"任務：判斷ESG承諾語義清晰度與漂綠風險。"
                        f"Clear=有明確ESG承諾且含具體數字或年份或比例目標；"
                        f"Not Clear=有ESG承諾但語義模糊缺乏量化指標；"
                        f"Misleading=ESG陳述有誇大或誤導有漂綠疑慮；"
                        f"N/A=非ESG承諾僅為一般業務或財務或背景描述。"
                        f"[原文] {image_raw} | 摘要: {data} | 類別: {esg_type}"
                    )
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
                            "labels3":      torch.tensor(label3, dtype=torch.long),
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

            global_attn    = [0] * self.chunk_size
            global_attn[0] = 1
            for i in range(1, seq_len - 1):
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


class ESGModel(LongformerPreTrainedModel):
    _tied_weights_keys: list[str] = []

    @property
    def all_tied_weights_keys(self) -> dict:
        return {}

    def tie_weights(self, **_) -> None:
        return

    def __init__(self, config: LongformerConfig):
        super().__init__(config)
        self.longformer   = LongformerModel(config, add_pooling_layer=False)
        self.keyword_proj = nn.Linear(NUM_KEYWORDS, config.hidden_size)
        self.dropout      = nn.Dropout(0.2)
        hidden = config.hidden_size
        self.classifier   = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 4),
        )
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
        outputs  = self.longformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
        )
        cls_vec  = outputs.last_hidden_state[:, 0]
        mean_vec = self._mean_pool(outputs.last_hidden_state, attention_mask)

        if keyword_feat is not None:
            gate    = torch.sigmoid(self.keyword_proj(keyword_feat))
            cls_vec = cls_vec * gate

        pooled = self.dropout(torch.cat([cls_vec, mean_vec], dim=-1))
        return {"logits3": self.classifier(pooled)}


def esg_collator(features: list[dict]) -> dict:
    return {
        "input_ids":             torch.stack([f["input_ids"]             for f in features]),
        "attention_mask":        torch.stack([f["attention_mask"]        for f in features]),
        "global_attention_mask": torch.stack([f["global_attention_mask"] for f in features]),
        "keyword_feat":          torch.stack([f["keyword_feat"]          for f in features]),
        "labels3":               torch.stack([f["labels3"]               for f in features]),
        "chunk_count":           torch.stack([f["chunk_count"]           for f in features]),
    }


def _make_weighted_sampler(dataset: ESGDataset) -> WeightedRandomSampler:
    labels = [s["labels3"].item() for s in dataset.samples]
    counts = np.bincount(labels, minlength=4).astype(float)
    print(f"[Sampler] Clear={int(counts[0])}, NotClear={int(counts[1])}, "
          f"Misleading={int(counts[2])}, N/A={int(counts[3])}")
    weights_per_class = 1.0 / np.where(counts == 0, 1.0, counts)
    sample_weights = torch.tensor([weights_per_class[l] for l in labels], dtype=torch.float)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def compute_metrics(eval_pred):
    logits_all, labels_all = eval_pred

    preds3 = np.argmax(logits_all, axis=-1)
    f1_3   = f1_score(labels_all, preds3, average="macro", zero_division=0)
    pr3    = precision_score(labels_all, preds3, average=None, zero_division=0, labels=[0, 1, 2, 3])
    rc3    = recall_score   (labels_all, preds3, average=None, zero_division=0, labels=[0, 1, 2, 3])

    r = lambda v: round(float(v), 4)
    return {
        "task3_f1":           r(f1_3),
        "t3_prec_clear":      r(pr3[0]), "t3_prec_notclear":  r(pr3[1]),
        "t3_prec_mislead":    r(pr3[2]), "t3_prec_na":        r(pr3[3]),
        "t3_recall_clear":    r(rc3[0]), "t3_recall_notclear": r(rc3[1]),
        "t3_recall_mislead":  r(rc3[2]), "t3_recall_na":      r(rc3[3]),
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
    logits3: torch.Tensor,
    labels3: torch.Tensor,
    chunk_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    device = logits3.device
    loss   = _focal_loss(logits3, labels3, weight=TASK3_WEIGHTS.to(device))
    if chunk_counts is not None:
        loss = loss * (1.0 / chunk_counts.float().to(device))
    return loss.mean()


class ESGTrainer(Trainer):

    def _get_train_sampler(self, *_):
        if self.train_dataset is None:
            return None
        return _make_weighted_sampler(self.train_dataset)

    def compute_loss(self, model, inputs, return_outputs=False, **_):
        labels3      = inputs.get("labels3")
        chunk_counts = inputs.get("chunk_count")
        outputs      = model(**inputs)
        loss         = _weighted_loss(outputs["logits3"], labels3, chunk_counts)
        outputs["loss"] = loss
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **_):
        inputs  = self._prepare_inputs(inputs)
        labels3 = inputs.get("labels3")

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.args.fp16 or self.args.bf16):
                outputs = model(**inputs)

        loss = None
        if labels3 is not None:
            loss = _weighted_loss(outputs["logits3"], labels3).detach()

        if prediction_loss_only:
            return (loss, None, None)

        logits = outputs["logits3"].detach()
        labels = labels3.detach() if labels3 is not None else None
        return (loss, logits, labels)


def _run_inference(model, dataset: ESGDataset, collator, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=8, collate_fn=collator, shuffle=False)
    all_probs, all_labels, all_counts = [], [], []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels_cpu = batch.pop("labels3").cpu()
            counts_cpu = batch.pop("chunk_count").cpu()
            batch      = {k: v.to(device) for k, v in batch.items()}
            outputs    = model(**batch)
            probs      = torch.softmax(outputs["logits3"].cpu(), dim=-1)
            all_probs.extend(probs.numpy().tolist())
            all_labels.extend(labels_cpu.numpy().tolist())
            all_counts.extend(counts_cpu.numpy().tolist())

    return np.array(all_probs), np.array(all_labels), np.array(all_counts, dtype=int)


def _aggregate_chunks(raw_probs: np.ndarray, raw_labels: np.ndarray, raw_counts: np.ndarray):
    doc_probs, doc_labels = [], []
    i = 0
    while i < len(raw_probs):
        n = int(raw_counts[i])
        doc_probs.append(raw_probs[i:i + n].mean(axis=0))
        doc_labels.append(int(raw_labels[i]))
        i += n
    return np.array(doc_probs), np.array(doc_labels)


def _calibrate_biases(probs_arr: np.ndarray, labels_arr: np.ndarray) -> tuple[float, float]:
    best_f1, best_nc, best_ml = 0.0, 0.0, 0.0
    for nc_bias in np.arange(0.0, 0.5, 0.025):
        for ml_bias in np.arange(0.0, 0.5, 0.025):
            adj = probs_arr.copy()
            adj[:, 1] += nc_bias
            adj[:, 2] += ml_bias
            preds = np.argmax(adj, axis=1)
            f1 = f1_score(labels_arr, preds, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1, best_nc, best_ml = f1, nc_bias, ml_bias
    print(f"[Calibration] nc_bias={best_nc:.3f}  ml_bias={best_ml:.3f}  macro-F1={best_f1:.4f}")
    return best_nc, best_ml


def evaluate_final_metrics(
    model, eval_dataset: ESGDataset, val_dataset: ESGDataset,
    collator, device: torch.device
) -> dict:
    raw_probs, raw_labels, raw_counts = _run_inference(model, eval_dataset, collator, device)
    probs_arr, labels_arr = _aggregate_chunks(raw_probs, raw_labels, raw_counts)

    val_probs, val_labels, val_counts = _run_inference(model, val_dataset, collator, device)
    vp_arr, vl_arr = _aggregate_chunks(val_probs, val_labels, val_counts)
    nc_bias, ml_bias = _calibrate_biases(vp_arr, vl_arr)

    adj_probs = probs_arr.copy()
    adj_probs[:, 1] += nc_bias
    adj_probs[:, 2] += ml_bias
    preds_arr = np.argmax(adj_probs, axis=1)

    f1_macro = float(f1_score(labels_arr, preds_arr, average="macro", zero_division=0))
    f1_per   = f1_score(labels_arr, preds_arr, average=None, zero_division=0, labels=[0, 1, 2, 3]).tolist()
    pr_per   = precision_score(labels_arr, preds_arr, average=None, zero_division=0, labels=[0, 1, 2, 3]).tolist()
    rc_per   = recall_score   (labels_arr, preds_arr, average=None, zero_division=0, labels=[0, 1, 2, 3]).tolist()
    acc      = float((preds_arr == labels_arr).mean())

    print(f"\n  Accuracy : {acc:.4f}")
    print(f"  Macro-F1 : {f1_macro:.4f}")
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>8}")
    for i, name in enumerate(["Clear", "Not Clear", "Misleading", "N/A"]):
        print(f"  {name:<12} {pr_per[i]:>10.4f} {rc_per[i]:>10.4f} {f1_per[i]:>8.4f}")

    return {
        "task3_macro_f1":      round(f1_macro,   4),
        "task3_acc":           round(acc,         4),
        "task3_f1_clear":      round(f1_per[0],  4),
        "task3_f1_not_clear":  round(f1_per[1],  4),
        "task3_f1_misleading": round(f1_per[2],  4),
        "task3_f1_na":         round(f1_per[3],  4),
        "not_clear_bias":      round(nc_bias,     4),
        "misleading_bias":     round(ml_bias,     4),
    }


def _upsample_hard_negatives(
    model: ESGModel,
    train_dataset: ESGDataset,
    collator,
    device: torch.device,
    mislead_factor: int   = 10,
    not_clear_factor: int = 5,
    clear_na_factor: int  = 4,
    hn_threshold: float   = 0.35,
) -> ESGDataset:
    raw_probs, raw_labels, _ = _run_inference(model, train_dataset, collator, device)
    all_probs  = raw_probs.tolist()
    all_labels = raw_labels.tolist()

    mislead_idx = [i for i, l in enumerate(all_labels) if l == 2]
    extra_mislead = [
        train_dataset.samples[i]
        for i in mislead_idx
        for _ in range(mislead_factor - 1)
    ]
    print(f"[HNM] {len(mislead_idx)} Misleading → ×{mislead_factor}")

    nc_hard_idx = [
        i for i, (p, l) in enumerate(zip(all_probs, all_labels))
        if l == 1 and (p[0] >= hn_threshold or p[3] >= hn_threshold)
    ]
    extra_nc = [
        train_dataset.samples[i]
        for i in nc_hard_idx
        for _ in range(not_clear_factor - 1)
    ]
    print(f"[HNM] {len(nc_hard_idx)} Not Clear hard (→Clear/N/A) → ×{not_clear_factor}")

    clear_na_idx = [
        i for i, (p, l) in enumerate(zip(all_probs, all_labels))
        if l == 0 and p[3] >= hn_threshold
    ]
    extra_clear = [
        train_dataset.samples[i]
        for i in clear_na_idx
        for _ in range(clear_na_factor - 1)
    ]
    print(f"[HNM] {len(clear_na_idx)} Clear hard (→N/A) → ×{clear_na_factor}")

    aug: ESGDataset = ESGDataset.__new__(ESGDataset)
    aug.tokenizer      = train_dataset.tokenizer
    aug.chunk_size     = train_dataset.chunk_size
    aug.overlap        = train_dataset.overlap
    aug._kw_token_ids  = train_dataset._kw_token_ids
    aug.samples        = train_dataset.samples + extra_mislead + extra_nc + extra_clear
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
        per_device_train_batch_size=2,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_task3_f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        report_to="none",
        remove_unused_columns=False,
    )


def main():
    resolved, is_local = _resolve_model_path(MODEL_NAME)
    tokenizer = LongformerTokenizer.from_pretrained(resolved, local_files_only=is_local)

    original_vocab_size = len(tokenizer)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[原文]"]})
    existing_vocab = set(tokenizer.get_vocab().keys())
    new_tokens     = [t for t in ESG_KEYWORDS if t not in existing_vocab]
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
    val_dataset   = ESGDataset(VAL_FILE_PATH,   tokenizer)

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
        mislead_factor=10, not_clear_factor=5, clear_na_factor=4, hn_threshold=0.35,
    )
    hnm_output = OUTPUT_DIR + "_hnm"
    trainer2 = ESGTrainer(
        model=trainer.model,
        args=_training_args(hnm_output, epochs=5, lr=5e-6),
        train_dataset=aug_train,
        eval_dataset=eval_dataset,
        data_collator=esg_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer2.train()
    # ── End Phase 2 ────────────────────────────────────────────────────────

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer2.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved → {OUTPUT_DIR}")

    final_model = trainer2.model.eval()
    final_model.to(device)

    metrics = evaluate_final_metrics(
        final_model, eval_dataset, val_dataset, esg_collator, device
    )

    with open(os.path.join(OUTPUT_DIR, "final_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    bias_cfg = {
        "not_clear_bias":  metrics["not_clear_bias"],
        "misleading_bias": metrics["misleading_bias"],
    }
    with open(os.path.join(OUTPUT_DIR, "threshold_config.json"), "w", encoding="utf-8") as f:
        json.dump(bias_cfg, f, indent=2)

    print(f"\nTask 3 final metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print("Done.")


if __name__ == "__main__":
    main()
