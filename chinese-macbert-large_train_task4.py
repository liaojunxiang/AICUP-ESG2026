import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import (
    BertTokenizer, BertConfig, BertPreTrainedModel, BertModel,
    TrainingArguments, Trainer, EarlyStoppingCallback,
)
from sklearn.metrics import f1_score, precision_score, recall_score

os.environ.setdefault("HF_HUB_DISABLE_DISCUSSIONS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TRAIN_FILE = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\vlm_predictions_from_qwen_tol_train.jsonl"
VAL_FILE   = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\vlm_predictions_from_qwen_tol_val.jsonl"
MODEL_NAME = "hfl/chinese-macbert-large"
OUTPUT_DIR = "./esg_macbert_task4_output"

SEQ_A     = 256
SEQ_B     = 256
OVERLAP_B = 64
BATCH     = 8
GRAD_ACCUM = 2
NUM_EPOCHS = 15

# Already=0, Within2y=1, 2-5y=2, 5y+=3, N/A=4
# within_2y only ~30 samples → heavy weight + HNM ×10
TASK4_WEIGHTS = torch.tensor([1.0, 15.0, 1.5, 2.0, 2.0])
FOCAL_GAMMA   = 2.5

_LABEL_MAP = {
    "": 4, "n/a": 4, "4": 4,
    "already": 0, "0": 0,
    "within 2 years": 1, "within_2_years": 1, "within2years": 1, "1": 1,
    "between 2 and 5 years": 2, "between_2_and_5_years": 2, "2-5 years": 2,
    "between2and5years": 2, "2": 2,
    "more than 5 years": 3, "more_than_5_years": 3, "morethan5years": 3, "3": 3,
}

def _parse_label(raw) -> int:
    return _LABEL_MAP.get(str(raw).strip().lower(), 4)


class SiameseDataset(Dataset):
    def __init__(self, file_path, tokenizer):
        self.tokenizer = tokenizer
        self.samples: list[dict] = []
        fps = [file_path] if isinstance(file_path, str) else file_path
        for fp in fps:
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item  = json.loads(line)
                    data  = item.get("data", "")
                    img   = item.get("extract_image", "") or data
                    label = _parse_label(item.get("task4"))

                    text_a = (
                        f"任務:判斷ESG承諾的預期完成時間。"
                        f"Already=已完成或已實施或現況描述；"
                        f"Within2y=2025或2026年等近兩年內計畫；"
                        f"2to5y=2027至2029年等中期計畫；"
                        f"5yplus=2030年及以後的長期目標；"
                        f"N/A=無明確時間承諾或非ESG承諾。"
                        f"{data}"
                    )
                    enc_a    = self._enc_single(text_a, SEQ_A)
                    b_chunks = self._chunk(img)
                    n        = len(b_chunks)

                    for b_enc in b_chunks:
                        self.samples.append({
                            **{k + "_a": v for k, v in enc_a.items()},
                            **{k + "_b": v for k, v in b_enc.items()},
                            "labels4":     torch.tensor(label, dtype=torch.long),
                            "chunk_count": torch.tensor(n,     dtype=torch.long),
                        })

    def _enc_single(self, text: str, max_len: int) -> dict:
        ids = self.tokenizer.encode(text, add_special_tokens=False)[: max_len - 2]
        cls, sep, pad = (self.tokenizer.cls_token_id,
                         self.tokenizer.sep_token_id,
                         self.tokenizer.pad_token_id)
        raw = [cls] + ids + [sep]
        n = len(raw); p = max_len - n
        return {
            "input_ids":      torch.tensor(raw + [pad] * p, dtype=torch.long),
            "attention_mask": torch.tensor([1] * n + [0] * p, dtype=torch.long),
            "token_type_ids": torch.zeros(max_len, dtype=torch.long),
        }

    def _chunk(self, text: str) -> list[dict]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        cls, sep, pad = (self.tokenizer.cls_token_id,
                         self.tokenizer.sep_token_id,
                         self.tokenizer.pad_token_id)
        content_len = SEQ_B - 2
        stride = max(1, content_len - OVERLAP_B)
        chunks, pos = [], 0
        while True:
            seg  = ids[pos: pos + content_len]
            raw  = [cls] + seg + [sep]
            n    = len(raw); p = SEQ_B - n
            chunks.append({
                "input_ids":      torch.tensor(raw + [pad] * p, dtype=torch.long),
                "attention_mask": torch.tensor([1] * n + [0] * p, dtype=torch.long),
                "token_type_ids": torch.zeros(SEQ_B, dtype=torch.long),
            })
            if pos + content_len >= len(ids):
                break
            pos += stride
        return chunks

    def __len__(self): return len(self.samples)
    def __getitem__(self, i): return self.samples[i]


class SiameseBert(BertPreTrainedModel):
    _tied_weights_keys: list = []

    @property
    def all_tied_weights_keys(self): return {}
    def tie_weights(self, **_): return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        num_labels = getattr(config, "num_labels", 5)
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
    def _pool(hid: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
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
        return {"logits4": self.classifier(self.drop(x))}


def collate(batch: list[dict]) -> dict:
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def _make_sampler(dataset: SiameseDataset) -> WeightedRandomSampler:
    labels = [s["labels4"].item() for s in dataset.samples]
    counts = np.bincount(labels, minlength=5).astype(float)
    print(f"[Sampler] Already={int(counts[0])}, W2y={int(counts[1])}, 2-5y={int(counts[2])}, 5y+={int(counts[3])}, N/A={int(counts[4])}")
    w  = 1.0 / np.where(counts == 0, 1.0, counts)
    sw = torch.tensor([w[l] for l in labels], dtype=torch.float)
    return WeightedRandomSampler(sw, len(sw), replacement=True)


def _focal(logits: torch.Tensor, labels: torch.Tensor,
           weight: torch.Tensor | None = None, gamma: float = FOCAL_GAMMA) -> torch.Tensor:
    log_p = torch.log_softmax(logits, dim=-1)
    pt    = torch.exp(log_p).gather(1, labels.unsqueeze(1)).squeeze(1)
    lpt   = log_p.gather(1, labels.unsqueeze(1)).squeeze(1)
    fw    = (1 - pt) ** gamma
    if weight is not None:
        fw = weight[labels] * fw
    return -(fw * lpt)


def _loss(logits: torch.Tensor, labels: torch.Tensor,
          chunk_counts: torch.Tensor | None = None) -> torch.Tensor:
    loss = _focal(logits, labels, TASK4_WEIGHTS.to(logits.device))
    if chunk_counts is not None:
        loss = loss / chunk_counts.float().to(logits.device)
    return loss.mean()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    pr = precision_score(labels, preds, average=None, zero_division=0, labels=[0, 1, 2, 3, 4])
    rc = recall_score(labels, preds, average=None, zero_division=0, labels=[0, 1, 2, 3, 4])
    return {
        "task4_f1":      round(float(f1), 4),
        "t4_prec_al":    round(float(pr[0]), 4), "t4_prec_w2y":   round(float(pr[1]), 4),
        "t4_prec_2_5y":  round(float(pr[2]), 4), "t4_prec_5yp":   round(float(pr[3]), 4),
        "t4_prec_na":    round(float(pr[4]), 4),
        "t4_recall_al":  round(float(rc[0]), 4), "t4_recall_w2y": round(float(rc[1]), 4),
        "t4_recall_2_5y":round(float(rc[2]), 4), "t4_recall_5yp": round(float(rc[3]), 4),
        "t4_recall_na":  round(float(rc[4]), 4),
    }


class ESGTrainer(Trainer):
    def _get_train_sampler(self, *_):
        return _make_sampler(self.train_dataset) if self.train_dataset else None

    def create_optimizer(self):
        no_decay = {"bias", "LayerNorm.weight"}
        nl = self.model.bert.config.num_hidden_layers; decay = 0.95
        groups = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad: continue
            li = (0 if "embeddings" in name else
                  int(name.split("encoder.layer.")[1].split(".")[0]) + 1
                  if "encoder.layer." in name else nl + 1)
            wd = 0.0 if any(n in name for n in no_decay) else self.args.weight_decay
            groups.append({"params": [param], "lr": self.args.learning_rate * decay ** (nl + 1 - li),
                           "weight_decay": wd})
        from torch.optim import AdamW
        self.optimizer = AdamW(groups, eps=1e-8)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **_):
        labels = inputs.get("labels4")
        counts = inputs.get("chunk_count")
        out    = model(**inputs)
        loss   = _loss(out["logits4"], labels, counts)
        out["loss"] = loss
        return (loss, out) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **_):
        inputs = self._prepare_inputs(inputs)
        labels = inputs.get("labels4")
        counts = inputs.get("chunk_count")
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.args.fp16 or self.args.bf16):
                out = model(**inputs)
        loss = _loss(out["logits4"], labels, counts).detach() if labels is not None else None
        if prediction_loss_only:
            return (loss, None, None)
        return (loss, out["logits4"].detach(),
                labels.detach() if labels is not None else None)


def _run_inference(model, dataset: SiameseDataset, device):
    loader = DataLoader(dataset, batch_size=32, collate_fn=collate, shuffle=False)
    all_probs, all_labels, all_counts = [], [], []
    model.eval()
    with torch.no_grad():
        for b in loader:
            lbl = b.pop("labels4").cpu(); cnt = b.pop("chunk_count").cpu()
            b   = {k: v.to(device) for k, v in b.items()}
            p   = torch.softmax(model(**b)["logits4"].cpu(), dim=-1)
            all_probs.extend(p.tolist())
            all_labels.extend(lbl.tolist())
            all_counts.extend(cnt.tolist())
    return np.array(all_probs), np.array(all_labels), np.array(all_counts, dtype=int)


def _aggregate_chunks(raw_probs, raw_labels, raw_counts):
    doc_probs, doc_labels = [], []
    i = 0
    while i < len(raw_probs):
        n = int(raw_counts[i])
        doc_probs.append(raw_probs[i: i + n].mean(axis=0))
        doc_labels.append(int(raw_labels[i]))
        i += n
    return np.array(doc_probs), np.array(doc_labels)


def _upsample_hn(model, dataset: SiameseDataset, device) -> SiameseDataset:
    raw_p, raw_l, raw_c = _run_inference(model, dataset, device)
    p_arr, l_arr = _aggregate_chunks(raw_p, raw_l, raw_c)

    doc_chunk_starts: list[int] = []
    i = 0
    while i < len(raw_p):
        doc_chunk_starts.append(i)
        i += int(raw_c[i])

    extra = []
    # All Within2y ×10
    all_w2y = [d for d, l in enumerate(l_arr) if l == 1]
    print(f"[HNM] Within2y ALL: {len(all_w2y)} × 10")
    for d in all_w2y:
        s = doc_chunk_starts[d]; n = int(raw_c[s])
        for _ in range(9): extra.extend(dataset.samples[s: s + n])

    # Time-horizon confusions ×3 (2-5y misclassified as 5y+ or N/A)
    hn_t = [d for d, (p, l) in enumerate(zip(p_arr, l_arr))
            if l in (2, 3) and p.argmax() not in (2, 3)]
    print(f"[HNM] Time-horizon hard: {len(hn_t)} × 3")
    for d in hn_t:
        s = doc_chunk_starts[d]; n = int(raw_c[s])
        for _ in range(2): extra.extend(dataset.samples[s: s + n])

    aug = SiameseDataset.__new__(SiameseDataset)
    aug.tokenizer = dataset.tokenizer
    aug.samples   = dataset.samples + extra
    print(f"[HNM] Dataset: {len(dataset)} → {len(aug)}")
    return aug


def evaluate_final(model, eval_ds: SiameseDataset, device) -> dict:
    raw_p, raw_l, raw_c = _run_inference(model, eval_ds, device)
    p_arr, l_arr = _aggregate_chunks(raw_p, raw_l, raw_c)

    best_f1, best_w2b, best_nab = 0.0, 0.0, 0.0
    for w2b in np.arange(-0.2, 0.4, 0.05):
        for nab in np.arange(-0.2, 0.2, 0.05):
            adj = p_arr.copy(); adj[:, 1] += w2b; adj[:, 4] += nab
            preds = adj.argmax(axis=-1)
            f1 = f1_score(l_arr, preds, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1, best_w2b, best_nab = f1, float(w2b), float(nab)

    adj   = p_arr.copy(); adj[:, 1] += best_w2b; adj[:, 4] += best_nab
    preds = adj.argmax(axis=-1)
    pr    = precision_score(l_arr, preds, average=None, zero_division=0, labels=[0, 1, 2, 3, 4])
    rc    = recall_score(l_arr, preds, average=None, zero_division=0, labels=[0, 1, 2, 3, 4])
    f1_per = f1_score(l_arr, preds, average=None, zero_division=0, labels=[0, 1, 2, 3, 4])

    print(f"\n{'='*60}")
    print(f"  Task 4 Val Macro-F1 : {best_f1:.4f}  (w2y_bias={best_w2b:.2f}, na_bias={best_nab:.2f})")
    print(f"  {'Class':<22} {'Precision':>10} {'Recall':>10} {'F1':>8}")
    for i, name in enumerate(["Already", "Within 2y", "2-5y", "5y+", "N/A"]):
        print(f"  {name:<22} {pr[i]:>10.4f} {rc[i]:>10.4f} {f1_per[i]:>8.4f}")
    print(f"{'='*60}")

    return {
        "within2y_bias":      round(best_w2b, 3),
        "na_bias":            round(best_nab, 3),
        "task4_val_macro_f1": round(best_f1, 4),
        "task4_f1_already":   round(float(f1_per[0]), 4),
        "task4_f1_w2y":       round(float(f1_per[1]), 4),
        "task4_f1_2_5y":      round(float(f1_per[2]), 4),
        "task4_f1_5yplus":    round(float(f1_per[3]), 4),
        "task4_f1_na":        round(float(f1_per[4]), 4),
    }


def _resolve(name: str) -> tuple[str, bool]:
    hf   = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
    snap = os.path.join(hf, "hub", "models--" + name.replace("/", "--"), "snapshots")
    if os.path.isdir(snap):
        revs = sorted(os.listdir(snap))
        if revs:
            p = os.path.join(snap, revs[-1]); print(f"[Cache] {p}"); return p, True
    return name, False


def _targs(out: str, epochs: int, lr: float) -> TrainingArguments:
    return TrainingArguments(
        output_dir=out, num_train_epochs=epochs,
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=16,
        gradient_accumulation_steps=GRAD_ACCUM, learning_rate=lr,
        lr_scheduler_type="cosine", warmup_ratio=0.1, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_task4_f1", greater_is_better=True,
        logging_steps=50, fp16=torch.cuda.is_available(),
        dataloader_num_workers=0, report_to="none", remove_unused_columns=False,
    )


def main():
    resolved, local = _resolve(MODEL_NAME)
    tokenizer = BertTokenizer.from_pretrained(resolved, local_files_only=local)
    config    = BertConfig.from_pretrained(resolved, local_files_only=local)
    config.num_labels = 5
    model     = SiameseBert.from_pretrained(
        resolved, config=config, local_files_only=local, ignore_mismatched_sizes=True
    )

    train_ds = SiameseDataset(TRAIN_FILE, tokenizer)
    eval_ds  = SiameseDataset(VAL_FILE,   tokenizer)

    trainer = ESGTrainer(
        model=model, args=_targs(OUTPUT_DIR, NUM_EPOCHS, lr=3e-5),
        train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=collate, compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
    )
    trainer.train()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer.model.to(device)

    aug_train = _upsample_hn(trainer.model, train_ds, device)
    trainer2 = ESGTrainer(
        model=trainer.model, args=_targs(OUTPUT_DIR + "_hnm", 3, lr=5e-6),
        train_dataset=aug_train, eval_dataset=eval_ds,
        data_collator=collate, compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer2.train()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer2.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    final   = trainer2.model.eval().to(device)
    metrics = evaluate_final(final, eval_ds, device)

    with open(os.path.join(OUTPUT_DIR, "final_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "threshold_config.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Model saved → {OUTPUT_DIR}\nDone.")


if __name__ == "__main__":
    main()
