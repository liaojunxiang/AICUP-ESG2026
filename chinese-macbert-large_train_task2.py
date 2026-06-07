import json
import os
import random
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
    "持續", "推動", "導入", "承諾", "提升", "實現", "執行", "落實",
    "計畫", "強化", "達成", "減碳目標", "投入", "完成", "預計", "長期",
    "2030", "改善", "淨零排放", "永續報告書", "不實", "GRI", "2050", "建立",
    "多元共融", "再生能源", "降低", "已完成", "節能", "科學基礎", "職場安全", "永續發展",
    "推進", "具體目標", "節水", "擴大", "減少", "監測", "評估", "揭露",
    "永續", "公益", "綠能", "採用", "人權保障", "SASB", "旨在", "2028",
    "CO2", "目標設定", "2027", "獨立董事", "基準年", "循環經濟", "永續發展目標", "反貪腐",
    "近期", "GHG", "推廣", "在地採購", "用電", "SDGs", "認證", "2029",
    "空氣品質", "驗證", "碳足跡", "查核", "甲烷", "2026", "太陽能", "植樹",
    "污染防治", "內部控制", "模糊", "ESG", "2040", "員工培訓", "綠化", "碳費",
    "包容性", "生態保育", "增加",
]

TRAIN_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\train.jsonl"
EVAL_FILE_PATH  = [
    r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\val.jsonl"
]
MODEL_NAME  = "hfl/chinese-macbert-large"
OUTPUT_DIR  = "./esg_macbert_task2_output"
CHUNK_SIZE    = 512
CHUNK_OVERLAP = 96

SEED = 42

# N/A=0, No=1, Yes=2  (Sampler 負責平衡分布，weights 提供額外梯度訊號)
TASK2_WEIGHTS        = torch.tensor([1.0, 1.5, 1.0])
BINARY_TASK2_WEIGHTS = torch.tensor([1.5, 1.0])   # No vs Yes (binary cascade mode)
NUM_EPOCHS           = 8
USE_HNM              = True   # Set False to skip Phase 2 Hard Negative Mining

# NOTE: BINARY_MODE=True training works, but cascade evaluation (evaluate_final_metrics
# with task1_labels) is not yet correct — full_eval_dataset contains N/A docs that the
# 2-class model was never trained on, causing label/logit misalignment.
# Keep False until a proper two-dataset cascade eval is implemented.
BINARY_MODE = False

_LABEL1_MAP = {"": 0, "n/a": 0, "0": 0, "no": 0, "1": 1, "yes": 1}
_LABEL2_MAP = {"": 0, "n/a": 0, "0": 0, "no": 1, "1": 1, "yes": 2, "2": 2}

def _parse_label1(raw) -> int:
    return _LABEL1_MAP[str(raw).strip().lower()]

def _parse_label2(raw) -> int:
    return _LABEL2_MAP[str(raw).strip().lower()]


class ESGDataset(Dataset):
    def __init__(
        self,
        file_path: str | list[str],
        tokenizer: BertTokenizer,
        chunk_size: int  = CHUNK_SIZE,
        overlap: int     = CHUNK_OVERLAP,
        binary_mode: bool = False,
    ):
        self.tokenizer   = tokenizer
        self.chunk_size  = chunk_size
        self.overlap     = overlap
        self.binary_mode = binary_mode
        self.samples:      list[dict] = []
        self.doc_labels:   list[int]  = []
        self.task1_labels: list[int]  = []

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

                    if binary_mode and label2 == 0:  # skip N/A docs in binary mode
                        continue
                    if binary_mode:
                        label2 = label2 - 1  # No(1)→0, Yes(2)→1

                    prefix = (
                        "任務：判斷ESG承諾是否有具體執行計畫或支持佐證。"
                        "N/A=文字沒有ESG承諾或不適用；"
                        "No=有承諾但缺少具體計畫、佐證、量化指標或執行方式；"
                        "Yes=有承諾且包含具體計畫、行動、時程、量化目標、完成狀態、查核、認證或佐證。"
                        f"摘要：{data}。"
                        f"類別：{esg_type}。"
                        "原文："
                    )
                    chunks = self._sliding_window_with_prefix(prefix, image_raw)
                    n      = len(chunks)

                    current_doc_id = len(self.doc_labels)
                    self.doc_labels.append(label2)
                    self.task1_labels.append(label1)

                    for chunk in chunks:
                        self.samples.append({
                            **chunk,
                            "labels2":     torch.tensor(label2,        dtype=torch.long),
                            "chunk_count": torch.tensor(n,             dtype=torch.long),
                            "doc_id":      torch.tensor(current_doc_id, dtype=torch.long),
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

    def _sliding_window_with_prefix(self, prefix: str, body: str) -> list[dict]:
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        body_ids   = self.tokenizer.encode(body,   add_special_tokens=False)

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id

        max_body_len = self.chunk_size - 2 - len(prefix_ids)

        if max_body_len <= 32:
            prefix_ids   = prefix_ids[: self.chunk_size // 3]
            max_body_len = self.chunk_size - 2 - len(prefix_ids)

        stride = max_body_len - self.overlap
        if stride <= 0:
            stride = max(1, max_body_len)

        chunks: list[dict] = []
        pos = 0
        while True:
            body_segment = body_ids[pos: pos + max_body_len]
            raw_ids  = [cls_id] + prefix_ids + body_segment + [sep_id]
            seq_len  = len(raw_ids)
            pad_len  = self.chunk_size - seq_len

            chunks.append({
                "input_ids":      torch.tensor(raw_ids + [pad_id] * pad_len, dtype=torch.long),
                "attention_mask": torch.tensor([1] * seq_len + [0] * pad_len, dtype=torch.long),
                "token_type_ids": torch.zeros(self.chunk_size, dtype=torch.long),
            })

            if pos + max_body_len >= len(body_ids):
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

    def tie_weights(self, **kwargs) -> None:
        return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert         = BertModel(config)
        self.dropout_low  = nn.Dropout(0.1)
        self.dropout_high = nn.Dropout(0.3)
        num_classes = getattr(config, "num_labels2", 3)
        self.classifier   = nn.Linear(config.hidden_size * 2, num_classes)
        self.init_weights()

    @staticmethod
    def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        expanded = mask.unsqueeze(-1).float()
        return (hidden * expanded).sum(1) / expanded.sum(1).clamp(min=1e-9)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **_):
        outputs  = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_rep  = outputs.last_hidden_state[:, 0, :]
        mean_rep = self._mean_pool(outputs.last_hidden_state, attention_mask)
        pooled   = torch.cat([cls_rep, mean_rep], dim=-1)
        # Multi-sample dropout: average two dropout masks for regularization
        logits   = (self.classifier(self.dropout_low(pooled)) +
                    self.classifier(self.dropout_high(pooled))) / 2.0
        return {"logits2": logits}


def esg_collator(features: list[dict]) -> dict:
    return {
        "input_ids":      torch.stack([f["input_ids"]      for f in features]),
        "attention_mask": torch.stack([f["attention_mask"] for f in features]),
        "token_type_ids": torch.stack([f["token_type_ids"] for f in features]),
        "labels2":        torch.stack([f["labels2"]        for f in features]),
        "chunk_count":    torch.stack([f["chunk_count"]    for f in features]),
        "doc_id":         torch.stack([f["doc_id"]         for f in features]),
    }


def _make_weighted_sampler(dataset: ESGDataset) -> WeightedRandomSampler:
    labels    = [s["labels2"].item() for s in dataset.samples]
    minlength = 2 if dataset.binary_mode else 3
    counts    = np.bincount(labels, minlength=minlength).astype(float)
    weights_per_class = 1.0 / np.where(counts == 0, 1.0, counts)
    sample_weights = torch.tensor([weights_per_class[l] for l in labels], dtype=torch.float)
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)


def _apply_rule(rule: str, p: np.ndarray, t_no: float, t_na: float) -> int:
    if rule == "rule1":   # No → N/A → Yes
        return 1 if p[1] >= t_no else (0 if p[0] >= t_na else 2)
    elif rule == "rule2": # N/A → No → Yes
        return 0 if p[0] >= t_na else (1 if p[1] >= t_no else 2)
    else:                 # rule3: threshold or argmax fallback
        return 1 if p[1] >= t_no else (0 if p[0] >= t_na else int(np.argmax(p)))


def _find_optimal_thresholds(
    probs: np.ndarray, labels: np.ndarray
) -> tuple[str, float, float]:
    """3-rule 2D grid-search; returns (rule, t_no, t_na) with best macro-F1."""
    best_f1, best = 0.0, ("rule3", 0.20, 0.28)
    grid = np.arange(0.05, 0.65, 0.05)
    for rule in ("rule1", "rule2", "rule3"):
        for t_no in grid:
            for t_na in grid:
                preds = [_apply_rule(rule, p, t_no, t_na) for p in probs]
                f1    = f1_score(labels, preds, average="macro", zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best    = (rule, float(t_no), float(t_na))
    rule, t_no, t_na = best
    print(f"[Threshold] rule={rule}, t_no={t_no:.2f}, t_na={t_na:.2f} → macro-F1={best_f1:.4f}")
    return rule, t_no, t_na


def _topk_mean_pool(chunk_probs: np.ndarray, k: int = 2) -> np.ndarray:
    k = min(k, len(chunk_probs))
    scores = np.array([np.sort(chunk_probs[:, c])[-k:].mean() for c in range(chunk_probs.shape[1])])
    return scores / scores.sum()


def _max_pool_doc(chunk_probs: np.ndarray) -> np.ndarray:
    pooled = chunk_probs.max(axis=0)
    return pooled / pooled.sum()


def compute_metrics(eval_pred):
    logits_all, labels_all = eval_pred
    # labels_all: (N, 2) — col 0 = label2, col 1 = doc_id
    labels2_all = labels_all[:, 0]
    doc_ids     = labels_all[:, 1]

    # Numerically-stable softmax
    shifted = logits_all - logits_all.max(axis=-1, keepdims=True)
    exp     = np.exp(shifted)
    probs   = exp / exp.sum(axis=-1, keepdims=True)

    # Document-level top-2 mean pooling (matches evaluate_final_metrics)
    unique_docs = np.unique(doc_ids)
    doc_probs:  list[np.ndarray] = []
    doc_labels: list[int]        = []
    for d in unique_docs:
        mask = doc_ids == d
        doc_probs.append(_topk_mean_pool(probs[mask], k=2))
        doc_labels.append(int(labels2_all[mask][0]))

    doc_probs_arr  = np.array(doc_probs)
    doc_labels_arr = np.array(doc_labels)

    r = lambda v: round(float(v), 4)
    if BINARY_MODE:
        preds2 = np.argmax(doc_probs_arr, axis=1)
        f1_2   = f1_score(doc_labels_arr, preds2, average="macro", zero_division=0)
        pr2    = precision_score(doc_labels_arr, preds2, average=None, zero_division=0, labels=[0, 1])
        rc2    = recall_score   (doc_labels_arr, preds2, average=None, zero_division=0, labels=[0, 1])
        return {
            "task2_f1":      r(f1_2),
            "t2_prec_no":    r(pr2[0]), "t2_prec_yes":   r(pr2[1]),
            "t2_recall_no":  r(rc2[0]), "t2_recall_yes": r(rc2[1]),
        }
    else:
        # Threshold search — same decision logic as evaluate_final_metrics
        preds_argmax = np.argmax(doc_probs_arr, axis=1)
        f1_argmax    = f1_score(doc_labels_arr, preds_argmax, average="macro", zero_division=0)

        rule, t_no, t_na = _find_optimal_thresholds(doc_probs_arr, doc_labels_arr)
        preds_thresh = np.array([_apply_rule(rule, p, t_no, t_na) for p in doc_probs_arr])
        f1_thresh    = f1_score(doc_labels_arr, preds_thresh, average="macro", zero_division=0)

        preds2 = preds_thresh if f1_thresh >= f1_argmax else preds_argmax
        f1_2   = max(f1_thresh, f1_argmax)

        pr2 = precision_score(doc_labels_arr, preds2, average=None, zero_division=0, labels=[0, 1, 2])
        rc2 = recall_score   (doc_labels_arr, preds2, average=None, zero_division=0, labels=[0, 1, 2])
        return {
            "task2_f1":      r(f1_2),
            "t2_prec_na":    r(pr2[0]), "t2_prec_no":    r(pr2[1]), "t2_prec_yes":   r(pr2[2]),
            "t2_recall_na":  r(rc2[0]), "t2_recall_no":  r(rc2[1]), "t2_recall_yes": r(rc2[2]),
        }


def _weighted_loss(
    logits2: torch.Tensor,
    labels2: torch.Tensor,
    chunk_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    device = logits2.device
    loss   = nn.functional.cross_entropy(
        logits2, labels2,
        weight=(BINARY_TASK2_WEIGHTS if BINARY_MODE else TASK2_WEIGHTS).to(device),
        reduction="none",
    )
    if chunk_counts is not None:
        loss = loss * (1.0 / chunk_counts.float().to(device))
    return loss.mean()


class ESGTrainer(Trainer):

    def _get_train_sampler(self, *_):
        if self.train_dataset is None:
            return None
        return _make_weighted_sampler(self.train_dataset)

    def create_optimizer(self):
        no_decay   = {"bias", "LayerNorm.weight"}
        num_layers = self.model.bert.config.num_hidden_layers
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
                layer_idx = num_layers + 1  # classifier / pooler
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
        labels2      = inputs.get("labels2")
        chunk_counts = inputs.get("chunk_count")
        outputs      = model(**inputs)
        loss         = _weighted_loss(outputs["logits2"], labels2, chunk_counts)
        outputs["loss"] = loss
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs  = self._prepare_inputs(inputs)
        labels2      = inputs.get("labels2")
        doc_id       = inputs.get("doc_id")
        chunk_counts = inputs.get("chunk_count")

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.args.fp16 or self.args.bf16):
                outputs = model(**inputs)

        loss = None
        if labels2 is not None:
            loss = _weighted_loss(outputs["logits2"], labels2, chunk_counts).detach()

        if prediction_loss_only:
            return (loss, None, None)

        logits = outputs["logits2"].detach()
        if labels2 is not None and doc_id is not None:
            labels = torch.stack([labels2.detach(), doc_id.detach()], dim=1)
        else:
            labels = labels2.detach() if labels2 is not None else None
        return (loss, logits, labels)


def evaluate_final_metrics(
    model, eval_dataset: ESGDataset, collator, device: torch.device,
    task1_labels: np.ndarray | None = None,
) -> dict:
    loader = DataLoader(eval_dataset, batch_size=32, collate_fn=collator, shuffle=False)

    all_probs:  list[np.ndarray] = []
    all_labels: list[int]        = []
    all_chunk_counts: list[int]  = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels2_cpu   = batch.pop("labels2").cpu()
            chunk_cnt_cpu = batch.pop("chunk_count").cpu()
            batch.pop("doc_id", None)
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs   = torch.softmax(outputs["logits2"].cpu(), dim=-1)
            all_probs.extend(probs.numpy().tolist())
            all_labels.extend(labels2_cpu.numpy().tolist())
            all_chunk_counts.extend(chunk_cnt_cpu.numpy().tolist())

    raw_probs  = np.array(all_probs)
    raw_labels = np.array(all_labels)
    raw_counts = np.array(all_chunk_counts, dtype=int)

    # Try three pooling strategies; pick the one with best macro-F1
    pool_strategies = {
        "top2_mean": lambda c: _topk_mean_pool(c, k=2),
        "max":       _max_pool_doc,
        "mean":      lambda c: c.mean(axis=0),
    }

    best_f1     = -1.0
    best_result: dict = {}

    for pool_name, pool_fn in pool_strategies.items():
        doc_probs:  list[np.ndarray] = []
        doc_labels: list[int]        = []
        i = 0
        while i < len(raw_probs):
            n = int(raw_counts[i])
            doc_probs.append(pool_fn(raw_probs[i:i + n]))
            doc_labels.append(int(raw_labels[i]))
            i += n

        probs_arr  = np.array(doc_probs)
        labels_arr = np.array(doc_labels)

        if task1_labels is not None:
            # Cascade: Task1=No → N/A(0); Task1=Yes → binary argmax remapped to No(1)/Yes(2)
            preds_best = np.where(
                task1_labels == 0,
                0,
                np.argmax(probs_arr, axis=1) + 1,
            )
            f1_best = float(f1_score(labels_arr, preds_best, average="macro", zero_division=0))
            rule, t_no, t_na = "cascade", 0.5, 0.5
            print(f"[Pool={pool_name}] cascade macro-F1={f1_best:.4f}")
        else:
            preds_argmax = np.argmax(probs_arr, axis=1)
            f1_argmax    = float(f1_score(labels_arr, preds_argmax, average="macro", zero_division=0))

            rule, t_no, t_na = _find_optimal_thresholds(probs_arr, labels_arr)
            preds_thresh = np.array([_apply_rule(rule, p, t_no, t_na) for p in probs_arr])
            f1_thresh    = float(f1_score(labels_arr, preds_thresh, average="macro", zero_division=0))

            if f1_thresh >= f1_argmax:
                preds_best = preds_thresh
                f1_best    = f1_thresh
            else:
                preds_best = preds_argmax
                f1_best    = f1_argmax
                rule, t_no, t_na = "argmax", 0.5, 0.5

            print(f"[Pool={pool_name}] macro-F1={f1_best:.4f}")

        if f1_best > best_f1:
            best_f1 = f1_best
            f1_per  = f1_score(labels_arr, preds_best, average=None, zero_division=0, labels=[0, 1, 2]).tolist()
            best_result = {
                "task2_macro_f1": round(f1_best, 4),
                "task2_f1_na":    round(f1_per[0], 4),
                "task2_f1_no":    round(f1_per[1], 4),
                "task2_f1_yes":   round(f1_per[2], 4),
                "threshold_no":   round(t_no, 2),
                "threshold_na":   round(t_na, 2),
                "pool_strategy":  pool_name,
                "decision_rule":  rule,
            }

    return best_result


def _upsample_hard_negatives(
    model: ESGModel,
    train_dataset: ESGDataset,
    collator,
    device: torch.device,
    hn_threshold: float = 0.3,
    upsample_factor: int = 5,
) -> ESGDataset:
    """Run inference on training set; duplicate whole documents predicted as Yes."""
    loader = DataLoader(train_dataset, batch_size=32, collate_fn=collator, shuffle=False)
    all_probs:   list[np.ndarray] = []
    all_labels:  list[int]        = []
    all_doc_ids: list[int]        = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels_cpu  = batch.pop("labels2").cpu()
            doc_ids_cpu = batch.pop("doc_id").cpu()
            batch.pop("chunk_count", None)
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs   = torch.softmax(outputs["logits2"].cpu(), dim=-1)
            all_probs.extend(probs.numpy().tolist())
            all_labels.extend(labels_cpu.numpy().tolist())
            all_doc_ids.extend(doc_ids_cpu.numpy().tolist())

    # Aggregate chunk-level probs → document-level (top-2 mean)
    doc_prob_map:  dict[int, list[np.ndarray]] = {}
    doc_label_map: dict[int, int]              = {}
    for p, y, d in zip(all_probs, all_labels, all_doc_ids):
        d = int(d); y = int(y)
        doc_prob_map.setdefault(d, []).append(np.array(p))
        doc_label_map[d] = y

    # Hard docs: No(1) or N/A(0) where document-level P(Yes=2) >= threshold
    hard_doc_ids: set[int] = set()
    for d, ps in doc_prob_map.items():
        doc_p = _topk_mean_pool(np.array(ps), k=2)
        if doc_label_map[d] in {0, 1} and doc_p[2] >= hn_threshold:
            hard_doc_ids.add(d)

    print(f"[HNM] {len(hard_doc_ids)} hard documents (doc-level P(Yes)≥{hn_threshold}) → ×{upsample_factor}")

    extra = [
        s for s in train_dataset.samples
        if int(s["doc_id"]) in hard_doc_ids
        for _ in range(upsample_factor - 1)
    ]

    aug: ESGDataset = ESGDataset.__new__(ESGDataset)
    aug.tokenizer    = train_dataset.tokenizer
    aug.chunk_size   = train_dataset.chunk_size
    aug.overlap      = train_dataset.overlap
    aug.binary_mode  = train_dataset.binary_mode
    aug.doc_labels   = train_dataset.doc_labels[:]
    aug.task1_labels = train_dataset.task1_labels[:]
    aug.samples      = train_dataset.samples + extra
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
        learning_rate=lr,  # base LR; lower layers scaled by layer-wise decay
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_task2_f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        report_to="none",
        remove_unused_columns=False,
        seed=SEED,
        data_seed=SEED,
    )


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    resolved, is_local = _resolve_model_path(MODEL_NAME)
    tokenizer = BertTokenizer.from_pretrained(resolved, local_files_only=is_local)
    original_vocab_size = len(tokenizer)
    new_tokens = [t for t in ESG_KEYWORDS if t not in tokenizer.vocab]
    if new_tokens:
        tokenizer.add_tokens(new_tokens)
        print(f"Added {len(new_tokens)} new tokens to tokenizer.")
    has_new_tokens = len(tokenizer) > original_vocab_size

    config = BertConfig.from_pretrained(resolved, local_files_only=is_local)
    config.num_labels2 = 2 if BINARY_MODE else 3
    model  = ESGModel.from_pretrained(resolved, config=config, local_files_only=is_local, ignore_mismatched_sizes=True)
    if has_new_tokens:
        model.resize_token_embeddings(len(tokenizer))
        print(f"Embedding layer resized → {len(tokenizer)} tokens.")

    train_dataset = ESGDataset(TRAIN_FILE_PATH, tokenizer, binary_mode=BINARY_MODE)
    eval_dataset  = ESGDataset(EVAL_FILE_PATH,  tokenizer, binary_mode=BINARY_MODE)

    ml = 2 if BINARY_MODE else 3
    print("Train doc labels:", np.bincount(train_dataset.doc_labels, minlength=ml))
    print("Eval  doc labels:", np.bincount(eval_dataset.doc_labels,  minlength=ml))
    print("Train chunks:", len(train_dataset))
    print("Eval  chunks:", len(eval_dataset))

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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer.model.to(device)

    if not USE_HNM or BINARY_MODE:
        # Skip HNM: either disabled by USE_HNM flag, or binary mode (HNM assumes 3-class logits)
        trainer2 = trainer
    else:
        # ── Phase 2: Hard Negative Mining fine-tune ───────────────────────
        aug_train  = _upsample_hard_negatives(
            trainer.model, train_dataset, esg_collator, device,
            hn_threshold=0.5, upsample_factor=2,
        )
        hnm_output = OUTPUT_DIR + "_hnm"
        trainer2   = ESGTrainer(
            model=trainer.model,
            args=_training_args(hnm_output, epochs=2, lr=5e-6),
            train_dataset=aug_train,
            eval_dataset=eval_dataset,
            data_collator=esg_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )
        trainer2.train()
        # ── End Phase 2 ───────────────────────────────────────────────────

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer2.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved → {OUTPUT_DIR}")

    final_model = trainer2.model.eval()
    final_model.to(device)

    if BINARY_MODE:
        # Cascade eval requires two aligned datasets (binary model on No/Yes subset +
        # task1_labels for N/A override on full set).  Not yet implemented — guard here
        # so we never silently emit wrong metrics.
        raise NotImplementedError(
            "BINARY_MODE cascade evaluation is not yet implemented. "
            "Set BINARY_MODE=False to use the 3-class path."
        )
    metrics = evaluate_final_metrics(final_model, eval_dataset, esg_collator, device)

    with open(os.path.join(OUTPUT_DIR, "final_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nTask 2 final metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}" if isinstance(v, str) else f"  {k}: {v:.4f}")
    print("Done.")


if __name__ == "__main__":
    main()
