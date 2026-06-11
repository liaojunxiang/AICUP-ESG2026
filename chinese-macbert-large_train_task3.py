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
    "執行", "導入", "計畫", "提升", "推動", "承諾", "持續", "減碳目標",
    "達成", "強化", "擴大", "長期", "完成", "永續報告書", "評估", "審計",
    "公司治理", "SASB", "ESG", "推進", "CO2", "不實", "科學基礎", "建立",
    "職場安全", "監測", "公益", "改善", "落實", "GRI", "採用", "2030",
    "淨零排放", "目標設定", "驗證", "中期", "2050", "降低", "董事會", "溫室氣體",
    "資訊揭露", "節能", "社會責任", "內部控制", "揭露", "透明度", "永續", "再生能源",
    "風力發電", "近期", "認證", "生態保育", "TCFD", "2040", "碳足跡", "在地採購",
    "CSR", "循環經濟", "永續發展", "用電", "實現", "短期", "多元共融", "獨立董事",
    "報告", "今年", "模糊", "污染防治", "綠能", "節水", "碳費", "永續發展目標",
    "2027", "植樹", "投入", "ISO14001", "勞工安全", "弱勢群體", "反貪腐", "節能減碳",
    "2029",
]

TRAIN_FILE_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\train.jsonl"
VAL_FILE_PATH   = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\val.jsonl"
TEST_FILE_PATH  = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\test.jsonl"
MODEL_NAME  = "hfl/chinese-macbert-large"
OUTPUT_DIR  = "./esg_macbert_task3_output"
CHUNK_SIZE    = 512
CHUNK_OVERLAP = 50
SEED          = 42

# Clear=0, Not Clear=1, Misleading=2, N/A=3
# A (stable baseline):
TASK3_WEIGHTS = torch.tensor([1.2, 3.0, 6.0, 1.0])
FOCAL_GAMMA   = 1.5
MARGIN        = 0.0
# B (minority boost):  [1.5, 4.0, 8.0, 1.0]  gamma=2.0  margin=0.0
# C (Misleading recall low): [1.2, 3.0, 8.0, 1.0]  gamma=1.5  margin=0.0
NUM_EPOCHS    = 5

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
        tokenizer: BertTokenizer,
        chunk_size: int = CHUNK_SIZE,
        overlap: int    = CHUNK_OVERLAP,
    ):
        self.tokenizer  = tokenizer
        self.chunk_size = chunk_size
        self.overlap    = overlap
        self.samples: list[dict] = []
        self.doc_labels: list[int] = []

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

                    current_doc_id = len(self.doc_labels)
                    self.doc_labels.append(label3)

                    prefix = (
                        "任務：判斷 ESG 陳述屬於 Clear、Not Clear、Misleading 或 N/A。"
                        "Clear=有明確 ESG 承諾，且包含具體數字、年份、比例、目標、完成狀態、認證或查核。"
                        "Not Clear=有 ESG 承諾，但只有願景、方向、持續推動、強化、提升等模糊描述，缺少量化指標或具體佐證。"
                        "Misleading=ESG 陳述可能誇大、宣稱不實、缺乏依據、與事實矛盾，或有漂綠疑慮。"
                        "N/A=不是 ESG 承諾，或只是一般業務、財務、產品、背景、新聞描述。"
                        f"類別：{esg_type}。摘要：{data}。原文："
                    )
                    chunks = self._sliding_window_with_prefix(prefix, image_raw)
                    n      = len(chunks)

                    for chunk in chunks:
                        self.samples.append({
                            **chunk,
                            "labels3":     torch.tensor(label3,         dtype=torch.long),
                            "chunk_count": torch.tensor(n,              dtype=torch.long),
                            "doc_id":      torch.tensor(current_doc_id, dtype=torch.long),
                        })

    def _sliding_window_with_prefix(self, prefix: str, body: str) -> list[dict]:
        cls_id     = self.tokenizer.cls_token_id
        sep_id     = self.tokenizer.sep_token_id
        pad_id     = self.tokenizer.pad_token_id
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        body_ids   = self.tokenizer.encode(body,   add_special_tokens=False)

        content_len = self.chunk_size - 2          # room for CLS + SEP
        body_len    = content_len - len(prefix_ids)

        # guarantee at least 64 tokens of body so image_raw is always visible
        if body_len < 64:
            prefix_ids = prefix_ids[: content_len - 64]
            body_len   = 64

        stride = max(1, body_len - self.overlap)
        chunks, pos = [], 0
        while True:
            segment = prefix_ids + body_ids[pos: pos + body_len]
            raw_ids = [cls_id] + segment + [sep_id]
            seq_len = len(raw_ids)
            pad_len = self.chunk_size - seq_len
            chunks.append({
                "input_ids":      torch.tensor(raw_ids + [pad_id] * pad_len, dtype=torch.long),
                "attention_mask": torch.tensor([1] * seq_len + [0] * pad_len, dtype=torch.long),
                "token_type_ids": torch.zeros(self.chunk_size, dtype=torch.long),
            })
            if pos + body_len >= len(body_ids):
                break
            pos += stride
        return chunks

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class ESGModel(BertPreTrainedModel):
    """CLS + mean pool 雙特徵拼接 + 2 層 MLP classifier"""
    _tied_weights_keys: list[str] = []

    @property
    def all_tied_weights_keys(self) -> dict:
        return {}

    def tie_weights(self, **_) -> None:
        return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert    = BertModel(config)
        self.dropout = nn.Dropout(0.2)
        hidden = config.hidden_size
        self.classifier = nn.Sequential(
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

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **_):
        outputs  = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_vec  = outputs.last_hidden_state[:, 0]
        mean_vec = self._mean_pool(outputs.last_hidden_state, attention_mask)
        pooled   = self.dropout(torch.cat([cls_vec, mean_vec], dim=-1))
        return {"logits3": self.classifier(pooled)}


def esg_collator(features: list[dict]) -> dict:
    return {
        "input_ids":      torch.stack([f["input_ids"]      for f in features]),
        "attention_mask": torch.stack([f["attention_mask"] for f in features]),
        "token_type_ids": torch.stack([f["token_type_ids"] for f in features]),
        "labels3":        torch.stack([f["labels3"]        for f in features]),
        "chunk_count":    torch.stack([f["chunk_count"]    for f in features]),
        "doc_id":         torch.stack([f["doc_id"]         for f in features]),
    }


def _make_weighted_sampler(dataset: ESGDataset) -> WeightedRandomSampler:
    labels = [s["labels3"].item() for s in dataset.samples]
    counts = np.bincount(labels, minlength=4).astype(float)
    print(f"[Sampler] Class counts: Clear={int(counts[0])}, NotClear={int(counts[1])}, "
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

    # labels_all shape: (N, 2)  col-0=label, col-1=doc_id
    chunk_labels = labels_all[:, 0]
    doc_ids      = labels_all[:, 1]

    # softmax → mean-pool probs per document
    shifted   = logits_all - logits_all.max(axis=-1, keepdims=True)
    exp       = np.exp(shifted)
    probs_all = exp / exp.sum(axis=-1, keepdims=True)

    unique_docs = np.unique(doc_ids)
    doc_probs, doc_labels = [], []
    for did in unique_docs:
        mask = doc_ids == did
        doc_probs.append(probs_all[mask].mean(axis=0))
        doc_labels.append(int(chunk_labels[mask][0]))
    doc_probs  = np.array(doc_probs)
    doc_labels = np.array(doc_labels)

    preds3 = np.argmax(doc_probs, axis=-1)
    f1_3 = f1_score(doc_labels, preds3, average="macro", zero_division=0)
    pr3  = precision_score(doc_labels, preds3, average=None, zero_division=0, labels=[0, 1, 2, 3])
    rc3  = recall_score   (doc_labels, preds3, average=None, zero_division=0, labels=[0, 1, 2, 3])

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
        doc_id  = inputs.get("doc_id")

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.args.fp16 or self.args.bf16):
                outputs = model(**inputs)

        loss = None
        if labels3 is not None:
            loss = _weighted_loss(outputs["logits3"], labels3).detach()

        if prediction_loss_only:
            return (loss, None, None)

        logits = outputs["logits3"].detach()
        labels = (
            torch.stack([labels3.detach(), doc_id.detach()], dim=1)
            if labels3 is not None and doc_id is not None
            else labels3.detach() if labels3 is not None else None
        )
        return (loss, logits, labels)


def _run_inference(model, dataset: ESGDataset, collator, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (probs, labels, doc_ids) arrays — all chunk-level, shuffle=False."""
    loader = DataLoader(dataset, batch_size=32, collate_fn=collator, shuffle=False)
    all_probs, all_labels, all_doc_ids = [], [], []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels_cpu  = batch.pop("labels3").cpu()
            doc_ids_cpu = batch.pop("doc_id").cpu()
            batch.pop("chunk_count", None)
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs   = torch.softmax(outputs["logits3"].cpu(), dim=-1)
            all_probs.extend(probs.numpy().tolist())
            all_labels.extend(labels_cpu.numpy().tolist())
            all_doc_ids.extend(doc_ids_cpu.numpy().tolist())

    return np.array(all_probs), np.array(all_labels), np.array(all_doc_ids, dtype=int)


def _max_pool_doc(chunk_probs: np.ndarray) -> np.ndarray:
    pooled = chunk_probs.max(axis=0)
    return pooled / pooled.sum()


def _topk_mean_pool(chunk_probs: np.ndarray, k: int = 2) -> np.ndarray:
    k = min(k, len(chunk_probs))
    scores = np.array([
        np.sort(chunk_probs[:, c])[-k:].mean()
        for c in range(chunk_probs.shape[1])
    ])
    return scores / scores.sum()


_POOL_STRATEGIES = {
    "mean":      lambda c: c.mean(axis=0),
    "max":       _max_pool_doc,
    "top2_mean": lambda c: _topk_mean_pool(c, k=2),
}


def _aggregate_chunks_by_doc(
    raw_probs: np.ndarray,
    raw_labels: np.ndarray,
    raw_doc_ids: np.ndarray,
    pool_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool chunks by doc_id; order of unique docs follows np.unique (sorted)."""
    if pool_fn is None:
        pool_fn = lambda c: c.mean(axis=0)
    doc_probs, doc_labels = [], []
    for did in np.unique(raw_doc_ids):
        mask = raw_doc_ids == did
        doc_probs.append(pool_fn(raw_probs[mask]))
        doc_labels.append(int(raw_labels[mask][0]))
    return np.array(doc_probs), np.array(doc_labels)


def _apply_task3_rule(p: np.ndarray, t_ml: float, t_nc: float, t_na: float) -> int:
    # Misleading first: rarest class, prioritise when confident
    if p[2] >= t_ml:
        return 2
    if p[1] >= t_nc:
        return 1
    if p[3] >= t_na:
        return 3
    return int(np.argmax(p))


def _find_task3_thresholds(
    probs_arr: np.ndarray, labels_arr: np.ndarray
) -> tuple[float, float, float]:
    best_f1 = -1.0
    best = (0.25, 0.25, 0.25)
    for t_ml in np.arange(0.05, 0.75, 0.05):
        for t_nc in np.arange(0.05, 0.75, 0.05):
            for t_na in np.arange(0.05, 0.75, 0.05):
                preds = np.array([
                    _apply_task3_rule(p, t_ml, t_nc, t_na)
                    for p in probs_arr
                ])
                f1 = f1_score(labels_arr, preds, average="macro", zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best = (float(t_ml), float(t_nc), float(t_na))
    print(
        f"[Threshold] t_ml={best[0]:.2f}, t_nc={best[1]:.2f}, t_na={best[2]:.2f}, "
        f"macro-F1={best_f1:.4f}"
    )
    return best


def evaluate_final_metrics(
    model, eval_dataset: ESGDataset, val_dataset: ESGDataset,
    collator, device: torch.device
) -> dict:
    # run inference (raw chunk probabilities, no aggregation yet)
    raw_probs, raw_labels, raw_doc_ids = _run_inference(model, eval_dataset, collator, device)
    val_probs, val_labels, val_doc_ids = _run_inference(model, val_dataset,  collator, device)

    # select best pooling strategy + thresholds on val set
    best_pool_name, best_pool_f1 = "mean", -1.0
    best_t_ml, best_t_nc, best_t_na = 0.25, 0.25, 0.25
    for name, pool_fn in _POOL_STRATEGIES.items():
        vp_arr, vl_arr = _aggregate_chunks_by_doc(val_probs, val_labels, val_doc_ids, pool_fn)
        t_ml, t_nc, t_na = _find_task3_thresholds(vp_arr, vl_arr)
        preds = np.array([_apply_task3_rule(p, t_ml, t_nc, t_na) for p in vp_arr])
        f1 = f1_score(vl_arr, preds, average="macro", zero_division=0)
        print(f"[PoolSelect] {name}: macro-F1={f1:.4f}  "
              f"(t_ml={t_ml:.2f}, t_nc={t_nc:.2f}, t_na={t_na:.2f})")
        if f1 > best_pool_f1:
            best_pool_name, best_pool_f1 = name, f1
            best_t_ml, best_t_nc, best_t_na = t_ml, t_nc, t_na
    print(f"[PoolSelect] Best pooling: {best_pool_name}  val macro-F1={best_pool_f1:.4f}")

    # aggregate test chunks with best pooling, then apply thresholds
    probs_arr, labels_arr = _aggregate_chunks_by_doc(
        raw_probs, raw_labels, raw_doc_ids, _POOL_STRATEGIES[best_pool_name]
    )
    preds_arr = np.array([
        _apply_task3_rule(p, best_t_ml, best_t_nc, best_t_na) for p in probs_arr
    ])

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
        "task3_macro_f1":      round(f1_macro,    4),
        "task3_acc":           round(acc,          4),
        "task3_f1_clear":      round(f1_per[0],   4),
        "task3_f1_not_clear":  round(f1_per[1],   4),
        "task3_f1_misleading": round(f1_per[2],   4),
        "task3_f1_na":         round(f1_per[3],   4),
        "t_ml":                round(best_t_ml,   4),
        "t_nc":                round(best_t_nc,   4),
        "t_na":                round(best_t_na,   4),
        "pool_strategy":       best_pool_name,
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
    """
    Document-level HNM: aggregate chunk probs per doc, identify hard docs,
    then duplicate ALL chunks of each hard document.
    - ALL Misleading docs × mislead_factor
    - Not Clear docs misclassified as Clear/N/A × not_clear_factor
    - Clear docs misclassified as N/A × clear_na_factor
    """
    raw_probs, raw_labels, _ = _run_inference(model, train_dataset, collator, device)

    # build doc_id → chunk indices mapping (order preserved since shuffle=False)
    doc_chunk_idx: dict[int, list[int]] = {}
    for cidx, sample in enumerate(train_dataset.samples):
        did = int(sample["doc_id"].item())
        doc_chunk_idx.setdefault(did, []).append(cidx)

    # aggregate chunk probs to doc level (mean pool)
    doc_probs:  dict[int, np.ndarray] = {}
    doc_labels: dict[int, int]        = {}
    for did, idxs in doc_chunk_idx.items():
        doc_probs[did]  = raw_probs[idxs].mean(axis=0)
        doc_labels[did] = int(raw_labels[idxs[0]])  # all chunks share the same label

    all_doc_ids = sorted(doc_chunk_idx.keys())

    # identify hard documents
    mislead_docs = [did for did in all_doc_ids if doc_labels[did] == 2]
    nc_hard_docs = [
        did for did in all_doc_ids
        if doc_labels[did] == 1
        and (doc_probs[did][0] >= hn_threshold or doc_probs[did][3] >= hn_threshold)
    ]
    clear_na_docs = [
        did for did in all_doc_ids
        if doc_labels[did] == 0 and doc_probs[did][3] >= hn_threshold
    ]

    def _dup_doc_chunks(doc_ids: list[int], factor: int) -> list[dict]:
        return [
            train_dataset.samples[cidx]
            for did in doc_ids
            for cidx in doc_chunk_idx[did]
            for _ in range(factor - 1)
        ]

    extra_mislead = _dup_doc_chunks(mislead_docs,  mislead_factor)
    extra_nc      = _dup_doc_chunks(nc_hard_docs,  not_clear_factor)
    extra_clear   = _dup_doc_chunks(clear_na_docs, clear_na_factor)

    print(f"[HNM] {len(mislead_docs)} Misleading docs → all chunks ×{mislead_factor}")
    print(f"[HNM] {len(nc_hard_docs)} Not Clear hard docs → all chunks ×{not_clear_factor}")
    print(f"[HNM] {len(clear_na_docs)} Clear hard docs → all chunks ×{clear_na_factor}")

    aug: ESGDataset = ESGDataset.__new__(ESGDataset)
    aug.tokenizer  = train_dataset.tokenizer
    aug.chunk_size = train_dataset.chunk_size
    aug.overlap    = train_dataset.overlap
    aug.doc_labels = train_dataset.doc_labels
    aug.samples    = train_dataset.samples + extra_mislead + extra_nc + extra_clear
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
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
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
    val_dataset   = ESGDataset(VAL_FILE_PATH,   tokenizer)
    test_dataset  = ESGDataset(TEST_FILE_PATH,  tokenizer)

    trainer = ESGTrainer(
        model=model,
        args=_training_args(OUTPUT_DIR, NUM_EPOCHS, lr=2e-5),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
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
        mislead_factor=5, not_clear_factor=3, clear_na_factor=2, hn_threshold=0.45,
    )
    hnm_output = OUTPUT_DIR + "_hnm"
    trainer2 = ESGTrainer(
        model=trainer.model,
        args=_training_args(hnm_output, epochs=3, lr=5e-6),
        train_dataset=aug_train,
        eval_dataset=val_dataset,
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
        final_model, test_dataset, val_dataset, esg_collator, device
    )

    # save decision threshold config alongside model
    with open(os.path.join(OUTPUT_DIR, "final_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    bias_cfg = {
        "t_ml":          metrics["t_ml"],
        "t_nc":          metrics["t_nc"],
        "t_na":          metrics["t_na"],
        "pool_strategy": metrics["pool_strategy"],
    }
    with open(os.path.join(OUTPUT_DIR, "threshold_config.json"), "w", encoding="utf-8") as f:
        json.dump(bias_cfg, f, indent=2)

    print(f"\nTask 3 final metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print("Done.")


if __name__ == "__main__":
    main()
