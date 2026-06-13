"""
ESG BERT Multi-Task Trainer — 四個子任務同時訓練
Model: ckiplab/bert-large-chinese (中研院 Academia Sinica, Taiwan)
       適合台灣公司 ESG 報告書的繁體中文文本

子任務定義:
  task1: 承諾識別  No=0, Yes=1                                     (2-class)
  task2: 支持證據  N/A=0, No=1, Yes=2                              (3-class)
  task3: 清晰度    N/A=0, Not_Clear=1, Clear=2, Misleading=3       (4-class)
  task4: 驗證時機  N/A=0, Already=1, Within_2Y=2, 2-5Y=3, >5Y=4   (5-class)

Cascade 規則 (推論時): task1=No → task2=N/A, task3=N/A, task4=N/A
"""

import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, WeightedRandomSampler
from transformers import (
    AutoTokenizer, AutoConfig,
    BertPreTrainedModel, BertModel, BertConfig,
    TrainingArguments, Trainer, EarlyStoppingCallback, TrainerCallback,
)
from sklearn.metrics import f1_score

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_DISCUSSIONS", "1")

# ─────────────────────────── 路徑設定 ────────────────────────────────────────
BASE_DIR   = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data"
TRAIN_FILE = os.path.join(BASE_DIR, "train.jsonl")
VAL_FILE   = os.path.join(BASE_DIR, "val.jsonl")

# ckiplab/bert-large-chinese: 中研院詞庫小組，專為繁體中文設計
# 備選: hfl/chinese-macbert-large (若 ckiplab 下載失敗可換此)
MODEL_NAME = "hfl/chinese-macbert-large"
OUTPUT_DIR = "./esg_ckiplab_multitask_output"

# ─────────────────────────── 超參數 ──────────────────────────────────────────
MAX_LEN    = 512      # 每個視窗大小
STRIDE     = 256      # 視窗滑動步長（重疊 256 token）
MAX_WINS   = 6        # 最多 6 個視窗，覆蓋約 3000+ token
BATCH      = 4        # 視窗數變多，縮小 batch 避免 OOM
GRAD_ACCUM = 8        # effective batch 維持 32 (4×8)
NUM_EPOCHS = 15
LR         = 2e-5
WARMUP_RATIO  = 0.1
FOCAL_GAMMA   = [2.0, 2.0, 2.5, 3.0]   # task1 / task2 / task3(稀有) / task4(極稀有)
EARLY_STOP_PATIENCE = 4

# ─────────────────────────── 標籤映射 ────────────────────────────────────────
# task1: No=0, Yes=1
T1_MAP = {
    "": 0, "no": 0, "0": 0,
    "yes": 1, "1": 1,
}

# task2: N/A=0, No=1, Yes=2
T2_MAP = {
    "": 0, "n/a": 0, "0": 0,
    "no": 1, "1": 1,
    "yes": 2, "2": 2,
}

# task3: N/A=0, Not Clear=1, Clear=2, Misleading=3
T3_MAP = {
    "": 0, "n/a": 0, "0": 0,
    "not clear": 1, "notclear": 1, "1": 1,
    "clear": 2, "2": 2,
    "misleading": 3, "3": 3,
}

# task4: N/A=0, Already=1, Within 2Y=2, 2-5Y=3, >5Y=4
T4_MAP = {
    "": 0, "n/a": 0, "0": 0,
    "already": 1, "1": 1,
    "within 2 years": 2, "within_2_years": 2, "within2years": 2, "2": 2,
    "between 2 and 5 years": 3, "between_2_and_5_years": 3, "2-5 years": 3,
    "between2and5years": 3, "3": 3,
    "more than 5 years": 4, "more_than_5_years": 4, "morethan5years": 4, "4": 4,
}

T1_NUM, T2_NUM, T3_NUM, T4_NUM = 2, 3, 4, 5

# ── 根據 train.jsonl 實際分佈計算的 inverse-frequency class weights ──────────
# 計算方式: w_i = max_count / count_i，再 clip 避免極端值
#
# task1  No=250  Yes=1094   → raw [4.38, 1.0]
T1_W = torch.tensor([4.4, 1.0])
#
# task2  N/A=250  No=197  Yes=897  → raw [3.59, 4.55, 1.0]
# No(197) 比 N/A(250) 還少，且兩者都遠少於 Yes(897)
T2_W = torch.tensor([3.6, 4.6, 1.0])
#
# task3  N/A=447  NotClear=156  Clear=739  Misleading=2(!!!)
#   Misleading 原始 raw_w = 369.5 → 強制 cap=30，避免壓垮梯度
#   ⚠ 警告：Misleading 訓練集僅 2 筆，模型極難泛化此類
T3_W = torch.tensor([1.7, 4.7, 1.0, 30.0])
#
# task4  N/A=250  Already=462  within_2Y=28  2-5Y=335  >5Y=269
#   within_2Y 原始 raw_w = 16.5，保留不 clip
#   ⚠ 警告：within_2Y 訓練集 28 筆，測試集 0 筆
T4_W = torch.tensor([1.9, 1.0, 16.5, 1.4, 1.7])


def _parse_labels(item: dict) -> tuple[int, int, int, int]:
    def g(m, k): return m.get(str(item.get(k, "")).strip().lower(), 0)
    return (g(T1_MAP, "task1"), g(T2_MAP, "task2"),
            g(T3_MAP, "task3"), g(T4_MAP, "task4"))


# ─────────────────────────── Dataset ─────────────────────────────────────────
class ESGDataset(Dataset):
    """
    Lazy-loading + 滑動視窗 dataset
    __init__: 只讀 JSON，存原始字串（不 tokenize）
    __getitem__: 將 data+extract_image 拼接後，以 STRIDE 步長切出最多 MAX_WINS 個視窗
    每個視窗: [CLS] chunk [SEP]，padding 到 MAX_LEN
    輸出 shape: input_ids / attention_mask → [MAX_WINS, MAX_LEN]
    """
    def __init__(self, file_paths, tokenizer, max_len: int = MAX_LEN):
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.raw: list[dict] = []       # 只存原始字串與標籤整數，不 tokenize
        fps = [file_paths] if isinstance(file_paths, str) else file_paths
        for fp in fps:
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    data = str(item.get("data", ""))
                    img  = str(item.get("extract_image", "") or "")
                    if not img.strip():
                        img = ""        # 空值保持空字串，不 fallback 到 data 避免重複 segment
                    t1, t2, t3, t4 = _parse_labels(item)
                    self.raw.append({
                        "data": data, "img": img,
                        "t1": t1, "t2": t2, "t3": t3, "t4": t4,
                    })

    def __len__(self): return len(self.raw)

    def __getitem__(self, i: int) -> dict:
        r    = self.raw[i]
        # 拼接兩段文字為單一序列，若 img 為空就直接用 data
        text = r["data"] + ("" if not r["img"] else " " + r["img"])

        # 全量 tokenize（不 padding / 不截斷），取 token id 列表
        token_ids = self.tokenizer(
            text,
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id
        win_size = self.max_len - 2          # 留給 [CLS] 和 [SEP]

        wins_ids, wins_mask = [], []
        start = 0
        while start < len(token_ids) and len(wins_ids) < MAX_WINS:
            chunk = token_ids[start : start + win_size]
            ids   = [cls_id] + chunk + [sep_id]
            mask  = [1] * len(ids)
            pad_n = self.max_len - len(ids)
            ids  += [pad_id] * pad_n
            mask += [0]      * pad_n
            wins_ids.append(ids)
            wins_mask.append(mask)
            start += STRIDE

        # 補零視窗，保持 batch collate 形狀一致
        while len(wins_ids) < MAX_WINS:
            wins_ids.append( [pad_id] * self.max_len)
            wins_mask.append([0]      * self.max_len)

        return {
            "input_ids":      torch.tensor(wins_ids,  dtype=torch.long),   # [W, L]
            "attention_mask": torch.tensor(wins_mask, dtype=torch.long),   # [W, L]
            "labels": torch.tensor([r["t1"], r["t2"], r["t3"], r["t4"]],
                                   dtype=torch.long),
        }


def print_label_stats(ds: ESGDataset, name: str = "Dataset"):
    labels = np.array([[r["t1"], r["t2"], r["t3"], r["t4"]] for r in ds.raw])  # [N, 4]
    for i, (task, num) in enumerate(
            [("task1", T1_NUM), ("task2", T2_NUM),
             ("task3", T3_NUM), ("task4", T4_NUM)]):
        cnt = np.bincount(labels[:, i], minlength=num)
        print(f"  [{name}] {task}: {cnt.tolist()}")


# ─────────────────────────── 模型 ────────────────────────────────────────────
class ESGMultiTaskBert(BertPreTrainedModel):
    """
    共享 BERT 主幹 + 四個分類頭 (head2/3/4 帶 task1 soft gate)
    forward 返回:
      training:   {"loss": scalar, "logits": [B, 14]}
      inference:  {"logits": [B, 14]}
    logits 排列: [t1:0-1 | t2:2-4 | t3:5-8 | t4:9-13]
    Gate: head2/3/4 輸入為 [pooled; softmax(l1.detach())]，感知 task1 判斷
    Loss: task2/3/4 只對 task1=Yes 的樣本計算 (cascade mask)
    """
    _tied_weights_keys: list = []

    @property
    def all_tied_weights_keys(self): return {}
    def tie_weights(self, **_): return

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert  = BertModel(config, add_pooling_layer=True)
        h      = config.hidden_size
        h_gate = h + T1_NUM   # head2/3/4 輸入: pooled (H) + task1 soft gate (2)

        def _head1(n_cls: int) -> nn.Module:
            return nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(h, h // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(h // 2, n_cls),
            )

        def _head(n_cls: int) -> nn.Module:
            return nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(h_gate, h_gate // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(h_gate // 2, n_cls),
            )

        self.head1 = _head1(T1_NUM)
        self.head2 = _head(T2_NUM)
        self.head3 = _head(T3_NUM)
        self.head4 = _head(T4_NUM)
        self.init_weights()

    def forward(
        self,
        input_ids=None,       # [B, W, L]
        attention_mask=None,  # [B, W, L]
        labels=None,          # [B, 4]
        token_type_ids=None,  # 滑動視窗不使用，保留避免 Trainer 傳入時報錯
        **kwargs,
    ):
        del token_type_ids, kwargs    # 明確丟棄，消除 unused-variable lint
        B, W, L = input_ids.shape

        # 展平成 [B*W, L]，批次餵入 BERT
        ids  = input_ids.view(B * W, L)
        mask = attention_mask.view(B * W, L)

        cls_all = self.bert(input_ids=ids, attention_mask=mask).pooler_output  # [B*W, H]
        cls_all = cls_all.view(B, W, -1)                                        # [B, W, H]

        # 有效視窗加權平均（padding-only 視窗 attention_mask 全零 → 不計入）
        win_mask = (attention_mask.sum(dim=-1) > 0).float().unsqueeze(-1)  # [B, W, 1]
        pooled   = (cls_all * win_mask).sum(dim=1)                          # [B, H]
        pooled   = pooled / win_mask.sum(dim=1).clamp(min=1.0)             # 平均

        # task1 head
        l1    = self.head1(pooled)                      # [B, 2]
        # soft gate: task1 機率注入下游頭，梯度不回流
        gate  = torch.softmax(l1.detach(), dim=-1)      # [B, 2]
        gated = torch.cat([pooled, gate], dim=-1)       # [B, H+2]

        l2 = self.head2(gated)                          # [B, 3]
        l3 = self.head3(gated)                          # [B, 4]
        l4 = self.head4(gated)                          # [B, 5]
        logits = torch.cat([l1, l2, l3, l4], dim=-1)   # [B, 14]

        loss = None
        if labels is not None:
            dev       = logits.device
            is_commit = (labels[:, 0] == 1).float().to(dev)

            l1_loss = _focal(l1, labels[:, 0], T1_W.to(dev), gamma=FOCAL_GAMMA[0])

            def masked_focal(lg, labs, weights, gamma):
                # task1=Yes 且 label 不是 N/A(0) 的樣本才計算
                valid = is_commit * (labs != 0).float().to(dev)
                ce    = nn.functional.cross_entropy(
                    lg, labs, weight=weights.to(dev), reduction="none"
                )
                pt    = torch.exp(-ce)
                focal = ((1 - pt) ** gamma) * ce
                return (focal * valid).sum() / (valid.sum() + 1e-8)

            loss = (l1_loss
                    + masked_focal(l2, labels[:, 1], T2_W, FOCAL_GAMMA[1])
                    + masked_focal(l3, labels[:, 2], T3_W, FOCAL_GAMMA[2])
                    + masked_focal(l4, labels[:, 3], T4_W, FOCAL_GAMMA[3]))

        return {"loss": loss, "logits": logits}


# ─────────────────────────── Cascade 規則 ───────────────────────────────────
def apply_cascade(p1: np.ndarray, p2: np.ndarray,
                  p3: np.ndarray, p4: np.ndarray):
    """Cascade 規則：task1=No(0) → task2/3/4 強制 N/A(0)"""
    no_mask = (p1 == 0)
    p2[no_mask] = 0
    p3[no_mask] = 0
    p4[no_mask] = 0
    return p1, p2, p3, p4


# ─────────────────────────── Focal Loss ──────────────────────────────────────
def _focal(logits: torch.Tensor, labels: torch.Tensor,
           weight: torch.Tensor | None = None,
           gamma: float = 2.0) -> torch.Tensor:
    ce = nn.functional.cross_entropy(
        logits, labels, weight=weight, reduction="none"
    )
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


# ─────────────────────────── WeightedSampler ─────────────────────────────────
def _make_sampler(dataset: ESGDataset) -> WeightedRandomSampler:
    """
    四個任務聯合採樣：每個任務獨立計算 inverse-frequency weight，相乘後歸一化。
    解決 task4 中 Within_2Y 等稀有類別幾乎看不到的問題。
    """
    labels = np.array([[r["t1"], r["t2"], r["t3"], r["t4"]] for r in dataset.raw])  # [N, 4]
    combined_w = np.ones(len(dataset), dtype=float)
    for i, (t_num, name) in enumerate(
            [(T1_NUM, "T1"), (T2_NUM, "T2"), (T3_NUM, "T3"), (T4_NUM, "T4")]):
        cnt   = np.bincount(labels[:, i], minlength=t_num).astype(float)
        cnt   = np.where(cnt == 0, 1.0, cnt)
        inv   = cnt.max() / cnt
        per_w = np.array([inv[l] for l in labels[:, i]])
        combined_w *= per_w
        print(f"[Sampler] {name} counts={cnt.astype(int).tolist()}")
    combined_w = np.clip(combined_w, 1.0, 20.0)    # 上限 20 倍，避免極端值
    sw = torch.tensor(combined_w / combined_w.sum(), dtype=torch.float)
    return WeightedRandomSampler(sw, len(sw), replacement=True)


# ─────────────────────────── ESGTrainer ──────────────────────────────────────
class ESGTrainer(Trainer):
    def _get_train_sampler(self, *_):
        return _make_sampler(self.train_dataset) if self.train_dataset else None

    def create_optimizer(self):
        no_decay = {"bias", "LayerNorm.weight"}
        params = [
            {"params": [p for n, p in self.model.named_parameters()
                        if not any(nd in n for nd in no_decay)],
             "weight_decay": 1e-2},
            {"params": [p for n, p in self.model.named_parameters()
                        if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0},
        ]
        from torch.optim import AdamW
        self.optimizer = AdamW(params, lr=self.args.learning_rate, eps=1e-8)
        return self.optimizer


# ─────────────────────────── 評估指標 ────────────────────────────────────────
def compute_metrics(eval_pred):
    """
    eval_pred.predictions: [N, 14]
    eval_pred.label_ids:   [N, 4]
    """
    logits_all, labels_all = eval_pred

    # 分割 logits
    p1 = np.argmax(logits_all[:,  :2], axis=-1)
    p2 = np.argmax(logits_all[:, 2:5], axis=-1)
    p3 = np.argmax(logits_all[:, 5:9], axis=-1)
    p4 = np.argmax(logits_all[:, 9:],  axis=-1)

    y1, y2, y3, y4 = (labels_all[:, 0], labels_all[:, 1],
                      labels_all[:, 2], labels_all[:, 3])

    p1, p2, p3, p4 = apply_cascade(p1, p2.copy(), p3.copy(), p4.copy())

    f1_t1 = f1_score(y1, p1, average="macro", zero_division=0)
    f1_t2 = f1_score(y2, p2, average="macro", zero_division=0)
    f1_t3 = f1_score(y3, p3, average="macro", zero_division=0)
    f1_t4 = f1_score(y4, p4, average="macro", zero_division=0)
    # 官方評分權重：task1=0.20, task2=0.30, task3=0.35, task4=0.15
    avg   = 0.20 * f1_t1 + 0.30 * f1_t2 + 0.35 * f1_t3 + 0.15 * f1_t4

    return {
        "f1_t1":  round(float(f1_t1), 4),
        "f1_t2":  round(float(f1_t2), 4),
        "f1_t3":  round(float(f1_t3), 4),
        "f1_t4":  round(float(f1_t4), 4),
        "avg_f1": round(float(avg),   4),
    }


class PerTaskF1Callback(TrainerCallback):
    """每次 eval 結束後將四個子任務的 F1 集中打印，方便觀察收斂曲線"""
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            metrics = {}
        keys = ["eval_f1_t1", "eval_f1_t2", "eval_f1_t3", "eval_f1_t4", "eval_avg_f1"]
        vals = {k.replace("eval_", ""): metrics.get(k) for k in keys
                if metrics.get(k) is not None}
        if vals:
            ep  = f"{state.epoch:.1f}" if state and state.epoch else "?"
            row = "  |  ".join(f"{k}={v:.4f}" for k, v in vals.items())
            print(f"  [Epoch {ep}] {row}")



def _compute_dynamic_weights(ds: ESGDataset):
    """根據訓練集實際分佈計算並更新全域 class weights (inverse-frequency, cap=15)"""
    global T1_W, T2_W, T3_W, T4_W
    labels = np.array([[r["t1"], r["t2"], r["t3"], r["t4"]] for r in ds.raw])
    new_weights = []
    for i, (t_num, name) in enumerate([
        (T1_NUM, "T1"), (T2_NUM, "T2"), (T3_NUM, "T3"), (T4_NUM, "T4")
    ]):
        cnt = np.bincount(labels[:, i], minlength=t_num).astype(float)
        cnt = np.where(cnt == 0, 1.0, cnt)
        w   = cnt.max() / cnt
        caps = {0: 15.0, 1: 15.0, 2: 30.0, 3: 15.0}   # T3 Misleading 只有 2 筆
        w   = np.clip(w, 1.0, caps[i])
        print(f"  [DynWeight] {name} counts={cnt.astype(int).tolist()} "
              f"weights={np.round(w, 2).tolist()}")
        new_weights.append(torch.tensor(w, dtype=torch.float))
    T1_W, T2_W, T3_W, T4_W = new_weights
    print("  [DynWeight] Global class weights updated.")


# ─────────────────────────── Main ────────────────────────────────────────────
def main():
    print(f"Model : {MODEL_NAME}")
    print(f"Train : {TRAIN_FILE}")
    print(f"Val   : {VAL_FILE}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading datasets...")
    train_ds = ESGDataset(TRAIN_FILE, tokenizer)
    val_ds   = ESGDataset(VAL_FILE,   tokenizer)
    print(f"  Train: {len(train_ds)} samples")
    print(f"  Val  : {len(val_ds)} samples")
    print_label_stats(train_ds, "Train")
    print_label_stats(val_ds,   "Val")

    # 計算動態 class weights（可覆蓋上方手動設定）
    _compute_dynamic_weights(train_ds)

    config = AutoConfig.from_pretrained(MODEL_NAME)
    model  = ESGMultiTaskBert.from_pretrained(MODEL_NAME, config=config)

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_ratio=WARMUP_RATIO,   # type: ignore[arg-type]
        lr_scheduler_type="cosine",
        weight_decay=1e-2,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="avg_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        dataloader_num_workers=0,
        report_to="none",
        label_names=["labels"],          # 告訴 Trainer labels 的 key
    )

    trainer = ESGTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE),
            PerTaskF1Callback(),
        ],
        processing_class=tokenizer,
    )

    print("\nStarting training...")
    trainer.train()

    best_dir = os.path.join(OUTPUT_DIR, "best_model")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    print(f"\nBest model saved → {best_dir}")

    # 測試集推論由外部腳本負責，此處只儲存模型權重


if __name__ == "__main__":
    main()
