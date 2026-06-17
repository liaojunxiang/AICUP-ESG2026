# ESG Sustainability Commitment Verification — AICUP 2026

自動分析台灣企業 ESG 永續報告書中的承諾語句，並對四個分類子任務進行預測。

---

## 競賽任務

輸入為從 ESG 報告書中擷取的文字片段，模型須輸出以下四個標籤：

| 欄位 | 說明 | 標籤 |
|------|------|------|
| `promise_status` | 是否包含明確未來承諾 | `Yes` / `No` |
| `evidence_status` | 承諾是否附有具體執行計畫或佐證 | `Yes` / `No` / `N/A` |
| `evidence_quality` | 佐證資料的清晰程度 | `Clear` / `Not Clear` / `Misleading` / `N/A` |
| `verification_timeline` | 承諾預計可驗證的時間點 | `already` / `within_2_years` / `between_2_and_5_years` / `more_than_5_years` / `N/A` |

**Cascade 規則**：`promise_status = No` 時，其餘三欄自動填 `N/A`。

---

## 方法架構

### MacBERT 雙流 Siamese（主力模型）

模型：`hfl/chinese-macbert-large`，四個子任務分別獨立訓練。

```
data 文字流 (SEQ_A=256)          extract_image VLM 流 (SEQ_B=256, overlap=64)
        │                                      │
    BertModel                             BertModel (共享權重)
  [CLS+mean pool]                       [CLS+mean pool]
        u                                      v
        └──────────────────┬──────────────────┘
                   [u, v, |u-v|, u*v]
                           │
                    3-Layer MLP
                           │
                         logit
```

- **長文處理**：`extract_image` 欄位以滑動視窗切成多 chunk，各 chunk 機率取平均後聚合為文件級預測
- **類別不平衡**：`WeightedRandomSampler` + Focal Loss (γ=2.0)，Task 1 的 No:Yes ≈ 1:4 時給 No 加權 4×
- **Hard Negative Mining**：第一階段訓練結束後，對預測錯誤的困難負例上採樣 5× 再訓練一輪
- **Threshold 調整**：在驗證集上暴力搜尋 0.10～0.90 最佳 macro-F1 閾值

### Qwen3-4B + LoRA（LLM 路線）

模型：`Qwen/Qwen3-4B`，使用 PEFT/LoRA + 4-bit 量化 (BitsAndBytes) 進行微調，以 causal LM 方式同時生成四個標籤的 JSON 輸出。

```
System Prompt（標籤定義 + 判斷要點）
+ data 文字 + extract_image 文字
        │
  Qwen3-4B (4-bit QLoRA, r=16, α=32)
        │
  生成固定格式 JSON
  {"task1": "Yes", "task2": "No", "task3": "N/A", "task4": "N/A"}
```

- 訓練：`esg_qwen3.5_lora_train.py`（MAX_LEN=5120，batch=1，grad_accum=4）
- 推論：`esg_qwen3_lora_infer.py`（批次解碼，regex 擷取 JSON）
- 含 Early Stopping（patience=3）與 oversample 稀有標籤

---

## 專案結構

```
ESG_AICUP2026/
├── chinese-macbert-large_train_task{1,2,3,4}.py   # MacBERT 訓練（各任務獨立）
├── chinese-macbert-large_test_task{1,2,3,4}.py    # MacBERT 推論 + 閾值套用
├── esg_qwen3.5_lora_train.py                      # Qwen3-4B LoRA 四任務訓練
├── esg_qwen3_lora_infer.py                        # Qwen3-4B LoRA 批次推論
├── requirements.txt
├── data/                                           # 資料集（csv / json / jsonl）
├── models/                                        # 訓練後模型權重（gitignore）
└── output/                                        # 預測結果輸出（gitignore）
```

---

## 環境安裝

```bash
pip install -r requirements.txt
```

主要依賴：`torch` (CUDA 12.8)、`transformers>=4.45`、`peft>=0.13`、`trl>=0.12`、`bitsandbytes>=0.43`、`datasets`、`scikit-learn`、`chromadb`、`PyMuPDF`、`opencc-python-reimplemented`

GPU 需求：MacBERT 訓練建議 VRAM ≥ 16 GB；Qwen3-4B QLoRA 建議 ≥ 24 GB。

---

## 訓練

### MacBERT

```bash
# 逐任務訓練
python chinese-macbert-large_train_task1.py
python chinese-macbert-large_train_task2.py
python chinese-macbert-large_train_task3.py
python chinese-macbert-large_train_task4.py
```

### Qwen3-4B LoRA

```bash
python esg_qwen3.5_lora_train.py
```

---

## 推論

### MacBERT

```bash
python chinese-macbert-large_test_task1.py
python chinese-macbert-large_test_task2.py
python chinese-macbert-large_test_task3.py
python chinese-macbert-large_test_task4.py
```

### Qwen3-4B LoRA

```bash
python esg_qwen3_lora_infer.py \
    --model_path ./models/esg_qwen3-4B_lora_tol/best_model \
    --input  ./data/vlm_predictions_from_qwen_test.jsonl \
    --output ./output/predictions.csv \
    --batch_size 8
```

---
