# fmt: off
# isort: off
import os
# 解決環境與權限警告 (必須在 torch 等依賴 C++ 的套件前設定)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
# isort: on
# fmt: on

import json
import torch
import numpy as np
import mlflow
import re
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.feature_extraction.text import TfidfVectorizer

# ================= 1. 強特徵工程 (Hybrid Feature Engineering) =================
class ESGFeatureEngineer:
    def __init__(self, top_keywords=None):
        self.top_keywords = top_keywords if top_keywords else []
        # Delta 關鍵詞：代表變動、增量或目標達成
        self.delta_keywords = ["增加", "減少", "提升", "降低", "改善", "優化", "增長", "縮減", "達成", "落實", "推進", "轉型"]
        
    def fit(self, texts, labels, top_n=30):
        print(f"🔍 正在訓練 TF-IDF 提取強相關詞彙 (Top {top_n})...")
        vectorizer = TfidfVectorizer(max_features=1000, stop_words=None)
        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        
        # 找出 Yes 類別 (承諾句) 中權重最高的詞
        yes_indices = [i for i, l in enumerate(labels) if l == 1]
        if not yes_indices: return
        
        yes_tfidf = tfidf_matrix[yes_indices].mean(axis=0).A1
        top_indices = yes_tfidf.argsort()[-top_n:][::-1]
        self.top_keywords = [feature_names[i] for i in top_indices]
        print(f"✅ 提取出的強特徵詞: {self.top_keywords[:10]}...")

    def get_header(self, text):
        """產生特徵標頭 (Feature Header)"""
        features = []
        # 1. 時間/年份特徵 (未來目標的時序標記)
        if re.search(r"20[2-5][0-9]", text):
            features.append("[時序]")
        
        # 2. 量化特徵 (Quantitative Evidence)
        if re.search(r"\d+(\.\d+)?%|(噸|度|MW|GJ|公斤|公噸|人次|小時)", text):
            features.append("[量化]")
            
        # 3. 增量/動作特徵 (Delta/Action)
        deltas = [w for w in self.delta_keywords if w in text]
        if deltas:
            features.append(f"[動作:{deltas[0]}]")
            
        # 4. 領域強特徵詞 (TF-IDF 語意特徵)
        keys = [w for w in self.top_keywords if w in text]
        if keys:
            features.append(f"[核心:{keys[0]}]")
            
        return "".join(features)

    def inject(self, text):
        """將特徵標頭注入文本前端，引導 BERT 關注強特徵"""
        header = self.get_header(text)
        if header:
            return f"{header} {text}"
        return text

# ================= 參數設定 =================
MODEL_ID = "hfl/chinese-macbert-large"
TRAIN_DATA_PATH = "C:\\Users\\liaojunxiang\\Desktop\\AI CUP TEST1\\vlmbert_data\\vlmbert_train_800.json"
VAL_DATA_PATH = "C:\\Users\\liaojunxiang\\Desktop\\AI CUP TEST1\\vlmbert_data\\vlmbert_val_100.json"
OUTPUT_DIR = "models/checkpoints/macbert-large-esg-v3-hybrid"

label2id = {"No": 0, "Yes": 1}
id2label = {0: "No", 1: "Yes"}

# ================= 2. 資料讀取與特徵注入 =================
def load_and_preprocess(train_path, val_path):
    print(f"正在讀取資料並套用 Hybrid 優化...")
    with open(train_path, 'r', encoding='utf-8') as f:
        train_raw = json.load(f)
    with open(val_path, 'r', encoding='utf-8') as f:
        val_raw = json.load(f)

    # 初步提取文本與標籤用於訓練 FeatureEngineer
    train_texts_raw = [item.get('enhanced_data', item.get('data', '')).replace("\n", " ").strip() for item in train_raw]
    train_labels = [label2id.get(item['promise_status'].strip().capitalize(), 0) for item in train_raw]
    
    # 訓練 FeatureEngineer (僅使用訓練集)
    engineer = ESGFeatureEngineer()
    engineer.fit(train_texts_raw, train_labels)
    
    # 套用注入邏輯
    def process_data(data):
        texts, labels = [], []
        for item in data:
            raw_text = item.get('enhanced_data', item.get('data', ''))
            text = raw_text.replace("\n", " ").strip()
            # 注入強特徵標頭 (Lead-in features)
            text = engineer.inject(text)
            texts.append(text)
            label_str = item['promise_status'].strip().capitalize()
            labels.append(label2id.get(label_str, 0))
        return Dataset.from_dict({"text": texts, "label": labels})

    return process_data(train_raw), process_data(val_raw), engineer

train_dataset, val_dataset, feature_engineer = load_and_preprocess(TRAIN_DATA_PATH, VAL_DATA_PATH)

# 計算類別權重
label_counts = train_dataset.to_pandas()['label'].value_counts().to_dict()
class_weights = {l: len(train_dataset) / (2 * c) for l, c in label_counts.items()}
print(f"類別分佈: {label_counts}, 權重: {class_weights}")

# ================= 3. Tokenization =================
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, padding=False, max_length=512)

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_val = val_dataset.map(tokenize_function, batched=True)

# ================= 4. 模型與 LoRA 設定 =================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID, num_labels=2, id2label=id2label, label2id=label2id
)

peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    inference_mode=False,
    r=64, lora_alpha=128, lora_dropout=0.05,
    target_modules=["query", "key", "value", "dense", "intermediate.dense", "output.dense"],
    bias="lora_only"
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# ================= 5. Trainer 與 指標 =================
class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(
            weight=torch.tensor([self.class_weights[0], self.class_weights[1]], device=logits.device)
        )
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.nn.functional.softmax(torch.tensor(logits), dim=-1).numpy()
    predictions = np.argmax(logits, axis=-1)
    
    # 計算基礎指標
    _, _, f1_macro, _ = precision_recall_fscore_support(labels, predictions, average='macro')
    acc = accuracy_score(labels, predictions)
    
    # 尋找驗證集上的最佳閾值
    best_f1_macro, best_thresh = 0, 0.5
    for t in np.arange(0.2, 0.8, 0.02):
        t_preds = (probs[:, 1] > t).astype(int)
        t_f1_macro = f1_score(labels, t_preds, average='macro')
        if t_f1_macro > best_f1_macro:
            best_f1_macro, best_thresh = t_f1_macro, t
            
    return {
        "accuracy": acc, 
        "f1_macro": f1_macro, 
        "best_f1_macro": best_f1_macro, 
        "best_thresh": best_thresh
    }

# ================= 6. 訓練 =================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=1e-4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=15,
    weight_decay=0.05,
    lr_scheduler_type="cosine_with_restarts",
    warmup_ratio=0.15,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="best_f1_macro",
    fp16=torch.cuda.is_available(),
    logging_steps=10,
    report_to="none"
)

trainer = WeightedTrainer(
    class_weights=class_weights, model=model, args=training_args,
    train_dataset=tokenized_train, eval_dataset=tokenized_val,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=7)]
)

print("🚀 啟動 ESG Hybrid Feature 強化訓練流程...")
trainer.train()

# 最終最佳閾值確認
print("\n🔍 正在驗證集上確認最終最佳分類閾值...")
eval_results = trainer.predict(tokenized_val)
probs = torch.nn.functional.softmax(torch.tensor(eval_results.predictions), dim=-1).numpy()
labels = eval_results.label_ids

best_threshold, max_f1 = 0.5, 0
for t in np.arange(0.1, 0.9, 0.01):
    f1 = f1_score(labels, (probs[:, 1] > t).astype(int), average='macro')
    if f1 > max_f1:
        max_f1, best_threshold = f1, t

print(f"✅ 最佳閾值: {best_threshold:.2f}, 驗證集 Macro-F1: {max_f1:.4f}")

# 儲存模型與配置
final_path = f"{OUTPUT_DIR}/final"
trainer.save_model(final_path)
tokenizer.save_pretrained(final_path)

# 儲存最佳閾值與強特徵關鍵詞
config_save = {
    "best_threshold": float(best_threshold),
    "max_f1_macro": float(max_f1),
    "top_keywords": feature_engineer.top_keywords,
    "delta_keywords": feature_engineer.delta_keywords,
    "model_id": MODEL_ID,
    "class_weights": {str(k): float(v) for k, v in class_weights.items()}
}
with open(f"{final_path}/threshold_config.json", "w", encoding="utf-8") as f:
    json.dump(config_save, f, indent=2, ensure_ascii=False)

print(f"✨ 訓練完成！Hybrid 優化模型已儲存至: {final_path}")
print(f"提示: 推論時請務必使用相同的 ESGFeatureEngineer 注入邏輯。")
