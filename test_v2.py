# fmt: off
# isort: off
import os
# ================= 系統設定 (必須在載入 torch 前設定) =================
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
# isort: on
# fmt: on

import json
import torch
import numpy as np
import pandas as pd
import re
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from sklearn.metrics import classification_report, accuracy_score

# ================= 1. 強特徵工程類別 (必須與訓練時一致) =================
class ESGFeatureEngineer:
    def __init__(self, top_keywords=None, delta_keywords=None):
        self.top_keywords = top_keywords if top_keywords else []
        self.delta_keywords = delta_keywords if delta_keywords else ["增加", "減少", "提升", "降低", "改善", "優化", "增長", "縮減", "達成", "落實"]
        
    def get_header(self, text):
        features = []
        if re.search(r"20[2-5][0-9]", text): features.append("[時序]")
        if re.search(r"\d+(\.\d+)?%|(噸|度|MW|GJ|公斤|公噸|人次|小時)", text): features.append("[量化]")
        deltas = [w for w in self.delta_keywords if w in text]
        if deltas: features.append(f"[動作:{deltas[0]}]")
        keys = [w for w in self.top_keywords if w in text]
        if keys: features.append(f"[核心:{keys[0]}]")
        return "".join(features)

    def inject(self, text):
        header = self.get_header(text)
        return f"{header} {text}" if header else text

# ================= 參數與路徑設定 =================
BASE_MODEL_ID = "hfl/chinese-macbert-large"
MODEL_WEIGHTS_PATH = "models/checkpoints/macbert-large-esg-v3-hybrid/final"
TEST_DATA_PATH = "C:\\Users\\liaojunxiang\\Desktop\\AI CUP TEST1\\vlmbert_data\\vlmbert_test_100.json"

SUBMISSION_JSON = "submission_hybrid.json"
ERROR_LOG_PATH = "test_errors_hybrid.json"

label2id = {"No": 0, "Yes": 1}
id2label = {0: "No", 1: "Yes"}

# ================= 2. 載入模型、配置與 FeatureEngineer =================
print(f"📦 正在載入 Hybrid 模型資源...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_WEIGHTS_PATH)

# 載入配置以獲取最佳閾值與強特徵詞
threshold = 0.5
feature_engineer = ESGFeatureEngineer()
config_path = os.path.join(MODEL_WEIGHTS_PATH, "threshold_config.json")
if os.path.exists(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
        threshold = config.get("best_threshold", 0.5)
        feature_engineer = ESGFeatureEngineer(
            top_keywords=config.get("top_keywords", []),
            delta_keywords=config.get("delta_keywords", None)
        )
        print(f"🎯 載入最佳閾值: {threshold:.2f} 並初始化 Hybrid 特徵引擎")

base_model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL_ID, num_labels=2, id2label=id2label, label2id=label2id
)

if os.path.exists(os.path.join(MODEL_WEIGHTS_PATH, "adapter_config.json")):
    model = PeftModel.from_pretrained(base_model, MODEL_WEIGHTS_PATH)
else:
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_WEIGHTS_PATH)

model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# ================= 3. 執行推論 =================
print(f"🚀 開始 Hybrid 推論: {TEST_DATA_PATH}")
with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

has_ground_truth = "promise_status" in test_data[0]
y_true, y_pred, submission_results, error_list = [], [], [], []

for i, item in enumerate(tqdm(test_data)):
    output_item = item.copy()
    raw_text = item.get('data', '').replace("\n", " ").strip()
    
    # 注入與訓練一致的強特徵標頭
    text = feature_engineer.inject(raw_text)
    
    inputs = tokenizer(text, truncation=True, padding=True, max_length=512, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        prob_yes = torch.nn.functional.softmax(outputs.logits, dim=-1)[0, 1].item()
        prediction = "Yes" if prob_yes > threshold else "No"
    
    output_item["promise_status"] = prediction
    if prediction == "No":
        for k in ["verification_timeline", "evidence_status", "evidence_quality"]:
            output_item[k] = "N/A"
    
    submission_results.append(output_item)
    
    if has_ground_truth:
        gt = item['promise_status'].strip().capitalize()
        y_true.append(gt)
        y_pred.append(prediction)
        if gt != prediction:
            error_list.append({"id": item.get('id', i), "text": text[:150], "gt": gt, "pred": prediction, "prob": prob_yes})

# ================= 4. 儲存結果 =================
with open(SUBMISSION_JSON, 'w', encoding='utf-8') as f:
    json.dump(submission_results, f, ensure_ascii=False, indent=4)

if has_ground_truth:
    print("\n" + "="*45)
    print("📊 Hybrid 模型評估報告")
    print(classification_report(y_true, y_pred, digits=4))
    with open(ERROR_LOG_PATH, 'w', encoding='utf-8') as f:
        json.dump(error_list, f, ensure_ascii=False, indent=2)

print(f"✅ 推論完成，結果存至: {SUBMISSION_JSON}")
