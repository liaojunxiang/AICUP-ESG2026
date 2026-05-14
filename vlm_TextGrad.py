import os
import json
import base64
import requests
import textgrad as tg
from textgrad.engine.openai import ChatOpenAI

# ================= 配置區 =================
API_BASE_URL = "http://192.168.0.215:1234/v1"
MODEL_ID = "qwen3.6-35b-a3b"

# 設定純文字用的環境變數 (供 TextGrad 的 Backward Engine 使用)
os.environ["OPENAI_BASE_URL"] = API_BASE_URL
os.environ["OPENAI_API_KEY"] = "lm-studio"

TRAIN_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\data\Vlm_train800.jsonl"
VAL_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\data\Vlm_val100.jsonl"

# ================= 自訂多模態視覺引擎 =================
class LMStudioVisionEngine:
    """專為 LM Studio 打造的自訂視覺引擎，完美解決圖片 Base64 格式問題"""
    def __init__(self, model_id, base_url):
        self.model_id = model_id
        # requests 呼叫需要完整的端點路徑
        self.endpoint = f"{base_url}/chat/completions"

    def __call__(self, text, **kwargs):
        # 巧妙的魔法：TextGrad 會把 Prompt 和「圖片路徑」用換行符號連在一起傳進來
        # 我們在這裡把它們切開
        lines = text.strip().split("\n")
        img_path = lines[-1].strip()         # 最後一行是圖片路徑
        system_prompt = "\n".join(lines[:-1]).strip() # 前面都是 Prompt

        # 讀取圖片並轉 Base64
        with open(img_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode('utf-8')

        # 組合您測試成功的 Payload
        payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": system_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
                    ]
                }
            ],
            "temperature": 0.1
        }
        
        # 發送請求並回傳純文字結果
        response = requests.post(self.endpoint, json=payload)
        return response.json()["choices"][0]["message"]["content"]

# ================= 輔助函式 =================
def load_jsonl(file_path):
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

# ================= 主程式 =================
print("正在載入資料集...")
train_data = load_jsonl(TRAIN_PATH)

# 1. 設定 TextGrad 反向傳播引擎 (處理文字反饋與優化)
# 這裡依照您的需求，將 backward_engine 換成 text-embedding-nomic-embed-text-v1.5
# 這樣在執行 backward() 或 optimizer.step() 時，就會用這個純文字模型去撰寫 Prompt
backward_engine = ChatOpenAI(model_string="qwen3.6-35b-a3b", client=None)
tg.set_backward_engine(backward_engine, override=True)

# 2. 初始化我們自訂的視覺引擎 (處理圖片推論，依舊使用原本的 Qwen VLM)
vision_engine = LMStudioVisionEngine(model_id=MODEL_ID, base_url=API_BASE_URL)

# 建立 Prompt 儲存資料夾
PROMPT_DIR = "vlm_prompt"
os.makedirs(PROMPT_DIR, exist_ok=True)
latest_prompt_path = os.path.join(PROMPT_DIR, "latest_prompt.txt")

# 3. 初始化 Prompt 變數 (讀取最新的紀錄或使用預設)
if os.path.exists(latest_prompt_path):
    print("\n✅ 找到先前的訓練紀錄，載入最新的 Prompt 繼續訓練！")
    with open(latest_prompt_path, "r", encoding="utf-8") as f:
        initial_system_prompt = f.read()
else:
    print("\n找不到先前的紀錄，使用預設 Prompt。")
    initial_system_prompt = """你是一位專業的 ESG 承諾分析專家。請觀察圖片，判斷文件中的 ESG 承諾，並「嚴格」以 JSON 格式輸出結果。
JSON 必須包含以下四個鍵值：
- "task1_commitment": "Yes" 或 "No" (是否有具體承諾)
- "task2_evidence": "Yes" 或 "No" (是否有具體證據)
- "task3_clarity": "Clear" 或 "Unclear" (描述是否清晰)
- "task4_timing": 填寫具體時間選項 (如 "more_than_5_years", "between_2_and_5_years" 等)

警告：請直接輸出 JSON 字串，不要包含任何 Markdown 格式(如 ```json)、不要包含 <think> 標籤，也不要包含任何推理與解釋文字。"""

prompt_var = tg.Variable(initial_system_prompt, role_description="系統指令", requires_grad=True)

# 將自訂視覺引擎與 Prompt 綁定
multimodal_llm = tg.BlackboxLLM(engine=vision_engine, system_prompt=prompt_var)
optimizer = tg.TGD(parameters=[prompt_var])

# 4. 訓練迭代 (從第 59 筆開始繼續訓練)
START_INDEX = 166  # Python 陣列從 0 開始，58 代表第 59 筆資料
train_data_subset = train_data[START_INDEX:]
EPOCHS = len(train_data_subset)
total_data_length = len(train_data)

for epoch in range(EPOCHS):
    real_epoch_number = START_INDEX + epoch + 1
    print(f"\n========== Epoch {real_epoch_number}/{total_data_length} ==========")
    train_item = train_data_subset[epoch] 
    
    # 【關鍵改變】我們直接把「圖片的絕對路徑」當作變數傳入！
    image_var = tg.Variable(train_item["pdf_image"], role_description="圖片路徑", requires_grad=False)
    # 【升級】將四個子任務打包成一個預期的 JSON 字典，然後轉成字串當作標準答案
    expected_json = {
        "task1_commitment": train_item["task1_commitment"],
        "task2_evidence": train_item["task2_evidence"],
        "task3_clarity": train_item["task3_clarity"],
        "task4_timing": train_item["task4_timing"]
    }
    # ensure_ascii=False 確保如果裡面有中文不會變亂碼
    ground_truth_str = json.dumps(expected_json, ensure_ascii=False)
    ground_truth = tg.Variable(ground_truth_str, role_description="正確的 JSON 答案", requires_grad=False)
    
    # --- 前向傳播 (Forward Pass) ---
    print("模型正在看圖思考中...")
    try:
        response = multimodal_llm(image_var) 
        # (此時系統會自動把 prompt_var 和 image_var 合併，交給我們自訂的引擎處理)
        print(f"模型回答: \n{response.value}\n")
    except requests.exceptions.ConnectionError as e:
        print(f"⚠️ LM Studio 連線中斷 (可能是模型 OOM 或圖片過大)。略過此筆圖片，繼續下一筆！")
        continue # 直接跳到下一個迴圈
    except Exception as e:
        print(f"⚠️ 前向傳播遭遇未知錯誤: {e}。略過此筆！")
        continue

    print(f"正確答案: {ground_truth.value}")
    
# --- 反向傳播與優化 (Backward Pass) ---
    print("正在計算優化梯度...")
    
    # 讓裁判嚴格審視「內容正確度」與「JSON 格式」
    eval_instruction = f"""請評估模型的回答是否完全符合以下兩點：
    1. 數值正確：回答中的四個鍵值是否與正確答案 '{ground_truth.value}' 完全一致？
    2. 格式正確：回答是否為純淨的 JSON？如果不包含大括號、或者包含了多餘的文字（例如 <think> 過程、Markdown 的 ```json 標記、或者總結性廢話），視為嚴重錯誤。
```json 標記、或者總結性廢話），視為嚴重錯誤。
    
    如果模型違反了上述任何一點，請具體指出原始 Prompt 該如何修改（例如：增加更強烈的語氣來禁止輸出 Markdown 或解釋文字），以強制模型未來只能產出完美的 JSON。"""
    
    loss_fn = tg.TextLoss(eval_instruction)
    loss = loss_fn(response) 
    loss.backward()
    
    # 更新 Prompt
    try:
        optimizer.step()
        
        print(f"✨ 自動更新後的 Prompt: \n{prompt_var.value}")
        
        # 每輪更新後，即時覆蓋儲存到資料夾中
        prompt_path = os.path.join(PROMPT_DIR, "latest_prompt.txt")
        with open(prompt_path, "w", encoding="utf-8") as f:
            f.write(prompt_var.value)

    except Exception as e:
        print(f"⚠️ 優化器在此輪更新失敗 (模型產生了無效的修改建議)。略過此筆，繼續下一筆！錯誤訊息: {e}")
        # 在發生錯誤時，略過這輪更新，直接進行下一輪的圖片
    
    finally:
        # 【非常重要】清空此輪的梯度紀錄，否則歷史記錄會不斷堆疊導致 Token 爆炸！
        # 放在 finally 中確保無論成功或失敗都會清空
        optimizer.zero_grad()

# ================= 訓練結束儲存 =================
print("\n🎉 所有訓練集已執行完畢！")
print(f"最終的 Prompt 已安穩儲存於：{prompt_path}")