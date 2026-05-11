import os
import json
import base64
import requests
import textgrad as tg
from textgrad.engine.openai import ChatOpenAI

# ================= 配置區 =================
API_BASE_URL = "http://192.168.0.215:1234/v1"
MODEL_ID = "qwen3.6-35b-a3b-ud-mlx"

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
backward_engine = ChatOpenAI(model_string=MODEL_ID, client=None)
tg.set_backward_engine(backward_engine, override=True)

# 2. 初始化我們自訂的視覺引擎 (處理圖片推論)
vision_engine = LMStudioVisionEngine(model_id=MODEL_ID, base_url=API_BASE_URL)

# 3. 初始化 Prompt 變數
initial_system_prompt = "請觀察圖片，判斷文件中是否有具體的 ESG 承諾。請只回答 'Yes' 或 'No'。"
prompt_var = tg.Variable(initial_system_prompt, role_description="系統指令", requires_grad=True)

# 將自訂視覺引擎與 Prompt 綁定
multimodal_llm = tg.BlackboxLLM(engine=vision_engine, system_prompt=prompt_var)
optimizer = tg.TGD(parameters=[prompt_var])

# 4. 訓練迭代 (跑過所有訓練集資料)
EPOCHS = len(train_data)
for epoch in range(EPOCHS):
    print(f"\n========== Epoch {epoch+1}/{EPOCHS} ==========")
    train_item = train_data[epoch] 
    
    # 【關鍵改變】我們直接把「圖片的絕對路徑」當作變數傳入！
    image_var = tg.Variable(train_item["pdf_image"], role_description="圖片路徑", requires_grad=False)
    ground_truth = tg.Variable(train_item["task1_commitment"], role_description="正確答案", requires_grad=False)
    
    # --- 前向傳播 (Forward Pass) ---
    print("模型正在看圖思考中...")
    response = multimodal_llm(image_var) 
    # (此時系統會自動把 prompt_var 和 image_var 合併，交給我們自訂的引擎處理)
    
    print(f"模型回答: \n{response.value}\n")
    print(f"正確答案: {ground_truth.value}")
    
    # --- 反向傳播與優化 (Backward Pass) ---
    print("正在計算優化梯度...")
    # 定義 Loss 評估邏輯
    # 把這筆資料的正確答案，動態寫入裁判的評估指令中
    eval_instruction = f"請評估模型的回答是否精準命中正確答案。正確答案為：'{ground_truth.value}'。如果不一致或包含太多多餘的解釋（例如要求只回答 Yes/No 卻回答了一大段），請具體指出原始 Prompt 該如何修改。"
    
    loss_fn = tg.TextLoss(eval_instruction)
    # 只把模型的回答遞給裁判評分
    loss = loss_fn(response)
    loss.backward()
    
    # 更新 Prompt
    optimizer.step()
    print(f"✨ 自動更新後的 Prompt: \n{prompt_var.value}")

# ================= 訓練結束儲存 =================
print("\n🎉 所有訓練集已執行完畢！正在儲存最終的 Prompt...")
with open("optimized_prompt.txt", "w", encoding="utf-8") as f:
    f.write(prompt_var.value)
print("儲存成功！檔案名稱：optimized_prompt.txt")