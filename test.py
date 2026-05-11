import requests
import base64
import json

# 1. 讀取您的第一張圖片並轉為 Base64
img_path = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\data\pdf_to_png\10513.png"
with open(img_path, "rb") as image_file:
    base64_image = base64.b64encode(image_file.read()).decode('utf-8')

# 2. 組合給 LM Studio 的標準 OpenAI Vision 請求
payload = {
  "model": "qwen3.6-35b-a3b-ud-mlx", # 換成您目前載入的模型
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "請判斷圖片中是否有 ESG 承諾？"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
      ]
    }
  ],
  "temperature": 0.1
}

print("正在發送圖片給 LM Studio...")
response = requests.post("http://192.168.0.215:1234/v1/chat/completions", json=payload)

# 3. 印出無碼的真實回應
print("\n=== 真實的 API 回應 ===")
print(json.dumps(response.json(), indent=2, ensure_ascii=False))