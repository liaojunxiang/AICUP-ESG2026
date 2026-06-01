import argparse
import base64
import io
import json
import mimetypes
import os
import re
import time
from pathlib import Path

import requests
from sklearn.metrics import classification_report, confusion_matrix, f1_score


# ==========================================
# 1. Basic settings
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_C_NAME = os.getenv("MODEL_C_NAME", "qwen3.6-35b-a3b")
LM_STUDIO_URL = os.getenv(
    "LM_STUDIO_URL",
    "http://192.168.0.215:1234/v1/chat/completions",
)

DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro")
DEEPSEEK_API_URL = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/v1/chat/completions")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-ccac6c532f7b40afa3b3feeb6388a399")

INPUT_FILE = PROJECT_ROOT / "data" / "Vlm_test100.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "data" / "Vlm_test100_task2_predictions.jsonl"

IMAGE_FIELD = "pdf_image"
LABEL_FIELD = "task2_evidence"

MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
REQUEST_SLEEP = float(os.getenv("REQUEST_SLEEP", "0.5"))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "180"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "12000"))
CLASSIFY_MAX_OUTPUT_TOKENS = int(os.getenv("CLASSIFY_MAX_OUTPUT_TOKENS", "1024"))
DEFAULT_ON_ERROR = os.getenv("DEFAULT_ON_ERROR", "")
VISION_UNSUPPORTED_MARKERS = (
    "unknown variant `image_url`",
    "expected `text`",
    "does not support image",
    "image input not supported",
    "not a vision model",
)

# Large PNG files are easy to exceed API payload limits. If Pillow is installed,
# images larger than this will be compressed before sending.
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(4 * 1024 * 1024)))
MAX_IMAGE_SIDE = int(os.getenv("MAX_IMAGE_SIDE", "1800"))


# ==========================================
# 2. Prompts for task2_evidence
# ==========================================
VISION_SYSTEM_PROMPT = """你是一個有用的視覺助理。
請仔細閱讀圖片中的 ESG 報告書頁面，完整擷取圖片中的文字、表格、圖表標題與重點資訊。"""

VISION_USER_PROMPT = "請完整讀取這張 ESG 報告書圖片中的內容與文字，保留可用於判斷承諾與支持證據的資訊。"

CLASSIFY_SYSTEM_PROMPT = """你是一位嚴謹的 ESG 永續報告書標註審核員。
你的任務是子任務二 task2_evidence：根據擷取出的 ESG 報告內容，判斷已識別的承諾語句是否附有具體執行計畫或支持佐證。

輸出類別：

Yes：
- 內容中存在企業自身的 ESG 承諾，且同一段或相鄰內容提供具體執行計畫、措施、制度、專案、量化目標、時程、資源投入、驗證方式、追蹤機制或實際佐證。
- 例：承諾減碳並說明導入再生能源、能源管理、設備汰換、供應鏈要求、SBTi/RE100 路徑、年度行動方案、投資計畫、稽核或盤查機制。
- 只要承諾和支持資訊有清楚語意關聯，即可判 Yes，不要求證據一定已完成。

No：
- 內容有企業自身的 ESG 承諾，但缺乏具體執行計畫或支持佐證。
- 只有願景、口號、方向性宣示、泛泛地說「持續努力」「致力推動」「重視永續」，沒有明確措施、計畫、數字、時程或機制。

N/A：
- 該內容不是承諾，或看不出企業自身的 ESG 承諾，因此無需判斷支持證據。
- 只有過去績效、統計資料、排放數據、獎項、組織介紹、利害關係人分析、法規遵循或一般活動紀錄，且沒有可辨識承諾時，判 N/A。

判斷策略：
1. 先判斷是否存在企業自身承諾；若不存在，直接 N/A。
2. 若存在承諾，再判斷是否有和承諾語意相關的具體計畫或佐證。
3. 若承諾與證據同時出現，優先判 Yes；若只有承諾沒有支持內容，判 No。

輸出規則：
只能輸出 Yes、No 或 N/A，不要輸出任何解釋、標點、Markdown 或 JSON。"""

CLASSIFY_USER_PROMPT_TEMPLATE = """以下是從 ESG 報告書圖片擷取出來的內容描述：

{extracted_text}

請根據上述內容判斷 task2_evidence：承諾是否有具體執行計畫或支持佐證。只能回答 Yes、No 或 N/A。"""


# ==========================================
# 3. Image encoding
# ==========================================
def resolve_path(path_value: str) -> Path:
    image_path = Path(path_value)
    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path
    return image_path


def compress_image_if_needed(image_path: Path) -> tuple[bytes, str]:
    raw = image_path.read_bytes()
    mime_type = mimetypes.guess_type(str(image_path))[0] or "image/png"

    if len(raw) <= MAX_IMAGE_BYTES:
        return raw, mime_type

    try:
        from PIL import Image, ImageOps

        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")

            width, height = img.size
            longest_side = max(width, height)
            if longest_side > MAX_IMAGE_SIDE:
                scale = MAX_IMAGE_SIDE / longest_side
                resample = getattr(Image, "Resampling", Image).LANCZOS
                img = img.resize((int(width * scale), int(height * scale)), resample)

            for quality in (85, 75, 65, 55):
                buffer = io.BytesIO()
                img.save(buffer, format="JPEG", quality=quality, optimize=True)
                compressed = buffer.getvalue()
                if len(compressed) <= MAX_IMAGE_BYTES or quality == 55:
                    return compressed, "image/jpeg"
    except Exception:
        # If Pillow is unavailable or compression fails, still send the original.
        return raw, mime_type

    return raw, mime_type


def image_to_data_url(image_path: Path) -> str:
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image_bytes, mime_type = compress_image_if_needed(image_path)
    base64_image = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{base64_image}"


# ==========================================
# 4. API inference
# ==========================================
def normalize_prediction(text: str, default_on_error: str = DEFAULT_ON_ERROR) -> str:
    value = (text or "").strip()
    if re.search(r"\bn\s*/?\s*a\b", value, flags=re.IGNORECASE):
        return "N/A"

    match = re.search(r"\b(yes|no)\b", value, flags=re.IGNORECASE)
    if match:
        return match.group(1).capitalize()

    compact = re.sub(r"\s+", "", value)
    if compact.upper().startswith(("N/A", "NA")) or compact.startswith(("不適用", "非承諾", "不是承諾")):
        return "N/A"
    if compact.startswith(("是", "有", "正確")):
        return "Yes"
    if compact.startswith(("否", "無", "无", "没有", "沒有", "不")):
        return "No"

    return default_on_error


def extract_message_content(message: dict) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(part))
        return "".join(parts)
    return str(content or "")


def predict_pipeline(
    image_path_value: str,
    default_on_error: str,
) -> tuple[str, str | None, str | None, str | None]:
    image_path = resolve_path(image_path_value)
    data_url = image_to_data_url(image_path)
    last_error = None
    extracted_text = ""

    # 步驟 1: 使用 qwen 讀取圖片內容
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            payload = {
                "model": MODEL_C_NAME,
                "messages": [
                    {"role": "system", "content": VISION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": VISION_USER_PROMPT},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ],
                "temperature": 0,
                "max_tokens": MAX_OUTPUT_TOKENS,
            }
            response = requests.post(LM_STUDIO_URL, json=payload, timeout=REQUEST_TIMEOUT)
            if response.status_code >= 400:
                raise RuntimeError(f"Vision API HTTP {response.status_code}: {response.text[:1000]}")

            response_json = response.json()
            extracted_text = response_json["choices"][0]["message"]["content"] or ""
            if not extracted_text.strip():
                raise RuntimeError("Vision API returned empty content")
            break
        except Exception as exc:
            last_error = str(exc)
            if attempt < MAX_RETRIES:
                time.sleep(min(2**attempt, 8))
    else:
        return default_on_error, f"Vision Parsing Failed: {last_error}", None, None

    # 步驟 2: 把文字交給 deepseek-v4-pro 判斷
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            user_msg = CLASSIFY_USER_PROMPT_TEMPLATE.format(extracted_text=extracted_text)
            payload = {
                "model": DEEPSEEK_MODEL,
                "messages": [
                    {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0,
                "max_tokens": CLASSIFY_MAX_OUTPUT_TOKENS,
            }
            headers = {
                "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                "Content-Type": "application/json"
            }
            response = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
            if response.status_code >= 400:
                raise RuntimeError(f"Classify API HTTP {response.status_code}: {response.text[:1000]}")

            response_json = response.json()
            choice = response_json["choices"][0]
            message = choice.get("message", {})
            raw_result = extract_message_content(message).strip()
            if not raw_result:
                finish_reason = choice.get("finish_reason", "<missing>")
                message_keys = ", ".join(message.keys()) or "<none>"
                raise RuntimeError(
                    "DeepSeek returned empty content "
                    f"(finish_reason={finish_reason}, message_keys={message_keys})"
                )
            prediction = normalize_prediction(raw_result, default_on_error)
            if prediction not in ("Yes", "No", "N/A"):
                raise RuntimeError(f"DeepSeek answer was not Yes/No/N/A: {raw_result[:200]!r}")
            return prediction, None, extracted_text, raw_result
        except Exception as exc:
            last_error = str(exc)
            if attempt < MAX_RETRIES:
                time.sleep(min(2**attempt, 8))

    return default_on_error, f"Classification Failed: {last_error}", extracted_text, None


# ==========================================
# 5. JSONL processing and scoring
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ESG evidence-support classification via two-step pipeline.")
    parser.add_argument("--input", type=Path, default=INPUT_FILE, help="Input JSONL path.")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE, help="Output JSONL path.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N records.")
    parser.add_argument("--sleep", type=float, default=REQUEST_SLEEP, help="Sleep seconds between requests.")
    parser.add_argument(
        "--default-on-error",
        default=DEFAULT_ON_ERROR,
        help="Prediction to write when a request fails.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    true_labels: list[str] = []
    pred_labels: list[str] = []
    processed = 0
    error_count = 0
    vision_payload_rejected = False

    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Step 1 (Vision OCR): {MODEL_C_NAME} at {LM_STUDIO_URL}")
    print(f"Step 2 (Classification): {DEEPSEEK_MODEL} at {DEEPSEEK_API_URL}")

    with args.input.open("r", encoding="utf-8") as infile, args.output.open("w", encoding="utf-8") as outfile:
        for row_number, line in enumerate(infile, start=1):
            if not line.strip():
                continue
            if args.limit is not None and processed >= args.limit:
                break

            data = json.loads(line)
            image_path_value = data.get(IMAGE_FIELD, "")
            true_label = data.get(LABEL_FIELD, "") or "N/A"

            if image_path_value:
                pred, error_message, extracted_text, raw_prediction = predict_pipeline(
                    image_path_value,
                    args.default_on_error,
                )
            else:
                pred = args.default_on_error
                error_message = f"Missing image field: {IMAGE_FIELD}"
                extracted_text = None
                raw_prediction = None

            data["prediction"] = pred
            if extracted_text is not None:
                data["qwen_extracted_text"] = extracted_text
            if raw_prediction is not None:
                data["deepseek_raw_prediction"] = raw_prediction
            if error_message:
                data["prediction_error"] = error_message

            is_scored = true_label in ("Yes", "No", "N/A") and pred in ("Yes", "No", "N/A")
            if is_scored:
                data["is_correct"] = true_label == pred

            outfile.write(json.dumps(data, ensure_ascii=False) + "\n")
            outfile.flush()

            if error_message:
                error_count += 1
                lowered_error = error_message.lower()
                if any(marker in lowered_error for marker in VISION_UNSUPPORTED_MARKERS):
                    vision_payload_rejected = True

            if is_scored:
                true_labels.append(true_label)
                pred_labels.append(pred)

            image_name = Path(image_path_value).name if image_path_value else "<missing>"
            status = f"[{row_number}] {image_name} | label={true_label or '-'} | pred={pred or '<error>'}"
            if extracted_text:
                status += f" | qwen={extracted_text[:80]!r}"
            if raw_prediction:
                status += f" | deepseek={raw_prediction[:80]!r}"
            if error_message:
                status += f" | error={error_message[:160]}"
            print(status)

            processed += 1
            if args.sleep > 0:
                time.sleep(args.sleep)

    print(f"\nFinished. Processed {processed} records.")
    if error_count:
        print(f"Requests with errors: {error_count}")
    if vision_payload_rejected:
        print(
            "Image payload rejected by API: the endpoint reported that image input is unsupported "
            "or text-only. This model/endpoint did not receive the PNG image."
        )

    if true_labels and len(true_labels) == len(pred_labels):
        labels = ["No", "Yes", "N/A"]
        incorrect_count = sum(1 for true, pred in zip(true_labels, pred_labels) if true != pred)
        print(f"Incorrect predictions: {incorrect_count} / {len(true_labels)}")
        macro_f1 = f1_score(true_labels, pred_labels, labels=labels, average="macro", zero_division=0)
        print(f"Macro-F1 Score: {macro_f1:.4f}")
        print("Confusion matrix labels:", labels)
        print(confusion_matrix(true_labels, pred_labels, labels=labels))
        print(classification_report(true_labels, pred_labels, labels=labels, zero_division=0))


if __name__ == "__main__":
    main()
