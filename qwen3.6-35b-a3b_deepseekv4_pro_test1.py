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
OUTPUT_FILE = PROJECT_ROOT / "data" / "Vlm_test100_predictions.jsonl"
ANSWER_FILE = PROJECT_ROOT / "data" / "answer.jsonl"

IMAGE_FIELD = "pdf_image"
LABEL_FIELD = "task1_commitment"

MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
REQUEST_SLEEP = float(os.getenv("REQUEST_SLEEP", "0.5"))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "420"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "18000"))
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
# 2. Prompts
# ==========================================
VISION_SYSTEM_PROMPT = """你是一個 ESG 報告書視覺補充分析助理。
你會收到一段已擷取的文字內容，以及對應的報告書圖片。
你的任務：找出圖片中視覺上特別突出、或文字未完整呈現的 ESG 承諾相關資訊。
重要：只報告圖片中確實可見的文字與內容，不要推斷或補充圖片未顯示的訊息。"""

VISION_USER_PROMPT_TEMPLATE = """以下是這頁報告書已擷取的文字：

{data_text}

請仔細觀察圖片，補充以下資訊：
1. 圖片中是否有文字版本未完整呈現的內容（如加框的目標聲明、粗體承諾、時間軸圖表）
2. 視覺上特別突出的承諾數字、目標年份、行動計畫（有底色/框線/標題標示者）
3. 任何與「企業 ESG 承諾或目標」相關但文字段落未提及的視覺元素

只描述圖片中實際看到的內容，不要推斷圖片以外的資訊。
若圖片與文字高度重疊，簡述確認即可，不需重複文字內容。"""

CLASSIFY_SYSTEM_PROMPT = """你是一位嚴謹的 ESG 永續報告書標註審核員。
你的任務是 task1_commitment 二分類：閱讀擷取的 ESG 報告書內容，判斷報告中是否出現「企業自身的 ESG 承諾」。

標籤定義：

回答 Yes：
- 內容中只要出現企業自身提出、採納或正式承諾的 ESG 目標、政策承諾、行動計畫、改善方案、投資方案、管理制度或長期方向，即可判 Yes。
- 承諾可以是未來目標，也可以是已納入制度且會持續執行的承諾；已建立並持續運行的 ESG 管理方案、行動計畫、稽核機制，即算承諾，不需再強調「未來將如何」。
- 常見訊號包含：承諾、目標、預計、將、規劃、訂定、推動、達成、致力、致力達成、持續推動、長期投入、以...為目標、確保、遵循...精神進行改善、淨零、減量、再生能源、RE100、SBTi、2050、2030、預計每年減排/節電、投入資源以改善 ESG 議題。
- 不要求同時具備時間、量化數字與完整證據；task1 重點是否存在可辨識的承諾或目標。

回答 No：
- 只有過去績效、歷史統計、排放數據、獎項、排名、組織架構、利害關係人分析、法規遵循、風險描述、教育訓練紀錄、公益活動回顧，而沒有企業自身可辨識的承諾、目標、政策或行動計畫。
- 只有空泛口號，例如「重視永續」、「善盡責任」、「共創未來」。
- 只提到政府、國際組織、同業或外部單位的承諾，主體不是本報告之主公司。
- 純業務績效指標不算 ESG 承諾，例如：客戶滿意度目標、申訴處理率、客訴回覆時效、員工行為準則簽署率、法規合規教育訓練受訓率，除非明確連結至 ESG 議題改善。
- 僅描述治理委員會的組成與職責架構（如設立永續委員會），而無具體的 ESG 目標承諾或行動計畫。
- 資訊不足或看不出承諾，判 No。

判斷策略：
1. 先確認承諾主體是否為本報告的主企業（而非其他公司、政府或外部機構）。
2. 確認承諾議題是否屬於 ESG 核心範疇（如：溫室氣體減量、再生能源、水資源、廢棄物管理、人權、多元共融、供應鏈永續、社區投入、反貪腐政策），而非純粹的業務效率或法規合規指標。
3. 若同時有歷史成果與承諾/目標，只要承諾明確，判 Yes。
4. 若看到已訂定並執行中的 ESG 管理方案或行動計畫，即視為持續性承諾，判 Yes。
5. 【文字內容】的可信度高於【圖片視覺補充】；若承諾訊號僅出現在圖片補充且文字完全未提及，需審慎確認，避免圖片萃取誤判。

輸出規則：
只能輸出 Yes 或 No，不要輸出任何解釋、標點、Markdown 或 JSON。"""

CLASSIFY_USER_PROMPT_TEMPLATE = """以下是從 ESG 報告書擷取的完整資訊：

【文字內容】（可信度較高）
{data_text}

【圖片視覺補充內容】（輔助參考，需審慎判斷）
{vision_supplement}

請根據以上兩個來源，判斷 task1_commitment。只能回答 Yes 或 No。"""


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
    match = re.search(r"\b(yes|no)\b", value, flags=re.IGNORECASE)
    if match:
        return match.group(1).capitalize()

    compact = re.sub(r"\s+", "", value)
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
    data_text: str,
    default_on_error: str,
) -> tuple[str, str | None, str | None, str | None, str | None]:
    image_path = resolve_path(image_path_value)
    data_url = image_to_data_url(image_path)
    last_error = None
    extracted_text = ""

    # 步驟 1: 使用 qwen 以 data 文字為錨點，補充圖片視覺資訊
    vision_user_msg = VISION_USER_PROMPT_TEMPLATE.format(data_text=data_text or "（無文字內容）")
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            payload = {
                "model": MODEL_C_NAME,
                "messages": [
                    {"role": "system", "content": VISION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": vision_user_msg},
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
        return default_on_error, f"Vision Parsing Failed: {last_error}", None, None, None

    # 步驟 2: 把 data 文字 + 視覺補充交給 deepseek-v4-pro 判斷
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            user_msg = CLASSIFY_USER_PROMPT_TEMPLATE.format(
                data_text=data_text or "（無文字內容）",
                vision_supplement=extracted_text,
            )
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
            # Extract thinking: prefer dedicated reasoning_content field (DeepSeek reasoner),
            # fall back to <think>...</think> embedded in the content.
            thinking_content = message.get("reasoning_content") or None
            if not thinking_content:
                think_match = re.search(r"<think>(.*?)</think>", raw_result, re.DOTALL)
                if think_match:
                    thinking_content = think_match.group(1).strip()
            clean_result = re.sub(r"<think>.*?</think>\s*", "", raw_result, flags=re.DOTALL).strip()
            prediction = normalize_prediction(clean_result or raw_result, default_on_error)
            if prediction not in ("Yes", "No"):
                raise RuntimeError(f"DeepSeek answer was not Yes/No: {raw_result[:200]!r}")
            return prediction, None, extracted_text, raw_result, thinking_content
        except Exception as exc:
            last_error = str(exc)
            if attempt < MAX_RETRIES:
                time.sleep(min(2**attempt, 8))

    return default_on_error, f"Classification Failed: {last_error}", extracted_text, None, None


# ==========================================
# 5. JSONL processing and scoring
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ESG commitment classification via two-step pipeline.")
    parser.add_argument("--input", type=Path, default=INPUT_FILE, help="Input JSONL path.")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE, help="Output JSONL path.")
    parser.add_argument("--answer", type=Path, default=ANSWER_FILE, help="Additional answer JSONL path.")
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
    args.answer.parent.mkdir(parents=True, exist_ok=True)

    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Answer: {args.answer}")
    print(f"Step 1 (Vision OCR): {MODEL_C_NAME} at {LM_STUDIO_URL}")
    print(f"Step 2 (Classification): {DEEPSEEK_MODEL} at {DEEPSEEK_API_URL}")

    with (
        args.input.open("r", encoding="utf-8") as infile,
        args.output.open("w", encoding="utf-8") as outfile,
        args.answer.open("w", encoding="utf-8") as answerfile,
    ):
        for row_number, line in enumerate(infile, start=1):
            if not line.strip():
                continue
            if args.limit is not None and processed >= args.limit:
                break

            data = json.loads(line)
            image_path_value = data.get(IMAGE_FIELD, "")
            true_label = data.get(LABEL_FIELD, "")
            data_text = data.get("data", "")

            if image_path_value:
                pred, error_message, extracted_text, raw_prediction, thinking_content = predict_pipeline(
                    image_path_value,
                    data_text,
                    args.default_on_error,
                )
            else:
                pred = args.default_on_error
                error_message = f"Missing image field: {IMAGE_FIELD}"
                extracted_text = None
                raw_prediction = None
                thinking_content = None

            data["prediction"] = pred
            if extracted_text is not None:
                data["qwen_extracted_text"] = extracted_text
            if raw_prediction is not None:
                data["deepseek_raw_prediction"] = raw_prediction
            if thinking_content is not None:
                data["deepseek_thinking"] = thinking_content
            if error_message:
                data["prediction_error"] = error_message

            is_scored = true_label in ("Yes", "No") and pred in ("Yes", "No")
            if is_scored:
                data["is_correct"] = true_label == pred

            outfile.write(json.dumps(data, ensure_ascii=False) + "\n")
            outfile.flush()
            answer_entry = {
                "id": data.get("id"),
                "ground_truth": true_label,
                "prediction": pred,
                "deepseek_thinking": thinking_content,
                "qwen_extracted_text": extracted_text,
            }
            answerfile.write(json.dumps(answer_entry, ensure_ascii=False) + "\n")
            answerfile.flush()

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
            if thinking_content:
                status += f" | thinking={thinking_content[:80]!r}"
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
        labels = ["No", "Yes"]
        incorrect_count = sum(1 for true, pred in zip(true_labels, pred_labels) if true != pred)
        print(f"Incorrect predictions: {incorrect_count} / {len(true_labels)}")
        macro_f1 = f1_score(true_labels, pred_labels, labels=labels, average="macro", zero_division=0)
        print(f"Macro-F1 Score: {macro_f1:.4f}")
        print("Confusion matrix labels:", labels)
        print(confusion_matrix(true_labels, pred_labels, labels=labels))
        print(classification_report(true_labels, pred_labels, labels=labels, zero_division=0))


if __name__ == "__main__":
    main()
