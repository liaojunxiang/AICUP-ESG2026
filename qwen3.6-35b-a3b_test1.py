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

INPUT_FILE = PROJECT_ROOT / "data" / "Vlm_test100.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "data" / "Vlm_test100_predictions.jsonl"

IMAGE_FIELD = "pdf_image"
LABEL_FIELD = "task1_commitment"

MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
REQUEST_SLEEP = float(os.getenv("REQUEST_SLEEP", "0.5"))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "120"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "10000"))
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
# 2. Prompt for task1_commitment
# ==========================================
SYSTEM_PROMPT = """你是一位嚴謹的 ESG 永續報告書標註審核員。
你的任務是 task1_commitment 二分類：閱讀圖片中的 ESG 報告書頁面，判斷該頁是否出現「企業自身的 ESG 承諾」。

標籤定義：

回答 Yes：
- 頁面中只要出現企業自身提出、採納或正式承諾的 ESG 目標、政策承諾、行動計畫、改善方案、投資方案、管理制度或長期方向，即可判 Yes。
- 承諾可以是未來目標，也可以是已納入制度且會持續執行的承諾。
- 常見訊號包含：承諾、目標、預計、將、規劃、訂定、推動、達成、致力達成、淨零、減量、再生能源、RE100、SBTi、2050、2030、預計每年減排/節電、投入資源以改善 ESG 議題。
- 不要求同時具備時間、量化數字與完整證據；task1 重點是頁面是否存在可辨識的承諾或目標。

回答 No：
- 頁面只有過去績效、歷史統計、排放數據、獎項、排名、組織架構、利害關係人分析、法規遵循、風險描述、教育訓練紀錄、公益活動回顧，而沒有企業自身可辨識的承諾、目標、政策或行動計畫。
- 只有空泛口號，例如「重視永續」、「善盡責任」、「共創未來」，但沒有具體政策、目標、行動或制度，判 No。
- 只提到政府、國際組織、同業或外部單位的承諾，企業本身沒有明確加入、採納或承諾達成，判 No。
- 圖片無法閱讀、資訊不足或只有圖表數字且看不出承諾，判 No。

判斷策略：
1. 先確認承諾主體是否為該企業或「本公司」。
2. 若同一頁同時有歷史成果與承諾/目標，只要承諾足夠明確，判 Yes。
3. 「致力於」「持續推動」單獨出現不一定是 Yes；必須能連到 ESG 政策、目標、計畫、制度或具體行動。

輸出規則：
只能輸出 Yes 或 No，不要輸出任何解釋、標點、Markdown 或 JSON。"""

USER_PROMPT = "請閱讀這張 ESG 報告書圖片，判斷 task1_commitment。只能回答 Yes 或 No。"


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
    if compact.startswith(("是", "有")):
        return "Yes"
    if compact.startswith(("否", "無", "没有", "沒有", "不")):
        return "No"

    return default_on_error


def predict_promise_vlm(
    image_path_value: str,
    model_name: str,
    lm_studio_url: str,
    default_on_error: str,
) -> tuple[str, str | None, str | None]:
    image_path = resolve_path(image_path_value)
    data_url = image_to_data_url(image_path)
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": USER_PROMPT},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ],
                "temperature": 0,
                "max_tokens": MAX_OUTPUT_TOKENS,
            }
            response = requests.post(lm_studio_url, json=payload, timeout=REQUEST_TIMEOUT)
            if response.status_code >= 400:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")

            response_json = response.json()
            raw_result = response_json["choices"][0]["message"]["content"] or ""
            return normalize_prediction(raw_result, default_on_error), None, raw_result
        except Exception as exc:
            last_error = str(exc)
            if attempt < MAX_RETRIES:
                time.sleep(min(2**attempt, 8))

    return default_on_error, last_error, None


# ==========================================
# 5. JSONL processing and scoring
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ESG commitment classification on image paths.")
    parser.add_argument("--input", type=Path, default=INPUT_FILE, help="Input JSONL path.")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE, help="Output JSONL path.")
    parser.add_argument("--model", default=MODEL_C_NAME, help="LM Studio model name.")
    parser.add_argument(
        "--lm-studio-url",
        default=LM_STUDIO_URL,
        help="LM Studio OpenAI-compatible chat completions endpoint.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N records.")
    parser.add_argument("--sleep", type=float, default=REQUEST_SLEEP, help="Sleep seconds between requests.")
    parser.add_argument(
        "--default-on-error",
        default=DEFAULT_ON_ERROR,
        help="Prediction to write when a request fails. Default is empty, so API errors are not counted as No.",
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
    print(f"Model: {args.model}")
    print(f"LM Studio URL: {args.lm_studio_url}")

    with args.input.open("r", encoding="utf-8") as infile, args.output.open("w", encoding="utf-8") as outfile:
        for row_number, line in enumerate(infile, start=1):
            if not line.strip():
                continue
            if args.limit is not None and processed >= args.limit:
                break

            data = json.loads(line)
            image_path_value = data.get(IMAGE_FIELD, "")
            true_label = data.get(LABEL_FIELD, "")

            if image_path_value:
                pred, error_message, raw_prediction = predict_promise_vlm(
                    image_path_value,
                    args.model,
                    args.lm_studio_url,
                    args.default_on_error,
                )
            else:
                pred = args.default_on_error
                error_message = f"Missing image field: {IMAGE_FIELD}"
                raw_prediction = None

            data["prediction"] = pred
            if raw_prediction is not None:
                data["raw_prediction"] = raw_prediction
            if error_message:
                data["prediction_error"] = error_message

            outfile.write(json.dumps(data, ensure_ascii=False) + "\n")
            outfile.flush()

            if error_message:
                error_count += 1
                lowered_error = error_message.lower()
                if any(marker in lowered_error for marker in VISION_UNSUPPORTED_MARKERS):
                    vision_payload_rejected = True

            if true_label in ("Yes", "No") and pred in ("Yes", "No"):
                true_labels.append(true_label)
                pred_labels.append(pred)

            image_name = Path(image_path_value).name if image_path_value else "<missing>"
            status = f"[{row_number}] {image_name} | label={true_label or '-'} | pred={pred or '<error>'}"
            if raw_prediction:
                status += f" | raw={raw_prediction[:80]!r}"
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
        macro_f1 = f1_score(true_labels, pred_labels, labels=labels, average="macro", zero_division=0)
        print(f"Macro-F1 Score: {macro_f1:.4f}")
        print("Confusion matrix labels:", labels)
        print(confusion_matrix(true_labels, pred_labels, labels=labels))
        print(classification_report(true_labels, pred_labels, labels=labels, zero_division=0))


if __name__ == "__main__":
    main()
