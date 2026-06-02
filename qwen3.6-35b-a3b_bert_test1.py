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

# BERT classification model (HuggingFace path or local directory)
BERT_MODEL_PATH = os.getenv("BERT_MODEL_PATH", "bert-base-chinese")
BERT_MAX_LENGTH = int(os.getenv("BERT_MAX_LENGTH", "512"))
# id2label mapping: adjust to match your fine-tuned model's label order
BERT_LABEL_MAP = {0: "No", 1: "Yes"}

INPUT_FILE = PROJECT_ROOT / "data" / "Vlm_test100.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "data" / "Vlm_test100_predictions.jsonl"
ANSWER_FILE = PROJECT_ROOT / "data" / "answer.jsonl"

IMAGE_FIELD = "pdf_image"
LABEL_FIELD = "task1_commitment"

MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
REQUEST_SLEEP = float(os.getenv("REQUEST_SLEEP", "0.5"))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "420"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "18000"))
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
# 2. Prompts (Vision only — BERT does not use prompts)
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
        return raw, mime_type

    return raw, mime_type


def image_to_data_url(image_path: Path) -> str:
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image_bytes, mime_type = compress_image_if_needed(image_path)
    base64_image = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{base64_image}"


# ==========================================
# 4. BERT classifier (lazy-loaded singleton)
# ==========================================
_bert_tokenizer = None
_bert_model = None


def get_bert_model():
    global _bert_tokenizer, _bert_model
    if _bert_tokenizer is None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        print(f"Loading BERT model from: {BERT_MODEL_PATH}")
        _bert_tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_PATH)
        _bert_model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_PATH)
        _bert_model.eval()
        if torch.cuda.is_available():
            _bert_model = _bert_model.cuda()
            print("BERT model moved to CUDA.")
    return _bert_tokenizer, _bert_model


def bert_classify(data_text: str, vision_supplement: str) -> str:
    import torch

    tokenizer, model = get_bert_model()

    # Use model's id2label if available, otherwise fall back to BERT_LABEL_MAP
    label_map = getattr(model.config, "id2label", None) or BERT_LABEL_MAP

    combined_text = f"{data_text}\n{vision_supplement}".strip()

    inputs = tokenizer(
        combined_text,
        return_tensors="pt",
        max_length=BERT_MAX_LENGTH,
        truncation=True,
        padding=True,
    )
    if next(model.parameters()).is_cuda:
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    predicted_id = torch.argmax(outputs.logits, dim=-1).item()
    label = label_map.get(predicted_id, str(predicted_id))
    return normalize_prediction(label)


# ==========================================
# 5. API inference helpers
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
) -> tuple[str, str | None, str | None]:
    image_path = resolve_path(image_path_value)
    data_url = image_to_data_url(image_path)
    last_error = None
    extracted_text = ""

    # 步驟 1: 使用 Qwen VLM 以 data 文字為錨點，補充圖片視覺資訊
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
        return default_on_error, f"Vision Parsing Failed: {last_error}", None

    # 步驟 2: 把 data 文字 + 視覺補充交給 BERT 判斷
    try:
        prediction = bert_classify(data_text or "（無文字內容）", extracted_text)
        if prediction not in ("Yes", "No"):
            raise RuntimeError(f"BERT output was not Yes/No: {prediction!r}")
        return prediction, None, extracted_text
    except Exception as exc:
        return default_on_error, f"BERT Classification Failed: {exc}", extracted_text


# ==========================================
# 6. JSONL processing and scoring
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ESG commitment classification via Qwen-VLM + BERT pipeline.")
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
    print(f"Step 2 (Classification): BERT at {BERT_MODEL_PATH} (max_length={BERT_MAX_LENGTH})")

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
                pred, error_message, extracted_text = predict_pipeline(
                    image_path_value,
                    data_text,
                    args.default_on_error,
                )
            else:
                pred = args.default_on_error
                error_message = f"Missing image field: {IMAGE_FIELD}"
                extracted_text = None

            data["prediction"] = pred
            if extracted_text is not None:
                data["qwen_extracted_text"] = extracted_text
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
