import argparse
import ast
import base64
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from sklearn.metrics import f1_score
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)

# --- Configuration ---
VAL_CSV = "./data/vpesg_val_100.csv"
IMAGE_DIR = "./data/images_db"
API_URL = "http://192.168.11.168:1234/v1/chat/completions"
MODEL_NAME = "qwen/qwen3.6-35b-a3b"
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "esg_multimodal_rag"
RECORDS_DIR = "records"

# Backward-compatible path for evaluate-only runs when --output is omitted.
LEGACY_OUTPUT_FILE = "records/val_rag_predictions_20260503_1530.jsonl"
METRICS_FILE = "records/evaluation_metrics_latest.txt"

PREDICTION_FIELDS = [
    "promise_status",
    "evidence_status",
    "evidence_quality",
    "verification_timeline",
]

VALID_LABELS = {
    "promise_status": ["Yes", "No"],
    "evidence_status": ["Yes", "No", "N/A"],
    "evidence_quality": ["Clear", "Not Clear", "Misleading", "N/A"],
    "verification_timeline": [
        "already",
        "within_2_years",
        "between_2_and_5_years",
        "more_than_5_years",
        "N/A",
    ],
}

LABEL_ALIASES = {
    "yes": "Yes",
    "no": "No",
    "n/a": "N/A",
    "na": "N/A",
    "none": "N/A",
    "null": "N/A",
    "nan": "N/A",
    "clear": "Clear",
    "not clear": "Not Clear",
    "not_clear": "Not Clear",
    "notclear": "Not Clear",
    "misleading": "Misleading",
    "already": "already",
    "within 2 years": "within_2_years",
    "within_2_years": "within_2_years",
    "between 2 and 5 years": "between_2_and_5_years",
    "between_2_and_5_years": "between_2_and_5_years",
    "more than 5 years": "more_than_5_years",
    "more_than_5_years": "more_than_5_years",
}


class ModelResponseError(Exception):
    pass


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def now_time():
    return datetime.now().strftime("%H:%M:%S")


def is_blank(value):
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except TypeError:
        pass
    return str(value).strip() == ""


def normalize_label(field, value):
    if is_blank(value):
        return "N/A" if field != "promise_status" else ""

    text = str(value).strip()
    key = re.sub(r"\s+", " ", text).lower()
    normalized = LABEL_ALIASES.get(key, text)

    if field != "promise_status" and normalized == "":
        return "N/A"
    return normalized


def postprocess_prediction(pred):
    cleaned = {}
    for field in PREDICTION_FIELDS:
        cleaned[field] = normalize_label(field, pred.get(field))

    unknown = {
        field: value
        for field, value in cleaned.items()
        if value not in VALID_LABELS[field]
    }
    if unknown:
        raise ValueError(f"Invalid labels: {unknown}")

    # Dataset schema rule: no promise means all dependent labels are N/A.
    if cleaned["promise_status"] == "No":
        cleaned["evidence_status"] = "N/A"
        cleaned["evidence_quality"] = "N/A"
        cleaned["verification_timeline"] = "N/A"
        return cleaned

    # For promised statements, N/A evidence is equivalent to missing support.
    if cleaned["evidence_status"] == "N/A":
        cleaned["evidence_status"] = "No"

    # Evidence quality is only defined when there is supporting evidence.
    if cleaned["evidence_status"] != "Yes":
        cleaned["evidence_quality"] = "N/A"
    elif cleaned["evidence_quality"] == "N/A":
        cleaned["evidence_quality"] = "Not Clear"

    # A positive promise needs a timeline label. Use the most common fallback.
    if cleaned["verification_timeline"] == "N/A":
        cleaned["verification_timeline"] = "already"

    return cleaned


def init_rag(args):
    import chromadb
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{now_time()}] Step 1: Loading embedding model on {device}...", flush=True)
    embed_model = SentenceTransformer(args.embedding_model, device=device)

    print(f"[{now_time()}] Step 2: Connecting to ChromaDB...", flush=True)
    client = chromadb.PersistentClient(path=args.chroma_db_path)
    collection = client.get_collection(name=args.collection_name)
    return embed_model, collection


def split_esg_types(value):
    if is_blank(value):
        return set()
    return {part.strip() for part in str(value).split(";") if part.strip()}


def same_esg_type(left, right):
    left_types = split_esg_types(left)
    right_types = split_esg_types(right)
    return bool(left_types and right_types and left_types.intersection(right_types))


def select_balanced_contexts(row, candidates, k):
    selected = []
    selected_ids = set()

    def add_first(predicate):
        for candidate in candidates:
            meta = candidate["meta"]
            candidate_id = str(meta.get("id", ""))
            if candidate_id in selected_ids:
                continue
            if predicate(meta):
                selected.append(candidate)
                selected_ids.add(candidate_id)
                return

    add_first(lambda meta: same_esg_type(row.get("esg_type", ""), meta.get("esg_type", "")))
    add_first(lambda meta: normalize_label("promise_status", meta.get("promise_status")) == "No")
    add_first(lambda meta: normalize_label("evidence_status", meta.get("evidence_status")) in {"No", "N/A"})
    add_first(lambda meta: normalize_label("evidence_quality", meta.get("evidence_quality")) in {"Not Clear", "N/A"})

    for candidate in candidates:
        if len(selected) >= k:
            break
        candidate_id = str(candidate["meta"].get("id", ""))
        if candidate_id not in selected_ids:
            selected.append(candidate)
            selected_ids.add(candidate_id)

    return selected[:k]


def format_context(candidate):
    meta = candidate["meta"]
    labels = {
        "promise_status": normalize_label("promise_status", meta.get("promise_status")),
        "evidence_status": normalize_label("evidence_status", meta.get("evidence_status")),
        "evidence_quality": normalize_label("evidence_quality", meta.get("evidence_quality")),
        "verification_timeline": normalize_label(
            "verification_timeline", meta.get("verification_timeline")
        ),
    }
    return (
        "--- 歷史案例參考 ---\n"
        f"案例ID：{meta.get('id', '')}\n"
        f"公司：{meta.get('company', '')}\n"
        f"ESG主題：{meta.get('esg_type', '')}\n"
        f"標準答案：{json.dumps(labels, ensure_ascii=False)}\n"
        f"分析摘要：{candidate['doc']}\n"
        f"承諾文字：{meta.get('promise_string', '')}\n"
        f"證據文字：{meta.get('evidence_string', '')}"
    )


def get_rag_context(row, embed_model, collection, k=4, candidate_k=12):
    query_vec = embed_model.encode([row["data"]]).tolist()
    results = collection.query(query_embeddings=query_vec, n_results=max(k, candidate_k))

    candidates = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0] if results.get("distances") else []
    for rank, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        candidates.append(
            {
                "doc": doc,
                "meta": meta or {},
                "rank": rank,
                "distance": distances[rank - 1] if rank - 1 < len(distances) else None,
            }
        )

    selected = select_balanced_contexts(row, candidates, k)
    contexts = [format_context(candidate) for candidate in selected]
    raw_contexts = []
    for candidate in selected:
        meta = candidate["meta"]
        raw_contexts.append(
            {
                "id": meta.get("id"),
                "rank": candidate["rank"],
                "distance": candidate["distance"],
                "company": meta.get("company"),
                "esg_type": meta.get("esg_type"),
                "promise_status": normalize_label("promise_status", meta.get("promise_status")),
                "evidence_status": normalize_label("evidence_status", meta.get("evidence_status")),
                "evidence_quality": normalize_label("evidence_quality", meta.get("evidence_quality")),
                "verification_timeline": normalize_label(
                    "verification_timeline", meta.get("verification_timeline")
                ),
                "summary": candidate["doc"],
            }
        )
    return "\n\n".join(contexts), raw_contexts


def build_prompt(row, context_str):
    return (
        "你是一位 ESG 競賽評審專家。隨附圖片是當前 ESG 報告頁面，"
        "請根據當前文本、圖片內容與歷史案例，完成四項子任務。\n\n"
        "【歷史參考案例 (RAG Context)】\n"
        f"{context_str}\n\n"
        "重要：歷史案例只能作為判斷尺度，不能直接複製其答案；"
        "請優先根據當前文本與圖片判斷。\n\n"
        "【當前任務資料】\n"
        f"- 公司：{row['company']}\n"
        f"- ESG 主題：{row.get('esg_type', '')}\n"
        f"- 待分析文本：{row['data']}\n\n"
        "【判斷規則】\n"
        "1. promise_status：先判斷文本是否有可抽取的 ESG 承諾語意。"
        "若文本表達目的、責任、承諾、管理方針、持續行動、規劃、期望、"
        "具體目標或未來/持續改善義務，且連到明確對象、行動、制度、需求或改善方向，判 Yes。"
        "若只有歷史成果、已取得認證、已完成結案、統計數據、合規揭露、內控/治理架構存在、"
        "新聞事件或一般活動描述，沒有後續承諾或改善義務，判 No。"
        "注意：漂綠風險不等於 promise_status 為 No；若有承諾但證據空泛、誇大或難驗證，"
        "promise_status 仍可為 Yes，並在 evidence_quality 判 Not Clear 或 Misleading。\n"
        "   任務一正例："
        "「為達成風險治理目標，推動風險管理機制」、"
        "「規劃員工發展計畫，期能強化員工專業技能」、"
        "「期望透過平台滿足弱勢族群保障需求」、"
        "「回應 SDGs 之承諾與行動，檢視永續策略進展」皆判 Yes。\n"
        "   任務一反例："
        "「2024 年申訴案件均已結案」、"
        "「已取得綠建築認證並揭露使用率」、"
        "「將永續資訊納入內控制度以確保報導完整」、"
        "「ESG 成為公司努力方向」但未說明具體行動，皆判 No。\n"
        "2. 四項任務有明確依賴關係：先判 promise_status。若 promise_status 為 No，"
        "代表沒有可評估承諾，其他三欄必須都是 N/A，不要再推論證據、品質或時程。"
        "若 promise_status 為 Yes，則 evidence_status 與 verification_timeline 原則上要繼續判斷；"
        "不要因為承諾有漂綠風險或證據不足就把後三欄全部判 N/A。"
        "此時 evidence_status 可為 Yes 或 No；只有 evidence_status 為 No 時，"
        "evidence_quality 才應為 N/A。\n"
        "3. evidence_status：在 promise_status 為 Yes 時，若文本或圖片提供執行計畫、"
        "制度、量化數據、標準、第三方驗證、已完成紀錄或具體做法，判 Yes；"
        "若只有口號或願景而缺乏支持，判 No。\n"
        "4. evidence_quality：只有 evidence_status 為 Yes 時才分類。"
        "指標、時程、範圍、數據或標準明確者判 Clear；語意模糊、難驗證或過度寬泛者判 Not Clear；"
        "若有誇大、矛盾或可能誤導，判 Misleading。evidence_status 為 No 或 N/A 時必須為 N/A。\n"
        "5. verification_timeline：promise_status 為 No 時必須為 N/A。"
        "已導入、已執行、已取得、2024 年成果或既有制度判 already；"
        "明確 1-2 年內期限才判 within_2_years；2025-2028 或約 2-5 年計畫判 between_2_and_5_years；"
        "2030、2050、長期淨零或超過 5 年目標判 more_than_5_years。"
        "不確定時不要過度使用 within_2_years。\n\n"
        "【輸出要求】\n"
        "只輸出 JSON，不要輸出解釋文字、Markdown 或 <think>。格式如下：\n"
        "{\n"
        '  "promise_status": "Yes/No",\n'
        '  "evidence_status": "Yes/No/N/A",\n'
        '  "evidence_quality": "Clear/Not Clear/Misleading/N/A",\n'
        '  "verification_timeline": "already/within_2_years/between_2_and_5_years/more_than_5_years/N/A"\n'
        "}"
    )


def parse_model_json(content):
    content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()
    content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE).strip()
    content = re.sub(r"\s*```$", "", content).strip()

    for candidate in extract_json_candidates(content):
        parsed = parse_json_candidate(candidate)
        if parsed is not None and has_prediction_fields(parsed):
            return parsed

    parsed = extract_fields_from_text(content)
    if parsed:
        return parsed

    raise ModelResponseError(f"No parseable prediction JSON found. Raw response: {content[:1000]}")


def extract_json_candidates(content):
    candidates = []
    stack = []
    start = None
    in_string = False
    quote_char = ""
    escaped = False

    for index, char in enumerate(content):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote_char:
                in_string = False
            continue

        if char in {'"', "'"}:
            in_string = True
            quote_char = char
            continue

        if char == "{":
            if not stack:
                start = index
            stack.append(char)
        elif char == "}" and stack:
            stack.pop()
            if not stack and start is not None:
                candidates.append(content[start : index + 1])
                start = None

    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if json_match:
        candidates.append(json_match.group(0))

    unique = []
    seen = set()
    for candidate in candidates:
        if candidate not in seen:
            unique.append(candidate)
            seen.add(candidate)
    return unique


def parse_json_candidate(candidate):
    normalized = normalize_json_like_text(candidate)
    for text in (candidate, normalized):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except Exception:
                continue
            if isinstance(parsed, dict):
                return parsed
    return None


def has_prediction_fields(value):
    return isinstance(value, dict) and all(field in value for field in PREDICTION_FIELDS)


def normalize_json_like_text(text):
    text = text.strip()
    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    text = re.sub(r",\s*([}\]])", r"\1", text)
    text = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:", r'\1"\2":', text)
    text = re.sub(r":\s*([A-Za-z_][A-Za-z0-9_ ]+)(\s*[,}])", r': "\1"\2', text)
    return text


def extract_fields_from_text(content):
    extracted = {}
    for field in PREDICTION_FIELDS:
        match = re.search(
            rf'["\']?{re.escape(field)}["\']?\s*[:：]\s*["\']?([^,"\';}}\]\n]+)',
            content,
            flags=re.IGNORECASE,
        )
        if match:
            extracted[field] = match.group(1).strip()
    return extracted if len(extracted) == len(PREDICTION_FIELDS) else {}


def decode_response_json(response):
    try:
        return response.json()
    except json.JSONDecodeError as exc:
        raise ModelResponseError(
            f"API returned non-JSON response. HTTP {response.status_code}. "
            f"Body: {response.text[:1000]}"
        ) from exc


def raise_for_status_with_body(response):
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise ModelResponseError(
            f"HTTP {response.status_code} from model API. Body: {response.text[:2000]}"
        ) from exc


def shorten_error(exc):
    message = str(exc)
    return message if len(message) <= 2000 else message[:2000] + "...[truncated]"


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=4, max=60), reraise=True)
def predict_rag_with_retry(row, base64_image, context_str, args):
    prompt = build_prompt(row, context_str)
    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            }
        ],
        "temperature": args.temperature,
    }

    response = requests.post(args.api_url, json=payload, timeout=args.timeout)
    raise_for_status_with_body(response)
    res_json = decode_response_json(response)

    if "choices" not in res_json:
        raise ModelResponseError(f"API JSON missing choices: {res_json}")

    content = res_json["choices"][0]["message"]["content"]
    parsed = parse_model_json(content)
    return postprocess_prediction(parsed)


def read_processed_ids(output_path):
    processed_ids = set()
    if not os.path.exists(output_path):
        return processed_ids

    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                processed_ids.add(str(json.loads(line)["id"]))
            except Exception:
                continue
    return processed_ids


def write_error(error_log, row_id, error_type, message):
    entry = {
        "time": datetime.now().isoformat(),
        "id": str(row_id),
        "error_type": error_type,
        "message": str(message),
    }
    with open(error_log, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_prediction_file(pred_path):
    predictions = {}
    parse_errors = []
    with open(pred_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                pred = json.loads(line)
                predictions[str(pred["id"])] = pred
            except Exception as exc:
                parse_errors.append((line_no, str(exc)))
    return predictions, parse_errors


def ordered_present_labels(field, y_true, y_pred):
    present = set(y_true).union(y_pred)
    return [label for label in VALID_LABELS[field] if label in present]


def class_stats(y_true, y_pred, labels):
    rows = []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "label": label,
                "support": sum(t == label for t in y_true),
                "predicted": sum(p == label for p in y_pred),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def evaluate_predictions(pred_path, val_csv, metrics_path):
    val_df = pd.read_csv(val_csv, keep_default_na=False)
    gold = {str(row["id"]): row for _, row in val_df.iterrows()}
    predictions, parse_errors = load_prediction_file(pred_path)
    common_ids = [row_id for row_id in gold if row_id in predictions]
    missing_ids = [row_id for row_id in gold if row_id not in predictions]
    extra_ids = [row_id for row_id in predictions if row_id not in gold]

    report = []
    report.append(f"Evaluation Report - {datetime.now().isoformat()}")
    report.append(f"Prediction file: {pred_path}")
    report.append(
        "Rows: "
        f"gold={len(gold)}, pred={len(predictions)}, common={len(common_ids)}, "
        f"missing={len(missing_ids)}, extra={len(extra_ids)}, parse_errors={len(parse_errors)}"
    )
    if missing_ids:
        report.append(f"Missing IDs: {', '.join(missing_ids)}")
    if extra_ids:
        report.append(f"Extra IDs: {', '.join(extra_ids)}")
    if parse_errors:
        report.append(f"Parse errors: {parse_errors[:10]}")

    row_correct_counts = Counter()
    full_correct_ids = []
    zero_correct_ids = []

    report.append("")
    report.append("Metrics")
    for field in PREDICTION_FIELDS:
        y_true = [normalize_label(field, gold[row_id][field]) for row_id in common_ids]
        y_pred = [
            normalize_label(field, predictions[row_id].get(field)) for row_id in common_ids
        ]
        labels = ordered_present_labels(field, y_true, y_pred)
        accuracy = (
            sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0
        )
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) if y_true else 0.0
        report.append(f"{field:22s} Accuracy: {accuracy:.4f}  Macro-F1: {macro_f1:.4f}")
        for row in class_stats(y_true, y_pred, labels):
            report.append(
                f"  {row['label']:22s} support={row['support']:3d} "
                f"pred={row['predicted']:3d} tp={row['tp']:3d} "
                f"fp={row['fp']:3d} fn={row['fn']:3d} "
                f"P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f}"
            )

    for row_id in common_ids:
        correct_count = sum(
            normalize_label(field, gold[row_id][field])
            == normalize_label(field, predictions[row_id].get(field))
            for field in PREDICTION_FIELDS
        )
        row_correct_counts[correct_count] += 1
        if correct_count == len(PREDICTION_FIELDS):
            full_correct_ids.append(row_id)
        if correct_count == 0:
            zero_correct_ids.append(row_id)

    report.append("")
    report.append(f"Row correctness counts: {dict(sorted(row_correct_counts.items()))}")
    report.append(f"Full correct ({len(full_correct_ids)}): {full_correct_ids}")
    report.append(f"Zero correct ({len(zero_correct_ids)}): {zero_correct_ids}")

    report.append("")
    report.append("Error IDs by field")
    for field in PREDICTION_FIELDS:
        error_ids = [
            row_id
            for row_id in common_ids
            if normalize_label(field, gold[row_id][field])
            != normalize_label(field, predictions[row_id].get(field))
        ]
        report.append(f"{field:22s} {len(error_ids):3d}: {error_ids}")

    report.append("")
    report.append("Confusion matrices")
    for field in PREDICTION_FIELDS:
        y_true = [normalize_label(field, gold[row_id][field]) for row_id in common_ids]
        y_pred = [
            normalize_label(field, predictions[row_id].get(field)) for row_id in common_ids
        ]
        labels = ordered_present_labels(field, y_true, y_pred)
        report.append(field)
        report.append("true\\pred," + ",".join(labels))
        for true_label in labels:
            row = [
                str(sum(t == true_label and p == pred_label for t, p in zip(y_true, y_pred)))
                for pred_label in labels
            ]
            report.append(true_label + "," + ",".join(row))

    report.append("")
    report.append("Errors by ESG type")
    by_esg = defaultdict(list)
    for row_id in common_ids:
        by_esg[str(gold[row_id].get("esg_type", ""))].append(row_id)
    for esg_type, row_ids in sorted(by_esg.items(), key=lambda item: (-len(item[1]), item[0])):
        field_acc = {}
        for field in PREDICTION_FIELDS:
            field_acc[field] = sum(
                normalize_label(field, gold[row_id][field])
                == normalize_label(field, predictions[row_id].get(field))
                for row_id in row_ids
            ) / len(row_ids)
        report.append(
            f"{esg_type or '<blank>'}: n={len(row_ids)} "
            f"field_acc={json.dumps(field_acc, ensure_ascii=False)}"
        )

    os.makedirs(os.path.dirname(metrics_path) or ".", exist_ok=True)
    report_text = "\n".join(report)
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")
    return report_text


def output_path_for_args(args):
    if args.output:
        return args.output
    if args.evaluate_only:
        return LEGACY_OUTPUT_FILE
    return os.path.join(args.records_dir, f"val_rag_predictions_{timestamp()}.jsonl")


def parse_args():
    parser = argparse.ArgumentParser(description="Run RAG-based ESG validation prediction.")
    parser.add_argument("--val-csv", default=VAL_CSV)
    parser.add_argument("--image-dir", default=IMAGE_DIR)
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL_NAME)
    parser.add_argument("--chroma-db-path", default=CHROMA_DB_PATH)
    parser.add_argument("--collection-name", default=COLLECTION_NAME)
    parser.add_argument("--records-dir", default=RECORDS_DIR)
    parser.add_argument("--output", default=None)
    parser.add_argument("--metrics-output", default=METRICS_FILE)
    parser.add_argument("--error-log", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--candidate-k", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-rows", type=int, default=None)
    return parser.parse_args()


def prepare_output(args, output_path):
    os.makedirs(args.records_dir, exist_ok=True)
    if args.error_log is None:
        args.error_log = os.path.join(args.records_dir, f"prediction_errors_{timestamp()}.jsonl")

    if args.evaluate_only:
        return set()

    if args.overwrite and os.path.exists(output_path):
        os.remove(output_path)

    if os.path.exists(output_path) and not args.resume:
        raise FileExistsError(
            f"Output file exists: {output_path}. Use --resume, --overwrite, or a new --output."
        )

    return read_processed_ids(output_path) if args.resume else set()


def run_predictions(args, output_path, processed_ids):
    val_df = pd.read_csv(args.val_csv, keep_default_na=False)
    if args.max_rows is not None:
        val_df = val_df.head(args.max_rows)

    embed_model, collection = init_rag(args)
    print(
        f"[{now_time()}] Writing predictions to {output_path}. "
        f"Already processed: {len(processed_ids)}",
        flush=True,
    )

    with open(output_path, "a", encoding="utf-8") as f_out:
        for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="RAG Predicting"):
            row = row.to_dict()
            row_id = str(row["id"])
            if row_id in processed_ids:
                continue

            image_path = os.path.join(args.image_dir, f"{row_id}.jpg")
            if not os.path.exists(image_path):
                write_error(args.error_log, row_id, "missing_image", image_path)
                continue

            with open(image_path, "rb") as img_file:
                base64_img = base64.b64encode(img_file.read()).decode("utf-8")

            try:
                context_str, raw_contexts = get_rag_context(
                    row,
                    embed_model,
                    collection,
                    k=args.k,
                    candidate_k=args.candidate_k,
                )
                pred = predict_rag_with_retry(row, base64_img, context_str, args)
                pred["id"] = row_id
                pred["rag_references"] = raw_contexts
                f_out.write(json.dumps(pred, ensure_ascii=False) + "\n")
                f_out.flush()
                processed_ids.add(row_id)
            except Exception as exc:
                write_error(args.error_log, row_id, "prediction_failed", shorten_error(exc))
                print(f"\nFailed ID {row_id}: {exc}", flush=True)


def main():
    args = parse_args()
    output_path = output_path_for_args(args)
    processed_ids = prepare_output(args, output_path)

    if not args.evaluate_only:
        run_predictions(args, output_path, processed_ids)
        print(f"[{now_time()}] Prediction task finished.", flush=True)

    if args.evaluate or args.evaluate_only:
        report = evaluate_predictions(output_path, args.val_csv, args.metrics_output)
        print(report, flush=True)


if __name__ == "__main__":
    main()
