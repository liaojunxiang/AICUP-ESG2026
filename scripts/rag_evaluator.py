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
EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
RERANKER_MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "esg_qwen3_embed_rerank_v1"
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
    from sentence_transformers import SentenceTransformer, CrossEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{now_time()}] Step 1: Loading embedding model on {device}...", flush=True)
    embed_model = SentenceTransformer(args.embedding_model, device=device, trust_remote_code=True)

    print(f"[{now_time()}] Step 2: Connecting to ChromaDB...", flush=True)
    client = chromadb.PersistentClient(path=args.chroma_db_path)
    collection = client.get_collection(name=args.collection_name)

    reranker = None
    if not args.no_rerank and args.reranker_model:
        print(f"[{now_time()}] Step 3: Loading reranker model...", flush=True)
        reranker = CrossEncoder(args.reranker_model, device=device, trust_remote_code=True)

    return embed_model, collection, reranker


def split_esg_types(value):
    if is_blank(value):
        return set()
    return {part.strip() for part in str(value).split(";") if part.strip()}


def same_esg_type(left, right):
    left_types = split_esg_types(left)
    right_types = split_esg_types(right)
    return bool(left_types and right_types and left_types.intersection(right_types))


def select_balanced_contexts(row, candidates, k, max_distance=10.0, max_rank=10):
    # Exclude candidates that are too distant or ranked too low to be reliable.
    # Analysis showed consistency drops sharply at rank >= 6 and distance > 10.
    filtered = [
        c for c in candidates
        if (c.get("distance") is None or c["distance"] <= max_distance)
        and c["rank"] <= max_rank
    ]
    # Fall back to unfiltered if filtering leaves too few candidates.
    pool = filtered if len(filtered) >= k else candidates

    selected = []
    selected_ids = set()

    def add_first(predicate):
        for candidate in pool:
            meta = candidate["meta"]
            candidate_id = str(meta.get("id", ""))
            if candidate_id in selected_ids:
                continue
            if predicate(meta):
                selected.append(candidate)
                selected_ids.add(candidate_id)
                return

    # Slot 1: same ESG type (most semantically relevant)
    add_first(lambda meta: same_esg_type(row.get("esg_type", ""), meta.get("esg_type", "")))
    # Slot 2: No-promise example (helps the model calibrate the No boundary)
    add_first(lambda meta: normalize_label("promise_status", meta.get("promise_status")) == "No")
    # Slot 3: timeline diversity — prefer a ref whose timeline differs from "already"
    # so the model sees non-"already" examples and doesn't default to it
    add_first(lambda meta: normalize_label(
        "verification_timeline", meta.get("verification_timeline")
    ) in {"between_2_and_5_years", "more_than_5_years", "within_2_years"})
    # Slot 4: weak-evidence example
    add_first(lambda meta: normalize_label("evidence_quality", meta.get("evidence_quality")) in {"Not Clear", "Misleading"})

    for candidate in pool:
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
    # summary is stored in metadata (doc field is now original_data for query alignment)
    summary_text = meta.get("summary") or candidate["doc"]
    return (
        "--- 歷史案例參考 ---\n"
        f"案例ID：{meta.get('id', '')}\n"
        f"公司：{meta.get('company', '')}\n"
        f"ESG主題：{meta.get('esg_type', '')}\n"
        f"標準答案：{json.dumps(labels, ensure_ascii=False)}\n"
        f"分析摘要：{summary_text}\n"
        f"承諾文字：{meta.get('promise_string', '')}\n"
        f"證據文字：{meta.get('evidence_string', '')}"
    )


def _encode_query(embed_model, text):
    """Encode query with task instruction when the model supports prompt_name."""
    try:
        return embed_model.encode(
            [text], prompt_name="query", normalize_embeddings=True
        ).tolist()
    except (TypeError, KeyError):
        return embed_model.encode([text], normalize_embeddings=True).tolist()


def get_rag_context(
    row, embed_model, collection, reranker=None,
    k=4, candidate_k=50, reranker_k=15,
    max_distance=None, max_rank=50,
):
    query_vec = _encode_query(embed_model, row["data"])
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

    if reranker is not None and candidates:
        pairs = [(row["data"], c["doc"]) for c in candidates]
        scores = reranker.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(scores, candidates), key=lambda x: float(x[0]), reverse=True)
        # Update rank field to reflect reranker order, then trim to reranker_k
        candidates = []
        for new_rank, (score, cand) in enumerate(ranked[:reranker_k], start=1):
            cand = dict(cand)
            cand["rerank"] = new_rank
            cand["rerank_score"] = float(score)
            candidates.append(cand)
        # After reranking, relax distance/rank filters so balanced selection
        # works on the already-quality-filtered pool.
        effective_max_dist = None
        effective_max_rank = reranker_k
    else:
        effective_max_dist = max_distance
        effective_max_rank = max_rank

    selected = select_balanced_contexts(
        row, candidates, k,
        max_distance=effective_max_dist,
        max_rank=effective_max_rank,
    )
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
                # summary stored in metadata after v2 rebuild; doc is now original_data
                "summary": meta.get("summary") or candidate["doc"],
                "rerank": candidate.get("rerank"),
                "rerank_score": candidate.get("rerank_score"),
            }
        )
    return "\n\n".join(contexts), raw_contexts


def build_prompt(row, context_str):
    return (
        "隨附圖片是當前 ESG 報告頁面，請根據文本、圖片與歷史案例完成四項子任務。\n\n"
        "【歷史參考案例 (RAG Context)】\n"
        f"{context_str}\n\n"
        "重要：歷史案例提供判斷尺度與邊界案例示範，不可直接複製其標籤；"
        "特別注意其中 promise_status=No 的案例，仔細比對其文本特徵。\n\n"
        "【當前任務資料】\n"
        f"- 公司：{row['company']}\n"
        f"- ESG 主題：{row.get('esg_type', '')}\n"
        f"- 待分析文本：{row['data']}\n\n"
        "【思考流程】請在 <think> 中嚴格按以下 5 步依序推理，每步得出結論後鎖定，不得回頭修改：\n"
        "Step 0｜承諾主體鑑別：文本的主詞是誰？動詞是承諾/規劃/期望，還是已完成/已揭露？"
        "若是已完成事實、歷史數據、制度架構說明、重大主題鑑別流程揭露，主體為「過去行為」→ 直接鎖定 promise=No，跳至 Step 4。\n"
        "Step 1｜promise_status：有無具體承諾語意（主體明確 + 未來行動動詞 + 連接對象/目標）？"
        "→ 鎖定 Yes 或 No。\n"
        "Step 2｜evidence_status（僅 promise=Yes 時執行）：圖片或文本中是否有執行計畫、量化數據、"
        "制度細節、第三方驗證來支持該承諾？→ 鎖定 Yes 或 No。\n"
        "Step 3｜evidence_quality（僅 evidence=Yes 時執行）：佐證的指標、時程、範圍是否清晰可驗證？"
        "→ 鎖定 Clear / Not Clear / Misleading。\n"
        "Step 4｜verification_timeline（promise=No 時必為 N/A）：\n"
        "  · already：承諾行動已在報告期內（通常 2024 年）完成或持續運作中的既有機制。\n"
        "  · within_2_years：文本明確提及「2025 年將…」「預計明年…」等尚未執行但短期計畫。\n"
        "  · between_2_and_5_years：明確提及 2026–2028 或「2–5 年內」期程。\n"
        "  · more_than_5_years：2030、2050 或「5 年以上」長期目標。\n"
        "  ⚠ 關鍵區分：「每年持續推動/鑑別/檢視」等循環機制 → already；"
        "「2025 年將首次導入/新設/啟動」等尚未發生 → within_2_years。\n"
        "  ⚠ 不確定時優先考慮 already 或 between_2_and_5_years，避免濫用 within_2_years。\n\n"
        "【promise_status 判斷邊界】\n"
        "  Yes 正例：「為達成目標，推動…機制」「規劃員工發展計畫，期能強化…」"
        "「期望透過…滿足…需求」「回應 SDGs 承諾，檢視永續策略進展」\n"
        "  No 反例：「2024 年申訴案件均已結案」「已取得綠建築認證」"
        "「將永續資訊納入內控制度以確保報導完整」"
        "「每年執行重大主題鑑別流程，識別利害關係人關注議題」（純流程揭露，無後續承諾）"
        "「ESG 成為公司努力方向」但無具體行動說明\n"
        "  注意：漂綠風險不等於 promise=No；若有承諾但佐證空泛，"
        "promise=Yes 且 evidence_quality=Not Clear 或 Misleading。\n\n"
        "【依賴關係】promise=No → 其餘三欄全為 N/A，立刻停止。"
        "promise=Yes 且 evidence=No → evidence_quality 為 N/A，但 verification_timeline 仍需判斷。\n\n"
        "【輸出要求】思考結束後，只輸出以下 JSON，不輸出任何其他文字：\n"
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
                "role": "system",
                "content": (
                    "你是 ESG 競賽評審專家。你可以在 <think> 中推理，"
                    "但推理必須按照提示中的【思考流程】步驟 0→1→2→3→4 依序走完，"
                    "每步得出結論後即鎖定，不得回頭修改。"
                    "最終只輸出一個 JSON 物件，不輸出任何其他文字。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            },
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
    parser.add_argument("--reranker-model", default=RERANKER_MODEL_NAME)
    parser.add_argument("--no-rerank", action="store_true",
                        help="Disable reranker; fall back to distance/rank-based balanced selection.")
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
    parser.add_argument("--candidate-k", type=int, default=50,
                        help="Number of ANN candidates to retrieve before reranking.")
    parser.add_argument("--reranker-k", type=int, default=15,
                        help="Top-k to keep after reranking, fed into balanced selection.")
    parser.add_argument("--max-dist", type=float, default=None,
                        help="Distance threshold for balanced selection (unused when reranker is active).")
    parser.add_argument("--max-rank", type=int, default=50,
                        help="Rank ceiling for balanced selection (set to reranker-k automatically when reranker is active).")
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

    embed_model, collection, reranker = init_rag(args)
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
                    reranker=reranker,
                    k=args.k,
                    candidate_k=args.candidate_k,
                    reranker_k=args.reranker_k,
                    max_distance=args.max_dist,
                    max_rank=args.max_rank,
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
