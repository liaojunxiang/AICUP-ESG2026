"""
ESG Qwen3-4B LoRA 推論腳本（批次版）
用法：
    python esg_qwen3_lora_infer.py \
        --model_path ./models/esg_qwen3-4B_lora_tol/best_model \
        --input     ./vlm_predictions_from_qwen_test.jsonl \
        --output    ./predictions.csv \
        --batch_size 8
"""

import argparse
import csv
import json
import os
import re
from opencc import OpenCC
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ─────────────────────────── 設定 ────────────────────────────────────────────
BASE_MODEL_NAME = "Qwen/Qwen3-4B"
EVAL_MAX_LEN    = 4096
BATCH_SIZE      = 16
MAX_NEW_TOKENS  = 1024

cc = OpenCC("t2s")

# ─────────────────────────── 合法標籤集合 ────────────────────────────────────
TASK1_LABELS = ["No", "Yes"]
TASK2_LABELS = ["No", "Yes", "N/A"]
TASK3_LABELS = ["Clear", "Not Clear", "Misleading", "N/A"]
TASK4_LABELS = ["already", "within_2_years", "between_2_and_5_years", "more_than_5_years", "N/A"]

VALID_T1 = set(TASK1_LABELS)
VALID_T2 = set(TASK2_LABELS)
VALID_T3 = set(TASK3_LABELS)
VALID_T4 = set(TASK4_LABELS)

# ─────────────────────────── Prompt ──────────────────────────────────────────
SYSTEM_PROMPT = """你是一個 ESG 報告文字分類模型。請根據輸入文字，判斷企業是否提出明確的未來 ESG 承諾，並輸出固定 JSON。

【task1】是否包含明確未來承諾
- Yes：文字含有企業對未來行動、目標、改善、計畫或預期達成事項的明確表述。
- No：文字只描述理念、原則、重視、關注、政策方向、現況、過去成果或已完成事項，沒有明確未來行動或目標。

task1 判斷要點：
- 「持續關注／重視／落實理念」→ No（態度宣示，非承諾）
- 「持續推動具體措施／降低排放／導入設備」→ Yes（有具體未來動作）
- 「已完成」「已達成」「已取得」描述過去事實 → No
- 「計畫」「預計」「目標」「將」「預期」開頭 → 通常為 Yes

【task2】承諾是否有具體執行計畫或支持證據（task1=No 時填 N/A）
- Yes：提到具體行動、措施、數據、設備、制度、時程、查驗或佐證其中之一。
- No：只有口號式承諾或宣示目標，完全沒有計畫細節或佐證。
- N/A：task1 為 No。

task2 判斷要點：
- 有具體數字、百分比、設備名稱、認證名稱、部門制度 → Yes
- 只說「努力達成」「積極推動」「朝向目標」但無任何支撐細節 → No

【task3】承諾清晰度（task1=No 時填 N/A）
- Clear：承諾具體、可量化或可驗證，有明確指標、數字、時程或措施。
- Not Clear：承諾模糊、抽象，使用「努力」「致力」「積極」「朝向」等難以量化的用語。
- Misleading：宣示遠大目標（如2050淨零）但缺乏中間路徑或計畫，或誇大成效，有漂綠風險。
- N/A：task1 為 No。

task3 判斷要點：
- 有具體數字＋時程 → Clear
- 有承諾但只有模糊動詞、無指標 → Not Clear
- 宣示大目標卻無任何中間計畫，或前後矛盾 → Misleading

【task4】預期驗證時機（task1=No 時填 N/A）
- already：承諾已實現，本報告期間內可驗證。
- within_2_years：完成時間明確在 2 年以內（如「明年」「2025年」等）。
- between_2_and_5_years：完成時間在 2 到 5 年之間（如「2026～2028年」）。
- more_than_5_years：完成時間超過 5 年（如「2030年」「2050年」）。
- N/A：task1 為 No，或承諾沒有任何時間資訊。

重要規則：
若 task1 = No，則 task2、task3、task4 必須全部為 "N/A"。

範例：

輸入：本公司重視環境保護，持續關注氣候變遷與能源管理議題。
輸出：{"task1":"No","task2":"N/A","task3":"N/A","task4":"N/A"}

輸入：本公司將持續推動節能改善措施，降低營運據點能源使用量。
輸出：{"task1":"Yes","task2":"Yes","task3":"Clear","task4":"N/A"}

輸入：本公司承諾未來將朝向碳中和方向努力，為地球盡一份心力。
輸出：{"task1":"Yes","task2":"No","task3":"Not Clear","task4":"N/A"}

輸入：本公司宣示2050年達成淨零排放，惟目前尚無具體減碳路徑規劃。
輸出：{"task1":"Yes","task2":"No","task3":"Misleading","task4":"more_than_5_years"}

輸入：本公司預計於2030年前完成全集團溫室氣體盤查與減量路徑規劃。
輸出：{"task1":"Yes","task2":"Yes","task3":"Clear","task4":"more_than_5_years"}

輸入：本公司訂定2027年將再生能源使用比例提升至30%之目標，並規劃分階段採購綠電。
輸出：{"task1":"Yes","task2":"Yes","task3":"Clear","task4":"between_2_and_5_years"}

只輸出 JSON，不要輸出解釋、理由、步驟或其他文字。

輸出格式：
{"task1":"...","task2":"...","task3":"...","task4":"..."}
"""


# ─────────────────────────── 工具函數 ────────────────────────────────────────
def build_user_text(data: str) -> str:
    return "摘要:" + data.strip()


def build_prompt_str(data: str) -> str:
    text = build_user_text(data)
    return (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def parse_output(text: str) -> dict:
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = text.strip()

    match = re.search(r'\{[^{}]+\}', text, re.DOTALL)
    
    if match:
        try:
            obj = json.loads(match.group())
            return {k: str(obj.get(k, "")).strip()
                    for k in ["task1", "task2", "task3", "task4"]}
        except json.JSONDecodeError:
            pass
    return {"task1": "No", "task2": "N/A", "task3": "N/A", "task4": "N/A"}


def correct_labels(pred: dict) -> dict:
    t1 = pred.get("task1", "") if pred.get("task1") in VALID_T1 else "No"
    t2 = pred.get("task2", "") if pred.get("task2") in VALID_T2 else "N/A"
    t3 = pred.get("task3", "") if pred.get("task3") in VALID_T3 else "N/A"
    t4 = pred.get("task4", "") if pred.get("task4") in VALID_T4 else "N/A"
    if t1 == "No":
        t2, t3, t4 = "N/A", "N/A", "N/A"
    elif t1 == "Yes":
        if t2 == "N/A":
            t2 = "Yes"
        if t3 == "N/A":
            t3 = "Clear"
    return {"task1": t1, "task2": t2, "task3": t3, "task4": t4}


def load_test_records(file_path: str) -> list:
    records, skipped = [], 0
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj  = json.loads(line)
                data = cc.convert(str(obj.get("data", "") or ""))
                if not data:
                    skipped += 1
                    continue
                records.append({"id": obj.get("id"), "data": data})
            except Exception as e:
                skipped += 1
                print(f"  [Skip] {e}")
    print(f"  Loaded {len(records)} records | skipped={skipped}")
    return records


# ─────────────────────────── 批次推論 ────────────────────────────────────────
def infer_batch(model, tokenizer, records: list, batch_size: int,
                max_len: int, max_new_tokens: int, device) -> list:
    """Left-padded batched generation. Returns list of corrected pred dicts."""
    results = []
    total   = len(records)

    for start in range(0, total, batch_size):
        batch = records[start: start + batch_size]

        # Build prompt strings and tokenize with left-padding
        prompts = [build_prompt_str(r["data"]) for r in batch]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )
        input_ids      = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_len = input_ids.shape[1]
        for i, seq in enumerate(out):
            new_tok = seq[prompt_len:]
            text    = tokenizer.decode(new_tok, skip_special_tokens=True)
            results.append(correct_labels(parse_output(text)))

        done = min(start + batch_size, total)
        print(f"  {done}/{total} 筆完成", end="\r")

    print()
    return results


# ─────────────────────────── Main ────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path",  default="./models/esg_qwen3-4B_lora_tol/best_model")
    parser.add_argument("--base_model",  default=BASE_MODEL_NAME)
    parser.add_argument("--input",       default=r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_predictions_from_qwen_test.jsonl")
    parser.add_argument("--output",      default="./predictions.csv")
    parser.add_argument("--batch_size",  type=int, default=BATCH_SIZE)
    parser.add_argument("--max_len",     type=int, default=EVAL_MAX_LEN)
    parser.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--no_lora",     action="store_true",
                        help="直接載入 base model，不套用 LoRA adapter")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")
    print(f"Model path : {args.model_path}")
    print(f"Input      : {args.input}")
    print(f"Output     : {args.output}")
    print(f"Batch size : {args.batch_size}\n")

    # ── Tokenizer（left-padding for batched generation）──────────────────────
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Model ────────────────────────────────────────────────────────────────
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print("載入 base model（4-bit）...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.config.use_cache = True

    if args.no_lora:
        model = base_model
        print("  LoRA 未套用（--no_lora 模式）")
    else:
        print(f"套用 LoRA adapter：{args.model_path}")
        model = PeftModel.from_pretrained(base_model, args.model_path)
        model = model.merge_and_unload()

    model.eval()

    # ── 載入資料 ─────────────────────────────────────────────────────────────
    print(f"\n載入測試資料：{args.input}")
    records = load_test_records(args.input)

    # ── 批次推論 ─────────────────────────────────────────────────────────────
    print(f"\n開始推論（batch_size={args.batch_size}）...")
    preds = infer_batch(
        model, tokenizer, records,
        batch_size=args.batch_size,
        max_len=args.max_len,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )

    # ── 輸出 CSV ─────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ID", "task1", "task2", "task3", "task4"])
        writer.writeheader()
        for r, p in zip(records, preds):
            writer.writerow({
                "ID":    r["id"],
                "task1": p["task1"],
                "task2": p["task2"],
                "task3": p["task3"],
                "task4": p["task4"],
            })
    print(f"預測結果已儲存至 {args.output}")


if __name__ == "__main__":
    main()
