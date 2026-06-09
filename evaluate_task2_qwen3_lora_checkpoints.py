"""
Evaluate every Task 2 Qwen3 LoRA checkpoint on a new labeled JSONL dataset.

Expected JSONL fields:
- task2: "Yes", "No", or "N/A" (N/A will be mapped to NA internally)
- data: summary text, preferred
- extract_image: original/extracted text, optional

Example:
python scripts/evaluate_task2_qwen3_lora_checkpoints.py \
  --data-file data/new_task2_eval.jsonl \
  --checkpoint-dir models/task2_qwen3_4b_lora
"""
import argparse
import csv
import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from opencc import OpenCC
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

cc = OpenCC("t2s")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent

# 資料中 N/A 統一轉為 NA，避免 slash 造成 tokenizer 切分不一致
LABELS = ["No", "Yes", "NA"]
LABEL_TO_ID = {"No": 0, "Yes": 1, "NA": 2}
ID_TO_LABEL = {0: "No", 1: "Yes", 2: "NA"}
RAW_LABEL_MAP = {"No": "No", "Yes": "Yes", "N/A": "NA", "NA": "NA"}


def resolve_project_path(path):
    resolved_path = Path(path).expanduser()
    if resolved_path.is_absolute():
        return resolved_path
    return PROJECT_ROOT / resolved_path


def build_prompt(text, image_text, to_simplified=True):
    prompt = f"""你是 ESG 支持證據連結分類器。請根據摘要與原文輸出 Yes、No 或 NA。

定義：
Yes：摘要是承諾語句，且摘要或原文中有與該承諾直接相關的具體支持證據。
No：摘要是承諾語句，但沒有直接相關的具體支持證據。
NA：摘要不是承諾語句，無需判斷支持證據。

承諾語句：
表示公司未來、持續性、目標性或改善性的行動意圖，例如將、預計、目標、承諾、致力於、持續、推動、強化、提升、降低、改善、落實、規劃、努力、導入、建立。

不是承諾：
單純事實、現況、過去成果、數據揭露、背景資訊、法規要求、風險描述、標題或名詞解釋，且沒有公司行動意圖。

具體支持證據：
時間、期限、數字、比例、KPI、量化目標、具體行動、執行方案、制度、流程、稽核、追蹤機制、負責單位、治理架構、已執行或正在執行的相關措施、案例、成果或數據。

判斷規則：
- 空泛承諾仍是承諾，不是 NA；若沒有具體證據，輸出 No。
- 支持證據必須與摘要承諾直接相關。
- 原文中無關的 ESG 資訊不能當作支持證據。
- 不要求證據同時具備時間、數字和行動；只要有一項具體且直接相關的支持內容，即可輸出 Yes。
- 若摘要完全沒有公司行動意圖，輸出 NA。

請只輸出 Yes、No 或 NA，不要輸出其他內容。

摘要：{text}

原文：{image_text}

答案："""

    if to_simplified:
        prompt = cc.convert(prompt)

    return prompt


def load_eval_records(data_file):
    records = []
    skipped = 0
    with data_file.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                skipped += 1
                logger.warning(f"Skip line {line_no}: invalid JSON: {exc}")
                continue

            raw_label = str(obj.get("task2", "")).strip()
            label = RAW_LABEL_MAP.get(raw_label)
            if label is None:
                skipped += 1
                continue

            text = obj.get("data", "") or obj.get("extract_image", "")
            image_text = obj.get("extract_image", "")
            if not text:
                skipped += 1
                continue

            records.append(
                {
                    "id": obj.get("id", line_no),
                    "text": text,
                    "image_text": image_text,
                    "label": label,
                }
            )

    if not records:
        raise ValueError(f"No usable Task 2 records found in {data_file}")

    logger.info(f"Loaded {len(records)} eval records from {data_file}")
    logger.info(f"Skipped {skipped} records")
    logger.info(f"Label distribution: {dict(Counter(r['label'] for r in records))}")
    return records


def checkpoint_sort_key(path):
    match = re.search(r"checkpoint-(\d+)$", path.name)
    return int(match.group(1)) if match else -1


def find_checkpoints(checkpoint_dir, include_final=False):
    checkpoints = sorted(
        [
            path
            for path in checkpoint_dir.iterdir()
            if path.is_dir() and re.match(r"checkpoint-\d+$", path.name)
        ],
        key=checkpoint_sort_key,
    )

    if include_final and (checkpoint_dir / "adapter_model.safetensors").exists():
        checkpoints.append(checkpoint_dir)

    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint-* directories found in {checkpoint_dir}")

    return checkpoints


def get_first_answer_token_id(tokenizer, label):
    token_ids = tokenizer(label, add_special_tokens=False)["input_ids"]
    if not token_ids:
        raise ValueError(f"Label {label!r} cannot be encoded by tokenizer.")
    return token_ids[0]


def tokenize_prompts(records, tokenizer, max_length):
    prompts = [
        build_prompt(record["text"], record["image_text"], to_simplified=True)
        for record in records
    ]
    return tokenizer(
        prompts,
        add_special_tokens=False,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def load_checkpoint_model(model_name, checkpoint_path, use_4bit=True, bf16=True):
    quantization_config = None
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        )

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=True,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        device_map="auto",
    )
    base_model.config.use_cache = False

    model = PeftModel.from_pretrained(
        base_model,
        str(checkpoint_path),
        is_trainable=False,
    )
    model.eval()
    return model


def predict_records(model, tokenizer, records, batch_size, max_length):
    no_token_id = get_first_answer_token_id(tokenizer, "No")
    yes_token_id = get_first_answer_token_id(tokenizer, "Yes")
    na_token_id = get_first_answer_token_id(tokenizer, "NA")
    predictions = []
    true_labels = []

    for start in range(0, len(records), batch_size):
        batch_records = records[start : start + batch_size]
        batch = tokenize_prompts(batch_records, tokenizer, max_length=max_length)
        batch = {key: value.to(model.device) for key, value in batch.items()}

        with torch.no_grad():
            outputs = model(**batch)

        last_token_positions = batch["attention_mask"].sum(dim=1) - 1
        batch_indices = torch.arange(outputs.logits.size(0), device=outputs.logits.device)
        answer_logits = outputs.logits[batch_indices, last_token_positions]
        class_logits = torch.stack(
            [
                answer_logits[:, no_token_id],
                answer_logits[:, yes_token_id],
                answer_logits[:, na_token_id],
            ],
            dim=-1,
        )
        pred_classes = torch.argmax(class_logits, dim=-1).detach().cpu().tolist()

        predictions.extend(ID_TO_LABEL[int(pred_class)] for pred_class in pred_classes)
        true_labels.extend(record["label"] for record in batch_records)

    return true_labels, predictions


def compute_scores(true_labels, predictions):
    y_true = [LABEL_TO_ID[label] for label in true_labels]
    y_pred = [LABEL_TO_ID[label] for label in predictions]

    no_total = sum(label == "No" for label in true_labels)
    yes_total = sum(label == "Yes" for label in true_labels)
    na_total = sum(label == "NA" for label in true_labels)
    no_correct = sum(t == p == "No" for t, p in zip(true_labels, predictions))
    yes_correct = sum(t == p == "Yes" for t, p in zip(true_labels, predictions))
    na_correct = sum(t == p == "NA" for t, p in zip(true_labels, predictions))

    return {
        "records": len(true_labels),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=[LABEL_TO_ID["No"], LABEL_TO_ID["Yes"], LABEL_TO_ID["NA"]],
            average="macro",
            zero_division=0,
        ),
        "micro_f1": f1_score(
            y_true,
            y_pred,
            labels=[LABEL_TO_ID["No"], LABEL_TO_ID["Yes"], LABEL_TO_ID["NA"]],
            average="micro",
            zero_division=0,
        ),
        "no_accuracy": no_correct / no_total if no_total else 0.0,
        "yes_accuracy": yes_correct / yes_total if yes_total else 0.0,
        "na_accuracy": na_correct / na_total if na_total else 0.0,
        "pred_no": sum(label == "No" for label in predictions),
        "pred_yes": sum(label == "Yes" for label in predictions),
        "pred_na": sum(label == "NA" for label in predictions),
    }


def evaluate_checkpoint(model_name, checkpoint_path, tokenizer, records, args):
    logger.info(f"Evaluating {checkpoint_path}")
    model = load_checkpoint_model(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        use_4bit=args.use_4bit,
        bf16=args.bf16,
    )

    true_labels, predictions = predict_records(
        model=model,
        tokenizer=tokenizer,
        records=records,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    scores = compute_scores(true_labels, predictions)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return scores


def write_results(results, output_file):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if output_file.suffix.lower() == ".json":
        with output_file.open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        return

    fieldnames = [
        "checkpoint",
        "records",
        "accuracy",
        "macro_f1",
        "micro_f1",
        "no_accuracy",
        "yes_accuracy",
        "na_accuracy",
        "pred_no",
        "pred_yes",
        "pred_na",
    ]
    with output_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint-dir", default="models/task2_qwen3_4b_lora")
    parser.add_argument("--data-file", default="vlm_qwen3.7_data/vlm_predictions_from_qwen_tol_val.jsonl")
    parser.add_argument("--output-file", default="models/task2_qwen3_4b_lora/checkpoint_eval_scores.csv")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--use-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--include-final",
        action="store_true",
        help="Also evaluate the adapter saved directly in --checkpoint-dir.",
    )
    args = parser.parse_args()

    data_file = resolve_project_path(args.data_file)
    checkpoint_dir = resolve_project_path(args.checkpoint_dir)
    output_file = resolve_project_path(args.output_file)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    records = load_eval_records(data_file)
    checkpoints = find_checkpoints(checkpoint_dir, include_final=args.include_final)
    logger.info(f"Found {len(checkpoints)} checkpoints")

    results = []
    for checkpoint in checkpoints:
        scores = evaluate_checkpoint(
            model_name=args.model_name,
            checkpoint_path=checkpoint,
            tokenizer=tokenizer,
            records=records,
            args=args,
        )
        row = {"checkpoint": checkpoint.name, **scores}
        results.append(row)
        logger.info(f"{checkpoint.name}: {row}")

    write_results(results, output_file)
    logger.info(f"Saved checkpoint scores to {output_file}")


if __name__ == "__main__":
    main()
