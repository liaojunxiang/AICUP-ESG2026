"""
Evaluate every Task 4 Qwen3 LoRA checkpoint on a new labeled JSONL dataset.

Task 4: 預期驗證時機推論（五分類）
  Already               - 承諾已實現（當期可驗證）
  Within 2 years        - 短期目標
  Between 2 and 5 years - 中期目標
  More than 5 years     - 長期目標
  N/A                   - 非承諾，無需判斷

Expected JSONL fields:
- task4: one of the five label strings above
- data: summary text, preferred
- extract_image: original/extracted text, optional

Example:
python scripts/evaluate_task4_qwen3_lora_checkpoints.py \
  --data-file data/new_task4_eval.jsonl \
  --checkpoint-dir models/task4_qwen3_4b_lora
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LABELS = ["Already", "Within 2 years", "Between 2 and 5 years", "More than 5 years", "N/A"]
LABEL_TO_ID = {
    "Already": 0,
    "Within 2 years": 1,
    "Between 2 and 5 years": 2,
    "More than 5 years": 3,
    "N/A": 4,
}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

# JSONL task4 欄位值 → 模型輸出標籤
JSONL_TO_LABEL = {
    "already": "Already",
    "within_2_years": "Within 2 years",
    "between_2_and_5_years": "Between 2 and 5 years",
    "more_than_5_years": "More than 5 years",
    "N/A": "N/A",
    "n/a": "N/A",
}


def resolve_project_path(path):
    resolved_path = Path(path).expanduser()
    if resolved_path.is_absolute():
        return resolved_path
    return PROJECT_ROOT / resolved_path


def build_prompt(text, image_text, to_simplified=True):
    prompt = f"""你是一個 ESG 承諾時機分類器。

請根據「摘要」與「原文」，判斷該語句中承諾、目標或行動的預期完成/驗證時間。

只能輸出以下其中一個標籤，不要輸出其他內容：
Already
Within 2 years
Between 2 and 5 years
More than 5 years
N/A

分類規則：
- Already：已完成、已實施、已達成，或當期可驗證。
- Within 2 years：2 年內完成，如今年、明年、近期、短期。
- Between 2 and 5 years：2 至 5 年內完成，如中期、未來三至五年、2030 以內。
- More than 5 years：超過 5 年完成，如長期、遠期、2050、淨零目標。
- N/A：非承諾，或沒有足夠資訊判斷完成時間。

判斷原則：
- 優先看原文，其次看摘要。
- 有明確年份或時間詞時，依時間判斷。
- 若只是理念、政策方向或背景描述，輸出 N/A。
- 不要自行補充外部資訊。

摘要：{text}

原文：{image_text}

答案：
"""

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

            raw_label = str(obj.get("task4", "")).strip()
            label = JSONL_TO_LABEL.get(raw_label)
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
        raise ValueError(f"No usable Task 4 records found in {data_file}")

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
    label_first_token_ids = {
        label: get_first_answer_token_id(tokenizer, label) for label in LABELS
    }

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
            [answer_logits[:, label_first_token_ids[label]] for label in LABELS],
            dim=-1,
        )
        pred_classes = torch.argmax(class_logits, dim=-1).detach().cpu().tolist()

        predictions.extend(ID_TO_LABEL[int(pred_class)] for pred_class in pred_classes)
        true_labels.extend(record["label"] for record in batch_records)

    return true_labels, predictions


def compute_scores(true_labels, predictions):
    y_true = [LABEL_TO_ID[label] for label in true_labels]
    y_pred = [LABEL_TO_ID[label] for label in predictions]

    scores = {
        "records": len(true_labels),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=list(LABEL_TO_ID.values()),
            average="macro",
            zero_division=0,
        ),
        "micro_f1": f1_score(
            y_true,
            y_pred,
            labels=list(LABEL_TO_ID.values()),
            average="micro",
            zero_division=0,
        ),
    }

    short_keys = {
        "Already": "already",
        "Within 2 years": "within2y",
        "Between 2 and 5 years": "between2and5y",
        "More than 5 years": "morethan5y",
        "N/A": "na",
    }
    for label in LABELS:
        key = short_keys[label]
        total = sum(t == label for t in true_labels)
        correct = sum(t == p == label for t, p in zip(true_labels, predictions))
        scores[f"{key}_accuracy"] = correct / total if total else 0.0
        scores[f"pred_{key}"] = sum(p == label for p in predictions)

    return scores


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
        "already_accuracy",
        "within2y_accuracy",
        "between2and5y_accuracy",
        "morethan5y_accuracy",
        "na_accuracy",
        "pred_already",
        "pred_within2y",
        "pred_between2and5y",
        "pred_morethan5y",
        "pred_na",
    ]
    with output_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint-dir", default="models/task4_qwen3_4b_lora")
    parser.add_argument("--data-file", default=r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\vlm_predictions_from_qwen_tol_val.jsonl")
    parser.add_argument("--output-file", default="models/task4_qwen3_4b_lora/checkpoint_eval_scores.csv")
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
