"""
Qwen3-4B LoRA 訓練腳本 - Task 4: 預期驗證時機推論 (五分類)

子任務四：根據語句推論承諾的預期完成時間，輸出類別：
  Already              - 承諾已實現（當期可驗證）
  Within 2 years       - 短期目標
  Between 2 and 5 years - 中期目標
  More than 5 years    - 長期目標
  N/A                  - 該語句非承諾，無需判斷

評估指標：Macro-F1（五分類時間推論能力）

訓練集：vlm_qwen3.7_data/train.jsonl（固定）
驗證集：vlm_qwen3.7_data/val.jsonl（固定）
加入 Oversampling 將少數類別的訓練資料複製擴增，改善類別不平衡問題。
此版本將原本 BERT sequence classification 改為 Qwen3-4B causal LM + LoRA/PEFT。
此版本可從既有 checkpoint 繼續訓練。

驗證頻率：每 1 個 epoch 驗證一次。
"""
import json
import math
import os
import argparse
import logging
from pathlib import Path
from collections import Counter, defaultdict
from opencc import OpenCC

# 避免 CUDA 記憶體碎片化
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

cc = OpenCC("t2s")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

DEFAULT_TRAIN_FILE = Path(r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\train.jsonl")
DEFAULT_VAL_FILE = Path(r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\val.jsonl")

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


def load_records(jsonl_path):
    """從 JSONL 載入 task4 記錄，並將 JSONL 標籤映射為模型輸出標籤。"""
    records = []
    skipped = 0
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                raw_label = obj.get("task4", "").strip()
                label = JSONL_TO_LABEL.get(raw_label)
                if label is None:
                    skipped += 1
                    continue
                text = obj.get("data", "") or obj.get("extract_image", "")
                extract_image = obj.get("extract_image", "")
                if not text:
                    skipped += 1
                    continue
                records.append(
                    {
                        "id": obj.get("id"),
                        "text": text,
                        "label": label,
                        "image_text": extract_image,
                    }
                )
            except Exception as e:
                logger.warning(f"Skip record: {e}")
                skipped += 1

    logger.info(f"Loaded {len(records)} records from {jsonl_path} (skipped {skipped})")
    logger.info(f"Label distribution: {dict(Counter(r['label'] for r in records))}")
    return records


def oversample_records(records, random_state=42):
    """對少數類別進行 oversampling，使各類別訓練樣本數等於最多數類別。"""
    rng = np.random.RandomState(random_state)

    class_records = defaultdict(list)
    for r in records:
        class_records[r["label"]].append(r)

    max_count = max(len(v) for v in class_records.values())
    logger.info(f"Oversampling target count per class: {max_count}")

    oversampled = []
    for label, recs in class_records.items():
        oversampled.extend(recs)
        deficit = max_count - len(recs)
        if deficit > 0:
            extra_indices = rng.choice(len(recs), size=deficit, replace=True)
            oversampled.extend([recs[i] for i in extra_indices])

    indices = np.arange(len(oversampled))
    rng.shuffle(indices)
    oversampled = [oversampled[i] for i in indices]

    logger.info(f"After oversampling: {len(oversampled)} records")
    logger.info(f"Label distribution after oversampling: {dict(Counter(r['label'] for r in oversampled))}")
    return oversampled


def build_prompt(text, image_text, to_simplified=True):
    """Qwen3 生成式五分類 prompt。模型只需輸出五個類別之一。"""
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


def create_sft_dataset(records, tokenizer, max_length=1024):
    """建立 causal LM SFT dataset。prompt 部分 label 設為 -100，只訓練答案 token。"""
    input_ids_list = []
    attention_mask_list = []
    labels_list = []

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    for record in records:
        prompt = build_prompt(record["text"], record["image_text"], to_simplified=True)
        answer = record["label"]

        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [eos_id]

        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids

        if len(input_ids) > max_length:
            answer_len = len(answer_ids)
            keep_prompt_len = max_length - answer_len
            if keep_prompt_len <= 0:
                raise ValueError("max_length 太短，無法保留答案 token。請提高 max_length。")
            prompt_ids = prompt_ids[-keep_prompt_len:]
            input_ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + answer_ids

        attention_mask = [1] * len(input_ids)

        pad_len = max_length - len(input_ids)
        input_ids = input_ids + [pad_id] * pad_len
        attention_mask = attention_mask + [0] * pad_len
        labels = labels + [-100] * pad_len

        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        labels_list.append(labels)

    return Dataset.from_dict(
        {
            "input_ids": input_ids_list,
            "attention_mask": attention_mask_list,
            "labels": labels_list,
        }
    )


def create_datasets(train_records, val_records, tokenizer, max_length=1024):
    train_dataset = create_sft_dataset(train_records, tokenizer, max_length=max_length)
    val_dataset = create_sft_dataset(val_records, tokenizer, max_length=max_length)
    return train_dataset, val_dataset


def resolve_project_path(path):
    """將相對路徑視為 project root 底下的路徑，方便從任何 cwd 執行腳本。"""
    resolved_path = Path(path).expanduser()
    if resolved_path.is_absolute():
        return resolved_path
    return PROJECT_ROOT / resolved_path


def resolve_resume_checkpoint(output_path, resume_from_checkpoint=None, auto_resume=False):
    """解析要續訓的 checkpoint。"""
    if resume_from_checkpoint:
        normalized = resume_from_checkpoint.strip().lower()
        if normalized in {"latest", "last", "auto"}:
            checkpoint = get_last_checkpoint(str(output_path))
            if checkpoint is None:
                raise FileNotFoundError(f"No checkpoint found in {output_path}")
            return checkpoint

        checkpoint_path = resolve_project_path(resume_from_checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        if not checkpoint_path.is_dir():
            raise NotADirectoryError(f"Checkpoint path must be a directory: {checkpoint_path}")
        return str(checkpoint_path)

    if auto_resume:
        checkpoint = get_last_checkpoint(str(output_path))
        if checkpoint:
            return checkpoint
        logger.warning(f"--auto-resume was set, but no checkpoint found in {output_path}.")

    return None


def get_first_answer_token_id(tokenizer, label):
    """取得 label 第一個 token id，用於把 causal LM logits 轉成五分類預測。"""
    token_ids = tokenizer(label, add_special_tokens=False)["input_ids"]
    if not token_ids:
        raise ValueError(f"Label {label!r} 無法被 tokenizer 編碼。")
    return token_ids[0]


def build_metric_functions(tokenizer):
    """
    建立 Trainer 使用的 preprocess_logits_for_metrics 與 compute_metrics。

    生成式分類只需要比較模型在答案第一個 token 位置上，五個類別 token 的 logits。
    """
    label_first_token_ids = {}
    for label in LABELS:
        label_first_token_ids[label] = get_first_answer_token_id(tokenizer, label)
        logger.info(f"Label '{label}' first token id: {label_first_token_ids[label]}")

    token_id_to_class = {token_id: LABEL_TO_ID[label] for label, token_id in label_first_token_ids.items()}

    def preprocess_logits_for_metrics(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]

        answer_positions = (labels != -100).int().argmax(dim=1)
        prediction_positions = torch.clamp(answer_positions - 1, min=0)
        batch_indices = torch.arange(logits.size(0), device=logits.device)
        answer_logits = logits[batch_indices, prediction_positions]

        class_logits = torch.stack(
            [answer_logits[:, label_first_token_ids[label]] for label in LABELS],
            dim=-1,
        )
        return torch.argmax(class_logits, dim=-1)

    def compute_metrics(eval_pred):
        pred_classes = np.asarray(eval_pred.predictions).reshape(-1)
        labels = np.asarray(eval_pred.label_ids)

        true_classes = []
        valid_pred_classes = []
        for pred_class, label_row in zip(pred_classes, labels):
            answer_token_positions = np.where(label_row != -100)[0]
            if len(answer_token_positions) == 0:
                continue

            first_answer_token_id = int(label_row[answer_token_positions[0]])
            true_class = token_id_to_class.get(first_answer_token_id)
            if true_class is None:
                continue

            true_classes.append(true_class)
            valid_pred_classes.append(int(pred_class))

        if not true_classes:
            return {
                "accuracy": 0.0,
                "macro_f1": 0.0,
                "micro_f1": 0.0,
            }

        return {
            "accuracy": accuracy_score(true_classes, valid_pred_classes),
            "macro_f1": f1_score(
                true_classes,
                valid_pred_classes,
                labels=list(LABEL_TO_ID.values()),
                average="macro",
                zero_division=0,
            ),
            "micro_f1": f1_score(
                true_classes,
                valid_pred_classes,
                labels=list(LABEL_TO_ID.values()),
                average="micro",
                zero_division=0,
            ),
        }

    return preprocess_logits_for_metrics, compute_metrics


def train_task4(
    model_name="Qwen/Qwen3-4B",
    epochs=20,
    batch_size=8,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    max_length=1536,
    output_dir="models/task4_qwen3_4b_lora",
    random_state=42,
    use_4bit=False,
    bf16=True,
    early_stopping_patience=3,
    early_stopping_threshold=0.0,
    resume_from_checkpoint=None,
    auto_resume=False,
    use_oversampling=True,
    train_file=None,
    val_file=None,
):
    """訓練 Task 4 Qwen3-4B LoRA 模型（五分類時間推論 + Oversampling）。"""
    output_path = resolve_project_path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_to_resume = resolve_resume_checkpoint(
        output_path,
        resume_from_checkpoint=resume_from_checkpoint,
        auto_resume=auto_resume,
    )

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    train_path = Path(train_file) if train_file else DEFAULT_TRAIN_FILE
    val_path = Path(val_file) if val_file else DEFAULT_VAL_FILE

    train_records = load_records(train_path)
    val_records = load_records(val_path)

    if not train_records:
        logger.error("No training data loaded!")
        return None

    if use_oversampling:
        logger.info("Applying oversampling to training set...")
        train_records = oversample_records(train_records, random_state=random_state)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    quantization_config = None
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        )

    # 嘗試啟用 Flash Attention 2（需安裝 flash-attn）
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=True,
            quantization_config=quantization_config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2",
        )
        logger.info("Flash Attention 2 enabled.")
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=True,
            quantization_config=quantization_config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        logger.info("Flash Attention 2 not available, using default attention.")

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset, val_dataset = create_datasets(
        train_records,
        val_records,
        tokenizer,
        max_length=max_length,
    )

    preprocess_logits_for_metrics, compute_metrics = build_metric_functions(tokenizer)

    steps_per_epoch = math.ceil(
        len(train_dataset) / (batch_size * gradient_accumulation_steps)
    )
    eval_save_steps = max(1, steps_per_epoch)
    logger.info(
        f"steps_per_epoch={steps_per_epoch}, "
        f"eval/save every {eval_save_steps} steps (= 1 epoch)"
    )
    logger.info(
        f"Early stopping: patience={early_stopping_patience}, "
        f"threshold={early_stopping_threshold}, monitor=eval_macro_f1"
    )

    training_args = TrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=0.03,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=eval_save_steps,
        save_strategy="steps",
        save_steps=eval_save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        bf16=bf16,
        fp16=not bf16,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
        dataloader_num_workers=0,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=early_stopping_patience,
                early_stopping_threshold=early_stopping_threshold,
            )
        ],
    )

    logger.info("Starting Qwen3-4B LoRA training for Task 4...")
    if checkpoint_to_resume:
        logger.info(f"Resuming training from checkpoint: {checkpoint_to_resume}")
    else:
        logger.info("No checkpoint selected. Starting training from scratch.")
    trainer.train(resume_from_checkpoint=checkpoint_to_resume)

    logger.info("Evaluating on validation set with best checkpoint...")
    val_results = trainer.evaluate(val_dataset, metric_key_prefix="eval")
    logger.info(f"Validation results: {val_results}")

    metrics_path = output_path / "final_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump({"validation": val_results}, f, ensure_ascii=False, indent=2)
    logger.info(f"Final metrics saved to {metrics_path}")

    logger.info("Saving LoRA adapter and tokenizer...")
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    logger.info(f"LoRA adapter saved to {output_path}")

    return model, tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--output-dir", default="models/task4_qwen3_4b_lora")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--use-4bit", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--early-stopping-threshold", type=float, default=0.0)
    parser.add_argument(
        "--use-oversampling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="對訓練集少數類別進行 oversampling（預設開啟）。",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help=(
            "Checkpoint directory to resume from, e.g. "
            "models/task4_qwen3_4b_lora/checkpoint-189. "
            "Use latest or last to pick the latest checkpoint in --output-dir."
        ),
    )
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="Automatically resume from the latest checkpoint in --output-dir if one exists.",
    )
    parser.add_argument("--train-file", default=None, help="訓練集 JSONL 路徑（預設使用內建路徑）。")
    parser.add_argument("--val-file", default=None, help="驗證集 JSONL 路徑（預設使用內建路徑）。")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("Using device:", device)
        print("GPU name:", torch.cuda.get_device_name(0))
        print("GPU capability:", torch.cuda.get_device_capability(0))
        print("bf16 supported:", torch.cuda.is_bf16_supported())

        x = torch.randn(2, 2, device=device)
        print("CUDA tensor test OK:")
        print(x)
    else:
        print("CUDA is NOT available. Using CPU.")
        device = torch.device("cpu")

    train_task4(
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        output_dir=args.output_dir,
        random_state=args.random_state,
        use_4bit=args.use_4bit,
        bf16=args.bf16,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_threshold=args.early_stopping_threshold,
        resume_from_checkpoint=args.resume_from_checkpoint,
        auto_resume=args.auto_resume,
        use_oversampling=args.use_oversampling,
        train_file=args.train_file,
        val_file=args.val_file,
    )
