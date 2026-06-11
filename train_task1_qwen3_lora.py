"""
Qwen3-4B LoRA 訓練腳本 - Task 1: 承諾狀態分類 (Yes/No)

使用 sklearn StratifiedShuffleSplit 進行分層切分，確保訓練/驗證/測試集中各標籤均勻分佈。
此版本將原本 BERT sequence classification 改為 Qwen3-4B causal LM + LoRA/PEFT。
此版本可從既有 checkpoint 繼續訓練。

驗證頻率：每 5 個 epoch 驗證一次。
實作方式：先根據 train_dataset 大小計算 steps_per_epoch，再設定 eval_steps = steps_per_epoch * 5。

新增功能：
1. Early stopping：根據驗證集 macro F1 停止訓練。
2. 驗證與測試指標：macro F1、micro F1、accuracy。
3. Resume training：可用 --resume-from-checkpoint 指定 checkpoint，或 --auto-resume 自動接最新 checkpoint。
"""
import json
import math
import argparse
import logging
from pathlib import Path
from collections import Counter
from opencc import OpenCC

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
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
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

LABELS = ["No", "Yes"]
LABEL_TO_ID = {"No": 0, "Yes": 1}
ID_TO_LABEL = {0: "No", 1: "Yes"}


def load_data_for_task1():
    """載入資料並篩選有 task1 標籤的記錄。"""
    jsonl_path = DATA_DIR / "vlm_predictions_from_qwen_train.jsonl"

    records = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                task1_label = obj.get("task1", "").strip()
                if task1_label in LABELS:
                    text = obj.get("data", "") or obj.get("extract_image", "")
                    extract_image = obj.get("extract_image", "")
                    if text:
                        records.append(
                            {
                                "id": obj.get("id"),
                                "text": text,
                                "label": task1_label,
                                "image_text": extract_image,
                            }
                        )
            except Exception as e:
                logger.warning(f"Skip record: {e}")

    logger.info(f"Loaded {len(records)} records with task1 labels")
    logger.info(f"Label distribution: {dict(Counter(r['label'] for r in records))}")
    return records


def split_data_stratified(records, test_size=0.1, val_size=0.1, random_state=42):
    """使用 StratifiedShuffleSplit 進行分層切分 (80% train / 10% val / 10% test)。"""
    labels = np.array([r["label"] for r in records])
    indices = np.arange(len(records))
    y = np.array([LABEL_TO_ID[l] for l in labels])

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(sss1.split(indices, y))

    val_size_from_train_val = val_size / (1 - test_size)
    sss2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=val_size_from_train_val,
        random_state=random_state,
    )
    train_local_idx, val_local_idx = next(sss2.split(indices[train_val_idx], y[train_val_idx]))

    train_idx = train_val_idx[train_local_idx]
    val_idx = train_val_idx[val_local_idx]

    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]
    test_records = [records[i] for i in test_idx]

    logger.info(f"Train: {len(train_records)}, Val: {len(val_records)}, Test: {len(test_records)}")
    logger.info(f"Train labels: {Counter(r['label'] for r in train_records)}")
    logger.info(f"Val labels: {Counter(r['label'] for r in val_records)}")
    logger.info(f"Test labels: {Counter(r['label'] for r in test_records)}")

    return train_records, val_records, test_records


def build_prompt(text,image_text,to_simplified=True):
    """Qwen3 生成式二分類 prompt。模型只需要學會輸出 Yes 或 No。"""
    prompt = (f"""你是一個 ESG 承諾偵測分類器。
            任務：
            判斷下列文字是否包含「企業對未來行動、政策、目標、持續推動事項」的承諾。

            判斷規則：
            - Yes：文字明確表達未來要做、將持續做、承諾要達成、將推動、將提升、將建置、將導入等承諾語意。
            - No：文字僅描述現況、既有成果、已完成事項、數據揭露、獎項、治理架構、風險說明、背景介紹，沒有明確承諾語意。

            請只回答 Yes 或 No，不要輸出其他內容。

            摘要：{text}

            原文：{image_text}

            答案：""")
    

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
        prompt = build_prompt(
            record["text"],
            record["image_text"],
            to_simplified=True
            )
        answer = record["label"]

        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [eos_id]

        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids

        if len(input_ids) > max_length:
            # 保留答案 token，從 prompt 前方截斷過長內容。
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


def create_datasets(train_records, val_records, test_records, tokenizer, max_length=1024):
    train_dataset = create_sft_dataset(train_records, tokenizer, max_length=max_length)
    val_dataset = create_sft_dataset(val_records, tokenizer, max_length=max_length)
    test_dataset = create_sft_dataset(test_records, tokenizer, max_length=max_length)
    return train_dataset, val_dataset, test_dataset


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
    """取得 Yes/No 第一個 token id，用於把 causal LM logits 轉成二分類預測。"""
    token_ids = tokenizer(label, add_special_tokens=False)["input_ids"]
    if not token_ids:
        raise ValueError(f"Label {label!r} 無法被 tokenizer 編碼。")
    return token_ids[0]


def build_metric_functions(tokenizer):
    """
    建立 Trainer 使用的 preprocess_logits_for_metrics 與 compute_metrics。

    生成式分類只需要比較模型在答案第一個 token 位置上，No/Yes 兩個 token 的 logits。
    這樣可以避免把完整 vocab logits 全部搬到 CPU，降低驗證時記憶體壓力。
    """
    no_token_id = get_first_answer_token_id(tokenizer, "No")
    yes_token_id = get_first_answer_token_id(tokenizer, "Yes")
    label_token_id_to_class = {
        no_token_id: LABEL_TO_ID["No"],
        yes_token_id: LABEL_TO_ID["Yes"],
    }

    logger.info(f"No first token id: {no_token_id}")
    logger.info(f"Yes first token id: {yes_token_id}")

    def preprocess_logits_for_metrics(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]

        # labels 中第一個非 -100 的位置就是答案第一個 token 的位置。
        answer_positions = (labels != -100).int().argmax(dim=1)
        prediction_positions = torch.clamp(answer_positions - 1, min=0)
        batch_indices = torch.arange(logits.size(0), device=logits.device)
        answer_logits = logits[batch_indices, prediction_positions]

        # class 0 = No, class 1 = Yes
        class_logits = torch.stack(
            [answer_logits[:, no_token_id], answer_logits[:, yes_token_id]],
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
            true_class = label_token_id_to_class.get(first_answer_token_id)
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
                labels=[LABEL_TO_ID["No"], LABEL_TO_ID["Yes"]],
                average="macro",
                zero_division=0,
            ),
            "micro_f1": f1_score(
                true_classes,
                valid_pred_classes,
                labels=[LABEL_TO_ID["No"], LABEL_TO_ID["Yes"]],
                average="micro",
                zero_division=0,
            ),
        }

    return preprocess_logits_for_metrics, compute_metrics


def train_task1(
    model_name="Qwen/Qwen3-4B",
    epochs=20,
    batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=2e-4,
    max_length=1024,
    output_dir="models/task1_qwen3_4b_lora",
    random_state=42,
    use_4bit=True,
    bf16=True,
    early_stopping_patience=3,
    early_stopping_threshold=0.0,
    resume_from_checkpoint=None,
    auto_resume=False,
):
    """訓練 Task 1 Qwen3-4B LoRA 模型。"""
    output_path = resolve_project_path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_to_resume = resolve_resume_checkpoint(
        output_path,
        resume_from_checkpoint=resume_from_checkpoint,
        auto_resume=auto_resume,
    )

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    records = load_data_for_task1()
    if not records:
        logger.error("No data loaded!")
        return None

    train_records, val_records, test_records = split_data_stratified(
        records,
        random_state=random_state,
    )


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

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=True,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",   # 不要先用 auto
    )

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

    train_dataset, val_dataset, test_dataset = create_datasets(
        train_records,
        val_records,
        test_records,
        tokenizer,
        max_length=max_length,
    )

    preprocess_logits_for_metrics, compute_metrics = build_metric_functions(tokenizer)

    # 每  1 個 epoch 驗證一次：將 epoch 換算成 optimizer update steps。
    steps_per_epoch = math.ceil(
        len(train_dataset) / (batch_size * gradient_accumulation_steps)
    )
    eval_save_steps = max(1, steps_per_epoch)
    logger.info(
        f"steps_per_epoch={steps_per_epoch}, "
        f"eval/save every {eval_save_steps} steps (= 5 epochs)"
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
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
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



    logger.info("Starting Qwen3-4B LoRA training...")
    if checkpoint_to_resume:
        logger.info(f"Resuming training from checkpoint: {checkpoint_to_resume}")
    else:
        logger.info("No checkpoint selected. Starting training from scratch.")
    trainer.train(resume_from_checkpoint=checkpoint_to_resume)

    logger.info("Evaluating on validation set with best checkpoint...")
    val_results = trainer.evaluate(val_dataset, metric_key_prefix="eval")
    logger.info(f"Validation results: {val_results}")

    logger.info("Evaluating on test set with best checkpoint...")
    test_results = trainer.evaluate(test_dataset, metric_key_prefix="test")
    logger.info(f"Test results: {test_results}")

    metrics_path = output_path / "final_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "validation": val_results,
                "test": test_results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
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
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--output-dir", default="models/task1_qwen3_4b_lora")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--use-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--early-stopping-threshold", type=float, default=0.0)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help=(
            "Checkpoint directory to resume from, e.g. "
            "models/task1_qwen3_4b_lora/checkpoint-189. "
            "Use latest or last to pick the latest checkpoint in --output-dir."
        ),
    )
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="Automatically resume from the latest checkpoint in --output-dir if one exists.",
    )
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


    train_task1(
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
    )
