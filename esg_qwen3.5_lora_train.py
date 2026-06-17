"""
ESG Qwen3-4B + LoRA 四任務訓練腳本 v2
修正：最佳模型儲存、記憶體優化、評估加速、訓練穩定性

安裝需求：
    pip install transformers>=4.45.0 peft>=0.12.0 trl>=0.11.0
    pip install bitsandbytes accelerate scikit-learn
"""

import json
import os
import re
import random
import inspect
from collections import Counter, defaultdict
from opencc import OpenCC
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig
from sklearn.metrics import f1_score

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
cc = OpenCC("t2s")

# ─────────────────────────── 路徑設定 ────────────────────────────────────────
TRAIN_FILE = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\vlm_predictions_from_qwen_tol_train 3232.jsonl"
VAL_FILE   = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\vlm_predictions_from_qwen_tol_val.jsonl"
OUTPUT_DIR = "./models/esg_qwen3-4B_lora_tol111"

MODEL_NAME = "Qwen/Qwen3-4B"

# ─────────────────────────── 超參數 ──────────────────────────────────────────
# 記憶體優化：MAX_LEN 降到 2048，訓練時只截斷輸入
# Qwen3 的 system prompt + 4000字文章 tokenize 後約 2500～3000 token
# 超出的部分在截斷時會丟失文章尾端，但通常承諾句在開頭居多
MAX_LEN            = 5120    # system prompt ~2764 tok + data+補充資料 p95 ~2000 tok = ~4764 tok
EVAL_MAX_LEN       = 5120   # 推論不需梯度，與訓練對齊
BATCH              = 1       # 4090 24GB + QLoRA 4B，batch=1 安全（模型僅佔 ~3GB）
GRAD_ACCUM         = 4       # effective batch = 4
NUM_EPOCHS         = 4      # 4B 收斂適中，5 epoch 為宜
LR                 = 1e-4    # 4B LoRA 標準 LR
WARMUP_RATIO       = 0.05    # 4B warmup
LORA_R             = 16      # 4B 隱藏維度 2560，r=16 表達力強（rank ratio ~0.625%）
LORA_ALPHA         = 32      # alpha=r，RSLoRA scaling=32/√32≈5.7，穩定
LORA_DROPOUT       = 0.05
SEED               = 42
# 每隔幾個 epoch 做一次 val 評估（EVAL_SAMPLE_SIZE 控制 quick/full eval）
EVAL_EVERY_N_EPOCH = 1
EARLY_STOP_PATIENCE = 3
EVAL_SAMPLE_SIZE   = 200     # 設為 0 或 None 可跑完整 val set
EVAL_BATCH_SIZE    = 4       # 驗證時 batch 大小（MAX_LEN=5120 後調低避免 OOM）
OVERSAMPLE_MAX_MULTIPLIER = 5
OVERSAMPLE_TARGET_RATIO   = 0.5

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
SYSTEM_PROMPT = """你是一个 ESG 报告文字分类模型。请根据输入文字，判断企业是否提出明确的未来 ESG 承诺，并输出固定 JSON。

【task1】是否包含明确未来承诺
- Yes：文字含有企业对未来行动、目标、改善、计划或预期达成事项的明确表述。
- No：文字只描述理念、原则、重视、关注、政策方向、现况、过去成果或已完成事项，没有明确未来行动或目标。

task1 判断要点：
- "持续关注／重视／落实理念" → No（态度宣示，非承诺）
- "持续推动具体措施／降低排放／导入设备" → Yes（有具体未来动作）
- "已完成""已达成""已取得" 描述过去事实 → No
- "计划""预计""目标""将""预期" 开头 → 通常为 Yes

【task2】承诺是否有具体执行计划或支持证据（task1=No 时填 N/A）
- Yes：提到具体行动、措施、数据、设备、制度、时程、查验或佐证其中之一。
- No：只有口号式承诺或宣示目标，完全没有计划细节或佐证。
- N/A：该语句不适用，无须判断。

task2 判断要点：
- 有具体数字、百分比、设备名称、认证名称、部门制度 → Yes
- 只说"努力达成""积极推动""朝向目标"但无任何支撑细节 → No

【task3】承诺清晰度（task1=No 时填 N/A）
- Clear：承诺具体、可量化或可验证，有明确指标、数字、时程或措施。
- Not Clear：承诺模糊、抽象，使用"努力""致力""积极""朝向"等难以量化的用语。
- Misleading：宣示远大目标（如2050净零）但缺乏中间路径或计划，或夸大成效，有漂绿风险。
- N/A：该语句不适用，无须判断。

task3 判断要点：
- 有具体数字＋时程 → Clear
- 有承诺但只有模糊动词、无指标 → Not Clear
- 宣示大目标却无任何中间计划，或前后矛盾 → Misleading

【task4】预期验证时机（task1=No 时填 N/A）
- already：承诺已实现，本报告期间内可验证。
- within_2_years：完成时间明确在 2 年以内（如"明年""2025年"等）。
- between_2_and_5_years：完成时间在 2 到 5 年之间（如"2026～2028年"）。
- more_than_5_years：完成时间超过 5 年（如"2030年""2050年"）。
- N/A：承诺没有任何时间信息。

重要规则：
若 task1 = No，则 task2、task3、task4 必须全部为 "N/A"。
只输出 JSON，不要输出解释、理由、步骤或其他文字。

输出格式：
{"task1":"...","task2":"...","task3":"...","task4":"..."}
"""


def build_user_text(data: str, img: str = "") -> str:
    text = "摘要:" + data.strip()
    if img:
        text += "\n補充資料:" + img.strip()
    return text


def build_prompt(data: str, img: str = "") -> str:
    text = build_user_text(data, img)
    return (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n")


def tokenize_prompt(tokenizer, data: str, img: str = "", max_len: int = MAX_LEN,
                    answer_ids=None, reserve_tokens: int = 10):
    """Tokenize prompt while preserving chat framing and truncating user text only."""
    answer_len = len(answer_ids) if answer_ids is not None else 0
    max_prompt = max_len - answer_len - reserve_tokens
    if max_prompt <= 0:
        return []

    system_part = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    user_prefix = "<|im_start|>user\n"
    user_suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"

    system_ids = tokenizer(system_part, add_special_tokens=False)["input_ids"]
    prefix_ids = tokenizer(user_prefix, add_special_tokens=False)["input_ids"]
    suffix_ids = tokenizer(user_suffix, add_special_tokens=False)["input_ids"]
    text_ids = tokenizer(build_user_text(data, img),
                         add_special_tokens=False)["input_ids"]

    max_text_len = max_prompt - len(system_ids) - len(prefix_ids) - len(suffix_ids)
    if max_text_len < 0:
        system_budget = max_prompt - len(prefix_ids) - len(suffix_ids)
        if system_budget < 0:
            return (system_ids + prefix_ids + suffix_ids)[:max_prompt]
        return system_ids[:system_budget] + prefix_ids + suffix_ids

    return system_ids + prefix_ids + text_ids[:max_text_len] + suffix_ids


def build_answer(t1, t2, t3, t4) -> str:
    return json.dumps(
        {"task1": t1, "task2": t2, "task3": t3, "task4": t4},
        ensure_ascii=False
    ) + "<|im_end|>"



# ─────────────────────────── 資料載入（聯合驗證 + OpenCC）─────────────────────

def load_joint_data(file_path, require_labels=True):
    """載入 JSONL，套用 OpenCC 繁→簡轉換，驗證四任務標籤皆合法後回傳 records 列表。
    require_labels=False 時僅載入文字（用於 test set 推論）。
    """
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
                img = cc.convert(str(obj.get("extract_image", "") or ""))
                record = {"id": obj.get("id"), "data": data, "img": img}
                if require_labels:
                    t1 = str(obj.get("task1", "") or "").strip()
                    t2 = str(obj.get("task2", "") or "").strip()
                    t3 = str(obj.get("task3", "") or "").strip()
                    t4 = str(obj.get("task4", "") or "").strip()
                    if not (t1 in VALID_T1 and t2 in VALID_T2
                            and t3 in VALID_T3 and t4 in VALID_T4):
                        skipped += 1
                        continue
                    record.update({"task1": t1, "task2": t2, "task3": t3, "task4": t4})
                records.append(record)
            except Exception as e:
                skipped += 1
                print(f"  [Skip] {e}")
    if require_labels:
        for task, valid in [("task1", VALID_T1), ("task2", VALID_T2),
                             ("task3", VALID_T3), ("task4", VALID_T4)]:
            cnt = Counter(r[task] for r in records)
            print(f"  [{task}] {dict(cnt)}")
    print(f"  Loaded {len(records)} records from {os.path.basename(file_path)} | skipped={skipped}")
    return records


def oversample_joint_records(records,
                              target_ratio=OVERSAMPLE_TARGET_RATIO,
                              seed=SEED,
                              max_oversample_ratio=OVERSAMPLE_MAX_MULTIPLIER):
    """依四任務「聯合標籤組合」進行 oversampling，保持四任務標籤綁定一致。
    與逐 task 分別 oversample 不同，此方式不會破壞標籤間的條件分布。
    """
    rng    = random.Random(seed)
    groups = defaultdict(list)
    for r in records:
        key = (r["task1"], r["task2"], r["task3"], r["task4"])
        groups[key].append(r)

    max_count = max(len(v) for v in groups.values())
    target    = int(max_count * target_ratio)
    result    = list(records)
    for _, items in groups.items():
        effective_target = min(target, int(len(items) * max_oversample_ratio))
        if len(items) < effective_target:
            result.extend(rng.choices(items, k=effective_target - len(items)))
    rng.shuffle(result)

    print(f"  [Joint Oversample] {len(records)} → {len(result)} 筆 "
          f"(target_ratio={target_ratio}, max_ratio={max_oversample_ratio})")
    for task in ["task1", "task2", "task3", "task4"]:
        print(f"  [{task}] {dict(Counter(r[task] for r in result))}")
    return result


# ─────────────────────────── Dataset ─────────────────────────────────────────
class ESGSFTDataset(Dataset):
    """
    SFT Dataset：prompt + answer 拼接，prompt 部分 label=-100 不計算 loss
    截斷策略：保留 system/chat framing，僅截斷 user text 的尾端
    接受由 load_joint_data() 回傳的 records 列表（已完成驗證與 OpenCC 轉換）。
    Oversampling 請在外部呼叫 oversample_joint_records() 後再傳入。
    """
    def __init__(self, records, tokenizer, max_len=MAX_LEN, has_labels=True):
        self.tokenizer  = tokenizer
        self.max_len    = max_len
        self.has_labels = has_labels
        self.samples    = []

        for r in records:
            if has_labels:
                t1 = r["task1"]
                t2 = r["task2"]
                t3 = r["task3"]
                t4 = r["task4"]
                if t1 == "No":
                    t2, t3, t4 = "N/A", "N/A", "N/A"
                self.samples.append({
                    "data":   r["data"],
                    "img":    r.get("img", ""),
                    "answer": build_answer(t1, t2, t3, t4),
                    "t1": t1, "t2": t2, "t3": t3, "t4": t4,
                })
            else:
                self.samples.append({
                    "data": r["data"],
                    "img":  r.get("img", ""),
                    "id":   r.get("id", ""),
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s      = self.samples[i]
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id

        if self.has_labels:
            answer_ids = self.tokenizer(
                s["answer"], add_special_tokens=False)["input_ids"]
            prompt_ids = tokenize_prompt(
                self.tokenizer, s["data"], s.get("img", ""),
                max_len=self.max_len, answer_ids=answer_ids,
            )

            input_ids = prompt_ids + answer_ids
            labels    = [-100] * len(prompt_ids) + list(answer_ids)

            # padding
            pad_len   = self.max_len - len(input_ids)
            input_ids = input_ids + [pad_id] * pad_len
            labels    = labels   + [-100]    * pad_len

            input_ids = torch.tensor(input_ids[:self.max_len], dtype=torch.long)
            labels    = torch.tensor(labels[:self.max_len],    dtype=torch.long)
            attn_mask = (input_ids != pad_id).long()

            return {"input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}
        else:
            prompt_ids = tokenize_prompt(
                self.tokenizer, s["data"], s.get("img", ""),
                max_len=self.max_len, reserve_tokens=0,
            )
            input_ids = prompt_ids[:self.max_len]
            pad_len   = self.max_len - len(input_ids)
            input_ids = input_ids + [pad_id] * pad_len
            input_ids = torch.tensor(input_ids, dtype=torch.long)
            attn_mask = (input_ids != pad_id).long()
            return {"input_ids": input_ids, "attention_mask": attn_mask}

def print_label_stats(ds, name="Dataset"):
    if not ds.has_labels:
        return
    for task, key, valid in [
        ("task1", "t1", VALID_T1), ("task2", "t2", VALID_T2),
        ("task3", "t3", VALID_T3), ("task4", "t4", VALID_T4),
    ]:
        vals = [s[key] for s in ds.samples]
        cnt  = {v: vals.count(v) for v in sorted(valid)}
        print(f"  [{name}] {task}: {cnt}")


# ─────────────────────────── 解析與修正輸出 ──────────────────────────────────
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


# ─────────────────────────── 評估 ────────────────────────────────────────────
def evaluate_on_val(model, tokenizer, val_ds, device, max_new_tokens=256):
    model.eval()
    # gradient_checkpointing 開著時 hidden states 是 float32，lm_head 是 bfloat16 → dtype mismatch
    model.gradient_checkpointing_disable()
    # 訓練時為配合 gradient checkpointing 設為 False，生成需要 KV-cache，否則每步都要
    # 重算整段序列的 attention，序列越長（5120）OOM 風險越高
    model.config.use_cache = True
    torch.cuda.empty_cache()

    p1, p2, p3, p4 = [], [], [], []
    g1, g2, g3, g4 = [], [], [], []

    eval_samples = val_ds.samples
    if EVAL_SAMPLE_SIZE and len(eval_samples) > EVAL_SAMPLE_SIZE:
        eval_samples = random.sample(eval_samples, EVAL_SAMPLE_SIZE)
        print(f"  [Eval] quick eval: {len(eval_samples)}/{len(val_ds.samples)} 筆")

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    with torch.no_grad():
        for i in range(0, len(eval_samples), EVAL_BATCH_SIZE):
            batch = eval_samples[i:i + EVAL_BATCH_SIZE]

            prompt_ids_list = [
                tokenize_prompt(tokenizer, s["data"], s.get("img", ""),
                                max_len=EVAL_MAX_LEN, reserve_tokens=0)
                for s in batch
            ]

            # 左 padding 對齊
            max_len_batch = max(len(ids) for ids in prompt_ids_list)
            input_ids_list, attn_mask_list = [], []
            for ids in prompt_ids_list:
                pad_len = max_len_batch - len(ids)
                input_ids_list.append([pad_id] * pad_len + ids)
                attn_mask_list.append([0] * pad_len + [1] * len(ids))

            input_ids     = torch.tensor(input_ids_list,  dtype=torch.long, device=device)
            attention_mask = torch.tensor(attn_mask_list, dtype=torch.long, device=device)

            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            for j, s in enumerate(batch):
                new_tok = out[j][input_ids.shape[1]:]
                text    = tokenizer.decode(new_tok, skip_special_tokens=True)
                pred    = correct_labels(parse_output(text))

                p1.append(pred["task1"]); g1.append(s["t1"])
                p2.append(pred["task2"]); g2.append(s["t2"])
                p3.append(pred["task3"]); g3.append(s["t3"])
                p4.append(pred["task4"]); g4.append(s["t4"])

    tokenizer.padding_side = orig_padding_side
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()

    f1_t1 = f1_score(g1, p1, average="macro", zero_division=0)
    f1_t2 = f1_score(g2, p2, average="macro", zero_division=0)
    f1_t3 = f1_score(g3, p3, average="macro", zero_division=0)
    f1_t4 = f1_score(g4, p4, average="macro", zero_division=0)
    avg   = 0.20*f1_t1 + 0.30*f1_t2 + 0.35*f1_t3 + 0.15*f1_t4
    return {"f1_t1": round(f1_t1,4), "f1_t2": round(f1_t2,4),
            "f1_t3": round(f1_t3,4), "f1_t4": round(f1_t4,4),
            "avg_f1": round(avg,4)}


# ─────────────────────────── Callback（含最佳模型儲存）──────────────────────
class ESGEvalCallback(TrainerCallback):
    def __init__(self, model, tokenizer, val_ds, device):
        self.model       = model
        self.tokenizer   = tokenizer
        self.val_ds      = val_ds
        self.device      = device
        self.best_avg_f1 = 0.0
        self.best_epoch  = 0
        self.no_improve  = 0
        self.last_eval_epoch = -1

    def on_epoch_end(self, args, state, control, **kwargs):
        if state.epoch is None:
            return

        ep = int(round(state.epoch))
        display_ep = round(state.epoch, 1)

        if ep <= 0 or ep == self.last_eval_epoch:
            return

        # 每 EVAL_EVERY_N_EPOCH 個 epoch 才評估一次
        if ep % EVAL_EVERY_N_EPOCH != 0:
            return

        self.last_eval_epoch = ep

        print(f"\n  [Epoch {display_ep}] 評估中（生成式推論）...")
        result = evaluate_on_val(self.model, self.tokenizer, self.val_ds, self.device)
        row    = "  |  ".join(f"{k}={v:.4f}" for k, v in result.items())
        print(f"  [Epoch {display_ep}] {row}")

        if result["avg_f1"] > self.best_avg_f1:
            self.best_avg_f1 = result["avg_f1"]
            self.best_epoch  = ep
            self.no_improve  = 0

            # 儲存最佳模型
            best_dir = os.path.join(OUTPUT_DIR, "best_model")
            self.model.save_pretrained(best_dir)
            self.tokenizer.save_pretrained(best_dir)
            print(f"  ✅ 新最佳 avg_f1={self.best_avg_f1:.4f} → 已儲存至 {best_dir}")
        else:
            self.no_improve += 1
            print(f"  [Epoch {display_ep}] 無改善 ({self.no_improve}/{EARLY_STOP_PATIENCE})")
            if self.no_improve >= EARLY_STOP_PATIENCE:
                print(f"  ⏹ Early stopping（最佳 Epoch {self.best_epoch}）")
                control.should_training_stop = True


# ─────────────────────────── Main ────────────────────────────────────────────
def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Model : {MODEL_NAME}")
    print(f"Device: {device}\n")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, trust_remote_code=True, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 4-bit 量化模型
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print("載入模型（4-bit 量化）...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=bnb_cfg,
        device_map="auto", trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # LoRA
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
        use_rslora=True,          # RSLoRA：rank 較大時更穩定，rank 小時影響不大但沒壞處
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # 資料：joint 驗證 + OpenCC + joint oversampling
    print("\n載入訓練資料...")
    train_records = load_joint_data(TRAIN_FILE, require_labels=True)
    train_records = oversample_joint_records(train_records)
    train_ds      = ESGSFTDataset(train_records, tokenizer, max_len=MAX_LEN, has_labels=True)

    print("\n載入驗證資料...")
    val_records = load_joint_data(VAL_FILE, require_labels=True)
    val_ds      = ESGSFTDataset(val_records, tokenizer, max_len=MAX_LEN, has_labels=True)

    print(f"\n  Train: {len(train_ds)} 筆  Val: {len(val_ds)} 筆")
    print_label_stats(train_ds, "Train")
    print_label_stats(val_ds,   "Val")

    # 訓練參數
    sft_args = SFTConfig(
        output_dir                  = OUTPUT_DIR,
        num_train_epochs            = NUM_EPOCHS,
        per_device_train_batch_size = BATCH,
        gradient_accumulation_steps = GRAD_ACCUM,
        learning_rate               = LR,
        warmup_ratio                = WARMUP_RATIO,
        lr_scheduler_type           = "cosine",
        weight_decay                = 0.01,
        bf16                        = torch.cuda.is_available(),
        logging_steps               = 10,
        save_strategy               = "no",        # 改由 callback 控制儲存
        report_to                   = "none",
        dataloader_num_workers      = 0,
        max_grad_norm               = 1.0,
        gradient_checkpointing      = True,
        max_length                  = MAX_LEN,
        dataset_kwargs              = {"skip_prepare_dataset": True},
        packing                     = False,
    )

    eval_cb = ESGEvalCallback(model, tokenizer, val_ds, device)

    trainer_kwargs = {
        "model": model,
        "args": sft_args,
        "train_dataset": train_ds,
        "callbacks": [eval_cb],
    }
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    print("\n開始訓練...")
    trainer.train()

    final_dir = os.path.join(OUTPUT_DIR, "final_model")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    print(f"\n訓練完成")
    print(f"最佳 avg_f1 = {eval_cb.best_avg_f1:.4f}（Epoch {eval_cb.best_epoch}）")
    print(f"最佳模型路徑 → {os.path.join(OUTPUT_DIR, 'best_model')}")
    print(f"最後模型路徑 → {final_dir}")



if __name__ == "__main__":
    main()