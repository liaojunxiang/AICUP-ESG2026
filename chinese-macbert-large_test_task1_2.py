import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertConfig, BertPreTrainedModel, BertModel
from tqdm import tqdm

# ── Paths ────────────────────────────────────────────────────────────────────
TEST_FILE_PATH  = ""
MODEL_DIR       = "./esg_macbert_output"   # directory saved by training script
OUTPUT_JSONL    = "./predictions.jsonl"
MAX_LENGTH      = 512
BATCH_SIZE      = 16
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Dataset ──────────────────────────────────────────────────────────────────
class ESGTestDataset(Dataset):
    def __init__(self, file_path: str, tokenizer: BertTokenizer, max_length: int = MAX_LENGTH):
        self.samples = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item      = self.samples[idx]
        esg_type  = item.get("ESG_Type", "")
        data      = item.get("data", "")
        image_raw = item.get("extract_image_raw", "")

        text = f"[CLS] 類別: {esg_type} | 內容: {data} | 影像資訊: {image_raw} [SEP]"

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
        }


# ── Model (must match training definition exactly) ────────────────────────────
class ESGModel(BertPreTrainedModel):
    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert        = BertModel(config)
        self.dropout     = nn.Dropout(config.hidden_dropout_prob)
        self.classifier1 = nn.Linear(config.hidden_size, 2)
        self.classifier2 = nn.Linear(config.hidden_size, 3)
        self.init_weights()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled  = self.dropout(outputs.pooler_output)
        logits1 = self.classifier1(pooled)
        logits2 = self.classifier2(pooled)
        return logits1, logits2


# ── Inference ─────────────────────────────────────────────────────────────────
def run_inference(model, dataloader):
    model.eval()
    all_pred1, all_pred2 = [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Inference"):
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            token_type_ids = batch["token_type_ids"].to(DEVICE)

            logits1, logits2 = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

            pred1 = torch.argmax(logits1, dim=-1).cpu().tolist()  # 0 or 1
            pred2 = torch.argmax(logits2, dim=-1).cpu().tolist()  # 0, 1, or 2

            # ── Logical constraint ────────────────────────────────────────────
            # If task1 == 0 (No commitment), task2 must be 0 (N/A)
            pred2 = [0 if p1 == 0 else p2 for p1, p2 in zip(pred1, pred2)]

            all_pred1.extend(pred1)
            all_pred2.extend(pred2)

    return all_pred1, all_pred2


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    config    = BertConfig.from_pretrained(MODEL_DIR)
    model     = ESGModel.from_pretrained(MODEL_DIR, config=config).to(DEVICE)

    test_dataset = ESGTestDataset(TEST_FILE_PATH, tokenizer)
    test_loader  = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    pred1_list, pred2_list = run_inference(model, test_loader)

    # ── Write output JSONL ────────────────────────────────────────────────────
    with open(TEST_FILE_PATH,  "r", encoding="utf-8") as f_in, \
         open(OUTPUT_JSONL, "w", encoding="utf-8") as f_out:

        for i, line in enumerate(f_in):
            line = line.strip()
            if not line:
                continue
            record         = json.loads(line)
            record["task1_pred"] = pred1_list[i]
            record["task2_pred"] = pred2_list[i]
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Predictions written to {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()
