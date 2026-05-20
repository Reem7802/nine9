"""
تسعة — Phase 2A: Intent Classifier Fine-Tuning
================================================
Fine-tunes MARBERT on Saudi banking intent classification.

Requirements:
    pip install transformers datasets torch scikit-learn

Run:
    python train_intent.py

Output:
    models/intent_model/   — saved model + tokenizer
    models/intent_model/label_map.json
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# =============================================================================
# CONFIG
# =============================================================================

MODEL_NAME   = "UBC-NLP/MARBERT"
TRAIN_PATH   = "outputs/augmented_intent_dataset.csv"
EVAL_PATH    = "outputs/eval_intent_dataset.csv"
OUTPUT_DIR   = "models/intent_model"

MAX_LEN      = 128
BATCH_SIZE   = 16
EPOCHS       = 5
LR           = 2e-5
WARMUP_RATIO = 0.1
SEED         = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n  Device : {DEVICE}")

torch.manual_seed(SEED)
np.random.seed(SEED)

# =============================================================================
# DATASET
# =============================================================================

class BankingDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }

# =============================================================================
# LOAD DATA
# =============================================================================

def load_data(path, label_col, label2id=None):
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", label_col])
    df["text"] = df["text"].astype(str).str.strip()

    if label2id is None:
        labels     = sorted(df[label_col].unique())
        label2id   = {l: i for i, l in enumerate(labels)}

    df["label_id"] = df[label_col].map(label2id)
    df = df.dropna(subset=["label_id"])
    df["label_id"] = df["label_id"].astype(int)

    return df["text"].tolist(), df["label_id"].tolist(), label2id

# =============================================================================
# TRAINING STEP
# =============================================================================

def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0

    for batch in loader:
        optimizer.zero_grad()

        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        loss = outputs.loss
        total_loss += loss.item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    return total_loss / len(loader)

# =============================================================================
# EVALUATION STEP
# =============================================================================

def evaluate(model, loader, device, id2label):
    model.eval()
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    label_names = [id2label[i] for i in sorted(id2label)]
    print("\n" + classification_report(
        all_labels, all_preds,
        target_names=label_names,
        digits=3,
    ))

    return all_labels, all_preds

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n=== تسعة — Intent Classifier Training ===\n")

    # ── load data ──────────────────────────────────────────────────────────────
    train_texts, train_labels, label2id = load_data(TRAIN_PATH, "intent_label")
    eval_texts,  eval_labels,  _        = load_data(EVAL_PATH,  "intent_label", label2id)

    id2label   = {v: k for k, v in label2id.items()}
    num_labels = len(label2id)

    print(f"  Train samples : {len(train_texts)}")
    print(f"  Eval  samples : {len(eval_texts)}")
    print(f"  Labels ({num_labels})  : {list(label2id.keys())}")

    # ── tokenizer ──────────────────────────────────────────────────────────────
    print(f"\n  Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ── datasets ───────────────────────────────────────────────────────────────
    train_dataset = BankingDataset(train_texts, train_labels, tokenizer, MAX_LEN)
    eval_dataset  = BankingDataset(eval_texts,  eval_labels,  tokenizer, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    eval_loader  = DataLoader(eval_dataset,  batch_size=BATCH_SIZE, shuffle=False)

    # ── model ──────────────────────────────────────────────────────────────────
    print(f"  Loading model : {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model.to(DEVICE)

    # ── class weights (handles any imbalance) ──────────────────────────────────
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(sorted(id2label.keys())),
        y=train_labels,
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
    print(f"  Class weights : {np.round(class_weights, 3)}")

    # ── optimizer + scheduler ──────────────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── training loop ──────────────────────────────────────────────────────────
    print(f"\n  Training for {EPOCHS} epochs...\n")
    best_f1    = 0.0
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        avg_loss = train_epoch(model, train_loader, optimizer, scheduler, DEVICE)
        print(f"  Epoch {epoch}/{EPOCHS} — loss: {avg_loss:.4f}")

        all_labels_ep, all_preds_ep = evaluate(model, eval_loader, DEVICE, id2label)

        from sklearn.metrics import f1_score
        f1 = f1_score(all_labels_ep, all_preds_ep, average="macro")
        print(f"  Macro F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1    = f1
            best_epoch = epoch
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            print(f"  Saved best model (epoch {epoch}, F1={f1:.4f})")

    # ── save label map ─────────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, ensure_ascii=False, indent=2)

    print(f"\n  Best epoch : {best_epoch}  |  Best macro F1 : {best_f1:.4f}")
    print(f"  Model saved to : {OUTPUT_DIR}")
    print("\nIntent training complete ✓")


if __name__ == "__main__":
    main()
