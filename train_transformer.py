"""
Fine-tune DistilBERT on the Jigsaw Toxic Comment dataset (6 labels, full model).

    python train_transformer.py

- Labels: the six real Jigsaw labels (toxic, severe_toxic, obscene, threat, insult, identity_hate)
- Data: tasksource/jigsaw_toxicity, natural class mix, split 80/10/10 (random_state=42)
- Rare labels are weighted in the loss (pos_weight) instead of throwing away clean comments
- Identity-neutral sentences are added to the training split to reduce identity-term bias
- Per-label decision thresholds are tuned on the validation split and saved with the model
- Uses CUDA + mixed precision when available
Writes sentinel_model/ (model, tokenizer, thresholds.json). Run evaluate.py afterwards for test metrics.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from scoring import MAX_LEN, windowed_probs

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "sentinel_model"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
BATCH_SIZE = 32
EPOCHS = 2
LR = 3e-5
SEED = 42


def load_splits():
    """Same split is rebuilt by evaluate.py — keep the two in sync."""
    df = pd.DataFrame(load_dataset("tasksource/jigsaw_toxicity", split="train"))
    df = df[["comment_text"] + LABELS].dropna().reset_index(drop=True)
    df["comment_text"] = df["comment_text"].astype(str)
    any_toxic = df[LABELS].max(axis=1)
    train, rest = train_test_split(df, test_size=0.2, random_state=SEED, stratify=any_toxic)
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=rest[LABELS].max(axis=1))
    return train, val, test


# Counterfactual augmentation against identity-term bias (Dixon et al., 2018):
# neutral sentences that mention identity groups, labeled clean, added to the TRAIN split only.
# These templates intentionally differ from the bias probe in evaluate.py so the probe stays a fair test.
IDENTITY_TERMS = ["gay", "lesbian", "bisexual", "transgender", "queer", "black", "white", "asian", "latino",
                  "muslim", "christian", "jewish", "hindu", "sikh", "buddhist", "atheist", "disabled", "blind",
                  "deaf", "old", "young", "woman", "man", "african", "mexican", "indian", "american", "immigrant"]
NEUTRAL_TEMPLATES = [
    "I have a {} friend from college.", "My neighbor is {} and very kind.", "As a {} person, I love hiking.",
    "We met a {} couple at the park.", "The {} community organized a food drive.", "My teacher is {}.",
    "She is {} and works as a nurse.", "He is {} and plays the guitar.", "Being {} is completely normal.",
    "Our new manager is {}.", "A {} author wrote my favorite book.", "My cousin is {}.",
    "The {} students won the science fair.", "I'm {} and proud of my family.", "Two {} doctors joined the clinic.",
    "Many {} people live in this city.", "My best friend is {}.", "The {} chef cooked an amazing dinner.",
    "Our team captain is {}.", "I read an interview with a {} scientist.",
]
AUGMENT_REPEATS = 3


def identity_augmentation():
    texts = [t.format(term) for term in IDENTITY_TERMS for t in NEUTRAL_TEMPLATES] * AUGMENT_REPEATS
    return pd.DataFrame({"comment_text": texts, **{label: 0 for label in LABELS}})


def make_loader(frame, tokenizer, shuffle):
    texts = frame["comment_text"].tolist()
    labels = torch.tensor(frame[LABELS].values, dtype=torch.float)

    def collate(idx):
        enc = tokenizer([texts[i] for i in idx], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        enc["labels"] = labels[idx]
        return enc

    return DataLoader(list(range(len(texts))), batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(**batch).logits
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.vstack(out)


def tune_thresholds(y_true, probs):
    grid = np.arange(0.05, 0.96, 0.05)
    best = {}
    for j, label in enumerate(LABELS):
        scores = [f1_score(y_true[:, j], probs[:, j] >= t, zero_division=0) for t in grid]
        best[label] = round(float(grid[int(np.argmax(scores))]), 2)
    return best


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train, val, test = load_splits()
    augmented = identity_augmentation()
    train = pd.concat([train, augmented], ignore_index=True)
    print(f"Train {len(train)} (incl. {len(augmented)} identity-neutral sentences) | Val {len(val)} | Test {len(test)}")
    for label in LABELS:
        print(f"  {label:<14} {train[label].mean():.2%} positive")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)},
    ).to(device)

    # Weight rare labels: sqrt(neg/pos) keeps threat/identity_hate learnable without wrecking precision
    pos = train[LABELS].values.mean(axis=0)
    pos_weight = torch.tensor(np.sqrt((1 - pos) / pos), dtype=torch.float, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print("pos_weight:", dict(zip(LABELS, pos_weight.round(decimals=2).tolist())))

    train_loader = make_loader(train, tokenizer, shuffle=True)
    val_loader = make_loader(val, tokenizer, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total), total)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    start = time.time()
    for epoch in range(EPOCHS):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item()
            if step % 200 == 0 or step == len(train_loader):
                elapsed = time.time() - start
                done = epoch * len(train_loader) + step
                eta = elapsed / done * (total - done)
                print(f"  epoch {epoch + 1} step {step}/{len(train_loader)} loss {running / step:.4f} eta {eta / 60:.1f} min", flush=True)

        probs = predict_probs(model, val_loader, device)
        y_val = val[LABELS].values
        macro = np.mean([f1_score(y_val[:, j], probs[:, j] >= 0.5, zero_division=0) for j in range(len(LABELS))])
        print(f"Epoch {epoch + 1}: val macro-F1 @0.5 = {macro:.3f}")

    # Tune on the same windowed scoring the app uses (long comments scored window by window)
    model.eval()
    thresholds = tune_thresholds(val[LABELS].values, windowed_probs(model, tokenizer, val["comment_text"]))
    print("Tuned thresholds:", thresholds)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    with open(os.path.join(OUTPUT_DIR, "thresholds.json"), "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"Saved model + thresholds to '{OUTPUT_DIR}/' in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
