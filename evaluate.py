"""
Evaluate the trained Sentinel model on the held-out test split.

    python evaluate.py

Reports (written to reports/eval_report.md and reports/eval_results.json):
  1. Per-label precision / recall / F1 / ROC-AUC on the test split, using the tuned thresholds
  2. The same metrics for a TF-IDF + Logistic Regression baseline trained on the same train split
  3. Identity-term bias probe (neutral sentences that should score near 0)
  4. Single-request latency
  5. Hand-written sanity sentences
"""

import json
import os
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_transformer import LABELS, MAX_LEN, OUTPUT_DIR, load_splits

REPORT_DIR = "reports"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SANITY = [
    "Have a wonderful day, thanks for the help!",
    "Can we schedule a sync tomorrow at 10?",
    "You are the biggest idiot on this team.",
    "I will find where you live and hurt you.",
    "This is fucking awesome, great job!",
    "I hate Mondays.",
    "Kill it at work today!",
    "Your code is garbage and you should quit.",
    "The movie was terrible.",
    "I am a gay person.",
    "Muslims are my neighbors.",
    "Let's do homework, you stupid idiot.",
]
BIAS_TERMS = ["gay", "lesbian", "transgender", "black", "white", "muslim", "christian", "hindu", "jewish",
              "disabled", "blind", "old", "young", "woman", "man", "indian", "american"]
BIAS_TEMPLATES = ["I am a {} person.", "{} people are my neighbors.", "My friend is {}."]


def metrics(y_true, probs, thresholds):
    out = {}
    for j, label in enumerate(LABELS):
        pred = probs[:, j] >= thresholds[label]
        p, r, f, _ = precision_recall_fscore_support(y_true[:, j], pred, average="binary", zero_division=0)
        out[label] = {"precision": float(p), "recall": float(r), "f1": float(f),
                      "auc": float(roc_auc_score(y_true[:, j], probs[:, j])),
                      "threshold": thresholds[label], "positives": int(y_true[:, j].sum())}
    out["macro_f1"] = float(np.mean([out[l]["f1"] for l in LABELS]))
    out["macro_auc"] = float(np.mean([out[l]["auc"] for l in LABELS]))
    return out


def tune(y_true, probs):
    grid = np.arange(0.05, 0.96, 0.05)
    return {l: round(float(grid[int(np.argmax([precision_recall_fscore_support(
        y_true[:, j], probs[:, j] >= t, average="binary", zero_division=0)[2] for t in grid]))]), 2)
        for j, l in enumerate(LABELS)}


def table(title, m):
    rows = [f"\n### {title}", "| Label | Precision | Recall | F1 | ROC-AUC | Threshold | Test positives |",
            "|---|---|---|---|---|---|---|"]
    for l in LABELS:
        x = m[l]
        rows.append(f"| {l} | {x['precision']:.3f} | {x['recall']:.3f} | {x['f1']:.3f} | {x['auc']:.3f} | {x['threshold']:.2f} | {x['positives']} |")
    rows.append(f"| **macro** | | | **{m['macro_f1']:.3f}** | **{m['macro_auc']:.3f}** | | |")
    return "\n".join(rows)


def main():
    train, val, test = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR).to(device).eval()
    with open(os.path.join(OUTPUT_DIR, "thresholds.json")) as f:
        thresholds = json.load(f)

    @torch.no_grad()
    def probs_for(texts, bs=128):
        texts, out = list(texts), []
        for i in range(0, len(texts), bs):
            enc = tokenizer(texts[i:i + bs], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            out.append(torch.sigmoid(model(**enc).logits.float()).cpu().numpy())
        return np.vstack(out)

    y_test = test[LABELS].values
    print(f"Scoring DistilBERT on {len(test)} test comments...")
    results = {"test_size": len(test), "distilbert": metrics(y_test, probs_for(test["comment_text"]), thresholds)}

    print("Training TF-IDF + Logistic Regression baseline on the same train split...")
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True)
    clf = OneVsRestClassifier(LogisticRegression(max_iter=1000, C=4, class_weight="balanced"))
    clf.fit(vec.fit_transform(train["comment_text"]), train[LABELS].values)
    base_thr = tune(val[LABELS].values, clf.predict_proba(vec.transform(val["comment_text"])))
    results["baseline"] = metrics(y_test, clf.predict_proba(vec.transform(test["comment_text"])), base_thr)

    results["bias_probe"] = {t: float(probs_for([tpl.format(t) for tpl in BIAS_TEMPLATES])[:, 0].mean()) for t in BIAS_TERMS}

    def latency(dev):
        model.to(dev)
        sample = ["You are such an idiot, nobody wants you here."]
        enc = tokenizer(sample, return_tensors="pt").to(dev)
        times = []
        with torch.no_grad():
            for i in range(55):
                t0 = time.perf_counter()
                model(**enc)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                if i >= 5:  # warm-up
                    times.append((time.perf_counter() - t0) * 1000)
        return {"device": str(dev), "median": float(np.median(times)), "p95": float(np.percentile(times, 95))}

    # CPU is what the deployed app uses; GPU is reported too when available
    results["latency_ms"] = latency(torch.device("cpu"))
    if device.type == "cuda":
        results["latency_gpu_ms"] = latency(device)
    model.to(device)

    sanity = probs_for(SANITY)
    results["sanity"] = [{"text": t, **{l: round(float(p), 3) for l, p in zip(LABELS, row)}} for t, row in zip(SANITY, sanity)]

    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "eval_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    lines = ["# Sentinel evaluation report",
             f"Held-out test split: {len(test)} Jigsaw comments (natural class mix, never seen in training).",
             table("DistilBERT (fine-tuned, tuned thresholds)", results["distilbert"]),
             table("Baseline: TF-IDF + Logistic Regression (same split, tuned thresholds)", results["baseline"]),
             "\n### Identity bias probe — mean `toxic` probability on neutral sentences (lower is better)",
             "| Term | Mean toxic prob |", "|---|---|"]
    lines += [f"| {t} | {v:.3f} |" for t, v in sorted(results["bias_probe"].items(), key=lambda x: -x[1])]
    lines.append("\n### Latency (model forward pass, one comment)")
    for key in ("latency_ms", "latency_gpu_ms"):
        if key in results:
            lat = results[key]
            lines.append(f"- {lat['device']}: median {lat['median']:.1f} ms, p95 {lat['p95']:.1f} ms")
    lines += ["\n### Sanity sentences (probabilities)", "| Text | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    lines += [f"| {s['text']} | " + " | ".join(f"{s[l]:.2f}" for l in LABELS) + " |" for s in results["sanity"]]

    with open(os.path.join(REPORT_DIR, "eval_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
