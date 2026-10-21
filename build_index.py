"""
Build Sentinel's "similar past cases" FAISS index from the Jigsaw dataset.

Samples 1,000 toxic and 1,000 clean short comments (15-300 chars, random_state=42), embeds them
with all-MiniLM-L6-v2, and writes sentinel_index/index.faiss + meta.json.

Usage:
    python build_index.py
"""

import faiss
import pandas as pd
from datasets import load_dataset

import vector_store

N_PER_CLASS = 1000
MAX_CHARS = 300
JIGSAW_LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def main():
    print("Loading Jigsaw dataset...")
    df = pd.DataFrame(load_dataset("tasksource/jigsaw_toxicity", split="train"))

    # Same toxic definition as train_transformer.py
    available = [c for c in JIGSAW_LABELS if c in df.columns]
    df["is_toxic"] = df[available].max(axis=1).astype(int)

    # Short comments only: long Wikipedia talk-page rants match everything a little and nothing well
    df = df[df["comment_text"].str.len().between(15, MAX_CHARS)]
    toxic = df[df["is_toxic"] == 1].sample(n=N_PER_CLASS, random_state=42)
    clean = df[df["is_toxic"] == 0].sample(n=N_PER_CLASS, random_state=42)
    sample = pd.concat([toxic, clean]).reset_index(drop=True)

    texts = [" ".join(str(t).split()) for t in sample["comment_text"]]  # collapse newlines/whitespace
    meta = [
        {
            "text": text[:vector_store.MAX_TEXT_CHARS],
            "categories": [c for c in available if row[c] == 1],
            "source": "jigsaw",
            "decision": "toxic" if row["is_toxic"] else "clean",
        }
        for text, (_, row) in zip(texts, sample.iterrows())
    ]

    print(f"Embedding {len(texts)} comments with {vector_store.MODEL_NAME}...")
    vectors = vector_store.embed(texts)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    vector_store.save(index, meta, vector_store.DEFAULT_DIR)
    print(f"Saved {index.ntotal} cases to '{vector_store.DEFAULT_DIR}/'")


if __name__ == "__main__":
    main()
