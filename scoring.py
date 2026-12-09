"""
Windowed scoring shared by the app (engine.py), training (threshold tuning) and evaluation,
so thresholds are tuned and measured on exactly what the app runs.
"""

from typing import List

import torch

MAX_LEN = 128       # tokens the model reads at once
CHUNK_STRIDE = 32   # tokens shared by neighbouring windows, so a sentence cut at a window edge is still read whole


@torch.no_grad()
def chunked_probs(model, tokenizer, texts: List[str]) -> torch.Tensor:
    """
    Label probabilities per text, shape (len(texts), num_labels), on the CPU.
    Long texts are split into overlapping 128-token windows and each label keeps its highest
    window score, so abuse after the first ~100 words is still seen.
    """
    enc = tokenizer(texts, truncation=True, max_length=MAX_LEN, stride=CHUNK_STRIDE,
                    return_overflowing_tokens=True, padding=True, return_tensors="pt").to(model.device)
    owner = enc.pop("overflow_to_sample_mapping")
    probs = torch.sigmoid(model(**enc).logits.float())
    return torch.stack([probs[owner == i].max(dim=0).values for i in range(len(texts))]).cpu()


def windowed_probs(model, tokenizer, texts: List[str], batch_size: int = 64):
    """chunked_probs over a long list, in batches, as a numpy array."""
    texts = list(texts)
    return torch.cat([chunked_probs(model, tokenizer, texts[i:i + batch_size])
                      for i in range(0, len(texts), batch_size)]).numpy()
