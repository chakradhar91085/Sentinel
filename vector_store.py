"""
Sentinel Vector Store — "similar past cases" search over a local FAISS index.

Text is embedded with sentence-transformers "all-MiniLM-L6-v2" (normalized),
so inner product in a FAISS IndexFlatIP equals cosine similarity.

Files:
  sentinel_index/index.faiss  — the vectors
  sentinel_index/meta.json    — one record per vector: text, categories, source, decision

Every public function degrades to a no-op / empty list when faiss or
sentence-transformers is missing or the index has not been built.
"""

import json
import os
from typing import Any, Dict, List, Optional

try:
    import faiss
    from sentence_transformers import SentenceTransformer
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_DIR = "sentinel_index"
MAX_TEXT_CHARS = 500  # stored/embedded text is truncated; MiniLM only reads ~256 tokens anyway
MIN_SIMILARITY = 0.30  # weaker matches are noise, not "similar cases"
DUPLICATE_SIMILARITY = 0.98  # re-adding (almost) the same text updates the existing case

_state: Dict[str, Any] = {"dir": DEFAULT_DIR, "model": None, "index": None, "meta": [], "loaded": False}


def _paths(index_dir: str):
    return os.path.join(index_dir, "index.faiss"), os.path.join(index_dir, "meta.json")


def _get_model():
    if _state["model"] is None:
        _state["model"] = SentenceTransformer(MODEL_NAME)
    return _state["model"]


def embed(texts: List[str]):
    """Normalized float32 embeddings, shape (n, 384)."""
    return _get_model().encode(
        [t[:MAX_TEXT_CHARS] for t in texts],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")


def load(index_dir: Optional[str] = None) -> bool:
    """Load the index from disk. Returns True if a built index was found."""
    _state.update(dir=index_dir or _state["dir"], index=None, meta=[], loaded=True)
    if not HAS_DEPS:
        print("[VectorStore] faiss / sentence-transformers not installed — similar cases disabled")
        return False

    index_path, meta_path = _paths(_state["dir"])
    if not (os.path.exists(index_path) and os.path.exists(meta_path)):
        print(f"[VectorStore] No index in '{_state['dir']}/' — run build_index.py to enable similar cases")
        return False

    try:
        _state["index"] = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            _state["meta"] = json.load(f)
        print(f"[VectorStore] Loaded {_state['index'].ntotal} cases from '{_state['dir']}/'")
        _get_model()  # load the embedding model now so the first flagged request isn't slow
        return True
    except Exception as e:
        print(f"[VectorStore] Failed to load index: {e}")
        _state.update(index=None, meta=[])
        return False


def save(index, meta: List[Dict[str, Any]], index_dir: Optional[str] = None) -> None:
    index_dir = index_dir or _state["dir"]
    os.makedirs(index_dir, exist_ok=True)
    index_path, meta_path = _paths(index_dir)
    faiss.write_index(index, index_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


def add(text: str, meta: Dict[str, Any]) -> bool:
    """Embed `text`, append it with its metadata, and persist. Creates the index if needed."""
    if not _state["loaded"]:
        load()
    if not HAS_DEPS or not text or not text.strip():
        return False

    try:
        vec = embed([text])
        record = {"text": text[:MAX_TEXT_CHARS], **meta}
        index = _state["index"]
        if index is not None and index.ntotal:
            scores, ids = index.search(vec, 1)
            if scores[0][0] >= DUPLICATE_SIMILARITY:
                _state["meta"][ids[0][0]] = record  # latest decision wins
                save(index, _state["meta"])
                return True
        if _state["index"] is None:
            _state["index"] = faiss.IndexFlatIP(vec.shape[1])
            _state["meta"] = []
        _state["index"].add(vec)
        _state["meta"].append(record)
        save(_state["index"], _state["meta"])
        return True
    except Exception as e:
        print(f"[VectorStore] add failed: {e}")
        return False


def size() -> int:
    return _state["index"].ntotal if _state["index"] is not None else 0


def search(text: str, k: int = 3) -> List[Dict[str, Any]]:
    """Top-k most similar stored cases: [{text, categories, decision, source, similarity}]."""
    if not _state["loaded"]:
        load()
    index = _state["index"]
    if not HAS_DEPS or index is None or index.ntotal == 0 or not text or not text.strip():
        return []

    try:
        k = max(1, min(int(k), index.ntotal))
        scores, ids = index.search(embed([text]), k)
        results = []
        for score, i in zip(scores[0], ids[0]):
            if i < 0 or score < MIN_SIMILARITY:
                continue
            m = _state["meta"][i]
            results.append({
                "text": m.get("text", ""),
                "categories": m.get("categories", []),
                "decision": m.get("decision", ""),
                "source": m.get("source", ""),
                "similarity": round(float(score), 4),
            })
        return results
    except Exception as e:
        print(f"[VectorStore] search failed: {e}")
        return []
