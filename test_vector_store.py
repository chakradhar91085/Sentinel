"""
Tests for the "similar past cases" FAISS index.

Run:
    python -m pytest test_vector_store.py -q
"""

import vector_store


def test_search_returns_results(tmp_path):
    vector_store.load(str(tmp_path))
    vector_store.add("You are a complete idiot and nobody likes you.", {"categories": ["insult"], "source": "test", "decision": "toxic"})
    vector_store.add("Thanks for the quick review, much appreciated!", {"categories": [], "source": "test", "decision": "clean"})

    results = vector_store.search("you absolute idiot", k=2)

    assert len(results) == 2
    assert results[0]["decision"] == "toxic"
    assert results[0]["similarity"] > results[1]["similarity"]
    assert set(results[0]) == {"text", "categories", "decision", "source", "similarity"}


def test_empty_index_returns_empty_list(tmp_path):
    assert vector_store.load(str(tmp_path)) is False
    assert vector_store.search("anything at all") == []


def test_resolved_queue_item_becomes_searchable(tmp_path):
    from fastapi.testclient import TestClient
    import app as sentinel_app

    vector_store.load(str(tmp_path))
    text = "Get off this server, you worthless clown."
    sentinel_app.MODERATOR_QUEUE.insert(0, {
        "id": "test-item", "text": text, "score": 0.9, "severity": "critical",
        "action": "QUARANTINE", "reason": "test", "categories": ["insult"],
        "similar_cases": [], "timestamp": "00:00:00", "status": "PENDING",
    })

    res = TestClient(sentinel_app.app).post("/api/queue/action", json={"item_id": "test-item", "action": "BLOCK"})
    assert res.status_code == 200

    top = vector_store.search(text, k=1)[0]
    assert top["text"] == text
    assert top["decision"] == "BLOCK"
    assert top["source"] == "moderator"
    assert (tmp_path / "index.faiss").exists() and (tmp_path / "meta.json").exists()
