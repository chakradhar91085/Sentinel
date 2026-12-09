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

    assert results and results[0]["decision"] == "toxic"
    assert all(r["similarity"] >= vector_store.MIN_SIMILARITY for r in results)
    assert set(results[0]) == {"text", "categories", "decision", "source", "similarity"}


def test_re_adding_same_text_updates_instead_of_duplicating(tmp_path):
    vector_store.load(str(tmp_path))
    vector_store.add("Get lost, clown.", {"categories": ["insult"], "source": "moderator", "decision": "ALLOW"})
    vector_store.add("Get lost, clown.", {"categories": ["insult"], "source": "moderator", "decision": "BLOCK"})

    assert vector_store.size() == 1
    assert vector_store.search("Get lost, clown.", k=3)[0]["decision"] == "BLOCK"


def test_empty_index_returns_empty_list(tmp_path):
    assert vector_store.load(str(tmp_path)) is False
    assert vector_store.search("anything at all") == []


def test_resolved_queue_item_becomes_searchable(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import app as sentinel_app

    monkeypatch.setattr(sentinel_app, "ADMIN_KEY", "test-key")
    vector_store.load(str(tmp_path))
    text = "Get off this server, you worthless clown."
    sentinel_app.MODERATOR_QUEUE.insert(0, {
        "id": "test-item", "text": text, "score": 0.9, "severity": "critical",
        "action": "QUARANTINE", "reason": "test", "categories": ["insult"],
        "similar_cases": [], "timestamp": "00:00:00", "status": "PENDING",
    })

    res = TestClient(sentinel_app.app).post("/api/queue/action", json={"item_id": "test-item", "action": "BLOCK"},
                                            headers={"X-API-Key": "test-key"})
    assert res.status_code == 200

    top = vector_store.search(text, k=1)[0]
    assert top["text"] == text
    assert top["decision"] == "BLOCK"
    assert top["source"] == "moderator"
    assert (tmp_path / "index.faiss").exists() and (tmp_path / "meta.json").exists()
